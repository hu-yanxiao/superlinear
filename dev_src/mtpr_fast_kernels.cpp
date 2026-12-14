// Exact, dense legacy Static/Effect CPU kernels. Adapted from the MPtrj
// Superlinear snapshot e7e41ca. Unsupported layouts use the native implementation.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <limits>
#include <string>
#include <vector>

#include "mtpr.h"
#include "rd_m0_angular.h"

#ifdef MLIP_INTEL_MKL
#	include <mkl_cblas.h>
#else
#	include <cblas.h>
#endif

namespace {

constexpr int kFastMaxSHL = 6;
constexpr int kFastMaxSHComp = (kFastMaxSHL + 1) * (kFastMaxSHL + 1); // 49
constexpr int kFastMaxRBSize = 64;
constexpr int kFastMaxMu = 64;

inline bool FastSHDisabledByEnv()
{
	static const bool disabled = []() {
		const char* v = std::getenv("SUS2_FAST_DISABLE");
		return v != nullptr && std::strcmp(v, "0") != 0 && std::strcmp(v, "") != 0;
	}();
	return disabled;
}

inline bool FastIsLmpTable(const AnyRadialBasis* rb)
{
	if (rb == nullptr)
		return true;
	const std::string t = const_cast<AnyRadialBasis*>(rb)->GetRBTypeString();
	return t == "RBChebyshev_sss_lmp" || t == "RBChebyshev_sss_rational_lmp";
}

// Optional zero-overhead-when-disabled sub-phase profiler (SUS2_FAST_SUBPROF=1)
struct FastSubProf {
	bool enabled = false;
	long geom_hits = 0, geom_misses = 0, geom_scratch_hits = 0, geom_scratch_fills = 0;
	long build_calls = 0, fwd_calls = 0, comb_calls = 0, comb_fm_hits = 0, tang_calls = 0, sp_calls = 0;
	long sta_fwd_calls = 0, sta_bwd_calls = 0, sta_reuse_hits = 0;
	int n_outer_prods = 0, n_gate_prods = 0, eb_cnt = 0;
	double t_geom = 0, t_rb = 0, t_gmom = 0;
	double t_fwd_mom = 0, t_fwd_prod = 0, t_fwd_frc = 0;
	double t_comb_tang = 0, t_comb_prod = 0, t_comb_param = 0;
	double t_tang_e = 0, t_tang_prod = 0, t_tang_param = 0;
	double t_sp_prod = 0, t_sp_param = 0;
	double t_sta_rb = 0, t_sta_mom = 0, t_sta_frc = 0;
	double t_sta_bwd_tang = 0, t_sta_bwd_prod = 0, t_sta_bwd_param = 0;

	FastSubProf()
	{
		const char* v = std::getenv("SUS2_FAST_SUBPROF");
		enabled = (v != nullptr && v[0] != '0' && v[0] != '\0');
	}
	~FastSubProf()
	{
		if (!enabled)
			return;
		std::cerr << "[FAST_SUBPROF] geom_hits=" << geom_hits << " geom_misses=" << geom_misses
		          << " scratch_hits=" << geom_scratch_hits << " scratch_fills=" << geom_scratch_fills
		          << " perm_cache_mb=" << (static_cast<double>(Neighborhoods::GlobalSHGeomCachedBytes().load(std::memory_order_relaxed)) / (1024.0 * 1024.0))
		          << " outer_prods=" << n_outer_prods << " gate_prods=" << n_gate_prods
		          << " eb=" << eb_cnt << "\n";
		if (build_calls)
			std::cerr << "[FAST_SUBPROF_BUILD] calls=" << build_calls
			          << " geom_ms=" << t_geom * 1e3
			          << " rb_and_mu_ms=" << t_rb * 1e3
			          << " gmom_ms=" << t_gmom * 1e3 << "\n";
		if (fwd_calls)
			std::cerr << "[FAST_SUBPROF_FWD] calls=" << fwd_calls
			          << " mom_ms=" << t_fwd_mom * 1e3
			          << " prod_ms=" << t_fwd_prod * 1e3
			          << " frc_ms=" << t_fwd_frc * 1e3 << "\n";
		if (comb_calls)
			std::cerr << "[FAST_SUBPROF_COMB] calls=" << comb_calls
			          << " fm_hits=" << comb_fm_hits
			          << " tang_ms=" << t_comb_tang * 1e3
			          << " prod_ms=" << t_comb_prod * 1e3
			          << " param_ms=" << t_comb_param * 1e3 << "\n";
		if (tang_calls)
			std::cerr << "[FAST_SUBPROF_TANG] calls=" << tang_calls
			          << " edge_ms=" << t_tang_e * 1e3
			          << " prod_ms=" << t_tang_prod * 1e3
			          << " param_ms=" << t_tang_param * 1e3 << "\n";
		if (sp_calls)
			std::cerr << "[FAST_SUBPROF_SP] calls=" << sp_calls
			          << " prod_ms=" << t_sp_prod * 1e3
			          << " param_ms=" << t_sp_param * 1e3 << "\n";
		if (sta_fwd_calls || sta_bwd_calls)
			std::cerr << "[FAST_SUBPROF_STA] fwd=" << sta_fwd_calls
			          << " bwd=" << sta_bwd_calls << " reuse=" << sta_reuse_hits
			          << " rb_ms=" << t_sta_rb * 1e3
			          << " mom_ms=" << t_sta_mom * 1e3
			          << " frc_ms=" << t_sta_frc * 1e3
			          << " bwd_tang_ms=" << t_sta_bwd_tang * 1e3
			          << " bwd_prod_ms=" << t_sta_bwd_prod * 1e3
			          << " bwd_param_ms=" << t_sta_bwd_param * 1e3 << "\n";
	}
};

thread_local FastSubProf g_sp;

inline double sp_now()
{
	return g_sp.enabled
		? std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count()
		: 0.0;
}

// ----------------------------------------------------------------------------
// 8-lane SIMD Chebyshev_sss & Chebyshev_sss_rational evaluators.
// Exact algebraic match to RadialBasis_Chebyshev_sss::RB_Calc in radial_basis.cpp.
// Uses #pragma omp simd on lane=0..7 (zero cross-lane FP reassociation -> IEEE-754 exact!).
// ----------------------------------------------------------------------------
// The scaling index alone is insufficient when k changes the coordinate
// warp or the angular shell has a separate cutoff. Evaluate each of these
// distinct groups once per ordered edge. Reuse the existing basis for the
// mixed derivatives, then feed the same lane-major contraction and GEMM
// pullback as a symmetric basis. Padding lanes repeat a valid input.
template<int Mode>
inline void EvalMappedLane8(AnyRadialBasis& basis,int k,double cutoff,double factor,
                            const double* r,const double* slope,const double* shift,
                            double* value,double* dr=nullptr,double* da=nullptr,
                            double* dra=nullptr,double* ds=nullptr,double* drs=nullptr)
{
	const int R=basis.rb_size;
	for (int t=0;t<8;++t) {
		basis.RB_CalcForCutoff(r[t],slope[t],shift[t],k,cutoff,Mode);
		const auto* v=basis.rb_vals.data();
		const auto* d=basis.rb_ders.data();
		for (int n=0;n<R;++n) {
			const int at=8*n+t;
			value[at]=factor*v[n];
			if (Mode) dr[at]=factor*d[n];
			if (Mode==2) {
				da[at]=factor*d[R+n]; dra[at]=factor*d[2*R+n];
				ds[at]=factor*d[3*R+n]; drs[at]=factor*d[4*R+n];
			}
		}
	}
}

inline void EvalRBChebyshevSSS_Lane8_Full(
	int R,
	double scale_total,
	const double* __restrict r,
	const double* __restrict cf,
	const double* __restrict cd,
	const double* __restrict scal,
	const double* __restrict s,
	double* __restrict vals,
	double* __restrict d0,
	double* __restrict d1,
	double* __restrict d2,
	double* __restrict d3,
	double* __restrict d4)
{
	double ksi[8], mult[8], mult_scal[8], mult_scal_r[8], mult_s[8], mult_s_r[8];
	double vp2[8], vp1[8], d0p2[8], d0p1[8], d1p2[8], d1p1[8];
	double d2p2[8], d2p1[8], d3p2[8], d3p1[8], d4p2[8], d4p1[8];
#pragma omp simd
	for (int lane = 0; lane < 8; ++lane) {
		const double dr_s = r[lane] - s[lane];
		const double sc = scal[lane];
		const double x = sc * dr_s * 0.5;
		const double k = std::tanh(x);
		const double der = 1.0 - k * k;
		const double dder = -2.0 * k * der;
		const double m = der * sc * 0.5;
		const double msr = -dder * sc * sc * 0.25;
		const double mscr = der * 0.5 + dder * dr_s * sc * 0.25;
		const double msc = der * dr_s * 0.5;
		const double ms = -m;

		ksi[lane] = k;
		mult[lane] = m;
		mult_scal[lane] = msc;
		mult_scal_r[lane] = mscr;
		mult_s[lane] = ms;
		mult_s_r[lane] = msr;

		const double scf = scale_total * cf[lane];
		const double scd = scale_total * cd[lane];
		vp2[lane] = scf; vals[lane] = scf;
		d0p2[lane] = scd; d0[lane] = scd;
		d1p2[lane] = 0.0; d1[lane] = 0.0;
		d2p2[lane] = 0.0; d2[lane] = 0.0;
		d3p2[lane] = 0.0; d3[lane] = 0.0;
		d4p2[lane] = 0.0; d4[lane] = 0.0;

		if (R > 1) {
			const double v1 = k * scf;
			const double q0 = m * scf + k * scd;
			const double q1 = msc * scf;
			const double q2 = mscr * scf + msc * scd;
			const double q3 = ms * scf;
			const double q4 = msr * scf + ms * scd;
			vp1[lane] = v1; vals[8 + lane] = v1;
			d0p1[lane] = q0; d0[8 + lane] = q0;
			d1p1[lane] = q1; d1[8 + lane] = q1;
			d2p1[lane] = q2; d2[8 + lane] = q2;
			d3p1[lane] = q3; d3[8 + lane] = q3;
			d4p1[lane] = q4; d4[8 + lane] = q4;
		}
	}
	for (int i = 2; i < R; ++i) {
		double* __restrict vo = vals + i * 8;
		double* __restrict o0 = d0 + i * 8;
		double* __restrict o1 = d1 + i * 8;
		double* __restrict o2 = d2 + i * 8;
		double* __restrict o3 = d3 + i * 8;
		double* __restrict o4 = d4 + i * 8;
#pragma omp simd
		for (int lane = 0; lane < 8; ++lane) {
			const double k = ksi[lane];
			const double v1 = vp1[lane];
			const double q0_1 = d0p1[lane];
			const double q1_1 = d1p1[lane];
			const double q2_1 = d2p1[lane];
			const double q3_1 = d3p1[lane];
			const double q4_1 = d4p1[lane];
			const double v0 = 2.0 * k * v1 - vp2[lane];
			const double q0 = 2.0 * (mult[lane] * v1 + k * q0_1) - d0p2[lane];
			const double q1 = 2.0 * (mult_scal[lane] * v1 + k * q1_1) - d1p2[lane];
			const double q2 = 2.0 * (mult_scal_r[lane] * v1 + mult[lane] * q1_1
				+ k * q2_1 + mult_scal[lane] * q0_1) - d2p2[lane];
			const double q3 = 2.0 * (mult_s[lane] * v1 + k * q3_1) - d3p2[lane];
			const double q4 = 2.0 * (mult_s_r[lane] * v1 + mult[lane] * q3_1
				+ k * q4_1 + mult_s[lane] * q0_1) - d4p2[lane];
			vp2[lane] = v1; vp1[lane] = v0; vo[lane] = v0;
			d0p2[lane] = q0_1; d0p1[lane] = q0; o0[lane] = q0;
			d1p2[lane] = q1_1; d1p1[lane] = q1; o1[lane] = q1;
			d2p2[lane] = q2_1; d2p1[lane] = q2; o2[lane] = q2;
			d3p2[lane] = q3_1; d3p1[lane] = q3; o3[lane] = q3;
			d4p2[lane] = q4_1; d4p1[lane] = q4; o4[lane] = q4;
		}
	}
}

inline void EvalRBChebyshevSSS_Lane8_RDer(
	int R,
	double scale_total,
	const double* __restrict r,
	const double* __restrict cf,
	const double* __restrict cd,
	const double* __restrict scal,
	const double* __restrict s,
	double* __restrict vals,
	double* __restrict d0)
{
	double ksi[8], mult[8], vp2[8], vp1[8], d0p2[8], d0p1[8];
#pragma omp simd
	for (int lane = 0; lane < 8; ++lane) {
		const double x = scal[lane] * (r[lane] - s[lane]) * 0.5;
		const double k = std::tanh(x);
		const double m = (1.0 - k * k) * scal[lane] * 0.5;
		ksi[lane] = k;
		mult[lane] = m;
		const double scf = scale_total * cf[lane];
		const double scd = scale_total * cd[lane];
		vp2[lane] = scf; vals[lane] = scf;
		d0p2[lane] = scd; d0[lane] = scd;
		if (R > 1) {
			const double v1 = k * scf;
			const double q0 = m * scf + k * scd;
			vp1[lane] = v1; vals[8 + lane] = v1;
			d0p1[lane] = q0; d0[8 + lane] = q0;
		}
	}
	for (int i = 2; i < R; ++i) {
		double* __restrict vo = vals + i * 8;
		double* __restrict o0 = d0 + i * 8;
#pragma omp simd
		for (int lane = 0; lane < 8; ++lane) {
			const double k = ksi[lane];
			const double v1 = vp1[lane];
			const double q0_1 = d0p1[lane];
			const double v0 = 2.0 * k * v1 - vp2[lane];
			const double q0 = 2.0 * (mult[lane] * v1 + k * q0_1) - d0p2[lane];
			vp2[lane] = v1; vp1[lane] = v0; vo[lane] = v0;
			d0p2[lane] = q0_1; d0p1[lane] = q0; o0[lane] = q0;
		}
	}
}

inline void EvalRBChebyshevSSS_Lane8_ValOnly(
	int R,
	double scale_total,
	const double* __restrict r,
	const double* __restrict cf,
	const double* __restrict scal,
	const double* __restrict s,
	double* __restrict vals)
{
	double ksi[8], vp2[8], vp1[8];
#pragma omp simd
	for (int lane = 0; lane < 8; ++lane) {
		const double x = scal[lane] * (r[lane] - s[lane]) * 0.5;
		const double k = std::tanh(x);
		ksi[lane] = k;
		const double scf = scale_total * cf[lane];
		vp2[lane] = scf; vals[lane] = scf;
		if (R > 1) {
			const double v1 = k * scf;
			vp1[lane] = v1; vals[8 + lane] = v1;
		}
	}
	for (int i = 2; i < R; ++i) {
		double* __restrict vo = vals + i * 8;
#pragma omp simd
		for (int lane = 0; lane < 8; ++lane) {
			const double v1 = vp1[lane];
			const double v0 = 2.0 * ksi[lane] * v1 - vp2[lane];
			vp2[lane] = v1; vp1[lane] = v0; vo[lane] = v0;
		}
	}
}

inline void EvalRBChebyshevSSSRational_Lane8_Full(
	int R,
	double scale_total,
	const double* __restrict r,
	const double* __restrict cf,
	const double* __restrict cd,
	const double* __restrict scal,
	const double* __restrict s,
	double* __restrict vals,
	double* __restrict d0,
	double* __restrict d1,
	double* __restrict d2,
	double* __restrict d3,
	double* __restrict d4)
{
	double ksi[8], mult[8], mult_scal[8], mult_scal_r[8], mult_s[8], mult_s_r[8];
	double vp2[8], vp1[8], d0p2[8], d0p1[8], d1p2[8], d1p1[8];
	double d2p2[8], d2p1[8], d3p2[8], d3p1[8], d4p2[8], d4p1[8];
#pragma omp simd
	for (int lane = 0; lane < 8; ++lane) {
		const double dr_s = r[lane] - s[lane];
		const double sc = scal[lane];
		const double x = sc * dr_s * 0.5;
		const double inv = 1.0 / std::sqrt(1.0 + x * x);
		const double k = x * inv;
		const double inv2 = inv * inv;
		const double der = inv * inv2;
		const double dder = -3.0 * x * der * inv2;
		const double m = der * sc * 0.5;
		const double msr = -dder * sc * sc * 0.25;
		const double mscr = der * 0.5 + dder * dr_s * sc * 0.25;
		const double msc = der * dr_s * 0.5;
		const double ms = -m;

		ksi[lane] = k;
		mult[lane] = m;
		mult_scal[lane] = msc;
		mult_scal_r[lane] = mscr;
		mult_s[lane] = ms;
		mult_s_r[lane] = msr;

		const double scf = scale_total * cf[lane];
		const double scd = scale_total * cd[lane];
		vp2[lane] = scf; vals[lane] = scf;
		d0p2[lane] = scd; d0[lane] = scd;
		d1p2[lane] = 0.0; d1[lane] = 0.0;
		d2p2[lane] = 0.0; d2[lane] = 0.0;
		d3p2[lane] = 0.0; d3[lane] = 0.0;
		d4p2[lane] = 0.0; d4[lane] = 0.0;
		if (R > 1) {
			const double v1 = k * scf;
			const double q0 = m * scf + k * scd;
			const double q1 = msc * scf;
			const double q2 = mscr * scf + msc * scd;
			const double q3 = ms * scf;
			const double q4 = msr * scf + ms * scd;
			vp1[lane] = v1; vals[8 + lane] = v1;
			d0p1[lane] = q0; d0[8 + lane] = q0;
			d1p1[lane] = q1; d1[8 + lane] = q1;
			d2p1[lane] = q2; d2[8 + lane] = q2;
			d3p1[lane] = q3; d3[8 + lane] = q3;
			d4p1[lane] = q4; d4[8 + lane] = q4;
		}
	}
	for (int i = 2; i < R; ++i) {
		double* __restrict vo = vals + i * 8;
		double* __restrict o0 = d0 + i * 8;
		double* __restrict o1 = d1 + i * 8;
		double* __restrict o2 = d2 + i * 8;
		double* __restrict o3 = d3 + i * 8;
		double* __restrict o4 = d4 + i * 8;
#pragma omp simd
		for (int lane = 0; lane < 8; ++lane) {
			const double k = ksi[lane];
			const double v1 = vp1[lane];
			const double q0_1 = d0p1[lane];
			const double q1_1 = d1p1[lane];
			const double q2_1 = d2p1[lane];
			const double q3_1 = d3p1[lane];
			const double q4_1 = d4p1[lane];
			const double v0 = 2.0 * k * v1 - vp2[lane];
			const double q0 = 2.0 * (mult[lane] * v1 + k * q0_1) - d0p2[lane];
			const double q1 = 2.0 * (mult_scal[lane] * v1 + k * q1_1) - d1p2[lane];
			const double q2 = 2.0 * (mult_scal_r[lane] * v1 + mult[lane] * q1_1
				+ k * q2_1 + mult_scal[lane] * q0_1) - d2p2[lane];
			const double q3 = 2.0 * (mult_s[lane] * v1 + k * q3_1) - d3p2[lane];
			const double q4 = 2.0 * (mult_s_r[lane] * v1 + mult[lane] * q3_1
				+ k * q4_1 + mult_s[lane] * q0_1) - d4p2[lane];
			vp2[lane] = v1; vp1[lane] = v0; vo[lane] = v0;
			d0p2[lane] = q0_1; d0p1[lane] = q0; o0[lane] = q0;
			d1p2[lane] = q1_1; d1p1[lane] = q1; o1[lane] = q1;
			d2p2[lane] = q2_1; d2p1[lane] = q2; o2[lane] = q2;
			d3p2[lane] = q3_1; d3p1[lane] = q3; o3[lane] = q3;
			d4p2[lane] = q4_1; d4p1[lane] = q4; o4[lane] = q4;
		}
	}
}

inline void EvalRBChebyshevSSSRational_Lane8_RDer(
	int R,
	double scale_total,
	const double* __restrict r,
	const double* __restrict cf,
	const double* __restrict cd,
	const double* __restrict scal,
	const double* __restrict s,
	double* __restrict vals,
	double* __restrict d0)
{
	double ksi[8], mult[8], vp2[8], vp1[8], d0p2[8], d0p1[8];
#pragma omp simd
	for (int lane = 0; lane < 8; ++lane) {
		const double x = scal[lane] * (r[lane] - s[lane]) * 0.5;
		const double inv = 1.0 / std::sqrt(1.0 + x * x);
		const double k = x * inv;
		const double m = (inv * inv * inv) * scal[lane] * 0.5;
		ksi[lane] = k;
		mult[lane] = m;
		const double scf = scale_total * cf[lane];
		const double scd = scale_total * cd[lane];
		vp2[lane] = scf; vals[lane] = scf;
		d0p2[lane] = scd; d0[lane] = scd;
		if (R > 1) {
			const double v1 = k * scf;
			const double q0 = m * scf + k * scd;
			vp1[lane] = v1; vals[8 + lane] = v1;
			d0p1[lane] = q0; d0[8 + lane] = q0;
		}
	}
	for (int i = 2; i < R; ++i) {
		double* __restrict vo = vals + i * 8;
		double* __restrict o0 = d0 + i * 8;
#pragma omp simd
		for (int lane = 0; lane < 8; ++lane) {
			const double k = ksi[lane];
			const double v1 = vp1[lane];
			const double q0_1 = d0p1[lane];
			const double v0 = 2.0 * k * v1 - vp2[lane];
			const double q0 = 2.0 * (mult[lane] * v1 + k * q0_1) - d0p2[lane];
			vp2[lane] = v1; vp1[lane] = v0; vo[lane] = v0;
			d0p2[lane] = q0_1; d0p1[lane] = q0; o0[lane] = q0;
		}
	}
}

inline void EvalRBChebyshevSSSRational_Lane8_ValOnly(
	int R,
	double scale_total,
	const double* __restrict r,
	const double* __restrict cf,
	const double* __restrict scal,
	const double* __restrict s,
	double* __restrict vals)
{
	double ksi[8], vp2[8], vp1[8];
#pragma omp simd
	for (int lane = 0; lane < 8; ++lane) {
		const double x = scal[lane] * (r[lane] - s[lane]) * 0.5;
		const double k = x / std::sqrt(1.0 + x * x);
		ksi[lane] = k;
		const double scf = scale_total * cf[lane];
		vp2[lane] = scf; vals[lane] = scf;
		if (R > 1) {
			const double v1 = k * scf;
			vp1[lane] = v1; vals[8 + lane] = v1;
		}
	}
	for (int i = 2; i < R; ++i) {
		double* __restrict vo = vals + i * 8;
#pragma omp simd
		for (int lane = 0; lane < 8; ++lane) {
			const double v1 = vp1[lane];
			const double v0 = 2.0 * ksi[lane] * v1 - vp2[lane];
			vp2[lane] = v1; vp1[lane] = v0; vo[lane] = v0;
		}
	}
}

enum class MuAccumMode {
	kValOnly,
	kValAndCoordWdy,
	kValAndSaNoWdy
};

inline bool FastBwdUseDenseGemmForVal()
{
	static const bool use_gemm = []() {
		const char* v = std::getenv("SUS2_FAST_BWD_GEMM_VAL");
		if (v != nullptr && std::strcmp(v, "0") == 0)
			return false;
		return true;
	}();
	return use_gemm;
}

// Pad matrix leading dimension to an odd multiple of 8 doubles (64B AVX-512 aligned,
// never a multiple of 16 doubles / 128B) to eliminate Skylake-SP 4K-aliasing & L1D
// set-conflict thrashing on power-of-2 K_mu / sh_count (e.g. 16 -> 24, 32 -> 40).
inline int PadLdNo4KAlias(int n)
{
	const int a = (n + 7) & ~7;
	return ((a & 15) == 0) ? (a + 8) : a;
}

// Compute val_accum (and coord_accum/sa_accum when requested) across all n_nbh edges
// from stacked per-atom dense matrix D_both:
//   - kValOnly        : D_both is [K_mu x sh_count] = D_dmom;
//                       vc_out is [n_nbh x vc_stride] (val at [0..K_mu)).
//   - kValAndSaNoWdy  : D_both is [2*K_mu x sh_count] = [D_dmom; D_sed];
//                       vc_out is [n_nbh x vc_stride] (val at [0..K_mu), sa at [K_mu..2*K_mu)).
//                       Computed in ONE single MKL cblas_dgemm!
//   - kValAndCoordWdy : D_both is [2*K_mu x sh_count] = [D_dmom; D_sed];
//                       vc_out is [n_nbh x vc_stride] (val at [0..K_mu), coord at [K_mu..2*K_mu)).
//                       Computed in TWO MKL cblas_dgemm calls (reads Y once, 2x wider N)!
inline void ComputeAtomMuAccum(
	MuAccumMode mode,
	int n_nbh,
	int K_mu,
	int sh_count,
	const double* __restrict Y,
	const double* __restrict WdY,
	const double* __restrict D_both,
	const int* __restrict mu_h_beg,
	const int* __restrict mu_h_end,
	double* __restrict vc_out,
	int vc_stride)
{
	if (n_nbh <= 0 || K_mu <= 0)
		return;
	const double* __restrict D_dmom = D_both;
	const double* __restrict D_sed = D_both + static_cast<size_t>(K_mu) * sh_count;
	if (FastBwdUseDenseGemmForVal() && n_nbh >= 8) {
		if (mode == MuAccumMode::kValOnly) {
			cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
			            n_nbh, K_mu, sh_count,
			            1.0, Y, sh_count, D_dmom, sh_count,
			            0.0, vc_out, vc_stride);
		} else if (mode == MuAccumMode::kValAndSaNoWdy) {
			cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
			            n_nbh, 2 * K_mu, sh_count,
			            1.0, Y, sh_count, D_both, sh_count,
			            0.0, vc_out, vc_stride);
		} else {
			cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
			            n_nbh, 2 * K_mu, sh_count,
			            1.0, Y, sh_count, D_both, sh_count,
			            0.0, vc_out, vc_stride);
			cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
			            n_nbh, K_mu, sh_count,
			            1.0, WdY, sh_count, D_sed, sh_count,
			            1.0, vc_out, vc_stride);
		}
		return;
	}

	double y_tile[kFastMaxSHComp * 8];
	double wdy_tile[kFastMaxSHComp * 8];
	for (int j0 = 0; j0 < n_nbh; j0 += 8) {
		const int cnt = std::min(8, n_nbh - j0);
		for (int lane = 0; lane < cnt; ++lane) {
			const double* __restrict y_row = Y + static_cast<size_t>(j0 + lane) * sh_count;
			for (int h = 0; h < sh_count; ++h)
				y_tile[h * 8 + lane] = y_row[h];
		}
		for (int lane = cnt; lane < 8; ++lane) {
			for (int h = 0; h < sh_count; ++h)
				y_tile[h * 8 + lane] = 0.0;
		}
		if (mode == MuAccumMode::kValAndCoordWdy) {
			for (int lane = 0; lane < cnt; ++lane) {
				const double* __restrict w_row = WdY + static_cast<size_t>(j0 + lane) * sh_count;
				for (int h = 0; h < sh_count; ++h)
					wdy_tile[h * 8 + lane] = w_row[h];
			}
			for (int lane = cnt; lane < 8; ++lane) {
				for (int h = 0; h < sh_count; ++h)
					wdy_tile[h * 8 + lane] = 0.0;
			}
		}

		if (mode == MuAccumMode::kValAndCoordWdy) {
			for (int mu = 0; mu < K_mu; ++mu) {
				const int hb = mu_h_beg[mu];
				const int he = mu_h_end[mu];
				double va8[8] = {}, ca8[8] = {};
				if (hb < he) {
					const double* __restrict dm_row = D_dmom + static_cast<size_t>(mu) * sh_count;
					const double* __restrict ds_row = D_sed + static_cast<size_t>(mu) * sh_count;
					for (int h = hb; h < he; ++h) {
						const double dm = dm_row[h];
						const double ds = ds_row[h];
						const double* __restrict yh = y_tile + h * 8;
						const double* __restrict wh = wdy_tile + h * 8;
#pragma omp simd
						for (int lane = 0; lane < 8; ++lane) {
							va8[lane] += dm * yh[lane] + ds * wh[lane];
							ca8[lane] += ds * yh[lane];
						}
					}
				}
				for (int lane = 0; lane < cnt; ++lane) {
					double* __restrict row = vc_out + static_cast<size_t>(j0 + lane) * vc_stride;
					row[mu] = va8[lane];
					row[K_mu + mu] = ca8[lane];
				}
			}
		} else if (mode == MuAccumMode::kValAndSaNoWdy) {
			for (int mu = 0; mu < K_mu; ++mu) {
				const int hb = mu_h_beg[mu];
				const int he = mu_h_end[mu];
				double va8[8] = {}, ca8[8] = {};
				if (hb < he) {
					const double* __restrict dm_row = D_dmom + static_cast<size_t>(mu) * sh_count;
					const double* __restrict ds_row = D_sed + static_cast<size_t>(mu) * sh_count;
					for (int h = hb; h < he; ++h) {
						const double dm = dm_row[h];
						const double ds = ds_row[h];
						const double* __restrict yh = y_tile + h * 8;
#pragma omp simd
						for (int lane = 0; lane < 8; ++lane) {
							va8[lane] += dm * yh[lane];
							ca8[lane] += ds * yh[lane];
						}
					}
				}
				for (int lane = 0; lane < cnt; ++lane) {
					double* __restrict row = vc_out + static_cast<size_t>(j0 + lane) * vc_stride;
					row[mu] = va8[lane];
					row[K_mu + mu] = ca8[lane];
				}
			}
		} else {
			for (int mu = 0; mu < K_mu; ++mu) {
				const int hb = mu_h_beg[mu];
				const int he = mu_h_end[mu];
				double va8[8] = {};
				if (hb < he) {
					const double* __restrict dm_row = D_dmom + static_cast<size_t>(mu) * sh_count;
					for (int h = hb; h < he; ++h) {
						const double dm = dm_row[h];
						const double* __restrict yh = y_tile + h * 8;
#pragma omp simd
						for (int lane = 0; lane < 8; ++lane)
							va8[lane] += dm * yh[lane];
					}
				}
				for (int lane = 0; lane < cnt; ++lane)
					vc_out[static_cast<size_t>(j0 + lane) * vc_stride + mu] = va8[lane];
			}
		}
	}
}

// Zero-copy cblas_dgemm radial coefficient gradient accumulation for one scaling block:
//   G_rad[mu_list[0..n_mu-1], 0..R-1] += W_v^T * RB_v_sb (+ W_d^T * RB_d_sb)
// where W_v, W_d have shape [E x ldW] (columns 0..n_mu-1 correspond to mu_list[0..n_mu-1]),
// and RB_v_sb, RB_d_sb have shape [E x R] with row stride ldRB = sb_cnt * R.
inline void AccumRadialGradGemmSB(
	int n_mu,
	int R,
	int E,
	const double* __restrict W_v,
	const double* __restrict W_d,
	int ldW,
	const double* __restrict RB_v_sb,
	const double* __restrict RB_d_sb,
	int ldRB,
	bool mu_contiguous,
	const int* __restrict mu_list,
	double* __restrict grad_out,
	int rad_coeff_base,
	int rad_coeff_stride)
{
	if (n_mu <= 0 || R <= 0 || E <= 0)
		return;
	if (mu_contiguous && rad_coeff_stride >= R) {
		double* C_out = grad_out + rad_coeff_base + mu_list[0] * rad_coeff_stride;
		cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
		            n_mu, R, E,
		            1.0, W_v, ldW, RB_v_sb, ldRB,
		            1.0, C_out, rad_coeff_stride);
		if (W_d != nullptr) {
			cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
			            n_mu, R, E,
			            1.0, W_d, ldW, RB_d_sb, ldRB,
			            1.0, C_out, rad_coeff_stride);
		}
	} else {
		double G_tmp[kFastMaxMu * kFastMaxRBSize];
		cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
		            n_mu, R, E,
		            1.0, W_v, ldW, RB_v_sb, ldRB,
		            0.0, G_tmp, R);
		if (W_d != nullptr) {
			cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
			            n_mu, R, E,
			            1.0, W_d, ldW, RB_d_sb, ldRB,
			            1.0, G_tmp, R);
		}
		for (int k = 0; k < n_mu; ++k) {
			double* __restrict dst = grad_out + rad_coeff_base + mu_list[k] * rad_coeff_stride;
			const double* __restrict src = G_tmp + static_cast<size_t>(k) * R;
#pragma omp simd
			for (int xi = 0; xi < R; ++xi)
				dst[xi] += src[xi];
		}
	}
}

} // anonymous namespace

// ============================================================================
// Auxiliary L2-friendly flat tables (zero cross-TU calls in hot loops!)
// ============================================================================
struct MLMTPR::FastSHAux {
	// Full structural signature so RefreshFastSHCaches rebuilds aux whenever ANY
	// scaling map, K_, offset, K-rank, or gate layout changes after initial Load!
	bool sig_valid = false;
	int sig_K = -1;
	int sig_radial_off = -1;
	int sig_radial_blk = -1;
	int sig_lin_off = -1;
	bool sig_species_ro = false;
	bool sig_outer_krank_en = false;
	bool sig_outer_krank_dir = false;
	int sig_outer_krank_r = -1;
	bool sig_gate_en = false;
	bool sig_gate_sr = false;
	bool sig_gate_ds = false;
	bool sig_gate_krank_en = false;
	int sig_gate_krank_r = -1;
	int sig_gate_scalar_cnt = -1;
	int sig_gate_rad_off = -1;
	std::vector<int> sig_eb_to_sb;
	std::vector<int> sig_mu_to_eb;
	std::vector<int> sig_mu_to_K;

	// Single-slot reusable geometry scratch cache (prevents OOM on 1M+ structure datasets)
	Neighborhoods::StaticSHGeomCache scratch_geom_cache_;
	const Neighborhoods* scratch_geom_owner_ptr = nullptr;
	uint64_t scratch_geom_owner_uid = 0;

	// Compact L2-resident radial derivative cache: [edge * eval_block_count * R + eb * R + xi]
	// 5x smaller than two_layer_edge_radial_ders_cache_ (eliminates dead d1..d4 memory traffic!)
	std::vector<double> edge_rb_dr;
	size_t edge_rb_dr_edge_count = 0;

	// Scaling-block-deduplicated compact radial basis caches: [edge * sb_count * R + sb * R + xi]
	// For RBChebyshev_sss / RBChebyshev_sss_rational (angular_max_dist == max_dist),
	// basis evaluation depends only on scaling_block (sb in 0..K_-1), eliminating up to
	// sh_k_max-fold redundant tanh/Chebyshev evaluations when scaling_map == pair!
	std::vector<double> edge_sb_rb_vals;
	std::vector<double> edge_sb_rb_dr;
	size_t edge_sb_rb_edge_count = 0;
	std::vector<double> edge_gate_sb_rb_vals;
	std::vector<double> edge_gate_sb_rb_dr;
	size_t edge_gate_sb_rb_edge_count = 0;

	// Eval-block -> list of mus (outer & gate)
	int eval_block_count = 0;
	std::vector<int> eb_outer_mu_offsets;
	std::vector<int> eb_outer_mus;
	std::vector<int> eb_gate_dm_offsets;
	std::vector<int> eb_gate_dms;
	std::vector<int> eb_gate_mus; // parallel to eb_gate_dms

	// Scaling-block (deduplicated) -> list of mus (outer & gate)
	// A group is a scaling block for the common single-cutoff case,
	// or an actual (scaling block, radial k, cutoff) evaluation block.
	bool mapped_basis = false;
	int sb_count = 0;
	std::vector<int> sb_outer_mu_offsets;
	std::vector<int> sb_outer_mus;
	std::vector<uint8_t> sb_outer_mu_contiguous;
	std::vector<int> sb_outer_slope_base;
	std::vector<int> sb_outer_shift_base;
	std::vector<int> sb_gate_dm_offsets;
	std::vector<int> sb_gate_dms;
	std::vector<int> sb_gate_mus;
	std::vector<uint8_t> sb_gate_mu_contiguous;
	std::vector<uint8_t> sb_gate_dm_contiguous;
	std::vector<int> sb_gate_slope_base;
	std::vector<int> sb_gate_shift_base;

	// Active harmonic slice [h_beg, h_end) per mu (for block-l SIMD matrixization)
	std::vector<int> outer_mu_h_beg;
	std::vector<int> outer_mu_h_end;
	std::vector<int> gate_mu_h_beg;
	std::vector<int> gate_mu_h_end;

	// Hoisted scratch buffers for matrixized forward/backward kernels (zero heap allocs)
	std::vector<double> fwd_w_v;
	std::vector<double> fwd_w_d;
	std::vector<double> fwd_cv;
	std::vector<double> fwd_cd;
	std::vector<double> fwd_sa;
	std::vector<double> bwd_val_accum;
	std::vector<double> bwd_coord_accum;
	std::vector<double> bwd_w_v;
	std::vector<double> bwd_w_d;
	std::vector<double> bwd_scratch_wr;
	std::vector<double> bwd_scratch_wdy;
	std::vector<int> bwd_type_to_slot;
	std::vector<int> bwd_uniq_types;
	std::vector<double> bwd_ot_acc;
	std::vector<double> bwd_add_acc;
	std::vector<double> bwd_sig_acc;
	std::vector<double> bwd_shf_acc;

	// Flat index tables (eliminates all cross-TU offset/index calls!)
	bool species_readout = false;
	int lin_off = 0;
	int radial_coeff_base = 0;
	int outer_type_coeff_offset = 0;
	int outer_type_coeff_stride = 0;
	int additive_coeff_offset = 0;
	int gate_type_coeff_offset = 0;
	int gate_rad_coeff_offset = 0;
	int gate_rad_coeff_stride = 0;
	std::vector<int> outer_slope_base; // [eb]
	std::vector<int> outer_shift_base; // [eb]
	std::vector<int> gate_slope_base;  // [eb]
	std::vector<int> gate_shift_base;  // [eb]

	// Readout tables [type * M + i] (zero string compare in inner loops!)
	int M = 0;
	std::vector<uint16_t> scalar_nodes;        // [M]
	std::vector<int> readout_coeff_idx;        // [C * M]
	std::vector<double> readout_lc;            // [C * M]
	std::vector<double> readout_mc;            // [C * M] = lc * linear_mults[i]

	// Gate scalar moment indices [G]
	int gate_scalar_count = 0;
	std::vector<uint16_t> gate_scalar_nodes;   // [G]

	// Inline Outer KRank1 tables (eliminates ALL ContractOuterKRank1Values / BackpropOuterKRank1Adjoints cross-TU calls!)
	bool outer_krank_enabled = false;
	bool outer_krank_direct = false;
	bool outer_krank_trainable = false;
	int outer_krank_rank = 0;
	int outer_krank_k_max = 0;
	int outer_krank_sh_count = 0;
	std::vector<uint16_t> outer_krank_outer_idx; // [ch * H + h]
	std::vector<uint16_t> outer_krank_raw_idx;   // [h * K + k]
	std::vector<int> outer_krank_weight_idx;     // [ch * (L+1) * K + l * K + k]
	std::vector<uint8_t> outer_krank_l_of_h;     // [H]
	std::vector<double> outer_krank_w;           // [ch * H * K + h * K + k]

	// Inline Gate KRank tables (eliminates ALL ContractTwoLayerGateKRankValues / Backprop / WeightGrad cross-TU calls!)
	bool gate_krank_enabled = false;
	int gate_krank_rank = 0;
	int gate_krank_k_max = 0;
	int gate_krank_sh_count = 0;
	std::vector<uint16_t> gate_krank_outer_idx;  // [ch * H + h]
	std::vector<uint16_t> gate_krank_raw_idx;    // [h * K + k]
	std::vector<int> gate_krank_weight_idx;      // [ch * (L+1) * K + l * K + k]
	std::vector<double> gate_krank_w;            // [ch * H * K + h * K + k]
	std::vector<double> gate_krank_wgrad_buf;    // [rank * (L+1) * K]

	// Inline KRank operations
	inline void ContractOuterKRank(double* __restrict values) const
	{
		if (!outer_krank_enabled)
			return;
		const int H = outer_krank_sh_count;
		const int K = outer_krank_k_max;
		const uint16_t* __restrict oidx = outer_krank_outer_idx.data();
		const uint16_t* __restrict ridx = outer_krank_raw_idx.data();
		if (outer_krank_direct) {
			for (int h = 0; h < H; ++h) {
				double sum = 0.0;
				const uint16_t* __restrict rrow = ridx + h * K;
				for (int k = 0; k < K; ++k)
					sum += values[rrow[k]];
				values[oidx[h]] = sum;
			}
			return;
		}
		const double* __restrict w = outer_krank_w.data();
		for (int ch = 0; ch < outer_krank_rank; ++ch) {
			const uint16_t* __restrict och = oidx + ch * H;
			const double* __restrict wch = w + ch * H * K;
			for (int h = 0; h < H; ++h) {
				double sum = 0.0;
				const uint16_t* __restrict rrow = ridx + h * K;
				const double* __restrict wrow = wch + h * K;
				for (int k = 0; k < K; ++k)
					sum += wrow[k] * values[rrow[k]];
				values[och[h]] = sum;
			}
		}
	}

	inline void BackpropOuterKRank(double* __restrict adj) const
	{
		if (!outer_krank_enabled)
			return;
		const int H = outer_krank_sh_count;
		const int K = outer_krank_k_max;
		const uint16_t* __restrict oidx = outer_krank_outer_idx.data();
		const uint16_t* __restrict ridx = outer_krank_raw_idx.data();
		if (outer_krank_direct) {
			for (int h = 0; h < H; ++h) {
				const double oa = adj[oidx[h]];
				if (oa == 0.0)
					continue;
				const uint16_t* __restrict rrow = ridx + h * K;
				for (int k = 0; k < K; ++k)
					adj[rrow[k]] += oa;
			}
			return;
		}
		const double* __restrict w = outer_krank_w.data();
		for (int ch = 0; ch < outer_krank_rank; ++ch) {
			const uint16_t* __restrict och = oidx + ch * H;
			const double* __restrict wch = w + ch * H * K;
			for (int h = 0; h < H; ++h) {
				const double oa = adj[och[h]];
				if (oa == 0.0)
					continue;
				const uint16_t* __restrict rrow = ridx + h * K;
				const double* __restrict wrow = wch + h * K;
				for (int k = 0; k < K; ++k)
					adj[rrow[k]] += wrow[k] * oa;
			}
		}
	}

	inline void AccumOuterKRankWeightGrad(
		double* __restrict grad_out,
		double center_linear,
		const double* __restrict tot_adj,
		const double* __restrict mv,
		const double* __restrict ene_adj,
		const double* __restrict dsend) const
	{
		if (!outer_krank_trainable)
			return;
		const int H = outer_krank_sh_count;
		const int K = outer_krank_k_max;
		const int L1 = static_cast<int>(outer_krank_weight_idx.size()) / (outer_krank_rank * K);
		const uint16_t* __restrict oidx = outer_krank_outer_idx.data();
		const uint16_t* __restrict ridx = outer_krank_raw_idx.data();
		const uint8_t* __restrict lh = outer_krank_l_of_h.data();
		const int* __restrict widx = outer_krank_weight_idx.data();
		const bool has_t = (ene_adj != nullptr && dsend != nullptr);
		for (int ch = 0; ch < outer_krank_rank; ++ch) {
			const uint16_t* __restrict och = oidx + ch * H;
			const int* __restrict wich = widx + ch * L1 * K;
			for (int h = 0; h < H; ++h) {
				const int outer = och[h];
				const double ta = tot_adj[outer];
				const double ea = has_t ? ene_adj[outer] : 0.0;
				const int l = lh[h];
				const uint16_t* __restrict rrow = ridx + h * K;
				const int* __restrict wirow = wich + l * K;
				if (has_t) {
					for (int k = 0; k < K; ++k) {
						const int raw = rrow[k];
						grad_out[wirow[k]] += center_linear * (ta * mv[raw] + ea * dsend[raw]);
					}
				} else if (ta != 0.0) {
					const double cta = center_linear * ta;
					for (int k = 0; k < K; ++k)
						grad_out[wirow[k]] += cta * mv[rrow[k]];
				}
			}
		}
	}

	inline void ContractGateKRank(double* __restrict values) const
	{
		if (!gate_krank_enabled)
			return;
		const int H = gate_krank_sh_count;
		const int K = gate_krank_k_max;
		const uint16_t* __restrict oidx = gate_krank_outer_idx.data();
		const uint16_t* __restrict ridx = gate_krank_raw_idx.data();
		const double* __restrict w = gate_krank_w.data();
		for (int ch = 0; ch < gate_krank_rank; ++ch) {
			const uint16_t* __restrict och = oidx + ch * H;
			const double* __restrict wch = w + ch * H * K;
			for (int h = 0; h < H; ++h) {
				double sum = 0.0;
				const uint16_t* __restrict rrow = ridx + h * K;
				const double* __restrict wrow = wch + h * K;
				for (int k = 0; k < K; ++k)
					sum += wrow[k] * values[rrow[k]];
				values[och[h]] = sum;
			}
		}
	}

	inline void BackpropGateKRank(double* __restrict adj) const
	{
		if (!gate_krank_enabled)
			return;
		const int H = gate_krank_sh_count;
		const int K = gate_krank_k_max;
		const uint16_t* __restrict oidx = gate_krank_outer_idx.data();
		const uint16_t* __restrict ridx = gate_krank_raw_idx.data();
		const double* __restrict w = gate_krank_w.data();
		for (int ch = 0; ch < gate_krank_rank; ++ch) {
			const uint16_t* __restrict och = oidx + ch * H;
			const double* __restrict wch = w + ch * H * K;
			for (int h = 0; h < H; ++h) {
				const double oa = adj[och[h]];
				if (oa == 0.0)
					continue;
				const uint16_t* __restrict rrow = ridx + h * K;
				const double* __restrict wrow = wch + h * K;
				for (int k = 0; k < K; ++k)
					adj[rrow[k]] += wrow[k] * oa;
			}
		}
	}

	inline void AccumGateKRankWeightGrad(
		double* __restrict grad_out,
		const double* __restrict val_adj,
		const double* __restrict mv,
		const double* __restrict ene_adj,
		const double* __restrict gmt) const
	{
		if (!gate_krank_enabled)
			return;
		const int H = gate_krank_sh_count;
		const int K = gate_krank_k_max;
		const int L1 = static_cast<int>(gate_krank_weight_idx.size()) / (gate_krank_rank * K);
		const uint16_t* __restrict oidx = gate_krank_outer_idx.data();
		const uint16_t* __restrict ridx = gate_krank_raw_idx.data();
		const uint8_t* __restrict lh = outer_krank_l_of_h.data();
		const int* __restrict widx = gate_krank_weight_idx.data();
		const bool has_t = (ene_adj != nullptr && gmt != nullptr);
		for (int ch = 0; ch < gate_krank_rank; ++ch) {
			const uint16_t* __restrict och = oidx + ch * H;
			const int* __restrict wich = widx + ch * L1 * K;
			for (int h = 0; h < H; ++h) {
				const int outer = och[h];
				const double va = val_adj[outer];
				const double ea = has_t ? ene_adj[outer] : 0.0;
				const int l = lh[h];
				const uint16_t* __restrict rrow = ridx + h * K;
				const int* __restrict wirow = wich + l * K;
				if (has_t) {
					for (int k = 0; k < K; ++k) {
						const int raw = rrow[k];
						grad_out[wirow[k]] += va * mv[raw] + ea * gmt[raw];
					}
				} else if (va != 0.0) {
					for (int k = 0; k < K; ++k)
						grad_out[wirow[k]] += va * mv[rrow[k]];
				}
			}
		}
	}
};

// ============================================================================
// 1. Static Geometry & Spherical Harmonics Cache (Auto-Budget + Single-Slot Scratch)
//    - SUS2_SH_GEOM_SCRATCH=1      : Force single-slot scratch (~1 MB/rank, 0 permanent cache)
//    - SUS2_SH_GEOM_CACHE_MB=<N>   : Per-rank permanent cache budget in MiB (default: 128; 0: scratch only; -1: unlimited)
//    When the per-rank budget is exceeded, additional structures seamlessly spill into
//    a single reusable scratch slot with 100% forward->backward hit and 0.000e+00 exactness.
// ============================================================================
namespace {

struct SHGeomCachePolicy {
	bool force_scratch = false;
	size_t budget_bytes = 128ULL * 1024ULL * 1024ULL;
	bool unlimited = false;
};

inline const SHGeomCachePolicy& GetSHGeomCachePolicy()
{
	static const SHGeomCachePolicy policy = []() {
		SHGeomCachePolicy p;
		const char* v_scr = std::getenv("SUS2_SH_GEOM_SCRATCH");
		if (v_scr != nullptr && std::strcmp(v_scr, "0") != 0 && std::strcmp(v_scr, "") != 0) {
			p.force_scratch = true;
			p.budget_bytes = 0;
			p.unlimited = false;
			return p;
		}
		const char* v_mb = std::getenv("SUS2_SH_GEOM_CACHE_MB");
		if (v_mb != nullptr && v_mb[0] != '\0') {
			char* endp = nullptr;
			const long long mb = std::strtoll(v_mb, &endp, 10);
			if (endp != v_mb && !*endp && mb>=-1 &&
			    mb<=static_cast<long long>(std::numeric_limits<size_t>::max()/(1024ULL*1024ULL))) {
				if (mb == -1) {
					p.unlimited = true;
					p.budget_bytes = 0;
				} else {
					p.unlimited = false;
					p.budget_bytes = static_cast<size_t>(mb) * 1024ULL * 1024ULL;
				}
			}
		}
		return p;
	}();
	return policy;
}

inline void FillStaticSHGeomCache(
	Neighborhoods::StaticSHGeomCache& cache,
	const Neighborhoods& neighborhoods,
	const AnyRadialBasis* rb,
	int sh_l_max,
	int sh_count,
	int atom_count,
	size_t edge_count)
{
	cache.valid = false;
	cache.sh_l_max = sh_l_max;
	cache.sh_count = sh_count;
	cache.cutoff_max_dist = rb->max_dist;
	cache.cutoff_type = rb->radial_cutoff_type;
	cache.cutoff_p = rb->radial_cutoff_p;

	cache.edge_offsets.resize(static_cast<size_t>(atom_count) + 1);
	size_t off = 0;
	for (int ind = 0; ind < atom_count; ++ind) {
		cache.edge_offsets[ind] = off;
		off += static_cast<size_t>(neighborhoods[ind].count);
	}
	cache.edge_offsets[atom_count] = off;

	cache.r_vals.resize(edge_count);
	cache.inv_r.resize(edge_count);
	cache.rx_hat.resize(edge_count);
	cache.ry_hat.resize(edge_count);
	cache.rz_hat.resize(edge_count);
	cache.cutoff_f.resize(edge_count);
	cache.cutoff_der.resize(edge_count);
	cache.sh_values.resize(edge_count * static_cast<size_t>(sh_count));
	cache.sh_ders_x.resize(edge_count * static_cast<size_t>(sh_count));
	cache.sh_ders_y.resize(edge_count * static_cast<size_t>(sh_count));
	cache.sh_ders_z.resize(edge_count * static_cast<size_t>(sh_count));

	double sh_d_tmp[3 * kFastMaxSHComp];
	for (int ind = 0; ind < atom_count; ++ind) {
		const Neighborhood& nbh = neighborhoods[ind];
		const size_t base = cache.edge_offsets[ind];
		for (int j = 0; j < nbh.count; ++j) {
			const size_t e = base + static_cast<size_t>(j);
			const Vector3& v = nbh.vecs[j];
			const double r = nbh.dists[j];
			const double ir = 1.0 / r;
			cache.r_vals[e] = r;
			cache.inv_r[e] = ir;
			cache.rx_hat[e] = v[0] * ir;
			cache.ry_hat[e] = v[1] * ir;
			cache.rz_hat[e] = v[2] * ir;
			double cf = 0.0, cd = 0.0;
			rb->CalcRadialCutoff(r, cf, cd);
			cache.cutoff_f[e] = cf;
			cache.cutoff_der[e] = cd;
			double* sh_v = cache.sh_values.data() + e * sh_count;
			EvalRealSH_Export(v, r, sh_l_max, sh_v, sh_d_tmp);
			double* dx = cache.sh_ders_x.data() + e * sh_count;
			double* dy = cache.sh_ders_y.data() + e * sh_count;
			double* dz = cache.sh_ders_z.data() + e * sh_count;
			for (int h = 0; h < sh_count; ++h) {
				dx[h] = sh_d_tmp[3 * h + 0];
				dy[h] = sh_d_tmp[3 * h + 1];
				dz[h] = sh_d_tmp[3 * h + 2];
			}
		}
	}
	cache.valid = true;
}

} // namespace

const Neighborhoods::StaticSHGeomCache* MLMTPR::EnsureStaticSHGeomCache(
	const Neighborhoods& neighborhoods)
{
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !is_sh_potential_ || p_RadialBasis == nullptr
	    || sh_l_max_ < 0 || sh_l_max_ > kFastMaxSHL)
		return nullptr;

	const int atom_count = neighborhoods.size();
	const int sh_count = (sh_l_max_ + 1) * (sh_l_max_ + 1);
	const SHGeomCachePolicy& policy = GetSHGeomCachePolicy();

	// 1. Check per-structure permanent cache first (when not forced to scratch)
	auto& perm = neighborhoods.sh_geom_cache_;
	if (!policy.force_scratch && neighborhoods.geom_uid_ != 0
	    && perm.valid
	    && perm.sh_l_max == sh_l_max_
	    && perm.sh_count == sh_count
	    && perm.cutoff_max_dist == p_RadialBasis->max_dist
	    && perm.cutoff_p == p_RadialBasis->radial_cutoff_p
	    && perm.cutoff_type == p_RadialBasis->radial_cutoff_type
	    && static_cast<int>(perm.edge_offsets.size()) == atom_count + 1) {
		g_sp.geom_hits++;
		return &perm;
	}

	// 2. Check single-slot scratch cache (100% forward->backward reuse on same structure)
	if (!fast_sh_.aux.unique())
		fast_sh_.aux = std::make_shared<FastSHAux>();
	FastSHAux& aux = *fast_sh_.aux;
	auto& scr = aux.scratch_geom_cache_;
	if (scr.valid
	    && aux.scratch_geom_owner_ptr == &neighborhoods
	    && aux.scratch_geom_owner_uid == neighborhoods.geom_uid_
	    && neighborhoods.geom_uid_ != 0
	    && scr.sh_l_max == sh_l_max_
	    && scr.sh_count == sh_count
	    && scr.cutoff_max_dist == p_RadialBasis->max_dist
	    && scr.cutoff_p == p_RadialBasis->radial_cutoff_p
	    && scr.cutoff_type == p_RadialBasis->radial_cutoff_type
	    && static_cast<int>(scr.edge_offsets.size()) == atom_count + 1) {
		g_sp.geom_scratch_hits++;
		return &scr;
	}

	// 3. Cache miss: count edges and decide permanent cache vs single-slot scratch
	size_t edge_count = 0;
	for (int ind = 0; ind < atom_count; ++ind)
		edge_count += static_cast<size_t>(neighborhoods[ind].count);

	const size_t needed_bytes =
		(static_cast<size_t>(atom_count) + 1) * sizeof(size_t)
		+ edge_count * (7ULL + 4ULL * static_cast<size_t>(sh_count)) * sizeof(double);

	// Reserve the process-wide budget before constructing a new cache.
	// A differently configured model may have populated this object.
	if (perm.valid || perm.tracked_bytes) perm.Clear();
	if (!policy.force_scratch && neighborhoods.geom_uid_ != 0) {
		auto& allocated=Neighborhoods::GlobalSHGeomCachedBytes();
		const size_t limit=policy.unlimited ? std::numeric_limits<size_t>::max() : policy.budget_bytes;
		size_t used=allocated.load(std::memory_order_relaxed);
		while (used<=limit && needed_bytes<=limit-used) {
			if (!allocated.compare_exchange_weak(used,used+needed_bytes,std::memory_order_relaxed))
				continue;
			perm.tracked_bytes=needed_bytes;
			try {
				FillStaticSHGeomCache(perm,neighborhoods,p_RadialBasis,sh_l_max_,sh_count,atom_count,edge_count);
			} catch (...) {
				perm.Clear();
				throw;
			}
			g_sp.geom_misses++;
			return &perm;
		}
	}

	// One reusable scratch entry suffices for non-resident structures.
	g_sp.geom_scratch_fills++;
	FillStaticSHGeomCache(scr, neighborhoods, p_RadialBasis, sh_l_max_, sh_count, atom_count, edge_count);
	aux.scratch_geom_owner_ptr = &neighborhoods;
	aux.scratch_geom_owner_uid = neighborhoods.geom_uid_;
	return &scr;
}

// ============================================================================
// 2. Structural & Coefficient Fast Caches (called from PrepareEvalCaches)
// ============================================================================
void MLMTPR::RefreshFastSHCaches()
{
	// The linear gate chain assumes one W(mu,q). The tanh down/up projection
	// needs the atom-dependent Jacobian and curvature in the general path.
	if (FastSHDisabledByEnv() || !is_sh_potential_ || p_RadialBasis == nullptr
        || EffectGateTanhProjection()
        || OuterUsesAdaptiveRadialCoefficients() || OuterUsesPureRadialMatrix()
        || DirectionalGateLMax() || JointReadoutEnabled() || tensor_message_lmax_
        || TwoLayerGateReadoutEnabled() || TwoLayerResidualEnabled()
        || TwoLayerGateRadialMixingEnabled() || TwoLayerGateEdgeL1Enabled()
        || multi_layer_gate_enabled_ || RDM0Angular::Enabled()
        || (p_RadialBasis->GetRBTypeString() != "RBChebyshev_sss" &&
            p_RadialBasis->GetRBTypeString() != "RBChebyshev_sss_asym" &&
            p_RadialBasis->GetRBTypeString() != "RBChebyshev_sss_rational")
        || p_RadialBasis->rb_size > kFastMaxRBSize
	    || EffectUsesMixBasis()
	    || sh_l_max_ < 0 || sh_l_max_ > kFastMaxSHL
	    || alpha_moments_count <= 0 || alpha_moments_count > 65535
	    || radial_func_count > kFastMaxMu) {
		fast_sh_.caches_built = false;
		return;
	}

	if (!fast_sh_.aux || !fast_sh_.aux.unique()) {
        fast_sh_.aux = std::make_shared<FastSHAux>();
        fast_sh_.caches_built = false;
    }
	FastSHAux& aux = *fast_sh_.aux;

	if (two_layer_gate_enabled_
	    && (two_layer_gate_required_moments_.empty()
	        || two_layer_gate_required_moment_indices_.empty()))
		BuildTwoLayerGateProductProgram();

	const int C = species_count;
	const int R = p_RadialBasis->rb_size;
	const int L = sh_l_max_;
	const int sh_count = (L + 1) * (L + 1);
	const int K_mu = radial_func_count;
	const int prod_start = OuterKRank1ProductStart();
	const size_t outer_prod_count =
		sh_products_.size() > static_cast<size_t>(prod_start)
			? sh_products_.size() - static_cast<size_t>(prod_start)
			: 0;
	const size_t gate_prod_count =
		two_layer_gate_enabled_ ? two_layer_gate_required_product_indices_.size() : 0;

	const int cur_radial_off = RadialCoeffOffset();
	const int cur_radial_blk = RadialCoeffBlockSize();
	const int cur_lin_off = LinearCoeffOffset();
	const bool cur_species_ro = UsesSpeciesReadout();
	const bool cur_outer_krank_en = OuterKRankEnabled();
	const bool cur_outer_krank_dir = OuterKRankUsesDirectRadial();
	const bool cur_gate_sr = two_layer_gate_enabled_ && TwoLayerGateUsesSharedRadial();
	const bool cur_gate_ds = two_layer_gate_enabled_ && TwoLayerGateUsesDecoupledScaling();
	const bool cur_gate_krank_en = two_layer_gate_enabled_ && TwoLayerGateKRankEnabled();
	const int cur_gate_scalar_cnt = two_layer_gate_enabled_ ? TwoLayerGateScalarCount() : 0;
	const int cur_gate_rad_off = two_layer_gate_enabled_ ? TwoLayerGateRadialCoeffIndex(0, 0) : -1;

	const auto rb_type = p_RadialBasis->GetRBTypeString();
	const bool mapped = rb_type == "RBChebyshev_sss_asym" || AngularCutoffActive();
	if (mapped && (mu_to_radial_eval_block_.size() != std::size_t(K_mu) ||
	               radial_eval_to_basis_k_.empty() ||
	               radial_eval_to_basis_k_.size() != radial_eval_to_scaling_block_.size())) {
		fast_sh_.caches_built = false;
		return;
	}
	const bool need_structural_rebuild =
		!fast_sh_.caches_built
		|| aux.mapped_basis != mapped
		|| fast_sh_.is_chebyshev_sss_rational != (rb_type=="RBChebyshev_sss_rational")
		|| !aux.sig_valid
		|| fast_sh_.cached_sh_l_max != L
		|| fast_sh_.cached_sh_k_max != sh_k_max_
		|| fast_sh_.cached_alpha_moments != alpha_moments_count
		|| fast_sh_.cached_alpha_basic != alpha_index_basic_count
		|| fast_sh_.cached_radial_func_count != K_mu
		|| fast_sh_.cached_species_count != C
		|| fast_sh_.cached_rb_size != R
		|| fast_sh_.cached_outer_prod_count != outer_prod_count
		|| fast_sh_.cached_gate_prod_count != gate_prod_count
		|| aux.sig_K != K_
		|| aux.sig_radial_off != cur_radial_off
		|| aux.sig_radial_blk != cur_radial_blk
		|| aux.sig_lin_off != cur_lin_off
		|| aux.sig_species_ro != cur_species_ro
		|| aux.sig_outer_krank_en != cur_outer_krank_en
		|| aux.sig_outer_krank_dir != cur_outer_krank_dir
		|| aux.sig_outer_krank_r != outer_k_rank_
		|| aux.sig_gate_en != two_layer_gate_enabled_
		|| aux.sig_gate_sr != cur_gate_sr
		|| aux.sig_gate_ds != cur_gate_ds
		|| aux.sig_gate_krank_en != cur_gate_krank_en
		|| aux.sig_gate_krank_r != two_layer_gate_k_rank_
		|| aux.sig_gate_scalar_cnt != cur_gate_scalar_cnt
		|| aux.sig_gate_rad_off != cur_gate_rad_off
		|| aux.sig_eb_to_sb != radial_eval_to_scaling_block_
		|| aux.sig_mu_to_eb != mu_to_radial_eval_block_
		|| aux.sig_mu_to_K != mu_to_K;

	if (need_structural_rebuild) {
		aux.mapped_basis = mapped;
		fast_sh_.is_chebyshev_sss = (rb_type == "RBChebyshev_sss" || rb_type == "RBChebyshev_sss_asym");
		fast_sh_.is_chebyshev_sss_rational = (rb_type == "RBChebyshev_sss_rational");
		fast_sh_.cached_sh_l_max = L;
		fast_sh_.cached_sh_k_max = sh_k_max_;
		fast_sh_.cached_alpha_moments = alpha_moments_count;
		fast_sh_.cached_alpha_basic = alpha_index_basic_count;
		fast_sh_.cached_radial_func_count = K_mu;
		fast_sh_.cached_species_count = C;
		fast_sh_.cached_rb_size = R;
		fast_sh_.cached_outer_prod_count = outer_prod_count;
		fast_sh_.cached_gate_prod_count = gate_prod_count;

		// Pack contiguous 16B outer products
		fast_sh_.compact_outer_products.resize(outer_prod_count);
		for (size_t i = 0; i < outer_prod_count; ++i) {
			const SHProduct& p = sh_products_[static_cast<size_t>(prod_start) + i];
			fast_sh_.compact_outer_products[i] = CompactSHProduct{
				static_cast<uint16_t>(p.left),
				static_cast<uint16_t>(p.right),
				static_cast<uint16_t>(p.target),
				0,
				p.coeff
			};
		}

		// Pack contiguous 16B gate products
		fast_sh_.compact_gate_products.resize(gate_prod_count);
		for (size_t i = 0; i < gate_prod_count; ++i) {
			const SHProduct& p = sh_products_[two_layer_gate_required_product_indices_[i]];
			fast_sh_.compact_gate_products[i] = CompactSHProduct{
				static_cast<uint16_t>(p.left),
				static_cast<uint16_t>(p.right),
				static_cast<uint16_t>(p.target),
				0,
				p.coeff
			};
		}

		// Group mus by eval_block (outer & gate)
		const int eb_cnt = static_cast<int>(radial_eval_to_scaling_block_.size());
		aux.eval_block_count = eb_cnt;
		aux.eb_outer_mu_offsets.assign(eb_cnt + 1, 0);
		aux.eb_outer_mus.clear();
		for (int eb = 0; eb < eb_cnt; ++eb) {
			aux.eb_outer_mu_offsets[eb] = static_cast<int>(aux.eb_outer_mus.size());
			for (int mu = 0; mu < K_mu; ++mu)
				if (mu_to_radial_eval_block_[mu] == eb)
					aux.eb_outer_mus.push_back(mu);
		}
		aux.eb_outer_mu_offsets[eb_cnt] = static_cast<int>(aux.eb_outer_mus.size());

		aux.outer_slope_base.resize(eb_cnt);
		aux.outer_shift_base.resize(eb_cnt);
		for (int eb = 0; eb < eb_cnt; ++eb) {
			const int sb = radial_eval_to_scaling_block_[eb];
			aux.outer_slope_base[eb] = C + 2 * sb * C * C;
			aux.outer_shift_base[eb] = C + 2 * sb * C * C + C * C;
		}

		// Different groups can send adjoints to the same scale slot.
		const int sb_cnt = mapped ? eb_cnt : std::max(1, K_);
		aux.sb_count = sb_cnt;
		aux.sb_outer_mu_offsets.assign(sb_cnt + 1, 0);
		aux.sb_outer_mus.clear();
		aux.sb_outer_mu_contiguous.assign(sb_cnt, 1);
		aux.sb_outer_slope_base.resize(sb_cnt);
		aux.sb_outer_shift_base.resize(sb_cnt);
		for (int sb = 0; sb < sb_cnt; ++sb) {
			const int block = mapped ? radial_eval_to_scaling_block_[sb] : sb;
			aux.sb_outer_slope_base[sb] = ScalingSlopeOffset(block,0,0);
			aux.sb_outer_shift_base[sb] = ScalingShiftOffset(block,0,0);
			aux.sb_outer_mu_offsets[sb] = static_cast<int>(aux.sb_outer_mus.size());
			for (int mu = 0; mu < K_mu; ++mu) {
				const int mu_sb = mapped ? mu_to_radial_eval_block_[mu] : mu_to_K[mu];
				if (mu_sb == sb)
					aux.sb_outer_mus.push_back(mu);
			}
			bool contig = true;
			const int beg = aux.sb_outer_mu_offsets[sb];
			const int end = static_cast<int>(aux.sb_outer_mus.size());
			for (int mi = beg + 1; mi < end; ++mi)
				if (aux.sb_outer_mus[mi] != aux.sb_outer_mus[mi - 1] + 1)
					contig = false;
			aux.sb_outer_mu_contiguous[sb] = contig ? 1 : 0;
		}
		aux.sb_outer_mu_offsets[sb_cnt] = static_cast<int>(aux.sb_outer_mus.size());

		// Active harmonic slice [h_beg, h_end) per mu for outer basic moments
		aux.outer_mu_h_beg.assign(K_mu, sh_count);
		aux.outer_mu_h_end.assign(K_mu, 0);
		for (int bi = 0; bi < alpha_index_basic_count; ++bi) {
			const int mu = basic_mu_cache_[bi];
			const int h = basic_sh_index_cache_[bi];
			if (mu >= 0 && mu < K_mu && h >= 0 && h < sh_count) {
				if (h < aux.outer_mu_h_beg[mu]) aux.outer_mu_h_beg[mu] = h;
				if (h + 1 > aux.outer_mu_h_end[mu]) aux.outer_mu_h_end[mu] = h + 1;
			}
		}
		for (int mu = 0; mu < K_mu; ++mu)
			if (aux.outer_mu_h_beg[mu] >= aux.outer_mu_h_end[mu]) {
				aux.outer_mu_h_beg[mu] = 0;
				aux.outer_mu_h_end[mu] = 0;
			}

		// Flat offsets & readout indices
		aux.species_readout = UsesSpeciesReadout();
		aux.lin_off = LinearCoeffOffset();
		aux.radial_coeff_base = C + 2 * C * C * K_;
		aux.outer_type_coeff_offset = RadialCoeffOffset();
		aux.outer_type_coeff_stride = RadialCoeffBlockSize();
		aux.M = alpha_scalar_moments;
		aux.scalar_nodes.resize(aux.M);
		for (int i = 0; i < aux.M; ++i)
			aux.scalar_nodes[i] = static_cast<uint16_t>(alpha_moment_mapping[i]);
		aux.readout_coeff_idx.resize(static_cast<size_t>(C) * aux.M);
		for (int t = 0; t < C; ++t)
			for (int i = 0; i < aux.M; ++i)
				aux.readout_coeff_idx[static_cast<size_t>(t) * aux.M + i] =
					ScalarReadoutCoeffIndex(t, i);
		aux.readout_lc.resize(static_cast<size_t>(C) * aux.M);
		aux.readout_mc.resize(static_cast<size_t>(C) * aux.M);

		// l_of_h table
		aux.outer_krank_l_of_h.resize(sh_count);
		for (int l = 0; l <= L; ++l)
			for (int m = -l; m <= l; ++m)
				aux.outer_krank_l_of_h[l * l + l + m] = static_cast<uint8_t>(l);

		// Precompute inline OuterKRank tables
		aux.outer_krank_enabled = OuterKRankEnabled();
		aux.outer_krank_direct = OuterKRankUsesDirectRadial();
		aux.outer_krank_trainable = OuterKRankHasTrainableWeights();
		aux.outer_krank_rank = outer_k_rank_;
		aux.outer_krank_k_max = sh_k_max_;
		aux.outer_krank_sh_count = sh_count;
		if (aux.outer_krank_enabled) {
			aux.outer_krank_outer_idx.resize(static_cast<size_t>(outer_k_rank_) * sh_count);
			aux.outer_krank_raw_idx.resize(static_cast<size_t>(sh_count) * sh_k_max_);
			for (int l = 0; l <= L; ++l) {
				for (int m = -l; m <= l; ++m) {
					const int h = l * l + l + m;
					for (int ch = 0; ch < outer_k_rank_; ++ch)
						aux.outer_krank_outer_idx[ch * sh_count + h] =
							static_cast<uint16_t>(OuterKRank1OuterBasicIndex(ch, l, m));
					for (int k = 0; k < sh_k_max_; ++k)
						aux.outer_krank_raw_idx[h * sh_k_max_ + k] =
							static_cast<uint16_t>(OuterKRank1RawBasicIndex(l, m, k));
				}
			}
			if (!aux.outer_krank_direct) {
				aux.outer_krank_weight_idx.resize(static_cast<size_t>(outer_k_rank_) * (L + 1) * sh_k_max_);
				for (int ch = 0; ch < outer_k_rank_; ++ch)
					for (int l = 0; l <= L; ++l)
						for (int k = 0; k < sh_k_max_; ++k)
							aux.outer_krank_weight_idx[(ch * (L + 1) + l) * sh_k_max_ + k] =
								OuterKRank1WeightIndex(ch, l, k);
				aux.outer_krank_w.resize(static_cast<size_t>(outer_k_rank_) * sh_count * sh_k_max_);
			}
		}

		// Gate structural tables
		fast_sh_.gate_mu_dense_of_mu.assign(K_mu, -1);
		aux.eb_gate_dm_offsets.assign(eb_cnt + 1, 0);
		aux.eb_gate_dms.clear();
		aux.eb_gate_mus.clear();
		aux.sb_gate_dm_offsets.assign(sb_cnt + 1, 0);
		aux.sb_gate_dms.clear();
		aux.sb_gate_mus.clear();
		aux.sb_gate_mu_contiguous.assign(sb_cnt, 1);
		aux.sb_gate_dm_contiguous.assign(sb_cnt, 1);
		aux.sb_gate_slope_base.assign(sb_cnt, 0);
		aux.sb_gate_shift_base.assign(sb_cnt, 0);
		aux.bwd_type_to_slot.assign(C, -1);
		aux.bwd_uniq_types.resize(C);
		aux.bwd_ot_acc.resize(static_cast<size_t>(C) * K_mu);
		aux.bwd_add_acc.resize(static_cast<size_t>(C) * K_mu);
		aux.bwd_sig_acc.resize(static_cast<size_t>(C) * sb_cnt);
		aux.bwd_shf_acc.resize(static_cast<size_t>(C) * sb_cnt);
		aux.gate_mu_h_beg.assign(K_mu, 0);
		aux.gate_mu_h_end.assign(K_mu, 0);
		aux.gate_scalar_count = 0;
		aux.gate_krank_enabled = false;
		if (two_layer_gate_enabled_) {
			aux.additive_coeff_offset = TwoLayerGateAdditiveCoeffIndex(0, 0);
			aux.gate_type_coeff_offset = TwoLayerGateTypeCoeffIndex(0, 0);
			aux.gate_rad_coeff_offset = TwoLayerGateRadialCoeffIndex(0, 0);
			aux.gate_rad_coeff_stride = (K_mu > 1)
				? (TwoLayerGateRadialCoeffIndex(1, 0) - aux.gate_rad_coeff_offset)
				: R;
			aux.gate_slope_base.resize(eb_cnt);
			aux.gate_shift_base.resize(eb_cnt);
			for (int eb = 0; eb < eb_cnt; ++eb) {
				const int sb = radial_eval_to_scaling_block_[eb];
				aux.gate_slope_base[eb] = TwoLayerGateScalingSlopeOffset(sb, 0, 0);
				aux.gate_shift_base[eb] = TwoLayerGateScalingShiftOffset(sb, 0, 0);
			}
			for (int sb = 0; sb < sb_cnt; ++sb) {
				const int block = mapped ? radial_eval_to_scaling_block_[sb] : sb;
				aux.sb_gate_slope_base[sb] = TwoLayerGateScalingSlopeOffset(block, 0, 0);
				aux.sb_gate_shift_base[sb] = TwoLayerGateScalingShiftOffset(block, 0, 0);
			}

			for (size_t dm = 0; dm < two_layer_gate_required_mu_indices_.size(); ++dm) {
				const int mu = two_layer_gate_required_mu_indices_[dm];
				if (mu >= 0 && mu < K_mu)
					fast_sh_.gate_mu_dense_of_mu[mu] = static_cast<int>(dm);
			}
			for (int eb = 0; eb < eb_cnt; ++eb) {
				aux.eb_gate_dm_offsets[eb] = static_cast<int>(aux.eb_gate_dms.size());
				for (size_t dm = 0; dm < two_layer_gate_required_mu_indices_.size(); ++dm) {
					const int mu = two_layer_gate_required_mu_indices_[dm];
					if (mu_to_radial_eval_block_[mu] == eb) {
						aux.eb_gate_dms.push_back(static_cast<int>(dm));
						aux.eb_gate_mus.push_back(mu);
					}
				}
			}
			aux.eb_gate_dm_offsets[eb_cnt] = static_cast<int>(aux.eb_gate_dms.size());

			for (int sb = 0; sb < sb_cnt; ++sb) {
				aux.sb_gate_dm_offsets[sb] = static_cast<int>(aux.sb_gate_dms.size());
				for (size_t dm = 0; dm < two_layer_gate_required_mu_indices_.size(); ++dm) {
					const int mu = two_layer_gate_required_mu_indices_[dm];
					const int mu_sb = mapped ? mu_to_radial_eval_block_[mu] : mu_to_K[mu];
					if (mu_sb == sb) {
						aux.sb_gate_dms.push_back(static_cast<int>(dm));
						aux.sb_gate_mus.push_back(mu);
					}
				}
				bool contig_mu = true;
				bool contig_dm = true;
				const int beg = aux.sb_gate_dm_offsets[sb];
				const int end = static_cast<int>(aux.sb_gate_mus.size());
				for (int gi = beg + 1; gi < end; ++gi) {
					if (aux.sb_gate_mus[gi] != aux.sb_gate_mus[gi - 1] + 1)
						contig_mu = false;
					if (aux.sb_gate_dms[gi] != aux.sb_gate_dms[gi - 1] + 1)
						contig_dm = false;
				}
				aux.sb_gate_mu_contiguous[sb] = contig_mu ? 1 : 0;
				aux.sb_gate_dm_contiguous[sb] = contig_dm ? 1 : 0;
			}
			aux.sb_gate_dm_offsets[sb_cnt] = static_cast<int>(aux.sb_gate_dms.size());

			std::vector<std::vector<int>> by_mu(K_mu);
			for (int bi : two_layer_gate_required_basic_indices_)
				by_mu[basic_mu_cache_[bi]].push_back(bi);
			fast_sh_.gate_mu_offsets.assign(K_mu + 1, 0);
			fast_sh_.gate_mu_basic_indices.clear();
			fast_sh_.gate_mu_sh_indices.clear();
			for (int mu = 0; mu < K_mu; ++mu) {
				fast_sh_.gate_mu_offsets[mu] = static_cast<int>(fast_sh_.gate_mu_basic_indices.size());
				int hb = sh_count, he = 0;
				for (int bi : by_mu[mu]) {
					const int h = basic_sh_index_cache_[bi];
					fast_sh_.gate_mu_basic_indices.push_back(bi);
					fast_sh_.gate_mu_sh_indices.push_back(h);
					if (h < hb) hb = h;
					if (h + 1 > he) he = h + 1;
				}
				if (hb < he) {
					aux.gate_mu_h_beg[mu] = hb;
					aux.gate_mu_h_end[mu] = he;
				}
			}
			fast_sh_.gate_mu_offsets[K_mu] = static_cast<int>(fast_sh_.gate_mu_basic_indices.size());

			aux.gate_scalar_count = TwoLayerGateScalarCount();
			aux.gate_scalar_nodes.resize(aux.gate_scalar_count);
			for (int q = 0; q < aux.gate_scalar_count; ++q)
				aux.gate_scalar_nodes[q] =
					static_cast<uint16_t>(TwoLayerGateScalarMomentIndexUnchecked(q));

			aux.gate_krank_enabled = TwoLayerGateKRankEnabled();
			aux.gate_krank_rank = two_layer_gate_k_rank_;
			aux.gate_krank_k_max = sh_k_max_;
			aux.gate_krank_sh_count = sh_count;
			if (aux.gate_krank_enabled) {
				aux.gate_krank_outer_idx.resize(static_cast<size_t>(two_layer_gate_k_rank_) * sh_count);
				aux.gate_krank_raw_idx.resize(static_cast<size_t>(sh_count) * sh_k_max_);
				aux.gate_krank_weight_idx.resize(static_cast<size_t>(two_layer_gate_k_rank_) * (L + 1) * sh_k_max_);
				aux.gate_krank_w.resize(static_cast<size_t>(two_layer_gate_k_rank_) * sh_count * sh_k_max_);
				for (int l = 0; l <= L; ++l) {
					for (int m = -l; m <= l; ++m) {
						const int h = l * l + l + m;
						for (int ch = 0; ch < two_layer_gate_k_rank_; ++ch)
							aux.gate_krank_outer_idx[ch * sh_count + h] =
								static_cast<uint16_t>(TwoLayerGateKRankBasicIndex(ch, l, m));
						for (int k = 0; k < sh_k_max_; ++k)
							aux.gate_krank_raw_idx[h * sh_k_max_ + k] =
								static_cast<uint16_t>(TwoLayerGateKRankRawBasicIndex(l, m, k));
					}
					for (int ch = 0; ch < two_layer_gate_k_rank_; ++ch)
						for (int k = 0; k < sh_k_max_; ++k)
							aux.gate_krank_weight_idx[(ch * (L + 1) + l) * sh_k_max_ + k] =
								TwoLayerGateKRankWeightIndex(ch, l, k);
				}
			}
		}

		fast_sh_.scratch_gate_adj_mu.resize(K_mu);
		fast_sh_.scratch_val_accum_mu.resize(K_mu);
		fast_sh_.scratch_coord_accum_mu.resize(K_mu);
		fast_sh_.scratch_direct_accum_mu.resize(K_mu);
		aux.sig_K = K_;
		aux.sig_radial_off = cur_radial_off;
		aux.sig_radial_blk = cur_radial_blk;
		aux.sig_lin_off = cur_lin_off;
		aux.sig_species_ro = cur_species_ro;
		aux.sig_outer_krank_en = cur_outer_krank_en;
		aux.sig_outer_krank_dir = cur_outer_krank_dir;
		aux.sig_outer_krank_r = outer_k_rank_;
		aux.sig_gate_en = two_layer_gate_enabled_;
		aux.sig_gate_sr = cur_gate_sr;
		aux.sig_gate_ds = cur_gate_ds;
		aux.sig_gate_krank_en = cur_gate_krank_en;
		aux.sig_gate_krank_r = two_layer_gate_k_rank_;
		aux.sig_gate_scalar_cnt = cur_gate_scalar_cnt;
		aux.sig_gate_rad_off = cur_gate_rad_off;
		aux.sig_eb_to_sb = radial_eval_to_scaling_block_;
		aux.sig_mu_to_eb = mu_to_radial_eval_block_;
		aux.sig_mu_to_K = mu_to_K;
		aux.sig_valid = true;
		fast_sh_.caches_built = true;
	}

	// Refresh dynamic coefficient tables (tiny O(C*mu + mu*R), ~1 KB)
	const int radial_offset = aux.outer_type_coeff_offset;
	const int block_size = aux.outer_type_coeff_stride;
	if (radial_offset >= 0 && radial_offset + K_mu * block_size <= static_cast<int>(regression_coeffs.size())) {
		fast_sh_.outer_type_coeff_t.resize(static_cast<size_t>(C) * K_mu);
		for (int t = 0; t < C; ++t) {
			double* dst = fast_sh_.outer_type_coeff_t.data() + static_cast<size_t>(t) * K_mu;
			for (int mu = 0; mu < K_mu; ++mu)
				dst[mu] = regression_coeffs[radial_offset + mu * block_size + R + t];
		}
		fast_sh_.outer_radial_coeffs.resize(static_cast<size_t>(K_mu) * R);
		for (int mu = 0; mu < K_mu; ++mu) {
			std::memcpy(fast_sh_.outer_radial_coeffs.data() + static_cast<size_t>(mu) * R,
			            regression_coeffs.data() + radial_offset + mu * block_size,
			            static_cast<size_t>(R) * sizeof(double));
		}
	}

	// Refresh readout_lc & readout_mc
	if (!linear_coeffs.empty() && static_cast<int>(linear_mults.size()) >= aux.M) {
		for (int t = 0; t < C; ++t) {
			for (int i = 0; i < aux.M; ++i) {
				const int lc_idx = aux.readout_coeff_idx[static_cast<size_t>(t) * aux.M + i] - aux.lin_off;
				const double lc = (lc_idx >= 0 && lc_idx < static_cast<int>(linear_coeffs.size()))
					? linear_coeffs[lc_idx] : 0.0;
				aux.readout_lc[static_cast<size_t>(t) * aux.M + i] = lc;
				aux.readout_mc[static_cast<size_t>(t) * aux.M + i] = lc * linear_mults[i];
			}
		}
	}

	// Refresh OuterKRank weights
	if (aux.outer_krank_enabled && !aux.outer_krank_direct) {
		const int rc_sz = static_cast<int>(regression_coeffs.size());
		for (int ch = 0; ch < outer_k_rank_; ++ch) {
			for (int h = 0; h < sh_count; ++h) {
				const int l = aux.outer_krank_l_of_h[h];
				for (int k = 0; k < sh_k_max_; ++k) {
					const int wi = aux.outer_krank_weight_idx[(ch * (L + 1) + l) * sh_k_max_ + k];
					aux.outer_krank_w[(ch * sh_count + h) * sh_k_max_ + k] =
						(wi >= 0 && wi < rc_sz) ? regression_coeffs[wi] : OuterKRank1Weight(ch, l, k);
				}
			}
		}
	}

	if (two_layer_gate_enabled_) {
		fast_sh_.gate_type_coeff_t.resize(static_cast<size_t>(C) * K_mu);
		const double* gt_mat = TwoLayerGateTypeCoeffMatrixData();
		if (gt_mat != nullptr) {
			std::memcpy(fast_sh_.gate_type_coeff_t.data(), gt_mat,
			            static_cast<size_t>(C) * K_mu * sizeof(double));
		} else {
			for (int t = 0; t < C; ++t)
				for (int mu = 0; mu < K_mu; ++mu)
					fast_sh_.gate_type_coeff_t[static_cast<size_t>(t) * K_mu + mu] =
						TwoLayerGateTypeCoeff(t, mu);
		}
		fast_sh_.gate_additive_coeff_t.resize(static_cast<size_t>(C) * K_mu);
		for (int t = 0; t < C; ++t) {
			const double* row = TwoLayerGateAdditiveCoeffRowData(t);
			double* dst = fast_sh_.gate_additive_coeff_t.data() + static_cast<size_t>(t) * K_mu;
			if (row != nullptr) {
				std::memcpy(dst, row, static_cast<size_t>(K_mu) * sizeof(double));
			} else {
				for (int mu = 0; mu < K_mu; ++mu)
					dst[mu] = TwoLayerGateAdditiveCoeff(t, mu);
			}
		}
		if (TwoLayerGateUsesSharedRadial()) {
			const int gate_mu_count = static_cast<int>(two_layer_gate_required_mu_indices_.size());
			fast_sh_.gate_radial_coeffs.resize(static_cast<size_t>(gate_mu_count) * R);
			for (int dm = 0; dm < gate_mu_count; ++dm) {
				const int mu = two_layer_gate_required_mu_indices_[dm];
				const int off = aux.gate_rad_coeff_offset + mu * aux.gate_rad_coeff_stride;
				std::memcpy(fast_sh_.gate_radial_coeffs.data() + static_cast<size_t>(dm) * R,
				            regression_coeffs.data() + off,
				            static_cast<size_t>(R) * sizeof(double));
			}
		}
		if (aux.gate_krank_enabled) {
			const int rc_sz = static_cast<int>(regression_coeffs.size());
			for (int ch = 0; ch < two_layer_gate_k_rank_; ++ch) {
				for (int h = 0; h < sh_count; ++h) {
					const int l = aux.outer_krank_l_of_h[h];
					for (int k = 0; k < sh_k_max_; ++k) {
						const int wi = aux.gate_krank_weight_idx[(ch * (L + 1) + l) * sh_k_max_ + k];
						aux.gate_krank_w[(ch * sh_count + h) * sh_k_max_ + k] =
							(wi >= 0 && wi < rc_sz) ? regression_coeffs[wi] : TwoLayerGateKRankWeight(ch, l, k);
					}
				}
			}
		}
	}
}

// ============================================================================
// 3. Per-Config Edge Weights + wr + w.dY Precomputation (once per config)
// ============================================================================
void MLMTPR::PrepareFastConfigEdgeWeightsAndWdy(
	const Configuration& cfg,
	const Neighborhoods& neighborhoods,
	const std::vector<Vector3>& frc_weights,
	const Matrix3& str_weights)
{
	fast_sh_.cfg_wdy_ready = false;
	if (FastSHDisabledByEnv() || !is_sh_potential_)
		return;
	const auto* geom = EnsureStaticSHGeomCache(neighborhoods);
	if (geom == nullptr)
		return;
	fast_sh_.active_geom_cache = geom;

	const int atom_count = cfg.size();
	const int sh_count = geom->sh_count;
	const size_t edge_count = geom->edge_offsets.back();
	fast_sh_.cfg_atom_count = atom_count;
	fast_sh_.cfg_sh_count = sh_count;
	fast_sh_.cfg_edge_offsets = geom->edge_offsets;
	fast_sh_.cfg_atom_has_weights.assign(atom_count, 0);
	fast_sh_.cfg_edge_nonzero.resize(edge_count);
	fast_sh_.cfg_edge_wx.resize(edge_count);
	fast_sh_.cfg_edge_wy.resize(edge_count);
	fast_sh_.cfg_edge_wz.resize(edge_count);
	fast_sh_.cfg_edge_wr.resize(edge_count);
	fast_sh_.cfg_edge_wdy.resize(edge_count * static_cast<size_t>(sh_count));

	const double s00 = str_weights[0][0], s01 = str_weights[0][1], s02 = str_weights[0][2];
	const double s10 = str_weights[1][0], s11 = str_weights[1][1], s12 = str_weights[1][2];
	const double s20 = str_weights[2][0], s21 = str_weights[2][1], s22 = str_weights[2][2];

	const double* __restrict rx_hat = geom->rx_hat.data();
	const double* __restrict ry_hat = geom->ry_hat.data();
	const double* __restrict rz_hat = geom->rz_hat.data();
	const double* __restrict sh_dx = geom->sh_ders_x.data();
	const double* __restrict sh_dy = geom->sh_ders_y.data();
	const double* __restrict sh_dz = geom->sh_ders_z.data();

	for (int ind = 0; ind < atom_count; ++ind) {
		const Neighborhood& nbh = neighborhoods[ind];
		const size_t base = geom->edge_offsets[ind];
		const double fx_i = frc_weights[ind][0];
		const double fy_i = frc_weights[ind][1];
		const double fz_i = frc_weights[ind][2];
		bool atom_nz = false;
		for (int j = 0; j < nbh.count; ++j) {
			const size_t e = base + static_cast<size_t>(j);
			const int nj = nbh.inds[j];
			const Vector3& v = nbh.vecs[j];
			const double wx = (fx_i - frc_weights[nj][0]) + (s00 * v[0] + s01 * v[1] + s02 * v[2]);
			const double wy = (fy_i - frc_weights[nj][1]) + (s10 * v[0] + s11 * v[1] + s12 * v[2]);
			const double wz = (fz_i - frc_weights[nj][2]) + (s20 * v[0] + s21 * v[1] + s22 * v[2]);
			fast_sh_.cfg_edge_wx[e] = wx;
			fast_sh_.cfg_edge_wy[e] = wy;
			fast_sh_.cfg_edge_wz[e] = wz;
			const bool nz = (wx != 0.0 || wy != 0.0 || wz != 0.0);
			fast_sh_.cfg_edge_nonzero[e] = nz ? 1 : 0;
			double* __restrict wdy_e = fast_sh_.cfg_edge_wdy.data() + e * sh_count;
			if (nz) {
				atom_nz = true;
				fast_sh_.cfg_edge_wr[e] = wx * rx_hat[e] + wy * ry_hat[e] + wz * rz_hat[e];
				const double* __restrict dx = sh_dx + e * sh_count;
				const double* __restrict dy = sh_dy + e * sh_count;
				const double* __restrict dz = sh_dz + e * sh_count;
#pragma omp simd
				for (int h = 0; h < sh_count; ++h)
					wdy_e[h] = wx * dx[h] + wy * dy[h] + wz * dz[h];
			} else {
				fast_sh_.cfg_edge_wr[e] = 0.0;
				std::memset(wdy_e, 0, static_cast<size_t>(sh_count) * sizeof(double));
			}
		}
		fast_sh_.cfg_atom_has_weights[ind] = atom_nz ? 1 : 0;
	}
	fast_sh_.cfg_wdy_ready = true;
}

// ============================================================================
// 4. Kernel 1: Static-Radial Fused Forward + Backward (sus2-static.yaml)
// ============================================================================
bool MLMTPR::CalcStaticSHEFSFast(Configuration& cfg,
                                 const Neighborhoods& neighborhoods,
                                 bool build_full_edge_cache)
{
	fast_sh_.static_cache_ready = false;
	fast_sh_.static_cache_has_param_ders = false;
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !fast_sh_.aux
	    || !(fast_sh_.is_chebyshev_sss || fast_sh_.is_chebyshev_sss_rational)
	    || FastIsLmpTable(p_RadialBasis)
	    || RDM0Angular::Enabled()
	    || OuterUsesPureRadialMatrix()
	    || OuterUsesAdaptiveRadialCoefficients()
	    || TwoLayerResidualEnabled()
	    || TwoLayerGateRadialMixingEnabled()
	    || p_RadialBasis->rb_size > kFastMaxRBSize)
		return false;

	const auto* geom = EnsureStaticSHGeomCache(neighborhoods);
	if (geom == nullptr)
		return false;
	fast_sh_.active_geom_cache = geom;
	FastSHAux& aux = *fast_sh_.aux;
	g_sp.sta_fwd_calls++;

	const int atom_count = cfg.size();
	const int C = species_count;
	const int R = p_RadialBasis->rb_size;
	const int sb_cnt = aux.sb_count;
	const int sh_count = geom->sh_count;
	const size_t edge_count = geom->edge_offsets.back();
	const double scale_total = p_RadialBasis->scaling * scaling;
	const int K_mu = radial_func_count;
	const int M = aux.M;
	const int radial_val_stride = sb_cnt * R;
	g_sp.eb_cnt = sb_cnt;

	cfg.has_energy(true);
	cfg.has_forces(true);
	cfg.has_stresses(true);
	cfg.has_site_energies(true);
	cfg.cal_se.resize(atom_count);
	cfg.cal_se0.resize(atom_count);
	cfg.type_mean.resize(cfg.unique_elems.size());
	FillWithZero(cfg.type_mean);

	fast_sh_.static_edge_mu_vals.resize(edge_count * static_cast<size_t>(K_mu));
	fast_sh_.static_edge_mu_ders.resize(edge_count * static_cast<size_t>(K_mu));
	if (build_full_edge_cache) {
		fast_sh_.static_edge_rb_vals.resize(edge_count * static_cast<size_t>(radial_val_stride));
		// Compact 1*R radial derivative cache (5x smaller than 5*R!)
		fast_sh_.static_edge_rb_ders.resize(edge_count * static_cast<size_t>(radial_val_stride));
		fast_sh_.static_edge_mu_ders_s.resize(edge_count * static_cast<size_t>(K_mu));
		fast_sh_.static_edge_mu_ders_ss.resize(edge_count * static_cast<size_t>(K_mu));
		fast_sh_.static_edge_mu_coord_ders_s.resize(edge_count * static_cast<size_t>(K_mu));
		fast_sh_.static_edge_mu_coord_ders_ss.resize(edge_count * static_cast<size_t>(K_mu));
		fast_sh_.static_moment_vals.resize(static_cast<size_t>(atom_count) * alpha_moments_count);
		fast_sh_.static_moment_ders.resize(static_cast<size_t>(atom_count) * alpha_moments_count);
	}

	const double* __restrict r_all = geom->r_vals.data();
	const double* __restrict cf_all = geom->cutoff_f.data();
	const double* __restrict cd_all = geom->cutoff_der.data();
	const double* __restrict sh_v_all = geom->sh_values.data();
	const double* __restrict sh_dx_all = geom->sh_ders_x.data();
	const double* __restrict sh_dy_all = geom->sh_ders_y.data();
	const double* __restrict sh_dz_all = geom->sh_ders_z.data();
	const double* __restrict rx_hat_all = geom->rx_hat.data();
	const double* __restrict ry_hat_all = geom->ry_hat.data();
	const double* __restrict rz_hat_all = geom->rz_hat.data();
	const double* __restrict rc_data = regression_coeffs.data();
	const double* __restrict outer_rad_c = fast_sh_.outer_radial_coeffs.data();
	const double* __restrict outer_type_t = fast_sh_.outer_type_coeff_t.data();
	const CompactSHProduct* __restrict prods = fast_sh_.compact_outer_products.data();
	const int n_prods = static_cast<int>(fast_sh_.compact_outer_products.size());
	const bool is_sss = fast_sh_.is_chebyshev_sss;
	const uint16_t* __restrict snodes = aux.scalar_nodes.data();
	const bool use_basic_mu_groups =
		static_cast<int>(basic_mu_offsets_.size()) == K_mu + 1
		&& static_cast<int>(basic_indices_by_mu_.size()) == alpha_index_basic_count;

	double b_v[kFastMaxRBSize * 8];
	double b_d0[kFastMaxRBSize * 8];
	double b_d1[kFastMaxRBSize * 8];
	double b_d2[kFastMaxRBSize * 8];
	double b_d3[kFastMaxRBSize * 8];
	double b_d4[kFastMaxRBSize * 8];

	site_energy_ders_wrt_moments_.resize(alpha_moments_count);

	for (int ind = 0; ind < atom_count; ++ind) {
		const Neighborhood& nbh = neighborhoods[ind];
		const int type_central = nbh.my_type;
		if (type_central < 0 || type_central >= C)
			throw MlipException("Too few species count in the MTP potential!");
		const size_t base_edge = geom->edge_offsets[ind];
		const int n_nbh = nbh.count;
		const double* __restrict center_type_row = outer_type_t + static_cast<size_t>(type_central) * K_mu;

		// Step A: 8-edge SIMD radial basis & eb-grouped mu contraction
		double t0 = sp_now();
		for (int j0 = 0; j0 < n_nbh; j0 += 8) {
			const int cnt = std::min(8, n_nbh - j0);
			double r8[8], cf8[8], cd8[8];
			int tout8[8];
			for (int lane = 0; lane < cnt; ++lane) {
				const size_t e = base_edge + static_cast<size_t>(j0 + lane);
				r8[lane] = r_all[e];
				cf8[lane] = cf_all[e];
				cd8[lane] = cd_all[e];
				tout8[lane] = nbh.types[j0 + lane];
			}
			for (int lane = cnt; lane < 8; ++lane) {
				r8[lane] = r8[0]; cf8[lane] = cf8[0]; cd8[lane] = cd8[0]; tout8[lane] = tout8[0];
			}

			for (int sb = 0; sb < sb_cnt; ++sb) {
				const int mu_beg = aux.sb_outer_mu_offsets[sb];
				const int mu_end = aux.sb_outer_mu_offsets[sb + 1];
				if (mu_beg == mu_end)
					continue;
				const int slope_row = aux.sb_outer_slope_base[sb] + C * type_central;
				const int shift_row = aux.sb_outer_shift_base[sb] + C * type_central;
				double sc8[8], sh8[8];
				for (int lane = 0; lane < 8; ++lane) {
					sc8[lane] = rc_data[slope_row + tout8[lane]];
					sh8[lane] = rc_data[shift_row + tout8[lane]];
				}
				if (build_full_edge_cache) {
					if (aux.mapped_basis)
						EvalMappedLane8<2>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
						                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v,b_d0,b_d1,b_d2,b_d3,b_d4);
					else if (is_sss)
						EvalRBChebyshevSSS_Lane8_Full(R, scale_total, r8, cf8, cd8, sc8, sh8,
						                              b_v, b_d0, b_d1, b_d2, b_d3, b_d4);
					else
						EvalRBChebyshevSSSRational_Lane8_Full(R, scale_total, r8, cf8, cd8, sc8, sh8,
						                                      b_v, b_d0, b_d1, b_d2, b_d3, b_d4);
					// Store ONLY compact rb_vals & rb_dr (1*R per unique scaling block!)
					for (int lane = 0; lane < cnt; ++lane) {
						const size_t e = base_edge + static_cast<size_t>(j0 + lane);
						double* __restrict dst_v = fast_sh_.static_edge_rb_vals.data() + e * radial_val_stride + sb * R;
						double* __restrict dst_d = fast_sh_.static_edge_rb_ders.data() + e * radial_val_stride + sb * R;
						for (int xi = 0; xi < R; ++xi) {
							dst_v[xi] = b_v[xi * 8 + lane];
							dst_d[xi] = b_d0[xi * 8 + lane];
						}
					}
					for (int mi = mu_beg; mi < mu_end; ++mi) {
						const int mu = aux.sb_outer_mus[mi];
						const double* __restrict c_mu = outer_rad_c + static_cast<size_t>(mu) * R;
						double sv[8] = {}, sd0[8] = {}, sd1[8] = {}, sd2[8] = {}, sd3[8] = {}, sd4[8] = {};
						for (int xi = 0; xi < R; ++xi) {
							const double c = c_mu[xi];
							const int off = xi * 8;
#pragma omp simd
							for (int lane = 0; lane < 8; ++lane) {
								sv[lane] += c * b_v[off + lane];
								sd0[lane] += c * b_d0[off + lane];
								sd1[lane] += c * b_d1[off + lane];
								sd2[lane] += c * b_d2[off + lane];
								sd3[lane] += c * b_d3[off + lane];
								sd4[lane] += c * b_d4[off + lane];
							}
						}
						for (int lane = 0; lane < cnt; ++lane) {
							const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * K_mu + mu;
							fast_sh_.static_edge_mu_vals[idx] = sv[lane];
							fast_sh_.static_edge_mu_ders[idx] = sd0[lane];
							fast_sh_.static_edge_mu_ders_s[idx] = sd1[lane];
							fast_sh_.static_edge_mu_coord_ders_s[idx] = sd2[lane];
							fast_sh_.static_edge_mu_ders_ss[idx] = sd3[lane];
							fast_sh_.static_edge_mu_coord_ders_ss[idx] = sd4[lane];
						}
					}
				} else {
					if (aux.mapped_basis)
						EvalMappedLane8<1>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
						                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v,b_d0);
					else if (is_sss)
						EvalRBChebyshevSSS_Lane8_RDer(R, scale_total, r8, cf8, cd8, sc8, sh8, b_v, b_d0);
					else
						EvalRBChebyshevSSSRational_Lane8_RDer(R, scale_total, r8, cf8, cd8, sc8, sh8, b_v, b_d0);
					for (int mi = mu_beg; mi < mu_end; ++mi) {
						const int mu = aux.sb_outer_mus[mi];
						const double* __restrict c_mu = outer_rad_c + static_cast<size_t>(mu) * R;
						double sv[8] = {}, sd0[8] = {};
						for (int xi = 0; xi < R; ++xi) {
							const double c = c_mu[xi];
							const int off = xi * 8;
#pragma omp simd
							for (int lane = 0; lane < 8; ++lane) {
								sv[lane] += c * b_v[off + lane];
								sd0[lane] += c * b_d0[off + lane];
							}
						}
						for (int lane = 0; lane < cnt; ++lane) {
							const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * K_mu + mu;
							fast_sh_.static_edge_mu_vals[idx] = sv[lane];
							fast_sh_.static_edge_mu_ders[idx] = sd0[lane];
						}
					}
				}
			}
		}
		g_sp.t_sta_rb += sp_now() - t0;

		// Step B: Matrixized basic moments (W_v^T * Y) + inline OuterKRank + 16B outer products
		double t1 = sp_now();
		double* __restrict mv = moment_vals;
		std::memset(mv, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
		const int ldW_fwd = PadLdNo4KAlias(K_mu);
		const int ldH_fwd = PadLdNo4KAlias(sh_count);
		if (n_nbh > 0) {
			aux.fwd_w_v.resize(static_cast<size_t>(2 * n_nbh) * ldW_fwd);
			double* __restrict wv_all = aux.fwd_w_v.data();
			double* __restrict wd_all = wv_all + static_cast<size_t>(n_nbh) * ldW_fwd;
			const double* __restrict mu_v_base = fast_sh_.static_edge_mu_vals.data() + base_edge * K_mu;
			const double* __restrict mu_d_base = fast_sh_.static_edge_mu_ders.data() + base_edge * K_mu;
			for (int j = 0; j < n_nbh; ++j) {
				const double* __restrict outer_row = outer_type_t + static_cast<size_t>(nbh.types[j]) * K_mu;
				const double* __restrict mu_v = mu_v_base + static_cast<size_t>(j) * K_mu;
				const double* __restrict mu_d = mu_d_base + static_cast<size_t>(j) * K_mu;
				double* __restrict wv_j = wv_all + static_cast<size_t>(j) * ldW_fwd;
				double* __restrict wd_j = wd_all + static_cast<size_t>(j) * ldW_fwd;
#pragma omp simd
				for (int mu = 0; mu < K_mu; ++mu) {
					const double ts = center_type_row[mu] * outer_row[mu];
					wv_j[mu] = ts * mu_v[mu];
					wd_j[mu] = ts * mu_d[mu];
				}
			}
			double M_raw[kFastMaxMu * (kFastMaxSHComp + 8)];
			cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
			            K_mu, sh_count, n_nbh,
			            1.0, wv_all, ldW_fwd,
			            sh_v_all + base_edge * sh_count, sh_count,
			            0.0, M_raw, ldH_fwd);
			for (int bi = 0; bi < alpha_index_basic_count; ++bi)
				mv[bi] = M_raw[basic_mu_cache_[bi] * ldH_fwd + basic_sh_index_cache_[bi]];
		}
		aux.ContractOuterKRank(mv);
		for (int p = 0; p < n_prods; ++p)
			mv[prods[p].target] += prods[p].coeff * mv[prods[p].left] * mv[prods[p].right];

		const double center_linear = aux.species_readout ? 1.0 : linear_coeffs[type_central];
		double* __restrict sed = site_energy_ders_wrt_moments_.data();
		std::memset(sed, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
		double se = rc_data[type_central] + linear_coeffs[type_central];
		double se0 = 0.0;
		const double* __restrict lc_row = aux.readout_lc.data() + static_cast<size_t>(type_central) * M;
		const double* __restrict mc_row = aux.readout_mc.data() + static_cast<size_t>(type_central) * M;
		for (int i = 0; i < M; ++i) {
			const int node = snodes[i];
			const double mc = mc_row[i];
			const double coeff = center_linear * mc;
			const double sv = mv[node];
			se += coeff * sv;
			se0 += coeff * sv;
			max_linear[i] = std::max(max_linear[i], std::abs(lc_row[i] * sv));
			sed[node] += mc;
		}
		for (int p = n_prods - 1; p >= 0; --p) {
			const double adj_t = sed[prods[p].target];
			if (adj_t == 0.0)
				continue;
			const double ca = prods[p].coeff * adj_t;
			sed[prods[p].left] += ca * mv[prods[p].right];
			sed[prods[p].right] += ca * mv[prods[p].left];
		}
		aux.BackpropOuterKRank(sed);
		g_sp.t_sta_mom += sp_now() - t1;

		if (build_full_edge_cache) {
			const size_t moff = static_cast<size_t>(ind) * alpha_moments_count;
			std::memcpy(fast_sh_.static_moment_vals.data() + moff, mv,
			            static_cast<size_t>(alpha_moments_count) * sizeof(double));
			std::memcpy(fast_sh_.static_moment_ders.data() + moff, sed,
			            static_cast<size_t>(alpha_moments_count) * sizeof(double));
		}

		cfg.cal_se[ind] = se;
		cfg.cal_se0[ind] = se0;
		cfg.energy += se;

		// Step C: Stacked single-DGEMM harmonic-factorized forces & stresses ([CV; CD] = [W_v; W_d] * D_sed)
		double t2 = sp_now();
		if (n_nbh > 0) {
			double D_sed[kFastMaxMu * (kFastMaxSHComp + 8)];
			std::memset(D_sed, 0, static_cast<size_t>(K_mu) * ldH_fwd * sizeof(double));
			for (int bi = 0; bi < alpha_index_basic_count; ++bi)
				D_sed[basic_mu_cache_[bi] * ldH_fwd + basic_sh_index_cache_[bi]] += center_linear * sed[bi];

			aux.fwd_cv.resize(static_cast<size_t>(2 * n_nbh) * ldH_fwd);
			double* __restrict cv_all = aux.fwd_cv.data();
			double* __restrict cd_all = cv_all + static_cast<size_t>(n_nbh) * ldH_fwd;
			cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
			            2 * n_nbh, sh_count, K_mu,
			            1.0, aux.fwd_w_v.data(), ldW_fwd,
			            D_sed, ldH_fwd,
			            0.0, cv_all, ldH_fwd);

			double fi_x = 0.0, fi_y = 0.0, fi_z = 0.0;
			double st00 = 0.0, st01 = 0.0, st02 = 0.0;
			double st10 = 0.0, st11 = 0.0, st12 = 0.0;
			double st20 = 0.0, st21 = 0.0, st22 = 0.0;
			for (int j = 0; j < n_nbh; ++j) {
				const size_t e = base_edge + static_cast<size_t>(j);
				const double* __restrict y = sh_v_all + e * sh_count;
				const double* __restrict dx = sh_dx_all + e * sh_count;
				const double* __restrict dy = sh_dy_all + e * sh_count;
				const double* __restrict dz = sh_dz_all + e * sh_count;
				const double* __restrict cv_row = cv_all + static_cast<size_t>(j) * ldH_fwd;
				const double* __restrict cd_row = cd_all + static_cast<size_t>(j) * ldH_fwd;

				double rad_s = 0.0, fx = 0.0, fy = 0.0, fz = 0.0;
#pragma omp simd reduction(+:rad_s, fx, fy, fz)
				for (int h = 0; h < sh_count; ++h) {
					rad_s += cd_row[h] * y[h];
					const double cv = cv_row[h];
					fx += cv * dx[h];
					fy += cv * dy[h];
					fz += cv * dz[h];
				}
				fx += rad_s * rx_hat_all[e];
				fy += rad_s * ry_hat_all[e];
				fz += rad_s * rz_hat_all[e];

				fi_x += fx; fi_y += fy; fi_z += fz;
				Vector3& fn = cfg.force(nbh.inds[j]);
				fn[0] -= fx; fn[1] -= fy; fn[2] -= fz;
				const Vector3& v = nbh.vecs[j];
				st00 -= fx * v[0]; st01 -= fx * v[1]; st02 -= fx * v[2];
				st10 -= fy * v[0]; st11 -= fy * v[1]; st12 -= fy * v[2];
				st20 -= fz * v[0]; st21 -= fz * v[1]; st22 -= fz * v[2];
			}
			Vector3& fc = cfg.force(ind);
			fc[0] += fi_x; fc[1] += fi_y; fc[2] += fi_z;
			cfg.stresses[0][0] += st00; cfg.stresses[0][1] += st01; cfg.stresses[0][2] += st02;
			cfg.stresses[1][0] += st10; cfg.stresses[1][1] += st11; cfg.stresses[1][2] += st12;
			cfg.stresses[2][0] += st20; cfg.stresses[2][1] += st21; cfg.stresses[2][2] += st22;
		}
		g_sp.t_sta_frc += sp_now() - t2;
	}

	if (build_full_edge_cache) {
		SaveEdgeCacheKey(neighborhoods);
		fast_sh_.static_cache_ready = true;
		fast_sh_.static_cache_has_param_ders = true;
		fast_sh_.static_cache_atom_count = atom_count;
	}
	return true;
}

bool MLMTPR::AccumulateStaticSHEFSCombinationGradFast(
	Configuration& cfg,
	std::vector<double>& ene_weight,
	const std::vector<Vector3>& frc_weights,
	const Matrix3& str_weights,
	Array1D& out_grads_accumulator,
	const Neighborhoods& neighborhoods)
{
	if (FastSHDisabledByEnv() || !is_sh_potential_ || two_layer_gate_enabled_
	    || FastIsLmpTable(p_RadialBasis)
	    || RDM0Angular::Enabled()
	    || OuterUsesPureRadialMatrix()
	    || OuterUsesAdaptiveRadialCoefficients()
	    || TwoLayerResidualEnabled()
	    || TwoLayerGateRadialMixingEnabled()
	    || p_RadialBasis->rb_size > kFastMaxRBSize)
		return false;

	out_grads_accumulator.resize(CoeffCount());
	PrepareEvalCaches();
	if (!fast_sh_.caches_built || !fast_sh_.aux
	    || !(fast_sh_.is_chebyshev_sss || fast_sh_.is_chebyshev_sss_rational))
		return false;

	const auto* geom = EnsureStaticSHGeomCache(neighborhoods);
	if (geom == nullptr)
		return false;
	fast_sh_.active_geom_cache = geom;
	FastSHAux& aux = *fast_sh_.aux;
	g_sp.sta_bwd_calls++;

	const int atom_count = cfg.size();
	const int C = species_count;
	const int R = p_RadialBasis->rb_size;
	const int sb_cnt = aux.sb_count;
	const int sh_count = geom->sh_count;
	const size_t edge_count = geom->edge_offsets.back();
	const int K_mu = radial_func_count;
	const int M = aux.M;
	const int radial_val_stride = sb_cnt * R;
	const int radial_coeff_base = aux.radial_coeff_base;
	const int outer_type_coeff_offset = aux.outer_type_coeff_offset;
	const int outer_type_coeff_stride = aux.outer_type_coeff_stride;
	const int lin_off = aux.lin_off;
	const bool reuse_forward_cache =
		fast_sh_.static_cache_ready
		&& fast_sh_.static_cache_has_param_ders
		&& EdgeCacheMatches(neighborhoods)
		&& fast_sh_.static_cache_atom_count == atom_count
		&& fast_sh_.static_edge_rb_vals.size() == edge_count * static_cast<size_t>(radial_val_stride)
		&& fast_sh_.static_edge_mu_vals.size() == edge_count * static_cast<size_t>(K_mu)
		&& fast_sh_.static_moment_vals.size() == static_cast<size_t>(atom_count) * alpha_moments_count;
	fast_sh_.static_cache_ready = false;
	fast_sh_.static_cache_has_param_ders = false;
	if (reuse_forward_cache)
		g_sp.sta_reuse_hits++;

	PrepareFastConfigEdgeWeightsAndWdy(cfg, neighborhoods, frc_weights, str_weights);

	const double* __restrict r_all = geom->r_vals.data();
	const double* __restrict cf_all = geom->cutoff_f.data();
	const double* __restrict cd_all = geom->cutoff_der.data();
	const double* __restrict sh_v_all = geom->sh_values.data();
	const double* __restrict rc_data = regression_coeffs.data();
	const double* __restrict outer_rad_c = fast_sh_.outer_radial_coeffs.data();
	const double* __restrict outer_type_t = fast_sh_.outer_type_coeff_t.data();
	const CompactSHProduct* __restrict prods = fast_sh_.compact_outer_products.data();
	const int n_prods = static_cast<int>(fast_sh_.compact_outer_products.size());
	const bool is_sss = fast_sh_.is_chebyshev_sss;
	const double scale_total = p_RadialBasis->scaling * scaling;
	const uint16_t* __restrict snodes = aux.scalar_nodes.data();
	const bool use_basic_mu_groups =
		static_cast<int>(basic_mu_offsets_.size()) == K_mu + 1
		&& static_cast<int>(basic_indices_by_mu_.size()) == alpha_index_basic_count;

	if (!reuse_forward_cache) {
		fast_sh_.static_edge_rb_vals.resize(edge_count * static_cast<size_t>(radial_val_stride));
		fast_sh_.static_edge_rb_ders.resize(edge_count * static_cast<size_t>(radial_val_stride));
		fast_sh_.static_edge_mu_vals.resize(edge_count * static_cast<size_t>(K_mu));
		fast_sh_.static_edge_mu_ders.resize(edge_count * static_cast<size_t>(K_mu));
		fast_sh_.static_edge_mu_ders_s.resize(edge_count * static_cast<size_t>(K_mu));
		fast_sh_.static_edge_mu_ders_ss.resize(edge_count * static_cast<size_t>(K_mu));
		fast_sh_.static_edge_mu_coord_ders_s.resize(edge_count * static_cast<size_t>(K_mu));
		fast_sh_.static_edge_mu_coord_ders_ss.resize(edge_count * static_cast<size_t>(K_mu));
		double b_v[kFastMaxRBSize * 8], b_d0[kFastMaxRBSize * 8], b_d1[kFastMaxRBSize * 8];
		double b_d2[kFastMaxRBSize * 8], b_d3[kFastMaxRBSize * 8], b_d4[kFastMaxRBSize * 8];
		for (int ind = 0; ind < atom_count; ++ind) {
			const Neighborhood& nbh = neighborhoods[ind];
			const int tc = nbh.my_type;
			const size_t base_edge = geom->edge_offsets[ind];
			for (int j0 = 0; j0 < nbh.count; j0 += 8) {
				const int cnt = std::min(8, nbh.count - j0);
				double r8[8], cf8[8], cd8[8];
				int tout8[8];
				for (int lane = 0; lane < cnt; ++lane) {
					const size_t e = base_edge + static_cast<size_t>(j0 + lane);
					r8[lane] = r_all[e]; cf8[lane] = cf_all[e]; cd8[lane] = cd_all[e];
					tout8[lane] = nbh.types[j0 + lane];
				}
				for (int lane = cnt; lane < 8; ++lane) {
					r8[lane] = r8[0]; cf8[lane] = cf8[0]; cd8[lane] = cd8[0]; tout8[lane] = tout8[0];
				}
				for (int sb = 0; sb < sb_cnt; ++sb) {
					const int mu_beg = aux.sb_outer_mu_offsets[sb];
					const int mu_end = aux.sb_outer_mu_offsets[sb + 1];
					if (mu_beg == mu_end)
						continue;
					const int slope_row = aux.sb_outer_slope_base[sb] + C * tc;
					const int shift_row = aux.sb_outer_shift_base[sb] + C * tc;
					double sc8[8], sh8[8];
					for (int lane = 0; lane < 8; ++lane) {
						sc8[lane] = rc_data[slope_row + tout8[lane]];
						sh8[lane] = rc_data[shift_row + tout8[lane]];
					}
					if (aux.mapped_basis)
						EvalMappedLane8<2>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
						                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v,b_d0,b_d1,b_d2,b_d3,b_d4);
					else if (is_sss)
						EvalRBChebyshevSSS_Lane8_Full(R, scale_total, r8, cf8, cd8, sc8, sh8,
						                              b_v, b_d0, b_d1, b_d2, b_d3, b_d4);
					else
						EvalRBChebyshevSSSRational_Lane8_Full(R, scale_total, r8, cf8, cd8, sc8, sh8,
						                                      b_v, b_d0, b_d1, b_d2, b_d3, b_d4);
					for (int lane = 0; lane < cnt; ++lane) {
						const size_t e = base_edge + static_cast<size_t>(j0 + lane);
						double* __restrict dst_v = fast_sh_.static_edge_rb_vals.data() + e * radial_val_stride + sb * R;
						double* __restrict dst_d = fast_sh_.static_edge_rb_ders.data() + e * radial_val_stride + sb * R;
						for (int xi = 0; xi < R; ++xi) {
							dst_v[xi] = b_v[xi * 8 + lane];
							dst_d[xi] = b_d0[xi * 8 + lane];
						}
					}
					for (int mi = mu_beg; mi < mu_end; ++mi) {
						const int mu = aux.sb_outer_mus[mi];
						const double* __restrict c_mu = outer_rad_c + static_cast<size_t>(mu) * R;
						double sv[8] = {}, sd0[8] = {}, sd1[8] = {}, sd2[8] = {}, sd3[8] = {}, sd4[8] = {};
						for (int xi = 0; xi < R; ++xi) {
							const double c = c_mu[xi];
							const int off = xi * 8;
#pragma omp simd
							for (int lane = 0; lane < 8; ++lane) {
								sv[lane] += c * b_v[off + lane];
								sd0[lane] += c * b_d0[off + lane];
								sd1[lane] += c * b_d1[off + lane];
								sd2[lane] += c * b_d2[off + lane];
								sd3[lane] += c * b_d3[off + lane];
								sd4[lane] += c * b_d4[off + lane];
							}
						}
						for (int lane = 0; lane < cnt; ++lane) {
							const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * K_mu + mu;
							fast_sh_.static_edge_mu_vals[idx] = sv[lane];
							fast_sh_.static_edge_mu_ders[idx] = sd0[lane];
							fast_sh_.static_edge_mu_ders_s[idx] = sd1[lane];
							fast_sh_.static_edge_mu_coord_ders_s[idx] = sd2[lane];
							fast_sh_.static_edge_mu_ders_ss[idx] = sd3[lane];
							fast_sh_.static_edge_mu_coord_ders_ss[idx] = sd4[lane];
						}
					}
				}
			}
		}
	}

	site_energy_ders_wrt_moments_.resize(alpha_moments_count);
	grad_dloss_dsenders_.resize(alpha_moments_count);
	grad_dloss_dmom_.resize(alpha_moments_count);
	double* __restrict grad_out = out_grads_accumulator.data();
	double ct_grad_local[kFastMaxMu];
	double D_both[2 * kFastMaxMu * kFastMaxSHComp];

	if (static_cast<int>(aux.bwd_type_to_slot.size()) < C)
		aux.bwd_type_to_slot.assign(C, -1);
	if (static_cast<int>(aux.bwd_uniq_types.size()) < C)
		aux.bwd_uniq_types.resize(C);
	if (aux.bwd_ot_acc.size() < static_cast<size_t>(C) * K_mu)
		aux.bwd_ot_acc.resize(static_cast<size_t>(C) * K_mu);
	if (aux.bwd_sig_acc.size() < static_cast<size_t>(C) * sb_cnt)
		aux.bwd_sig_acc.resize(static_cast<size_t>(C) * sb_cnt);
	if (aux.bwd_shf_acc.size() < static_cast<size_t>(C) * sb_cnt)
		aux.bwd_shf_acc.resize(static_cast<size_t>(C) * sb_cnt);

	const int ldW_bwd = PadLdNo4KAlias(K_mu);
	const int ldH_bwd = PadLdNo4KAlias(sh_count);
	aux.bwd_w_v.resize(edge_count * static_cast<size_t>(ldW_bwd));
	aux.bwd_w_d.resize(edge_count * static_cast<size_t>(ldW_bwd));
	bool any_atom_active = false;
	bool any_atom_has_w = false;

	for (int ind = 0; ind < atom_count; ++ind) {
		const Neighborhood& nbh = neighborhoods[ind];
		const int type_central = nbh.my_type;
		const size_t base_edge = geom->edge_offsets[ind];
		const int n_nbh = nbh.count;
		const double se_weight = ene_weight[ind];
		const bool has_w = (fast_sh_.cfg_atom_has_weights[ind] != 0);
		if (se_weight == 0.0 && !has_w) {
			if (n_nbh > 0) {
				std::memset(aux.bwd_w_v.data() + base_edge * ldW_bwd, 0,
				            static_cast<size_t>(n_nbh) * ldW_bwd * sizeof(double));
				std::memset(aux.bwd_w_d.data() + base_edge * ldW_bwd, 0,
				            static_cast<size_t>(n_nbh) * ldW_bwd * sizeof(double));
			}
			continue;
		}
		any_atom_active = true;
		if (has_w)
			any_atom_has_w = true;

		const double center_linear = aux.species_readout ? 1.0 : linear_coeffs[type_central];
		const double* __restrict center_type_row = outer_type_t + static_cast<size_t>(type_central) * K_mu;
		const double* __restrict mc_row = aux.readout_mc.data() + static_cast<size_t>(type_central) * M;
		const int* __restrict ro_idx_row = aux.readout_coeff_idx.data() + static_cast<size_t>(type_central) * M;
		double* __restrict mv = moment_vals;
		double* __restrict sed = site_energy_ders_wrt_moments_.data();
		double* __restrict dsend = grad_dloss_dsenders_.data();
		double* __restrict dmom = grad_dloss_dmom_.data();

		double scalar_sum = 0.0;
		if (reuse_forward_cache) {
			const size_t moff = static_cast<size_t>(ind) * alpha_moments_count;
			std::memcpy(mv, fast_sh_.static_moment_vals.data() + moff,
			            static_cast<size_t>(alpha_moments_count) * sizeof(double));
			std::memcpy(sed, fast_sh_.static_moment_ders.data() + moff,
			            static_cast<size_t>(alpha_moments_count) * sizeof(double));
			for (int i = 0; i < M; ++i)
				scalar_sum += mc_row[i] * mv[snodes[i]];
		} else {
			std::memset(mv, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
			for (int j = 0; j < n_nbh; ++j) {
				const size_t e = base_edge + static_cast<size_t>(j);
				const double* __restrict outer_row = outer_type_t + static_cast<size_t>(nbh.types[j]) * K_mu;
				const double* __restrict mu_v = fast_sh_.static_edge_mu_vals.data() + e * K_mu;
				const double* __restrict y = sh_v_all + e * sh_count;
				for (int mu = 0; mu < K_mu; ++mu) {
					const double rv = center_type_row[mu] * outer_row[mu] * mu_v[mu];
					const int beg = basic_mu_offsets_[mu];
					const int end = basic_mu_offsets_[mu + 1];
					for (int cur = beg; cur < end; ++cur) {
						const int bi = basic_indices_by_mu_[cur];
						mv[bi] += rv * y[basic_sh_index_cache_[bi]];
					}
				}
			}
			aux.ContractOuterKRank(mv);
			for (int p = 0; p < n_prods; ++p)
				mv[prods[p].target] += prods[p].coeff * mv[prods[p].left] * mv[prods[p].right];
			std::memset(sed, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
			for (int i = 0; i < M; ++i) {
				const int node = snodes[i];
				const double mc = mc_row[i];
				scalar_sum += mc * mv[node];
				sed[node] += mc;
			}
			for (int p = n_prods - 1; p >= 0; --p) {
				const double adj_t = sed[prods[p].target];
				if (adj_t == 0.0)
					continue;
				const double ca = prods[p].coeff * adj_t;
				sed[prods[p].left] += ca * mv[prods[p].right];
				sed[prods[p].right] += ca * mv[prods[p].left];
			}
			aux.BackpropOuterKRank(sed);
		}

		double t0 = sp_now();
		std::memset(dmom, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
		if (has_w) {
			std::memset(dsend, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
			if (n_nbh > 0) {
				aux.fwd_w_v.resize(static_cast<size_t>(n_nbh) * ldW_bwd);
				aux.fwd_w_d.resize(static_cast<size_t>(n_nbh) * ldW_bwd);
				double* __restrict wv_t = aux.fwd_w_v.data();
				double* __restrict wd_t = aux.fwd_w_d.data();
				const double* __restrict wr_atom = fast_sh_.cfg_edge_wr.data() + base_edge;
				const char* __restrict nz_atom = fast_sh_.cfg_edge_nonzero.data() + base_edge;
				const double* __restrict mu_v_base = fast_sh_.static_edge_mu_vals.data() + base_edge * K_mu;
				const double* __restrict mu_d_base = fast_sh_.static_edge_mu_ders.data() + base_edge * K_mu;
				for (int j = 0; j < n_nbh; ++j) {
					double* __restrict wv_j = wv_t + static_cast<size_t>(j) * ldW_bwd;
					double* __restrict wd_j = wd_t + static_cast<size_t>(j) * ldW_bwd;
					if (!nz_atom[j]) {
						std::memset(wv_j, 0, static_cast<size_t>(K_mu) * sizeof(double));
						std::memset(wd_j, 0, static_cast<size_t>(K_mu) * sizeof(double));
						continue;
					}
					const double wr = wr_atom[j];
					const double* __restrict outer_row = outer_type_t + static_cast<size_t>(nbh.types[j]) * K_mu;
					const double* __restrict mu_v = mu_v_base + static_cast<size_t>(j) * K_mu;
					const double* __restrict mu_d = mu_d_base + static_cast<size_t>(j) * K_mu;
#pragma omp simd
					for (int mu = 0; mu < K_mu; ++mu) {
						const double ts = center_type_row[mu] * outer_row[mu];
						wv_j[mu] = ts * mu_v[mu];
						wd_j[mu] = ts * mu_d[mu] * wr;
					}
				}
				double T_raw[kFastMaxMu * (kFastMaxSHComp + 8)];
				cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
				            K_mu, sh_count, n_nbh,
				            1.0, wd_t, ldW_bwd,
				            sh_v_all + base_edge * sh_count, sh_count,
				            0.0, T_raw, ldH_bwd);
				cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
				            K_mu, sh_count, n_nbh,
				            1.0, wv_t, ldW_bwd,
				            fast_sh_.cfg_edge_wdy.data() + base_edge * sh_count, sh_count,
				            1.0, T_raw, ldH_bwd);
				for (int bi = 0; bi < alpha_index_basic_count; ++bi)
					dsend[bi] = T_raw[basic_mu_cache_[bi] * ldH_bwd + basic_sh_index_cache_[bi]];
			}
		}
		g_sp.t_sta_bwd_tang += sp_now() - t0;

		double t1 = sp_now();
		if (has_w) {
			aux.ContractOuterKRank(dsend);
			for (int p = 0; p < n_prods; ++p)
				dsend[prods[p].target] += prods[p].coeff * (
					dsend[prods[p].left] * mv[prods[p].right]
					+ mv[prods[p].left] * dsend[prods[p].right]);
		}

		if (outer_k_rank1_enabled_) {
			for (int i = 0; i < outer_k_rank1_basic_count_; ++i) {
				const int outer = outer_k_rank1_basic_begin_ + i;
				dmom[outer] += se_weight * sed[outer];
			}
		} else {
			for (int i = 0; i < alpha_index_basic_count; ++i)
				dmom[i] += se_weight * sed[i];
		}

		if (has_w) {
			for (int p = n_prods - 1; p >= 0; --p) {
				const int t = prods[p].target;
				const double adj_t = sed[t];
				const double hvt_t = dmom[t];
				if (adj_t == 0.0 && hvt_t == 0.0)
					continue;
				const int l = prods[p].left;
				const int r = prods[p].right;
				const double c = prods[p].coeff;
				dmom[l] += c * (mv[r] * hvt_t + dsend[r] * adj_t);
				dmom[r] += c * (mv[l] * hvt_t + dsend[l] * adj_t);
			}
		}

		aux.AccumOuterKRankWeightGrad(grad_out, center_linear, dmom, mv,
		                              has_w ? sed : nullptr, has_w ? dsend : nullptr);
		aux.BackpropOuterKRank(dmom);

		if (shift_)
			grad_out[type_central] += se_weight;
		double center_linear_force_grad = 0.0;
		if (has_w) {
			for (int i = 0; i < M; ++i)
				center_linear_force_grad += mc_row[i] * dsend[snodes[i]];
		}
		grad_out[lin_off + type_central] +=
			aux.species_readout ? se_weight : (se_weight * (1.0 + scalar_sum) + center_linear_force_grad);
		for (int i = 0; i < M; ++i) {
			const int node = snodes[i];
			const double sender = has_w ? dsend[node] : 0.0;
			grad_out[ro_idx_row[i]] += center_linear * linear_mults[i] * (se_weight * mv[node] + sender);
		}
		g_sp.t_sta_bwd_prod += sp_now() - t1;

		// Matrixized parameter gradient accumulation across all n_nbh edges of atom ind
		double t2 = sp_now();
		if (n_nbh > 0) {
			const size_t dk_sz = static_cast<size_t>(K_mu) * sh_count;
			double* __restrict D_dmom = D_both;
			double* __restrict D_sed = D_both + dk_sz;
			std::memset(D_both, 0, (has_w ? 2 * dk_sz : dk_sz) * sizeof(double));
			if (has_w) {
				for (int bi = 0; bi < alpha_index_basic_count; ++bi) {
					const int idx = basic_mu_cache_[bi] * sh_count + basic_sh_index_cache_[bi];
					D_dmom[idx] += center_linear * dmom[bi];
					D_sed[idx] += center_linear * sed[bi];
				}
			} else {
				for (int bi = 0; bi < alpha_index_basic_count; ++bi) {
					const int idx = basic_mu_cache_[bi] * sh_count + basic_sh_index_cache_[bi];
					D_dmom[idx] += center_linear * dmom[bi];
				}
			}

			const int vc_stride = PadLdNo4KAlias(has_w ? (2 * K_mu) : K_mu);
			aux.bwd_val_accum.resize(static_cast<size_t>(n_nbh) * vc_stride);
			double* __restrict vc_mat = aux.bwd_val_accum.data();

			ComputeAtomMuAccum(
				has_w ? MuAccumMode::kValAndCoordWdy : MuAccumMode::kValOnly,
				n_nbh, K_mu, sh_count,
				sh_v_all + base_edge * sh_count,
				has_w ? (fast_sh_.cfg_edge_wdy.data() + base_edge * sh_count) : nullptr,
				D_both,
				aux.outer_mu_h_beg.data(), aux.outer_mu_h_end.data(),
				vc_mat, vc_stride);

			double* __restrict wv_all = aux.bwd_w_v.data() + base_edge * ldW_bwd;
			double* __restrict wd_all = has_w ? (aux.bwd_w_d.data() + base_edge * ldW_bwd) : nullptr;
			if (!has_w)
				std::memset(aux.bwd_w_d.data() + base_edge * ldW_bwd, 0,
				            static_cast<size_t>(n_nbh) * ldW_bwd * sizeof(double));

			std::memset(ct_grad_local, 0, static_cast<size_t>(K_mu) * sizeof(double));
			int n_uniq = 0;
			int* __restrict type_to_slot = aux.bwd_type_to_slot.data();
			int* __restrict uniq_types = aux.bwd_uniq_types.data();
			double* __restrict ot_acc_all = aux.bwd_ot_acc.data();
			double* __restrict sig_acc_all = aux.bwd_sig_acc.data();
			double* __restrict shf_acc_all = aux.bwd_shf_acc.data();

			const double* __restrict wr_all = fast_sh_.cfg_edge_wr.data();
			const double* __restrict mu_v_all = fast_sh_.static_edge_mu_vals.data();
			const double* __restrict mu_d_all = fast_sh_.static_edge_mu_ders.data();
			const double* __restrict mu_s_all = fast_sh_.static_edge_mu_ders_s.data();
			const double* __restrict mu_cs_all = fast_sh_.static_edge_mu_coord_ders_s.data();
			const double* __restrict mu_ss_all = fast_sh_.static_edge_mu_ders_ss.data();
			const double* __restrict mu_css_all = fast_sh_.static_edge_mu_coord_ders_ss.data();

			for (int j = 0; j < n_nbh; ++j) {
				const size_t e = base_edge + static_cast<size_t>(j);
				const int type_outer = nbh.types[j];
				int slot = type_to_slot[type_outer];
				if (slot < 0) {
					slot = n_uniq++;
					type_to_slot[type_outer] = slot;
					uniq_types[slot] = type_outer;
					std::memset(ot_acc_all + static_cast<size_t>(slot) * K_mu, 0,
					            static_cast<size_t>(K_mu) * sizeof(double));
					std::memset(sig_acc_all + static_cast<size_t>(slot) * sb_cnt, 0,
					            static_cast<size_t>(sb_cnt) * sizeof(double));
					std::memset(shf_acc_all + static_cast<size_t>(slot) * sb_cnt, 0,
					            static_cast<size_t>(sb_cnt) * sizeof(double));
				}
				double* __restrict ot_slot = ot_acc_all + static_cast<size_t>(slot) * K_mu;
				double* __restrict sig_slot = sig_acc_all + static_cast<size_t>(slot) * sb_cnt;
				double* __restrict shf_slot = shf_acc_all + static_cast<size_t>(slot) * sb_cnt;

				const double wr = has_w ? wr_all[e] : 0.0;
				const double* __restrict va_row = vc_mat + static_cast<size_t>(j) * vc_stride;
				const double* __restrict ca_row = has_w ? (va_row + K_mu) : nullptr;
				const double* __restrict mu_v = mu_v_all + e * K_mu;
				const double* __restrict mu_d = mu_d_all + e * K_mu;
				const double* __restrict mu_s = mu_s_all + e * K_mu;
				const double* __restrict mu_cs = mu_cs_all + e * K_mu;
				const double* __restrict mu_ss = mu_ss_all + e * K_mu;
				const double* __restrict mu_css = mu_css_all + e * K_mu;
				const double* __restrict outer_row = outer_type_t + static_cast<size_t>(type_outer) * K_mu;
				double* __restrict wv_j = wv_all + static_cast<size_t>(j) * ldW_bwd;
				double* __restrict wd_j = has_w ? (wd_all + static_cast<size_t>(j) * ldW_bwd) : nullptr;

				for (int sb = 0; sb < sb_cnt; ++sb) {
					const int m_beg = aux.sb_outer_mu_offsets[sb];
					const int m_end = aux.sb_outer_mu_offsets[sb + 1];
					const int n_mu = m_end - m_beg;
					if (n_mu == 0)
						continue;
					double g_sig = 0.0, g_shf = 0.0;
					if (aux.sb_outer_mu_contiguous[sb]) {
						const int mu0 = aux.sb_outer_mus[m_beg];
						double* __restrict wv_s = wv_j + m_beg;
						if (has_w) {
							double* __restrict wd_s = wd_j + m_beg;
							if (n_mu >= 8) {
#pragma omp simd reduction(+:g_sig, g_shf)
								for (int k = 0; k < n_mu; ++k) {
									const int mu = mu0 + k;
									const double va = va_row[mu];
									const double wca = wr * ca_row[mu];
									const double ct = center_type_row[mu];
									const double ot = outer_row[mu];
									const double ts = ct * ot;
									const double mc = mu_v[mu] * va + mu_d[mu] * wca;
									ct_grad_local[mu] += ot * mc;
									ot_slot[mu] += ct * mc;
									g_sig += ts * (mu_s[mu] * va + mu_cs[mu] * wca);
									g_shf += ts * (mu_ss[mu] * va + mu_css[mu] * wca);
									wv_s[k] = ts * va;
									wd_s[k] = ts * wca;
								}
							} else {
								for (int k = 0; k < n_mu; ++k) {
									const int mu = mu0 + k;
									const double va = va_row[mu];
									const double wca = wr * ca_row[mu];
									const double ct = center_type_row[mu];
									const double ot = outer_row[mu];
									const double ts = ct * ot;
									const double mc = mu_v[mu] * va + mu_d[mu] * wca;
									ct_grad_local[mu] += ot * mc;
									ot_slot[mu] += ct * mc;
									g_sig += ts * (mu_s[mu] * va + mu_cs[mu] * wca);
									g_shf += ts * (mu_ss[mu] * va + mu_css[mu] * wca);
									wv_s[k] = ts * va;
									wd_s[k] = ts * wca;
								}
							}
						} else {
							for (int k = 0; k < n_mu; ++k) {
								const int mu = mu0 + k;
								const double va = va_row[mu];
								const double ct = center_type_row[mu];
								const double ot = outer_row[mu];
								const double ts = ct * ot;
								const double mc = mu_v[mu] * va;
								ct_grad_local[mu] += ot * mc;
								ot_slot[mu] += ct * mc;
								g_sig += ts * mu_s[mu] * va;
								g_shf += ts * mu_ss[mu] * va;
								wv_s[k] = ts * va;
							}
						}
					} else if (has_w) {
						for (int mi = m_beg; mi < m_end; ++mi) {
							const int mu = aux.sb_outer_mus[mi];
							const double va = va_row[mu];
							const double wca = wr * ca_row[mu];
							const double ct = center_type_row[mu];
							const double ot = outer_row[mu];
							const double ts = ct * ot;
							const double mc = mu_v[mu] * va + mu_d[mu] * wca;
							ct_grad_local[mu] += ot * mc;
							ot_slot[mu] += ct * mc;
							g_sig += ts * (mu_s[mu] * va + mu_cs[mu] * wca);
							g_shf += ts * (mu_ss[mu] * va + mu_css[mu] * wca);
							wv_j[mi] = ts * va;
							wd_j[mi] = ts * wca;
						}
					} else {
						for (int mi = m_beg; mi < m_end; ++mi) {
							const int mu = aux.sb_outer_mus[mi];
							const double va = va_row[mu];
							const double ct = center_type_row[mu];
							const double ot = outer_row[mu];
							const double ts = ct * ot;
							const double mc = mu_v[mu] * va;
							ct_grad_local[mu] += ot * mc;
							ot_slot[mu] += ct * mc;
							g_sig += ts * mu_s[mu] * va;
							g_shf += ts * mu_ss[mu] * va;
							wv_j[mi] = ts * va;
						}
					}
					sig_slot[sb] += g_sig;
					shf_slot[sb] += g_shf;
				}
			}

			// Flush L1 species accumulators to grad_out (once per unique neighbor species)
			const int ct_base = outer_type_coeff_offset + R + type_central;
			for (int mu = 0; mu < K_mu; ++mu)
				grad_out[ct_base + mu * outer_type_coeff_stride] += ct_grad_local[mu];
			for (int u = 0; u < n_uniq; ++u) {
				const int type_outer = uniq_types[u];
				type_to_slot[type_outer] = -1;
				const double* __restrict ot_slot = ot_acc_all + static_cast<size_t>(u) * K_mu;
				const int ot_base = outer_type_coeff_offset + R + type_outer;
				for (int mu = 0; mu < K_mu; ++mu)
					grad_out[ot_base + mu * outer_type_coeff_stride] += ot_slot[mu];
				const double* __restrict sig_slot = sig_acc_all + static_cast<size_t>(u) * sb_cnt;
				const double* __restrict shf_slot = shf_acc_all + static_cast<size_t>(u) * sb_cnt;
				const int pair_off = type_central * C + type_outer;
				for (int sb = 0; sb < sb_cnt; ++sb) {
					grad_out[aux.sb_outer_slope_base[sb] + pair_off] += sig_slot[sb];
					grad_out[aux.sb_outer_shift_base[sb] + pair_off] += shf_slot[sb];
				}
			}
		}
		g_sp.t_sta_bwd_param += sp_now() - t2;
	}

	// Config-wide zero-copy MKL cblas_dgemm for radial coefficient gradients across all edge_count edges!
	if (any_atom_active && edge_count > 0) {
		double t_rad = sp_now();
		const int E = static_cast<int>(edge_count);
		for (int sb = 0; sb < sb_cnt; ++sb) {
			const int m_beg = aux.sb_outer_mu_offsets[sb];
			const int m_end = aux.sb_outer_mu_offsets[sb + 1];
			const int n_mu = m_end - m_beg;
			if (n_mu == 0)
				continue;
			AccumRadialGradGemmSB(
				n_mu, R, E,
				aux.bwd_w_v.data() + m_beg,
				any_atom_has_w ? (aux.bwd_w_d.data() + m_beg) : nullptr,
				ldW_bwd,
				fast_sh_.static_edge_rb_vals.data() + sb * R,
				fast_sh_.static_edge_rb_ders.data() + sb * R,
				radial_val_stride,
				aux.sb_outer_mu_contiguous[sb] != 0,
				aux.sb_outer_mus.data() + m_beg,
				grad_out,
				radial_coeff_base,
				R + C);
		}
		g_sp.t_sta_bwd_param += sp_now() - t_rad;
	}

	fast_sh_.cfg_wdy_ready = false;
	return true;
}

// ============================================================================
// 5. Kernel 2: Coordination-Effect Edge Primitive Cache + Forward Kernels
// ============================================================================
bool MLMTPR::BuildTwoLayerEdgePrimitiveCacheFast(const Neighborhoods& neighborhoods,
                                                 bool need_derivatives,
                                                 bool need_param_derivatives,
                                                 bool inference_only)
{
	if (FastSHDisabledByEnv() || !is_sh_potential_ || !two_layer_gate_enabled_)
		return false;
	if (FastIsLmpTable(p_RadialBasis) || RDM0Angular::Enabled()
	    || OuterUsesPureRadialMatrix() || OuterUsesAdaptiveRadialCoefficients()
	    || HasNonzeroTwoLayerGateRadialMixingCoeffs()
	    || TwoLayerGateRadialMixingEnabled()
	    || TwoLayerGateEdgeL1Enabled()
	    || HasNonzeroTwoLayerGateEdgeL1Weights()
	    || TwoLayerGateReadoutEnabled()
	    || TwoLayerResidualEnabled()
	    || multi_layer_gate_enabled_
	    || TwoLayerGateUsesCenterGate()
	    || p_RadialBasis->rb_size > kFastMaxRBSize)
		return false;

	RefreshFastSHCaches();
	if (!fast_sh_.caches_built || !fast_sh_.aux
	    || !(fast_sh_.is_chebyshev_sss || fast_sh_.is_chebyshev_sss_rational))
		return false;

	double sp_t0 = sp_now();
	const auto* geom = EnsureStaticSHGeomCache(neighborhoods);
	if (geom == nullptr)
		return false;
	fast_sh_.active_geom_cache = geom;
	FastSHAux& aux = *fast_sh_.aux;
	g_sp.t_geom += sp_now() - sp_t0;
	g_sp.build_calls++;
	g_sp.n_outer_prods = static_cast<int>(fast_sh_.compact_outer_products.size());
	g_sp.n_gate_prods = static_cast<int>(fast_sh_.compact_gate_products.size());
	g_sp.eb_cnt = aux.sb_count;

	const int atom_count = neighborhoods.size();
	const int C = species_count;
	const int R = p_RadialBasis->rb_size;
	const int eb_cnt = aux.eval_block_count;
	const int sb_cnt = aux.sb_count;
	const int sh_count = geom->sh_count;
	const int K_mu = radial_func_count;
	const int radial_val_stride = eb_cnt * R;
	const int radial_der_stride = radial_val_stride * 5;
	const int sb_val_stride = sb_cnt * R;
	const bool use_gate_radial = TwoLayerGateUsesSharedRadial();
	const bool decoupled_gate_scaling = use_gate_radial && TwoLayerGateUsesDecoupledScaling();
	const int gate_mu_stride =
		use_gate_radial ? static_cast<int>(two_layer_gate_required_mu_indices_.size()) : 0;
	const int gate_count = aux.gate_scalar_count;
	const int cached_gate_moment_count =
		static_cast<int>(two_layer_gate_required_moment_indices_.size());
	const bool prepare_moment_values_from_cache = cached_gate_moment_count > 0;
	const bool prepare_gate_values_from_cache =
		prepare_moment_values_from_cache && gate_count > 0 && atom_count > 0;
	const bool need_raw_radial_cache = need_derivatives && need_param_derivatives;
	const bool need_gate_raw_radial_cache =
		decoupled_gate_scaling && need_derivatives && need_param_derivatives;
	const bool coordinate_only = need_derivatives && !need_param_derivatives;
	const double scale_total = p_RadialBasis->scaling * scaling;
	const bool is_sss = fast_sh_.is_chebyshev_sss;

	two_layer_edge_offsets_cache_ = geom->edge_offsets;
	const size_t edge_count = geom->edge_offsets.back();

	// Keep sh_values populated (tiny ~128 KB memcpy) for energy-only fallback safety,
	// while avoiding dead sh_ders_aos (3x) and 5*R radial_ders (5x) cache pollution!
	two_layer_edge_sh_values_cache_.resize(edge_count * static_cast<size_t>(sh_count));
	if (edge_count > 0)
		std::memcpy(two_layer_edge_sh_values_cache_.data(), geom->sh_values.data(),
		            edge_count * static_cast<size_t>(sh_count) * sizeof(double));
	if (need_derivatives) {
		if (two_layer_edge_sh_ders_cache_.size() < edge_count * 3 * static_cast<size_t>(sh_count))
			two_layer_edge_sh_ders_cache_.resize(edge_count * 3 * static_cast<size_t>(sh_count));
	}

	two_layer_edge_mu_vals_cache_.resize(edge_count * static_cast<size_t>(K_mu));
	if (need_raw_radial_cache) {
		if (two_layer_edge_radial_vals_cache_.size() < edge_count * static_cast<size_t>(radial_val_stride))
			two_layer_edge_radial_vals_cache_.resize(edge_count * static_cast<size_t>(radial_val_stride));
		if (two_layer_edge_radial_ders_cache_.size() < edge_count * static_cast<size_t>(radial_der_stride))
			two_layer_edge_radial_ders_cache_.resize(edge_count * static_cast<size_t>(radial_der_stride));
		aux.edge_sb_rb_vals.resize(edge_count * static_cast<size_t>(sb_val_stride));
		aux.edge_sb_rb_dr.resize(edge_count * static_cast<size_t>(sb_val_stride));
		aux.edge_sb_rb_edge_count = edge_count;
		aux.edge_rb_dr_edge_count = 0;
	} else {
		aux.edge_sb_rb_edge_count = 0;
		aux.edge_rb_dr_edge_count = 0;
	}
	if (need_gate_raw_radial_cache) {
		if (two_layer_edge_gate_radial_vals_cache_.size() < edge_count * static_cast<size_t>(radial_val_stride))
			two_layer_edge_gate_radial_vals_cache_.resize(edge_count * static_cast<size_t>(radial_val_stride));
		if (two_layer_edge_gate_radial_dr_cache_.size() < edge_count * static_cast<size_t>(radial_val_stride))
			two_layer_edge_gate_radial_dr_cache_.resize(edge_count * static_cast<size_t>(radial_val_stride));
		aux.edge_gate_sb_rb_vals.resize(edge_count * static_cast<size_t>(sb_val_stride));
		aux.edge_gate_sb_rb_dr.resize(edge_count * static_cast<size_t>(sb_val_stride));
		aux.edge_gate_sb_rb_edge_count = edge_count;
	} else {
		aux.edge_gate_sb_rb_edge_count = 0;
	}
	if (need_derivatives) {
		two_layer_edge_mu_ders_cache_.resize(edge_count * static_cast<size_t>(K_mu));
		if (need_param_derivatives) {
			two_layer_edge_mu_ders_s_cache_.resize(edge_count * static_cast<size_t>(K_mu));
			two_layer_edge_mu_ders_ss_cache_.resize(edge_count * static_cast<size_t>(K_mu));
			two_layer_edge_mu_coord_ders_s_cache_.resize(edge_count * static_cast<size_t>(K_mu));
			two_layer_edge_mu_coord_ders_ss_cache_.resize(edge_count * static_cast<size_t>(K_mu));
		}
	}
	if (use_gate_radial) {
		two_layer_edge_gate_mu_vals_cache_.resize(edge_count * static_cast<size_t>(gate_mu_stride));
		if (need_derivatives) {
			two_layer_edge_gate_mu_ders_cache_.resize(edge_count * static_cast<size_t>(gate_mu_stride));
			if (need_param_derivatives) {
				two_layer_edge_gate_mu_ders_s_cache_.resize(edge_count * static_cast<size_t>(gate_mu_stride));
				two_layer_edge_gate_mu_ders_ss_cache_.resize(edge_count * static_cast<size_t>(gate_mu_stride));
				two_layer_edge_gate_mu_coord_ders_s_cache_.resize(edge_count * static_cast<size_t>(gate_mu_stride));
				two_layer_edge_gate_mu_coord_ders_ss_cache_.resize(edge_count * static_cast<size_t>(gate_mu_stride));
			}
		}
	}

	if (prepare_moment_values_from_cache) {
		two_layer_gate_moment_values_cache_.resize(
			static_cast<size_t>(atom_count) * cached_gate_moment_count);
	}
	const bool body_linear_combo = TwoLayerGateUsesBodyLinearCombo();
	if (prepare_gate_values_from_cache) {
		if (static_cast<int>(two_layer_gate_scalar_body_orders_.size()) != gate_count
		    || static_cast<int>(two_layer_gate_mu_body_orders_.size()) != K_mu)
			BuildTwoLayerGateBodyOrderBuckets();
		two_layer_gate_values_.assign(static_cast<size_t>(atom_count) * K_mu, 0.0);
		two_layer_gate_scalar_values_cache_.resize(static_cast<size_t>(atom_count) * gate_count);
		if (body_linear_combo)
			two_layer_gate_body_values_cache_.resize(
				static_cast<size_t>(atom_count) * TwoLayerGateBodyOrderCount());
		else
			two_layer_gate_body_values_cache_.clear();
	}

	const double* __restrict r_all = geom->r_vals.data();
	const double* __restrict cf_all = geom->cutoff_f.data();
	const double* __restrict cd_all = geom->cutoff_der.data();
	const double* __restrict sh_v_all = geom->sh_values.data();
	const double* __restrict rc_data = regression_coeffs.data();
	const double* __restrict outer_rad_c = fast_sh_.outer_radial_coeffs.data();
	const double* __restrict gate_rad_c = use_gate_radial ? fast_sh_.gate_radial_coeffs.data() : nullptr;
	const double* __restrict gate_type_t = fast_sh_.gate_type_coeff_t.data();
	const CompactSHProduct* __restrict gate_prods = fast_sh_.compact_gate_products.data();
	const int n_gate_prods = static_cast<int>(fast_sh_.compact_gate_products.size());
	const uint16_t* __restrict gs_nodes = aux.gate_scalar_nodes.data();

	double b_v[kFastMaxRBSize * 8];
	double b_d0[kFastMaxRBSize * 8];
	double b_d1[kFastMaxRBSize * 8];
	double b_d2[kFastMaxRBSize * 8];
	double b_d3[kFastMaxRBSize * 8];
	double b_d4[kFastMaxRBSize * 8];

	for (int ind = 0; ind < atom_count; ++ind) {
		const Neighborhood& nbh = neighborhoods[ind];
		const int type_central = nbh.my_type;
		if (type_central < 0 || type_central >= C)
			throw MlipException("Too few species count in the MTP potential!");
		const size_t base_edge = geom->edge_offsets[ind];
		const int n_nbh = nbh.count;

		double sp_trb = sp_now();
		for (int j0 = 0; j0 < n_nbh; j0 += 8) {
			const int cnt = std::min(8, n_nbh - j0);
			double r8[8], cf8[8], cd8[8];
			int tout8[8];
			for (int lane = 0; lane < cnt; ++lane) {
				const size_t e = base_edge + static_cast<size_t>(j0 + lane);
				r8[lane] = r_all[e];
				cf8[lane] = cf_all[e];
				cd8[lane] = cd_all[e];
				tout8[lane] = nbh.types[j0 + lane];
			}
			for (int lane = cnt; lane < 8; ++lane) {
				r8[lane] = r8[0]; cf8[lane] = cf8[0]; cd8[lane] = cd8[0]; tout8[lane] = tout8[0];
			}

			for (int sb = 0; sb < sb_cnt; ++sb) {
				const int o_beg = aux.sb_outer_mu_offsets[sb];
				const int o_end = aux.sb_outer_mu_offsets[sb + 1];
				const int g_beg = aux.sb_gate_dm_offsets[sb];
				const int g_end = aux.sb_gate_dm_offsets[sb + 1];
				if (o_beg == o_end && (!use_gate_radial || decoupled_gate_scaling || g_beg == g_end))
					continue;
				const int slope_row = aux.sb_outer_slope_base[sb] + C * type_central;
				const int shift_row = aux.sb_outer_shift_base[sb] + C * type_central;
				double sc8[8], sh8[8];
				for (int lane = 0; lane < 8; ++lane) {
					sc8[lane] = rc_data[slope_row + tout8[lane]];
					sh8[lane] = rc_data[shift_row + tout8[lane]];
				}

				if (need_derivatives && need_param_derivatives) {
					if (aux.mapped_basis)
						EvalMappedLane8<2>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
						                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v,b_d0,b_d1,b_d2,b_d3,b_d4);
					else if (is_sss)
						EvalRBChebyshevSSS_Lane8_Full(R, scale_total, r8, cf8, cd8, sc8, sh8,
						                              b_v, b_d0, b_d1, b_d2, b_d3, b_d4);
					else
						EvalRBChebyshevSSSRational_Lane8_Full(R, scale_total, r8, cf8, cd8, sc8, sh8,
						                                      b_v, b_d0, b_d1, b_d2, b_d3, b_d4);
					// Store ONLY compact 1*R per unique scaling block (eliminates redundant copies!)
					for (int lane = 0; lane < cnt; ++lane) {
						const size_t e = base_edge + static_cast<size_t>(j0 + lane);
						double* __restrict dst_v = aux.edge_sb_rb_vals.data() + e * sb_val_stride + sb * R;
						double* __restrict dst_d = aux.edge_sb_rb_dr.data() + e * sb_val_stride + sb * R;
						for (int xi = 0; xi < R; ++xi) {
							dst_v[xi] = b_v[xi * 8 + lane];
							dst_d[xi] = b_d0[xi * 8 + lane];
						}
					}
					for (int oi = o_beg; oi < o_end; ++oi) {
						const int mu = aux.sb_outer_mus[oi];
						const double* __restrict c_mu = outer_rad_c + static_cast<size_t>(mu) * R;
						double sv[8] = {}, sd0[8] = {}, sd1[8] = {}, sd2[8] = {}, sd3[8] = {}, sd4[8] = {};
						for (int xi = 0; xi < R; ++xi) {
							const double c = c_mu[xi];
							const int off = xi * 8;
#pragma omp simd
							for (int lane = 0; lane < 8; ++lane) {
								sv[lane] += c * b_v[off + lane];
								sd0[lane] += c * b_d0[off + lane];
								sd1[lane] += c * b_d1[off + lane];
								sd2[lane] += c * b_d2[off + lane];
								sd3[lane] += c * b_d3[off + lane];
								sd4[lane] += c * b_d4[off + lane];
							}
						}
						for (int lane = 0; lane < cnt; ++lane) {
							const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * K_mu + mu;
							two_layer_edge_mu_vals_cache_[idx] = sv[lane];
							two_layer_edge_mu_ders_cache_[idx] = sd0[lane];
							two_layer_edge_mu_ders_s_cache_[idx] = sd1[lane];
							two_layer_edge_mu_coord_ders_s_cache_[idx] = sd2[lane];
							two_layer_edge_mu_ders_ss_cache_[idx] = sd3[lane];
							two_layer_edge_mu_coord_ders_ss_cache_[idx] = sd4[lane];
						}
					}
					if (use_gate_radial && !decoupled_gate_scaling) {
						for (int gi = g_beg; gi < g_end; ++gi) {
							const int dm = aux.sb_gate_dms[gi];
							const double* __restrict c_mu = gate_rad_c + static_cast<size_t>(dm) * R;
							double sv[8] = {}, sd0[8] = {}, sd1[8] = {}, sd2[8] = {}, sd3[8] = {}, sd4[8] = {};
							for (int xi = 0; xi < R; ++xi) {
								const double c = c_mu[xi];
								const int off = xi * 8;
#pragma omp simd
								for (int lane = 0; lane < 8; ++lane) {
									sv[lane] += c * b_v[off + lane];
									sd0[lane] += c * b_d0[off + lane];
									sd1[lane] += c * b_d1[off + lane];
									sd2[lane] += c * b_d2[off + lane];
									sd3[lane] += c * b_d3[off + lane];
									sd4[lane] += c * b_d4[off + lane];
								}
							}
							for (int lane = 0; lane < cnt; ++lane) {
								const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * gate_mu_stride + dm;
								two_layer_edge_gate_mu_vals_cache_[idx] = sv[lane];
								two_layer_edge_gate_mu_ders_cache_[idx] = sd0[lane];
								two_layer_edge_gate_mu_ders_s_cache_[idx] = sd1[lane];
								two_layer_edge_gate_mu_coord_ders_s_cache_[idx] = sd2[lane];
								two_layer_edge_gate_mu_ders_ss_cache_[idx] = sd3[lane];
								two_layer_edge_gate_mu_coord_ders_ss_cache_[idx] = sd4[lane];
							}
						}
					}
				} else if (coordinate_only) {
					if (aux.mapped_basis)
						EvalMappedLane8<1>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
						                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v,b_d0);
					else if (is_sss)
						EvalRBChebyshevSSS_Lane8_RDer(R, scale_total, r8, cf8, cd8, sc8, sh8, b_v, b_d0);
					else
						EvalRBChebyshevSSSRational_Lane8_RDer(R, scale_total, r8, cf8, cd8, sc8, sh8, b_v, b_d0);
					for (int oi = o_beg; oi < o_end; ++oi) {
						const int mu = aux.sb_outer_mus[oi];
						const double* __restrict c_mu = outer_rad_c + static_cast<size_t>(mu) * R;
						double sv[8] = {}, sd0[8] = {};
						for (int xi = 0; xi < R; ++xi) {
							const double c = c_mu[xi];
							const int off = xi * 8;
#pragma omp simd
							for (int lane = 0; lane < 8; ++lane) {
								sv[lane] += c * b_v[off + lane];
								sd0[lane] += c * b_d0[off + lane];
							}
						}
						for (int lane = 0; lane < cnt; ++lane) {
							const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * K_mu + mu;
							two_layer_edge_mu_vals_cache_[idx] = sv[lane];
							two_layer_edge_mu_ders_cache_[idx] = sd0[lane];
						}
					}
					if (use_gate_radial && !decoupled_gate_scaling) {
						for (int gi = g_beg; gi < g_end; ++gi) {
							const int dm = aux.sb_gate_dms[gi];
							const double* __restrict c_mu = gate_rad_c + static_cast<size_t>(dm) * R;
							double sv[8] = {}, sd0[8] = {};
							for (int xi = 0; xi < R; ++xi) {
								const double c = c_mu[xi];
								const int off = xi * 8;
#pragma omp simd
								for (int lane = 0; lane < 8; ++lane) {
									sv[lane] += c * b_v[off + lane];
									sd0[lane] += c * b_d0[off + lane];
								}
							}
							for (int lane = 0; lane < cnt; ++lane) {
								const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * gate_mu_stride + dm;
								two_layer_edge_gate_mu_vals_cache_[idx] = sv[lane];
								two_layer_edge_gate_mu_ders_cache_[idx] = sd0[lane];
							}
						}
					}
				} else {
					if (aux.mapped_basis)
						EvalMappedLane8<0>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
						                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v);
					else if (is_sss)
						EvalRBChebyshevSSS_Lane8_ValOnly(R, scale_total, r8, cf8, sc8, sh8, b_v);
					else
						EvalRBChebyshevSSSRational_Lane8_ValOnly(R, scale_total, r8, cf8, sc8, sh8, b_v);
					for (int oi = o_beg; oi < o_end; ++oi) {
						const int mu = aux.sb_outer_mus[oi];
						const double* __restrict c_mu = outer_rad_c + static_cast<size_t>(mu) * R;
						double sv[8] = {};
						for (int xi = 0; xi < R; ++xi) {
							const double c = c_mu[xi];
							const int off = xi * 8;
#pragma omp simd
							for (int lane = 0; lane < 8; ++lane)
								sv[lane] += c * b_v[off + lane];
						}
						for (int lane = 0; lane < cnt; ++lane) {
							const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * K_mu + mu;
							two_layer_edge_mu_vals_cache_[idx] = sv[lane];
						}
					}
					if (use_gate_radial && !decoupled_gate_scaling) {
						for (int gi = g_beg; gi < g_end; ++gi) {
							const int dm = aux.sb_gate_dms[gi];
							const double* __restrict c_mu = gate_rad_c + static_cast<size_t>(dm) * R;
							double sv[8] = {};
							for (int xi = 0; xi < R; ++xi) {
								const double c = c_mu[xi];
								const int off = xi * 8;
#pragma omp simd
								for (int lane = 0; lane < 8; ++lane)
									sv[lane] += c * b_v[off + lane];
							}
							for (int lane = 0; lane < cnt; ++lane) {
								const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * gate_mu_stride + dm;
								two_layer_edge_gate_mu_vals_cache_[idx] = sv[lane];
							}
						}
					}
				}
			}

			// Optional decoupled gate scaling blocks (deduplicated by sb!)
			if (decoupled_gate_scaling) {
				for (int sb = 0; sb < sb_cnt; ++sb) {
					const int g_beg = aux.sb_gate_dm_offsets[sb];
					const int g_end = aux.sb_gate_dm_offsets[sb + 1];
					if (g_beg == g_end)
						continue;
					const int g_slope_row = aux.sb_gate_slope_base[sb] + C * type_central;
					const int g_shift_row = aux.sb_gate_shift_base[sb] + C * type_central;
					double sc8[8], sh8[8];
					for (int lane = 0; lane < 8; ++lane) {
						sc8[lane] = rc_data[g_slope_row + tout8[lane]];
						sh8[lane] = rc_data[g_shift_row + tout8[lane]];
					}
					if (need_derivatives && need_param_derivatives) {
						if (aux.mapped_basis)
							EvalMappedLane8<2>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
							                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v,b_d0,b_d1,b_d2,b_d3,b_d4);
						else if (is_sss)
							EvalRBChebyshevSSS_Lane8_Full(R, scale_total, r8, cf8, cd8, sc8, sh8,
							                              b_v, b_d0, b_d1, b_d2, b_d3, b_d4);
						else
							EvalRBChebyshevSSSRational_Lane8_Full(R, scale_total, r8, cf8, cd8, sc8, sh8,
							                                      b_v, b_d0, b_d1, b_d2, b_d3, b_d4);
						for (int lane = 0; lane < cnt; ++lane) {
							const size_t e = base_edge + static_cast<size_t>(j0 + lane);
							double* __restrict dst_v = aux.edge_gate_sb_rb_vals.data() + e * sb_val_stride + sb * R;
							double* __restrict dst_d = aux.edge_gate_sb_rb_dr.data() + e * sb_val_stride + sb * R;
							for (int xi = 0; xi < R; ++xi) {
								dst_v[xi] = b_v[xi * 8 + lane];
								dst_d[xi] = b_d0[xi * 8 + lane];
							}
						}
						for (int gi = g_beg; gi < g_end; ++gi) {
							const int dm = aux.sb_gate_dms[gi];
							const double* __restrict c_mu = gate_rad_c + static_cast<size_t>(dm) * R;
							double sv[8] = {}, sd0[8] = {}, sd1[8] = {}, sd2[8] = {}, sd3[8] = {}, sd4[8] = {};
							for (int xi = 0; xi < R; ++xi) {
								const double c = c_mu[xi];
								const int off = xi * 8;
#pragma omp simd
								for (int lane = 0; lane < 8; ++lane) {
									sv[lane] += c * b_v[off + lane];
									sd0[lane] += c * b_d0[off + lane];
									sd1[lane] += c * b_d1[off + lane];
									sd2[lane] += c * b_d2[off + lane];
									sd3[lane] += c * b_d3[off + lane];
									sd4[lane] += c * b_d4[off + lane];
								}
							}
							for (int lane = 0; lane < cnt; ++lane) {
								const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * gate_mu_stride + dm;
								two_layer_edge_gate_mu_vals_cache_[idx] = sv[lane];
								two_layer_edge_gate_mu_ders_cache_[idx] = sd0[lane];
								two_layer_edge_gate_mu_ders_s_cache_[idx] = sd1[lane];
								two_layer_edge_gate_mu_coord_ders_s_cache_[idx] = sd2[lane];
								two_layer_edge_gate_mu_ders_ss_cache_[idx] = sd3[lane];
								two_layer_edge_gate_mu_coord_ders_ss_cache_[idx] = sd4[lane];
							}
						}
					} else if (coordinate_only) {
						if (aux.mapped_basis)
							EvalMappedLane8<1>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
							                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v,b_d0);
						else if (is_sss)
							EvalRBChebyshevSSS_Lane8_RDer(R, scale_total, r8, cf8, cd8, sc8, sh8, b_v, b_d0);
						else
							EvalRBChebyshevSSSRational_Lane8_RDer(R, scale_total, r8, cf8, cd8, sc8, sh8, b_v, b_d0);
						for (int gi = g_beg; gi < g_end; ++gi) {
							const int dm = aux.sb_gate_dms[gi];
							const double* __restrict c_mu = gate_rad_c + static_cast<size_t>(dm) * R;
							double sv[8] = {}, sd0[8] = {};
							for (int xi = 0; xi < R; ++xi) {
								const double c = c_mu[xi];
								const int off = xi * 8;
#pragma omp simd
								for (int lane = 0; lane < 8; ++lane) {
									sv[lane] += c * b_v[off + lane];
									sd0[lane] += c * b_d0[off + lane];
								}
							}
							for (int lane = 0; lane < cnt; ++lane) {
								const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * gate_mu_stride + dm;
								two_layer_edge_gate_mu_vals_cache_[idx] = sv[lane];
								two_layer_edge_gate_mu_ders_cache_[idx] = sd0[lane];
							}
						}
					} else {
						if (aux.mapped_basis)
							EvalMappedLane8<0>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
							                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v);
						else if (is_sss)
							EvalRBChebyshevSSS_Lane8_ValOnly(R, scale_total, r8, cf8, sc8, sh8, b_v);
						else
							EvalRBChebyshevSSSRational_Lane8_ValOnly(R, scale_total, r8, cf8, sc8, sh8, b_v);
						for (int gi = g_beg; gi < g_end; ++gi) {
							const int dm = aux.sb_gate_dms[gi];
							const double* __restrict c_mu = gate_rad_c + static_cast<size_t>(dm) * R;
							double sv[8] = {};
							for (int xi = 0; xi < R; ++xi) {
								const double c = c_mu[xi];
								const int off = xi * 8;
#pragma omp simd
								for (int lane = 0; lane < 8; ++lane)
									sv[lane] += c * b_v[off + lane];
							}
							for (int lane = 0; lane < cnt; ++lane) {
								const size_t idx = (base_edge + static_cast<size_t>(j0 + lane)) * gate_mu_stride + dm;
								two_layer_edge_gate_mu_vals_cache_[idx] = sv[lane];
							}
						}
					}
				}
			}
		}
		g_sp.t_rb += sp_now() - sp_trb;

		double sp_tgm = sp_now();
		if (prepare_moment_values_from_cache) {
			double* __restrict mv = moment_vals;
			for (int mi : two_layer_gate_required_moment_indices_)
				mv[mi] = 0.0;
			const int n_g = use_gate_radial ? gate_mu_stride : K_mu;
			if (n_nbh > 0 && n_g > 0) {
				const double* __restrict gate_ct_row = gate_type_t + static_cast<size_t>(type_central) * K_mu;
				const double* __restrict g_mu_v_base = use_gate_radial
					? (two_layer_edge_gate_mu_vals_cache_.data() + base_edge * gate_mu_stride)
					: (two_layer_edge_mu_vals_cache_.data() + base_edge * K_mu);
				aux.fwd_w_v.resize(static_cast<size_t>(n_nbh) * n_g);
				double* __restrict wg_all = aux.fwd_w_v.data();
				if (!use_gate_radial) {
					for (int j = 0; j < n_nbh; ++j) {
						const double* __restrict gate_ot_row = gate_type_t + static_cast<size_t>(nbh.types[j]) * K_mu;
						const double* __restrict g_mu_v = g_mu_v_base + static_cast<size_t>(j) * K_mu;
						double* __restrict wg_j = wg_all + static_cast<size_t>(j) * K_mu;
#pragma omp simd
						for (int mu = 0; mu < K_mu; ++mu)
							wg_j[mu] = gate_ct_row[mu] * gate_ot_row[mu] * g_mu_v[mu];
					}
				} else {
					const int* __restrict req_mus = two_layer_gate_required_mu_indices_.data();
					for (int j = 0; j < n_nbh; ++j) {
						const double* __restrict gate_ot_row = gate_type_t + static_cast<size_t>(nbh.types[j]) * K_mu;
						const double* __restrict g_mu_v = g_mu_v_base + static_cast<size_t>(j) * n_g;
						double* __restrict wg_j = wg_all + static_cast<size_t>(j) * n_g;
						for (int dm = 0; dm < n_g; ++dm) {
							const int mu = req_mus[dm];
							wg_j[dm] = gate_ct_row[mu] * gate_ot_row[mu] * g_mu_v[dm];
						}
					}
				}
				double M_raw[kFastMaxMu * kFastMaxSHComp];
				cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
				            n_g, sh_count, n_nbh,
				            1.0, wg_all, n_g,
				            sh_v_all + base_edge * sh_count, sh_count,
				            0.0, M_raw, sh_count);
				for (int dm = 0; dm < n_g; ++dm) {
					const int mu = use_gate_radial ? two_layer_gate_required_mu_indices_[dm] : dm;
					const int beg = fast_sh_.gate_mu_offsets[mu];
					const int end = fast_sh_.gate_mu_offsets[mu + 1];
					const double* __restrict mrow = M_raw + static_cast<size_t>(dm) * sh_count;
					for (int cur = beg; cur < end; ++cur)
						mv[fast_sh_.gate_mu_basic_indices[cur]] += mrow[fast_sh_.gate_mu_sh_indices[cur]];
				}
			}
			aux.ContractGateKRank(mv);
			for (int p = 0; p < n_gate_prods; ++p)
				mv[gate_prods[p].target] +=
					gate_prods[p].coeff * mv[gate_prods[p].left] * mv[gate_prods[p].right];
			double* cached_m = two_layer_gate_moment_values_cache_.data()
				+ static_cast<size_t>(ind) * cached_gate_moment_count;
			for (int i = 0; i < cached_gate_moment_count; ++i)
				cached_m[i] = mv[two_layer_gate_required_moment_indices_[i]];
			if (prepare_gate_values_from_cache) {
				double* cached_s = two_layer_gate_scalar_values_cache_.data()
					+ static_cast<size_t>(ind) * gate_count;
				for (int q = 0; q < gate_count; ++q)
					cached_s[q] = mv[gs_nodes[q]];
				if (body_linear_combo) {
					double* bv = two_layer_gate_body_values_cache_.data()
						+ static_cast<size_t>(ind) * TwoLayerGateBodyOrderCount();
					double* gv = two_layer_gate_values_.data() + static_cast<size_t>(ind) * K_mu;
					ComputeTwoLayerGateBodySignals(cached_s, bv);
					ComputeTwoLayerGateMuSignals(bv, gv);
				}
			}
		}
		g_sp.t_gmom += sp_now() - sp_tgm;
	}

	if (prepare_gate_values_from_cache && TwoLayerGateUsesFullScalarWeights())
		ComputeTwoLayerGateFullMuSignalsForAtoms(atom_count);
	if (prepare_gate_values_from_cache)
		two_layer_gate_values_from_edge_cache_ready_ = true;

	two_layer_edge_cache_ready_ = true;
	two_layer_edge_cache_has_derivatives_ = need_derivatives;
	two_layer_edge_cache_has_param_derivatives_ = need_derivatives && need_param_derivatives;
	two_layer_edge_cache_atom_count_ = atom_count;
	two_layer_edge_cache_eval_block_count_ = eb_cnt;
	two_layer_edge_cache_sh_count_ = sh_count;
	two_layer_edge_cache_radial_func_count_ = K_mu;
	two_layer_edge_cache_gate_mu_count_ = gate_mu_stride;
	two_layer_edge_cache_rb_size_ = R;
	(void)inference_only;
	return true;
}

bool MLMTPR::CalcSHSiteEnergyDersLegacyFast(const Neighborhood& nbh)
{
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !fast_sh_.aux
	    || fast_sh_.active_geom_cache == nullptr
	    || active_two_layer_edge_cache_atom_index_ < 0
	    || !HasTwoLayerEdgePrimitiveCache(-1, true, false)
	    || TwoLayerResidualEnabled()
	    || TwoLayerGateRadialMixingEnabled()
	    || TwoLayerGateUsesCenterGate()
	    || TwoLayerGateEdgeL1Enabled()
	    || HasNonzeroTwoLayerGateEdgeL1Weights()
	    || RDM0Angular::Enabled())
		return false;

	const auto* geom = fast_sh_.active_geom_cache;
	FastSHAux& aux = *fast_sh_.aux;
	const int atom_idx = active_two_layer_edge_cache_atom_index_;
	if (atom_idx >= static_cast<int>(geom->edge_offsets.size()) - 1)
		return false;
	const size_t base_edge = geom->edge_offsets[atom_idx];
	const int n_nbh = nbh.count;
	if (geom->edge_offsets[atom_idx + 1] - base_edge != static_cast<size_t>(n_nbh))
		return false;

	g_sp.fwd_calls++;
	double sp_f0 = sp_now();

	const int K_mu = radial_func_count;
	const int M = aux.M;
	const int sh_count = geom->sh_count;
	const int type_central = nbh.my_type;
	const double* __restrict outer_type_t = fast_sh_.outer_type_coeff_t.data();
	const double* __restrict center_type_row = outer_type_t + static_cast<size_t>(type_central) * K_mu;
	const double* __restrict gate_add_t = fast_sh_.gate_additive_coeff_t.data();
	const double* __restrict gate_vals_all =
		active_two_layer_gate_values_ != nullptr ? active_two_layer_gate_values_->data() : nullptr;
	double* __restrict gate_adj_all =
		active_two_layer_gate_adjoints_ != nullptr ? active_two_layer_gate_adjoints_->data() : nullptr;
	const double* __restrict sh_v_all = geom->sh_values.data();
	const double* __restrict sh_dx_all = geom->sh_ders_x.data();
	const double* __restrict sh_dy_all = geom->sh_ders_y.data();
	const double* __restrict sh_dz_all = geom->sh_ders_z.data();
	const double* __restrict rx_hat_all = geom->rx_hat.data();
	const double* __restrict ry_hat_all = geom->ry_hat.data();
	const double* __restrict rz_hat_all = geom->rz_hat.data();
	const CompactSHProduct* __restrict prods = fast_sh_.compact_outer_products.data();
	const int n_prods = static_cast<int>(fast_sh_.compact_outer_products.size());
	const uint16_t* __restrict snodes = aux.scalar_nodes.data();

	// Step 1: Matrixized forward moments (W_v^T * Y)
	double* __restrict mv = moment_vals;
	std::memset(mv, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
	if (n_nbh > 0) {
		aux.fwd_w_v.resize(static_cast<size_t>(2 * n_nbh) * K_mu);
		double* __restrict wv_all = aux.fwd_w_v.data();
		double* __restrict wd_all = wv_all + static_cast<size_t>(n_nbh) * K_mu;
		const double* __restrict mu_v_base = two_layer_edge_mu_vals_cache_.data() + base_edge * K_mu;
		const double* __restrict mu_d_base = two_layer_edge_mu_ders_cache_.data() + base_edge * K_mu;
		if (gate_vals_all != nullptr) {
			for (int j = 0; j < n_nbh; ++j) {
				const int to = nbh.types[j];
				const double* __restrict outer_row = outer_type_t + static_cast<size_t>(to) * K_mu;
				const double* __restrict add_row = gate_add_t + static_cast<size_t>(to) * K_mu;
				const double* __restrict gsig = gate_vals_all + static_cast<size_t>(nbh.inds[j]) * K_mu;
				const double* __restrict mu_v = mu_v_base + static_cast<size_t>(j) * K_mu;
				const double* __restrict mu_d = mu_d_base + static_cast<size_t>(j) * K_mu;
				double* __restrict wv_j = wv_all + static_cast<size_t>(j) * K_mu;
				double* __restrict wd_j = wd_all + static_cast<size_t>(j) * K_mu;
#pragma omp simd
				for (int mu = 0; mu < K_mu; ++mu) {
					const double ts = center_type_row[mu] * (outer_row[mu] + add_row[mu] * gsig[mu]);
					wv_j[mu] = ts * mu_v[mu];
					wd_j[mu] = ts * mu_d[mu];
				}
			}
		} else {
			for (int j = 0; j < n_nbh; ++j) {
				const int to = nbh.types[j];
				const double* __restrict outer_row = outer_type_t + static_cast<size_t>(to) * K_mu;
				const double* __restrict mu_v = mu_v_base + static_cast<size_t>(j) * K_mu;
				const double* __restrict mu_d = mu_d_base + static_cast<size_t>(j) * K_mu;
				double* __restrict wv_j = wv_all + static_cast<size_t>(j) * K_mu;
				double* __restrict wd_j = wd_all + static_cast<size_t>(j) * K_mu;
#pragma omp simd
				for (int mu = 0; mu < K_mu; ++mu) {
					const double ts = center_type_row[mu] * outer_row[mu];
					wv_j[mu] = ts * mu_v[mu];
					wd_j[mu] = ts * mu_d[mu];
				}
			}
		}
		double M_raw[kFastMaxMu * kFastMaxSHComp];
		cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
		            K_mu, sh_count, n_nbh,
		            1.0, wv_all, K_mu,
		            sh_v_all + base_edge * sh_count, sh_count,
		            0.0, M_raw, sh_count);
		for (int bi = 0; bi < alpha_index_basic_count; ++bi)
			mv[bi] = M_raw[basic_mu_cache_[bi] * sh_count + basic_sh_index_cache_[bi]];
	}
	g_sp.t_fwd_mom += sp_now() - sp_f0;

	double sp_f1 = sp_now();
	aux.ContractOuterKRank(mv);
	for (int p = 0; p < n_prods; ++p)
		mv[prods[p].target] += prods[p].coeff * mv[prods[p].left] * mv[prods[p].right];

	buff_site_energy_ = regression_coeffs[type_central] + linear_coeffs[type_central];
	buff_site_energy_0 = 0.0;
	buff_site_energy_ders_.resize(n_nbh);
	const double center_linear = aux.species_readout ? 1.0 : linear_coeffs[type_central];
	site_energy_ders_wrt_moments_.resize(alpha_moments_count);
	double* __restrict sed = site_energy_ders_wrt_moments_.data();
	std::memset(sed, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
	const double* __restrict lc_row = aux.readout_lc.data() + static_cast<size_t>(type_central) * M;
	const double* __restrict mc_row = aux.readout_mc.data() + static_cast<size_t>(type_central) * M;
	for (int i = 0; i < M; ++i) {
		const int node = snodes[i];
		const double mc = mc_row[i];
		const double coeff = center_linear * mc;
		const double sv = mv[node];
		buff_site_energy_ += coeff * sv;
		buff_site_energy_0 += coeff * sv;
		max_linear[i] = std::max(max_linear[i], std::abs(lc_row[i] * sv));
		sed[node] += mc;
	}
	for (int p = n_prods - 1; p >= 0; --p) {
		const double adj_t = sed[prods[p].target];
		if (adj_t == 0.0)
			continue;
		const double ca = prods[p].coeff * adj_t;
		sed[prods[p].left] += ca * mv[prods[p].right];
		sed[prods[p].right] += ca * mv[prods[p].left];
	}
	aux.BackpropOuterKRank(sed);
	g_sp.t_fwd_prod += sp_now() - sp_f1;

	double sp_f2 = sp_now();
	if (n_nbh > 0) {
		double D_sed[kFastMaxMu * kFastMaxSHComp];
		std::memset(D_sed, 0, static_cast<size_t>(K_mu) * sh_count * sizeof(double));
		for (int bi = 0; bi < alpha_index_basic_count; ++bi)
			D_sed[basic_mu_cache_[bi] * sh_count + basic_sh_index_cache_[bi]] += center_linear * sed[bi];

		aux.fwd_cv.resize(static_cast<size_t>(2 * n_nbh) * sh_count);
		double* __restrict cv_all = aux.fwd_cv.data();
		double* __restrict cd_all = cv_all + static_cast<size_t>(n_nbh) * sh_count;
		cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
		            2 * n_nbh, sh_count, K_mu,
		            1.0, aux.fwd_w_v.data(), K_mu,
		            D_sed, sh_count,
		            0.0, cv_all, sh_count);
		double* __restrict sa_all = nullptr;
		if (gate_adj_all != nullptr) {
			aux.fwd_sa.resize(static_cast<size_t>(n_nbh) * K_mu);
			sa_all = aux.fwd_sa.data();
			cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
			            n_nbh, K_mu, sh_count,
			            1.0, sh_v_all + base_edge * sh_count, sh_count,
			            D_sed, sh_count,
			            0.0, sa_all, K_mu);
		}
		const double* __restrict mu_v_base = two_layer_edge_mu_vals_cache_.data() + base_edge * K_mu;
		for (int j = 0; j < n_nbh; ++j) {
			const size_t e = base_edge + static_cast<size_t>(j);
			if (sa_all != nullptr) {
				const double* __restrict add_row = gate_add_t + static_cast<size_t>(nbh.types[j]) * K_mu;
				const double* __restrict mu_v = mu_v_base + static_cast<size_t>(j) * K_mu;
				const double* __restrict sa_row = sa_all + static_cast<size_t>(j) * K_mu;
				double* __restrict gadj_dst = gate_adj_all + static_cast<size_t>(nbh.inds[j]) * K_mu;
#pragma omp simd
				for (int mu = 0; mu < K_mu; ++mu)
					gadj_dst[mu] += center_type_row[mu] * add_row[mu] * mu_v[mu] * sa_row[mu];
			}
			const double* __restrict y = sh_v_all + e * sh_count;
			const double* __restrict dx = sh_dx_all + e * sh_count;
			const double* __restrict dy = sh_dy_all + e * sh_count;
			const double* __restrict dz = sh_dz_all + e * sh_count;
			const double* __restrict cv_row = cv_all + static_cast<size_t>(j) * sh_count;
			const double* __restrict cd_row = cd_all + static_cast<size_t>(j) * sh_count;
			double rad_s = 0.0, fx = 0.0, fy = 0.0, fz = 0.0;
#pragma omp simd reduction(+:rad_s, fx, fy, fz)
			for (int h = 0; h < sh_count; ++h) {
				rad_s += cd_row[h] * y[h];
				const double cv = cv_row[h];
				fx += cv * dx[h];
				fy += cv * dy[h];
				fz += cv * dz[h];
			}
			buff_site_energy_ders_[j][0] = fx + rad_s * rx_hat_all[e];
			buff_site_energy_ders_[j][1] = fy + rad_s * ry_hat_all[e];
			buff_site_energy_ders_[j][2] = fz + rad_s * rz_hat_all[e];
		}
	}
	g_sp.t_fwd_frc += sp_now() - sp_f2;
	return true;
}

bool MLMTPR::CalcTwoLayerGateWeightedScalarDersForScalarSeedsFast(
	const Neighborhood& nbh,
	std::vector<Vector3>& gate_scalar_ders,
	int cache_atom_index,
	const double* scalar_seeds,
	const double* raw_moment_seeds)
{
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !fast_sh_.aux
	    || fast_sh_.active_geom_cache == nullptr
	    || cache_atom_index < 0
	    || !HasTwoLayerEdgePrimitiveCache(cache_atom_index, true, false)
	    || multi_layer_gate_enabled_
	    || RDM0Angular::Enabled())
		return false;

	const auto* geom = fast_sh_.active_geom_cache;
	FastSHAux& aux = *fast_sh_.aux;
	if (cache_atom_index >= static_cast<int>(geom->edge_offsets.size()) - 1)
		return false;
	const size_t base_edge = geom->edge_offsets[cache_atom_index];
	const int n_nbh = nbh.count;
	if (geom->edge_offsets[cache_atom_index + 1] - base_edge != static_cast<size_t>(n_nbh))
		return false;

	const int gate_count = aux.gate_scalar_count;
	gate_scalar_ders.assign(static_cast<size_t>(n_nbh), Vector3(0.0, 0.0, 0.0));
	if (gate_count == 0)
		return true;

	const int cached_mc = static_cast<int>(two_layer_gate_required_moment_indices_.size());
	const size_t moff = static_cast<size_t>(cache_atom_index) * cached_mc;
	if (cached_mc <= 0 || moff + cached_mc > two_layer_gate_moment_values_cache_.size())
		return false;

	double* __restrict mv = moment_vals;
	const double* __restrict cached_m = two_layer_gate_moment_values_cache_.data() + moff;
	for (int i = 0; i < cached_mc; ++i)
		mv[two_layer_gate_required_moment_indices_[i]] = cached_m[i];

	site_energy_ders_wrt_moments_.resize(alpha_moments_count);
	double* __restrict sed = site_energy_ders_wrt_moments_.data();
	for (int mi : two_layer_gate_required_moment_indices_)
		sed[mi] = 0.0;
	const uint16_t* __restrict gs_nodes = aux.gate_scalar_nodes.data();
	if (scalar_seeds != nullptr) {
		for (int q = 0; q < gate_count; ++q)
			sed[gs_nodes[q]] += scalar_seeds[q];
	}
	if (raw_moment_seeds != nullptr) {
		for (int mi : two_layer_gate_required_moment_indices_)
			sed[mi] += raw_moment_seeds[mi];
	}

	const CompactSHProduct* __restrict gprods = fast_sh_.compact_gate_products.data();
	const int n_gprods = static_cast<int>(fast_sh_.compact_gate_products.size());
	for (int p = n_gprods - 1; p >= 0; --p) {
		const double adj_t = sed[gprods[p].target];
		if (adj_t == 0.0)
			continue;
		const double ca = gprods[p].coeff * adj_t;
		sed[gprods[p].left] += ca * mv[gprods[p].right];
		sed[gprods[p].right] += ca * mv[gprods[p].left];
	}
	aux.BackpropGateKRank(sed);

	const int K_mu = radial_func_count;
	const int sh_count = geom->sh_count;
	const bool use_gate_radial = TwoLayerGateUsesSharedRadial();
	const int gate_mu_stride =
		use_gate_radial ? static_cast<int>(two_layer_gate_required_mu_indices_.size()) : K_mu;
	const int n_g = use_gate_radial ? gate_mu_stride : K_mu;
	if (n_nbh <= 0 || n_g <= 0)
		return true;

	const double* __restrict g_mu_v_base = use_gate_radial
		? (two_layer_edge_gate_mu_vals_cache_.data() + base_edge * gate_mu_stride)
		: (two_layer_edge_mu_vals_cache_.data() + base_edge * K_mu);
	const double* __restrict g_mu_d_base = use_gate_radial
		? (two_layer_edge_gate_mu_ders_cache_.data() + base_edge * gate_mu_stride)
		: (two_layer_edge_mu_ders_cache_.data() + base_edge * K_mu);
	const double* __restrict gate_type_t = fast_sh_.gate_type_coeff_t.data();
	const double* __restrict gate_ct_row = gate_type_t + static_cast<size_t>(nbh.my_type) * K_mu;
	const double* __restrict sh_v_all = geom->sh_values.data();
	const double* __restrict sh_dx_all = geom->sh_ders_x.data();
	const double* __restrict sh_dy_all = geom->sh_ders_y.data();
	const double* __restrict sh_dz_all = geom->sh_ders_z.data();
	const double* __restrict rx_hat_all = geom->rx_hat.data();
	const double* __restrict ry_hat_all = geom->ry_hat.data();
	const double* __restrict rz_hat_all = geom->rz_hat.data();

	double D_sed[kFastMaxMu * kFastMaxSHComp];
	std::memset(D_sed, 0, static_cast<size_t>(n_g) * sh_count * sizeof(double));
	for (int dm = 0; dm < n_g; ++dm) {
		const int mu = use_gate_radial ? two_layer_gate_required_mu_indices_[dm] : dm;
		const int beg = fast_sh_.gate_mu_offsets[mu];
		const int end = fast_sh_.gate_mu_offsets[mu + 1];
		double* __restrict drow = D_sed + static_cast<size_t>(dm) * sh_count;
		for (int cur = beg; cur < end; ++cur)
			drow[fast_sh_.gate_mu_sh_indices[cur]] += sed[fast_sh_.gate_mu_basic_indices[cur]];
	}

	aux.fwd_w_v.resize(static_cast<size_t>(2 * n_nbh) * n_g);
	aux.fwd_cv.resize(static_cast<size_t>(2 * n_nbh) * sh_count);
	double* __restrict wv_all = aux.fwd_w_v.data();
	double* __restrict wd_all = wv_all + static_cast<size_t>(n_nbh) * n_g;
	if (!use_gate_radial) {
		for (int j = 0; j < n_nbh; ++j) {
			const double* __restrict gate_ot_row = gate_type_t + static_cast<size_t>(nbh.types[j]) * K_mu;
			const double* __restrict mu_v = g_mu_v_base + static_cast<size_t>(j) * K_mu;
			const double* __restrict mu_d = g_mu_d_base + static_cast<size_t>(j) * K_mu;
			double* __restrict wv_j = wv_all + static_cast<size_t>(j) * K_mu;
			double* __restrict wd_j = wd_all + static_cast<size_t>(j) * K_mu;
#pragma omp simd
			for (int mu = 0; mu < K_mu; ++mu) {
				const double ts = gate_ct_row[mu] * gate_ot_row[mu];
				wv_j[mu] = ts * mu_v[mu];
				wd_j[mu] = ts * mu_d[mu];
			}
		}
	} else {
		const int* __restrict req_mus = two_layer_gate_required_mu_indices_.data();
		for (int j = 0; j < n_nbh; ++j) {
			const double* __restrict gate_ot_row = gate_type_t + static_cast<size_t>(nbh.types[j]) * K_mu;
			const double* __restrict mu_v = g_mu_v_base + static_cast<size_t>(j) * n_g;
			const double* __restrict mu_d = g_mu_d_base + static_cast<size_t>(j) * n_g;
			double* __restrict wv_j = wv_all + static_cast<size_t>(j) * n_g;
			double* __restrict wd_j = wd_all + static_cast<size_t>(j) * n_g;
			for (int dm = 0; dm < n_g; ++dm) {
				const int mu = req_mus[dm];
				const double ts = gate_ct_row[mu] * gate_ot_row[mu];
				wv_j[dm] = ts * mu_v[dm];
				wd_j[dm] = ts * mu_d[dm];
			}
		}
	}

	double* __restrict cv_all = aux.fwd_cv.data();
	double* __restrict cd_all = cv_all + static_cast<size_t>(n_nbh) * sh_count;
	cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
	            2 * n_nbh, sh_count, n_g,
	            1.0, wv_all, n_g,
	            D_sed, sh_count,
	            0.0, cv_all, sh_count);

	for (int j = 0; j < n_nbh; ++j) {
		const size_t e = base_edge + static_cast<size_t>(j);
		const double* __restrict y = sh_v_all + e * sh_count;
		const double* __restrict dx = sh_dx_all + e * sh_count;
		const double* __restrict dy = sh_dy_all + e * sh_count;
		const double* __restrict dz = sh_dz_all + e * sh_count;
		const double* __restrict cv_row = cv_all + static_cast<size_t>(j) * sh_count;
		const double* __restrict cd_row = cd_all + static_cast<size_t>(j) * sh_count;
		double rad_s = 0.0, fx = 0.0, fy = 0.0, fz = 0.0;
#pragma omp simd reduction(+:rad_s, fx, fy, fz)
		for (int h = 0; h < sh_count; ++h) {
			rad_s += cd_row[h] * y[h];
			const double cv = cv_row[h];
			fx += cv * dx[h];
			fy += cv * dy[h];
			fz += cv * dz[h];
		}
		gate_scalar_ders[j][0] = fx + rad_s * rx_hat_all[e];
		gate_scalar_ders[j][1] = fy + rad_s * ry_hat_all[e];
		gate_scalar_ders[j][2] = fz + rad_s * rz_hat_all[e];
	}
	return true;
}

// ============================================================================
// 6. Kernel 3: Coordination-Effect Backward Kernels (zero cross-TU, L1-buffered)
// ============================================================================
bool MLMTPR::AccumulateSHCombinationGradFast(const Neighborhood& nbh,
                                             std::vector<double>& out_grad_accumulator,
                                             double se_weight,
                                             const Vector3* se_ders_weights)
{
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !fast_sh_.aux
	    || fast_sh_.active_geom_cache == nullptr
	    || !two_layer_gate_enabled_
	    || active_two_layer_edge_cache_atom_index_ < 0
	    || !HasTwoLayerEdgePrimitiveCache(-1, true, true)
	    || TwoLayerResidualEnabled()
	    || TwoLayerGateRadialMixingEnabled()
	    || OuterUsesPureRadialMatrix()
	    || TwoLayerGateUsesCenterGate()
	    || TwoLayerGateEdgeL1Enabled()
	    || HasNonzeroTwoLayerGateEdgeL1Weights()
	    || RDM0Angular::Enabled()
	    || two_layer_residual_skip_outer_param_grad_)
		return false;

	const auto* geom = fast_sh_.active_geom_cache;
	FastSHAux& aux = *fast_sh_.aux;
	const int atom_idx = active_two_layer_edge_cache_atom_index_;
	if (atom_idx >= static_cast<int>(geom->edge_offsets.size()) - 1)
		return false;
	const size_t base_edge = geom->edge_offsets[atom_idx];
	const int n_nbh = nbh.count;
	if (geom->edge_offsets[atom_idx + 1] - base_edge != static_cast<size_t>(n_nbh))
		return false;
	if (aux.edge_sb_rb_edge_count != geom->edge_offsets.back())
		return false;

	out_grad_accumulator.resize(CoeffCount());
	const int C = species_count;
	const int R = p_RadialBasis->rb_size;
	const int K_mu = radial_func_count;
	const int M = aux.M;
	const int sh_count = geom->sh_count;
	const int sb_cnt = aux.sb_count;
	const int sb_val_stride = sb_cnt * R;
	const int radial_coeff_base = aux.radial_coeff_base;
	const int outer_type_coeff_offset = aux.outer_type_coeff_offset;
	const int outer_type_coeff_stride = aux.outer_type_coeff_stride;
	const int additive_coeff_offset = aux.additive_coeff_offset;
	const int lin_off = aux.lin_off;
	const int type_central = nbh.my_type;
	const double center_linear = aux.species_readout ? 1.0 : linear_coeffs[type_central];
	const bool has_w = (se_ders_weights != nullptr);
	const bool use_precomp_wdy =
		has_w && fast_sh_.cfg_wdy_ready && atom_idx < fast_sh_.cfg_atom_count;
	const bool use_basic_mu_groups =
		static_cast<int>(basic_mu_offsets_.size()) == K_mu + 1
		&& static_cast<int>(basic_indices_by_mu_.size()) == alpha_index_basic_count;

	const double* __restrict outer_type_t = fast_sh_.outer_type_coeff_t.data();
	const double* __restrict center_type_row = outer_type_t + static_cast<size_t>(type_central) * K_mu;
	const double* __restrict gate_add_t = fast_sh_.gate_additive_coeff_t.data();
	const double* __restrict gate_vals_all =
		active_two_layer_gate_values_ != nullptr ? active_two_layer_gate_values_->data() : nullptr;
	double* __restrict gate_adj_all =
		active_two_layer_gate_adjoints_ != nullptr ? active_two_layer_gate_adjoints_->data() : nullptr;
	const double* __restrict sh_v_all = geom->sh_values.data();
	const double* __restrict sh_dx_all = geom->sh_ders_x.data();
	const double* __restrict sh_dy_all = geom->sh_ders_y.data();
	const double* __restrict sh_dz_all = geom->sh_ders_z.data();
	const double* __restrict rx_hat_all = geom->rx_hat.data();
	const double* __restrict ry_hat_all = geom->ry_hat.data();
	const double* __restrict rz_hat_all = geom->rz_hat.data();
	const CompactSHProduct* __restrict prods = fast_sh_.compact_outer_products.data();
	const int n_prods = static_cast<int>(fast_sh_.compact_outer_products.size());
	const uint16_t* __restrict snodes = aux.scalar_nodes.data();
	const double* __restrict mc_row = aux.readout_mc.data() + static_cast<size_t>(type_central) * M;
	const int* __restrict ro_idx_row = aux.readout_coeff_idx.data() + static_cast<size_t>(type_central) * M;

	site_energy_ders_wrt_moments_.resize(alpha_moments_count);
	grad_dloss_dsenders_.resize(alpha_moments_count);
	grad_dloss_dmom_.resize(alpha_moments_count);
	double* __restrict mv = moment_vals;
	double* __restrict sed = site_energy_ders_wrt_moments_.data();
	double* __restrict dsend = grad_dloss_dsenders_.data();
	double* __restrict dmom = grad_dloss_dmom_.data();
	double* __restrict grad_out = out_grad_accumulator.data();

	g_sp.comb_calls++;
	double scalar_sum = 0.0;
	const size_t fm_off = static_cast<size_t>(atom_idx) * alpha_moments_count;
	const bool reuse_fm =
		two_layer_forward_final_moment_cache_ready_
		&& fm_off + alpha_moments_count <= two_layer_final_moment_values_cache_.size()
		&& fm_off + alpha_moments_count <= two_layer_final_moment_ders_cache_.size();

	if (reuse_fm) {
		g_sp.comb_fm_hits++;
		std::memcpy(mv, two_layer_final_moment_values_cache_.data() + fm_off,
		            static_cast<size_t>(alpha_moments_count) * sizeof(double));
		std::memcpy(sed, two_layer_final_moment_ders_cache_.data() + fm_off,
		            static_cast<size_t>(alpha_moments_count) * sizeof(double));
		for (int i = 0; i < M; ++i)
			scalar_sum += mc_row[i] * mv[snodes[i]];
	} else {
		std::memset(mv, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
		for (int j = 0; j < n_nbh; ++j) {
			const size_t e = base_edge + static_cast<size_t>(j);
			const int to = nbh.types[j];
			const double* __restrict outer_row = outer_type_t + static_cast<size_t>(to) * K_mu;
			const double* __restrict add_row = gate_add_t + static_cast<size_t>(to) * K_mu;
			const double* __restrict gsig = gate_vals_all != nullptr
				? (gate_vals_all + static_cast<size_t>(nbh.inds[j]) * K_mu) : nullptr;
			const double* __restrict mu_v = two_layer_edge_mu_vals_cache_.data() + e * K_mu;
			const double* __restrict y = sh_v_all + e * sh_count;
			for (int mu = 0; mu < K_mu; ++mu) {
				const double gs = gsig != nullptr ? gsig[mu] : 0.0;
				const double rv = center_type_row[mu] * (outer_row[mu] + add_row[mu] * gs) * mu_v[mu];
				const int beg = basic_mu_offsets_[mu];
				const int end = basic_mu_offsets_[mu + 1];
				for (int cur = beg; cur < end; ++cur) {
					const int bi = basic_indices_by_mu_[cur];
					mv[bi] += rv * y[basic_sh_index_cache_[bi]];
				}
			}
		}
		aux.ContractOuterKRank(mv);
		for (int p = 0; p < n_prods; ++p)
			mv[prods[p].target] += prods[p].coeff * mv[prods[p].left] * mv[prods[p].right];
		std::memset(sed, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
		for (int i = 0; i < M; ++i) {
			const int node = snodes[i];
			const double mc = mc_row[i];
			scalar_sum += mc * mv[node];
			sed[node] += mc;
		}
		for (int p = n_prods - 1; p >= 0; --p) {
			const double adj_t = sed[prods[p].target];
			if (adj_t == 0.0)
				continue;
			const double ca = prods[p].coeff * adj_t;
			sed[prods[p].left] += ca * mv[prods[p].right];
			sed[prods[p].right] += ca * mv[prods[p].left];
		}
		aux.BackpropOuterKRank(sed);
	}

	double sp_c0 = sp_now();
	const double* wr_atom_ptr = nullptr;
	const double* wdy_atom_ptr = nullptr;
	if (has_w && n_nbh > 0) {
		if (use_precomp_wdy) {
			wr_atom_ptr = fast_sh_.cfg_edge_wr.data() + base_edge;
			wdy_atom_ptr = fast_sh_.cfg_edge_wdy.data() + base_edge * sh_count;
		} else {
			aux.bwd_scratch_wr.resize(static_cast<size_t>(n_nbh));
			aux.bwd_scratch_wdy.resize(static_cast<size_t>(n_nbh) * sh_count);
			for (int j = 0; j < n_nbh; ++j) {
				const size_t e = base_edge + static_cast<size_t>(j);
				const double wx = se_ders_weights[j][0];
				const double wy = se_ders_weights[j][1];
				const double wz = se_ders_weights[j][2];
				double* __restrict wdy_j = aux.bwd_scratch_wdy.data() + static_cast<size_t>(j) * sh_count;
				if (wx == 0.0 && wy == 0.0 && wz == 0.0) {
					aux.bwd_scratch_wr[j] = 0.0;
					std::memset(wdy_j, 0, static_cast<size_t>(sh_count) * sizeof(double));
				} else {
					aux.bwd_scratch_wr[j] = wx * rx_hat_all[e] + wy * ry_hat_all[e] + wz * rz_hat_all[e];
					const double* __restrict dx = sh_dx_all + e * sh_count;
					const double* __restrict dy = sh_dy_all + e * sh_count;
					const double* __restrict dz = sh_dz_all + e * sh_count;
#pragma omp simd
					for (int h = 0; h < sh_count; ++h)
						wdy_j[h] = wx * dx[h] + wy * dy[h] + wz * dz[h];
				}
			}
			wr_atom_ptr = aux.bwd_scratch_wr.data();
			wdy_atom_ptr = aux.bwd_scratch_wdy.data();
		}
	}
	std::memset(dmom, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
	if (has_w) {
		std::memset(dsend, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
		if (n_nbh > 0) {
			aux.fwd_w_v.resize(static_cast<size_t>(n_nbh) * K_mu);
			aux.fwd_w_d.resize(static_cast<size_t>(n_nbh) * K_mu);
			double* __restrict wv_t = aux.fwd_w_v.data();
			double* __restrict wd_t = aux.fwd_w_d.data();
			const char* __restrict nz_atom = use_precomp_wdy
				? (fast_sh_.cfg_edge_nonzero.data() + base_edge) : nullptr;
			const double* __restrict mu_v_base = two_layer_edge_mu_vals_cache_.data() + base_edge * K_mu;
			const double* __restrict mu_d_base = two_layer_edge_mu_ders_cache_.data() + base_edge * K_mu;
			for (int j = 0; j < n_nbh; ++j) {
				double* __restrict wv_j = wv_t + static_cast<size_t>(j) * K_mu;
				double* __restrict wd_j = wd_t + static_cast<size_t>(j) * K_mu;
				if (nz_atom != nullptr ? !nz_atom[j]
				    : (se_ders_weights[j][0] == 0.0 && se_ders_weights[j][1] == 0.0 && se_ders_weights[j][2] == 0.0)) {
					std::memset(wv_j, 0, static_cast<size_t>(K_mu) * sizeof(double));
					std::memset(wd_j, 0, static_cast<size_t>(K_mu) * sizeof(double));
					continue;
				}
				const double wr = wr_atom_ptr[j];
				const int to = nbh.types[j];
				const double* __restrict outer_row = outer_type_t + static_cast<size_t>(to) * K_mu;
				const double* __restrict add_row = gate_add_t + static_cast<size_t>(to) * K_mu;
				const double* __restrict mu_v = mu_v_base + static_cast<size_t>(j) * K_mu;
				const double* __restrict mu_d = mu_d_base + static_cast<size_t>(j) * K_mu;
				if (gate_vals_all != nullptr) {
					const double* __restrict gsig = gate_vals_all + static_cast<size_t>(nbh.inds[j]) * K_mu;
#pragma omp simd
					for (int mu = 0; mu < K_mu; ++mu) {
						const double ts = center_type_row[mu] * (outer_row[mu] + add_row[mu] * gsig[mu]);
						wv_j[mu] = ts * mu_v[mu];
						wd_j[mu] = ts * mu_d[mu] * wr;
					}
				} else {
#pragma omp simd
					for (int mu = 0; mu < K_mu; ++mu) {
						const double ts = center_type_row[mu] * outer_row[mu];
						wv_j[mu] = ts * mu_v[mu];
						wd_j[mu] = ts * mu_d[mu] * wr;
					}
				}
			}
			double T_raw[kFastMaxMu * kFastMaxSHComp];
			cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
			            K_mu, sh_count, n_nbh,
			            1.0, wd_t, K_mu,
			            sh_v_all + base_edge * sh_count, sh_count,
			            0.0, T_raw, sh_count);
			cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
			            K_mu, sh_count, n_nbh,
			            1.0, wv_t, K_mu,
			            wdy_atom_ptr, sh_count,
			            1.0, T_raw, sh_count);
			for (int bi = 0; bi < alpha_index_basic_count; ++bi)
				dsend[bi] = T_raw[basic_mu_cache_[bi] * sh_count + basic_sh_index_cache_[bi]];
		}
	}
	g_sp.t_comb_tang += sp_now() - sp_c0;

	double sp_c1 = sp_now();
	if (has_w) {
		aux.ContractOuterKRank(dsend);
		for (int p = 0; p < n_prods; ++p)
			dsend[prods[p].target] += prods[p].coeff * (
				dsend[prods[p].left] * mv[prods[p].right]
				+ mv[prods[p].left] * dsend[prods[p].right]);
	}

	if (outer_k_rank1_enabled_) {
		for (int i = 0; i < outer_k_rank1_basic_count_; ++i) {
			const int outer = outer_k_rank1_basic_begin_ + i;
			dmom[outer] += se_weight * sed[outer];
		}
	} else {
		for (int i = 0; i < alpha_index_basic_count; ++i)
			dmom[i] += se_weight * sed[i];
	}

	if (has_w) {
		for (int p = n_prods - 1; p >= 0; --p) {
			const int t = prods[p].target;
			const double adj_t = sed[t];
			const double hvt_t = dmom[t];
			if (adj_t == 0.0 && hvt_t == 0.0)
				continue;
			const int l = prods[p].left;
			const int r = prods[p].right;
			const double c = prods[p].coeff;
			dmom[l] += c * (mv[r] * hvt_t + dsend[r] * adj_t);
			dmom[r] += c * (mv[l] * hvt_t + dsend[l] * adj_t);
		}
	}

	aux.AccumOuterKRankWeightGrad(grad_out, center_linear, dmom, mv,
	                              has_w ? sed : nullptr, has_w ? dsend : nullptr);
	aux.BackpropOuterKRank(dmom);

	buff_site_energy_ += regression_coeffs[type_central] + linear_coeffs[type_central] + center_linear * scalar_sum;
	buff_site_energy_0 += center_linear * scalar_sum;
	if (shift_)
		grad_out[type_central] += se_weight;
	double center_linear_force_grad = 0.0;
	if (has_w) {
		for (int i = 0; i < M; ++i)
			center_linear_force_grad += mc_row[i] * dsend[snodes[i]];
	}
	grad_out[lin_off + type_central] +=
		aux.species_readout ? se_weight : (se_weight * (1.0 + scalar_sum) + center_linear_force_grad);
	for (int i = 0; i < M; ++i) {
		const int node = snodes[i];
		const double sender = has_w ? dsend[node] : 0.0;
		grad_out[ro_idx_row[i]] += center_linear * linear_mults[i] * (se_weight * mv[node] + sender);
	}
	g_sp.t_comb_prod += sp_now() - sp_c1;

	// Step 3: Matrixized parameter & gate adjoint accumulation (zero-copy DGEMM!)
	double sp_c2 = sp_now();
	if (n_nbh > 0) {
		double D_both[2 * kFastMaxMu * kFastMaxSHComp];
		const size_t dk_sz = static_cast<size_t>(K_mu) * sh_count;
		double* __restrict D_dmom = D_both;
		double* __restrict D_sed = D_both + dk_sz;
		std::memset(D_both, 0, (has_w ? 2 * dk_sz : dk_sz) * sizeof(double));
		if (has_w) {
			for (int bi = 0; bi < alpha_index_basic_count; ++bi) {
				const int idx = basic_mu_cache_[bi] * sh_count + basic_sh_index_cache_[bi];
				D_dmom[idx] += center_linear * dmom[bi];
				D_sed[idx] += center_linear * sed[bi];
			}
		} else {
			for (int bi = 0; bi < alpha_index_basic_count; ++bi) {
				const int idx = basic_mu_cache_[bi] * sh_count + basic_sh_index_cache_[bi];
				D_dmom[idx] += center_linear * dmom[bi];
			}
		}

		const int vc_stride = PadLdNo4KAlias(has_w ? (2 * K_mu) : K_mu);
		aux.bwd_val_accum.resize(static_cast<size_t>(n_nbh) * vc_stride);
		double* __restrict vc_mat = aux.bwd_val_accum.data();

		ComputeAtomMuAccum(
			has_w ? MuAccumMode::kValAndCoordWdy : MuAccumMode::kValOnly,
			n_nbh, K_mu, sh_count,
			sh_v_all + base_edge * sh_count,
			has_w ? wdy_atom_ptr : nullptr,
			D_both,
			aux.outer_mu_h_beg.data(), aux.outer_mu_h_end.data(),
			vc_mat, vc_stride);

		aux.bwd_w_v.resize(static_cast<size_t>(n_nbh) * K_mu);
		if (has_w)
			aux.bwd_w_d.resize(static_cast<size_t>(n_nbh) * K_mu);
		double* __restrict wv_all = aux.bwd_w_v.data();
		double* __restrict wd_all = has_w ? aux.bwd_w_d.data() : nullptr;

		double ct_grad_local[kFastMaxMu];
		std::memset(ct_grad_local, 0, static_cast<size_t>(K_mu) * sizeof(double));
		if (static_cast<int>(aux.bwd_type_to_slot.size()) < C)
			aux.bwd_type_to_slot.assign(C, -1);
		if (static_cast<int>(aux.bwd_uniq_types.size()) < C)
			aux.bwd_uniq_types.resize(C);
		if (aux.bwd_ot_acc.size() < static_cast<size_t>(C) * K_mu)
			aux.bwd_ot_acc.resize(static_cast<size_t>(C) * K_mu);
		if (aux.bwd_add_acc.size() < static_cast<size_t>(C) * K_mu)
			aux.bwd_add_acc.resize(static_cast<size_t>(C) * K_mu);
		if (aux.bwd_sig_acc.size() < static_cast<size_t>(C) * sb_cnt)
			aux.bwd_sig_acc.resize(static_cast<size_t>(C) * sb_cnt);
		if (aux.bwd_shf_acc.size() < static_cast<size_t>(C) * sb_cnt)
			aux.bwd_shf_acc.resize(static_cast<size_t>(C) * sb_cnt);
		int n_uniq = 0;
		int* __restrict type_to_slot = aux.bwd_type_to_slot.data();
		int* __restrict uniq_types = aux.bwd_uniq_types.data();
		double* __restrict ot_acc_all = aux.bwd_ot_acc.data();
		double* __restrict add_acc_all = aux.bwd_add_acc.data();
		double* __restrict sig_acc_all = aux.bwd_sig_acc.data();
		double* __restrict shf_acc_all = aux.bwd_shf_acc.data();
		const bool has_gsig = (gate_vals_all != nullptr);
		const bool has_gadj = (gate_adj_all != nullptr);

		const double* __restrict mu_v_all = two_layer_edge_mu_vals_cache_.data();
		const double* __restrict mu_d_all = two_layer_edge_mu_ders_cache_.data();
		const double* __restrict mu_s_all = two_layer_edge_mu_ders_s_cache_.data();
		const double* __restrict mu_cs_all = two_layer_edge_mu_coord_ders_s_cache_.data();
		const double* __restrict mu_ss_all = two_layer_edge_mu_ders_ss_cache_.data();
		const double* __restrict mu_css_all = two_layer_edge_mu_coord_ders_ss_cache_.data();

		for (int j = 0; j < n_nbh; ++j) {
			const size_t e = base_edge + static_cast<size_t>(j);
			const int type_outer = nbh.types[j];
			const int nj = nbh.inds[j];
			int slot = type_to_slot[type_outer];
			if (slot < 0) {
				slot = n_uniq++;
				type_to_slot[type_outer] = slot;
				uniq_types[slot] = type_outer;
				std::memset(ot_acc_all + static_cast<size_t>(slot) * K_mu, 0,
				            static_cast<size_t>(K_mu) * sizeof(double));
				std::memset(add_acc_all + static_cast<size_t>(slot) * K_mu, 0,
				            static_cast<size_t>(K_mu) * sizeof(double));
				std::memset(sig_acc_all + static_cast<size_t>(slot) * sb_cnt, 0,
				            static_cast<size_t>(sb_cnt) * sizeof(double));
				std::memset(shf_acc_all + static_cast<size_t>(slot) * sb_cnt, 0,
				            static_cast<size_t>(sb_cnt) * sizeof(double));
			}
			double* __restrict ot_slot = ot_acc_all + static_cast<size_t>(slot) * K_mu;
			double* __restrict add_slot = add_acc_all + static_cast<size_t>(slot) * K_mu;
			double* __restrict sig_slot = sig_acc_all + static_cast<size_t>(slot) * sb_cnt;
			double* __restrict shf_slot = shf_acc_all + static_cast<size_t>(slot) * sb_cnt;

			const double wr = has_w ? wr_atom_ptr[j] : 0.0;
			const double* __restrict va_row = vc_mat + static_cast<size_t>(j) * vc_stride;
			const double* __restrict ca_row = has_w ? (va_row + K_mu) : nullptr;
			const double* __restrict mu_v = mu_v_all + e * K_mu;
			const double* __restrict mu_d = mu_d_all + e * K_mu;
			const double* __restrict mu_s = mu_s_all + e * K_mu;
			const double* __restrict mu_cs = mu_cs_all + e * K_mu;
			const double* __restrict mu_ss = mu_ss_all + e * K_mu;
			const double* __restrict mu_css = mu_css_all + e * K_mu;
			const double* __restrict outer_row = outer_type_t + static_cast<size_t>(type_outer) * K_mu;
			const double* __restrict add_row = gate_add_t + static_cast<size_t>(type_outer) * K_mu;
			const double* __restrict gsig = has_gsig ? (gate_vals_all + static_cast<size_t>(nj) * K_mu) : nullptr;
			double* __restrict gadj_dst = has_gadj ? (gate_adj_all + static_cast<size_t>(nj) * K_mu) : nullptr;
			double* __restrict wv_j = wv_all + static_cast<size_t>(j) * K_mu;
			double* __restrict wd_j = has_w ? (wd_all + static_cast<size_t>(j) * K_mu) : nullptr;

			for (int sb = 0; sb < sb_cnt; ++sb) {
				const int m_beg = aux.sb_outer_mu_offsets[sb];
				const int m_end = aux.sb_outer_mu_offsets[sb + 1];
				const int n_mu = m_end - m_beg;
				if (n_mu == 0)
					continue;
				double g_sig = 0.0, g_shf = 0.0;
				if (aux.sb_outer_mu_contiguous[sb] && has_gsig) {
					const int mu0 = aux.sb_outer_mus[m_beg];
					double* __restrict wv_s = wv_j + m_beg;
					if (has_w && has_gadj) {
						double* __restrict wd_s = wd_j + m_beg;
#pragma omp simd reduction(+:g_sig, g_shf)
						for (int k = 0; k < n_mu; ++k) {
							const int mu = mu0 + k;
							const double va = va_row[mu];
							const double wca = wr * ca_row[mu];
							const double ct = center_type_row[mu];
							const double ot = outer_row[mu];
							const double add_c = add_row[mu];
							const double gs = gsig[mu];
							const double gate_outer = ot + add_c * gs;
							const double ts = ct * gate_outer;
							const double mc = mu_v[mu] * va + mu_d[mu] * wca;
							gadj_dst[mu] += ct * add_c * mc;
							add_slot[mu] += ct * gs * mc;
							ct_grad_local[mu] += gate_outer * mc;
							ot_slot[mu] += ct * mc;
							g_sig += ts * (mu_s[mu] * va + mu_cs[mu] * wca);
							g_shf += ts * (mu_ss[mu] * va + mu_css[mu] * wca);
							wv_s[k] = ts * va;
							wd_s[k] = ts * wca;
						}
					} else if (has_w) {
						double* __restrict wd_s = wd_j + m_beg;
#pragma omp simd reduction(+:g_sig, g_shf)
						for (int k = 0; k < n_mu; ++k) {
							const int mu = mu0 + k;
							const double va = va_row[mu];
							const double wca = wr * ca_row[mu];
							const double ct = center_type_row[mu];
							const double ot = outer_row[mu];
							const double add_c = add_row[mu];
							const double gs = gsig[mu];
							const double gate_outer = ot + add_c * gs;
							const double ts = ct * gate_outer;
							const double mc = mu_v[mu] * va + mu_d[mu] * wca;
							add_slot[mu] += ct * gs * mc;
							ct_grad_local[mu] += gate_outer * mc;
							ot_slot[mu] += ct * mc;
							g_sig += ts * (mu_s[mu] * va + mu_cs[mu] * wca);
							g_shf += ts * (mu_ss[mu] * va + mu_css[mu] * wca);
							wv_s[k] = ts * va;
							wd_s[k] = ts * wca;
						}
					} else if (has_gadj) {
#pragma omp simd reduction(+:g_sig, g_shf)
						for (int k = 0; k < n_mu; ++k) {
							const int mu = mu0 + k;
							const double va = va_row[mu];
							const double ct = center_type_row[mu];
							const double ot = outer_row[mu];
							const double add_c = add_row[mu];
							const double gs = gsig[mu];
							const double gate_outer = ot + add_c * gs;
							const double ts = ct * gate_outer;
							const double mc = mu_v[mu] * va;
							gadj_dst[mu] += ct * add_c * mc;
							add_slot[mu] += ct * gs * mc;
							ct_grad_local[mu] += gate_outer * mc;
							ot_slot[mu] += ct * mc;
							g_sig += ts * mu_s[mu] * va;
							g_shf += ts * mu_ss[mu] * va;
							wv_s[k] = ts * va;
						}
					} else {
#pragma omp simd reduction(+:g_sig, g_shf)
						for (int k = 0; k < n_mu; ++k) {
							const int mu = mu0 + k;
							const double va = va_row[mu];
							const double ct = center_type_row[mu];
							const double ot = outer_row[mu];
							const double add_c = add_row[mu];
							const double gs = gsig[mu];
							const double gate_outer = ot + add_c * gs;
							const double ts = ct * gate_outer;
							const double mc = mu_v[mu] * va;
							add_slot[mu] += ct * gs * mc;
							ct_grad_local[mu] += gate_outer * mc;
							ot_slot[mu] += ct * mc;
							g_sig += ts * mu_s[mu] * va;
							g_shf += ts * mu_ss[mu] * va;
							wv_s[k] = ts * va;
						}
					}
				} else if (has_w) {
					for (int mi = m_beg; mi < m_end; ++mi) {
						const int mu = aux.sb_outer_mus[mi];
						const double va = va_row[mu];
						const double wca = wr * ca_row[mu];
						const double ct = center_type_row[mu];
						const double ot = outer_row[mu];
						const double add_c = add_row[mu];
						const double gs = has_gsig ? gsig[mu] : 0.0;
						const double gate_outer = ot + add_c * gs;
						const double ts = ct * gate_outer;
						const double mc = mu_v[mu] * va + mu_d[mu] * wca;
						if (has_gadj)
							gadj_dst[mu] += ct * add_c * mc;
						add_slot[mu] += ct * gs * mc;
						ct_grad_local[mu] += gate_outer * mc;
						ot_slot[mu] += ct * mc;
						g_sig += ts * (mu_s[mu] * va + mu_cs[mu] * wca);
						g_shf += ts * (mu_ss[mu] * va + mu_css[mu] * wca);
						wv_j[mi] = ts * va;
						wd_j[mi] = ts * wca;
					}
				} else {
					for (int mi = m_beg; mi < m_end; ++mi) {
						const int mu = aux.sb_outer_mus[mi];
						const double va = va_row[mu];
						const double ct = center_type_row[mu];
						const double ot = outer_row[mu];
						const double add_c = add_row[mu];
						const double gs = has_gsig ? gsig[mu] : 0.0;
						const double gate_outer = ot + add_c * gs;
						const double ts = ct * gate_outer;
						const double mc = mu_v[mu] * va;
						if (has_gadj)
							gadj_dst[mu] += ct * add_c * mc;
						add_slot[mu] += ct * gs * mc;
						ct_grad_local[mu] += gate_outer * mc;
						ot_slot[mu] += ct * mc;
						g_sig += ts * mu_s[mu] * va;
						g_shf += ts * mu_ss[mu] * va;
						wv_j[mi] = ts * va;
					}
				}
				sig_slot[sb] += g_sig;
				shf_slot[sb] += g_shf;
			}
		}

		for (int sb = 0; sb < sb_cnt; ++sb) {
			const int m_beg = aux.sb_outer_mu_offsets[sb];
			const int m_end = aux.sb_outer_mu_offsets[sb + 1];
			const int n_mu = m_end - m_beg;
			if (n_mu == 0)
				continue;
			AccumRadialGradGemmSB(
				n_mu, R, n_nbh,
				wv_all + m_beg,
				has_w ? (wd_all + m_beg) : nullptr,
				K_mu,
				aux.edge_sb_rb_vals.data() + base_edge * sb_val_stride + sb * R,
				aux.edge_sb_rb_dr.data() + base_edge * sb_val_stride + sb * R,
				sb_val_stride,
				aux.sb_outer_mu_contiguous[sb] != 0,
				aux.sb_outer_mus.data() + m_beg,
				grad_out,
				radial_coeff_base,
				R + C);
		}
		const int ct_base = outer_type_coeff_offset + R + type_central;
		for (int mu = 0; mu < K_mu; ++mu)
			grad_out[ct_base + mu * outer_type_coeff_stride] += ct_grad_local[mu];
		for (int u = 0; u < n_uniq; ++u) {
			const int type_outer = uniq_types[u];
			type_to_slot[type_outer] = -1;
			const double* __restrict ot_slot = ot_acc_all + static_cast<size_t>(u) * K_mu;
			const double* __restrict add_slot = add_acc_all + static_cast<size_t>(u) * K_mu;
			const int ot_base = outer_type_coeff_offset + R + type_outer;
			const int add_outer_base = additive_coeff_offset + type_outer * K_mu;
			for (int mu = 0; mu < K_mu; ++mu) {
				grad_out[ot_base + mu * outer_type_coeff_stride] += ot_slot[mu];
				grad_out[add_outer_base + mu] += add_slot[mu];
			}
			const double* __restrict sig_slot = sig_acc_all + static_cast<size_t>(u) * sb_cnt;
			const double* __restrict shf_slot = shf_acc_all + static_cast<size_t>(u) * sb_cnt;
			const int pair_off = type_central * C + type_outer;
			for (int sb = 0; sb < sb_cnt; ++sb) {
				grad_out[aux.sb_outer_slope_base[sb] + pair_off] += sig_slot[sb];
				grad_out[aux.sb_outer_shift_base[sb] + pair_off] += shf_slot[sb];
			}
		}
	}
	g_sp.t_comb_param += sp_now() - sp_c2;
	return true;
}

bool MLMTPR::CalcTwoLayerGateScalarDirectionalDerivativesFast(
	const Neighborhood& nbh,
	const std::vector<Vector3>& direction_weights,
	std::vector<double>& gate_scalar_tangents,
	std::vector<double>* gate_moment_tangents,
	int cache_atom_index,
	const std::vector<double>* second_gate_directional_values)
{
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !fast_sh_.aux
	    || fast_sh_.active_geom_cache == nullptr
	    || cache_atom_index < 0
	    || !HasTwoLayerEdgePrimitiveCache(cache_atom_index, true, false)
	    || multi_layer_gate_enabled_
	    || second_gate_directional_values != nullptr
	    || RDM0Angular::Enabled())
		return false;

	const auto* geom = fast_sh_.active_geom_cache;
	FastSHAux& aux = *fast_sh_.aux;
	if (cache_atom_index >= static_cast<int>(geom->edge_offsets.size()) - 1)
		return false;
	const size_t base_edge = geom->edge_offsets[cache_atom_index];
	const int n_nbh = nbh.count;
	if (geom->edge_offsets[cache_atom_index + 1] - base_edge != static_cast<size_t>(n_nbh))
		return false;

	const int cached_mc = static_cast<int>(two_layer_gate_required_moment_indices_.size());
	const size_t moff = static_cast<size_t>(cache_atom_index) * cached_mc;
	if (cached_mc <= 0 || moff + cached_mc > two_layer_gate_moment_values_cache_.size())
		return false;

	double* __restrict mv = moment_vals;
	const double* __restrict cached_m = two_layer_gate_moment_values_cache_.data() + moff;
	for (int i = 0; i < cached_mc; ++i)
		mv[two_layer_gate_required_moment_indices_[i]] = cached_m[i];

	grad_dloss_dsenders_.assign(alpha_moments_count, 0.0);
	double* __restrict dsend = grad_dloss_dsenders_.data();

	const int K_mu = radial_func_count;
	const int sh_count = geom->sh_count;
	const bool use_gate_radial = TwoLayerGateUsesSharedRadial();
	const int gate_mu_stride =
		use_gate_radial ? static_cast<int>(two_layer_gate_required_mu_indices_.size()) : K_mu;
	const int n_g = use_gate_radial ? gate_mu_stride : K_mu;
	const double* __restrict g_mu_v_base = use_gate_radial
		? (two_layer_edge_gate_mu_vals_cache_.data() + base_edge * gate_mu_stride)
		: (two_layer_edge_mu_vals_cache_.data() + base_edge * K_mu);
	const double* __restrict g_mu_d_base = use_gate_radial
		? (two_layer_edge_gate_mu_ders_cache_.data() + base_edge * gate_mu_stride)
		: (two_layer_edge_mu_ders_cache_.data() + base_edge * K_mu);
	const double* __restrict gate_type_t = fast_sh_.gate_type_coeff_t.data();
	const double* __restrict gate_ct_row = gate_type_t + static_cast<size_t>(nbh.my_type) * K_mu;
	const double* __restrict sh_v_all = geom->sh_values.data();
	const double* __restrict sh_dx_all = geom->sh_ders_x.data();
	const double* __restrict sh_dy_all = geom->sh_ders_y.data();
	const double* __restrict sh_dz_all = geom->sh_ders_z.data();
	const double* __restrict rx_hat_all = geom->rx_hat.data();
	const double* __restrict ry_hat_all = geom->ry_hat.data();
	const double* __restrict rz_hat_all = geom->rz_hat.data();
	const bool use_precomp_wdy =
		fast_sh_.cfg_wdy_ready && cache_atom_index < fast_sh_.cfg_atom_count;

	if (n_nbh > 0 && n_g > 0) {
		const double* wr_atom_ptr = nullptr;
		const double* wdy_atom_ptr = nullptr;
		if (use_precomp_wdy) {
			wr_atom_ptr = fast_sh_.cfg_edge_wr.data() + base_edge;
			wdy_atom_ptr = fast_sh_.cfg_edge_wdy.data() + base_edge * sh_count;
		} else {
			aux.bwd_scratch_wr.resize(static_cast<size_t>(n_nbh));
			aux.bwd_scratch_wdy.resize(static_cast<size_t>(n_nbh) * sh_count);
			for (int j = 0; j < n_nbh; ++j) {
				const size_t e = base_edge + static_cast<size_t>(j);
				const double wx = direction_weights[j][0];
				const double wy = direction_weights[j][1];
				const double wz = direction_weights[j][2];
				double* __restrict wdy_j = aux.bwd_scratch_wdy.data() + static_cast<size_t>(j) * sh_count;
				if (wx == 0.0 && wy == 0.0 && wz == 0.0) {
					aux.bwd_scratch_wr[j] = 0.0;
					std::memset(wdy_j, 0, static_cast<size_t>(sh_count) * sizeof(double));
				} else {
					aux.bwd_scratch_wr[j] = wx * rx_hat_all[e] + wy * ry_hat_all[e] + wz * rz_hat_all[e];
					const double* __restrict dx = sh_dx_all + e * sh_count;
					const double* __restrict dy = sh_dy_all + e * sh_count;
					const double* __restrict dz = sh_dz_all + e * sh_count;
#pragma omp simd
					for (int h = 0; h < sh_count; ++h)
						wdy_j[h] = wx * dx[h] + wy * dy[h] + wz * dz[h];
				}
			}
			wr_atom_ptr = aux.bwd_scratch_wr.data();
			wdy_atom_ptr = aux.bwd_scratch_wdy.data();
		}

		aux.fwd_w_v.resize(static_cast<size_t>(n_nbh) * n_g);
		aux.fwd_w_d.resize(static_cast<size_t>(n_nbh) * n_g);
		double* __restrict wv_all = aux.fwd_w_v.data();
		double* __restrict wd_all = aux.fwd_w_d.data();
		const char* __restrict nz_atom = use_precomp_wdy
			? (fast_sh_.cfg_edge_nonzero.data() + base_edge) : nullptr;
		if (!use_gate_radial) {
			for (int j = 0; j < n_nbh; ++j) {
				double* __restrict wv_j = wv_all + static_cast<size_t>(j) * K_mu;
				double* __restrict wd_j = wd_all + static_cast<size_t>(j) * K_mu;
				if (nz_atom != nullptr ? !nz_atom[j]
				    : (direction_weights[j][0] == 0.0 && direction_weights[j][1] == 0.0 && direction_weights[j][2] == 0.0)) {
					std::memset(wv_j, 0, static_cast<size_t>(K_mu) * sizeof(double));
					std::memset(wd_j, 0, static_cast<size_t>(K_mu) * sizeof(double));
					continue;
				}
				const double wr = wr_atom_ptr[j];
				const double* __restrict gate_ot_row = gate_type_t + static_cast<size_t>(nbh.types[j]) * K_mu;
				const double* __restrict mu_v = g_mu_v_base + static_cast<size_t>(j) * K_mu;
				const double* __restrict mu_d = g_mu_d_base + static_cast<size_t>(j) * K_mu;
#pragma omp simd
				for (int mu = 0; mu < K_mu; ++mu) {
					const double ts = gate_ct_row[mu] * gate_ot_row[mu];
					wv_j[mu] = ts * mu_v[mu];
					wd_j[mu] = ts * mu_d[mu] * wr;
				}
			}
		} else {
			const int* __restrict req_mus = two_layer_gate_required_mu_indices_.data();
			for (int j = 0; j < n_nbh; ++j) {
				double* __restrict wv_j = wv_all + static_cast<size_t>(j) * n_g;
				double* __restrict wd_j = wd_all + static_cast<size_t>(j) * n_g;
				if (nz_atom != nullptr ? !nz_atom[j]
				    : (direction_weights[j][0] == 0.0 && direction_weights[j][1] == 0.0 && direction_weights[j][2] == 0.0)) {
					std::memset(wv_j, 0, static_cast<size_t>(n_g) * sizeof(double));
					std::memset(wd_j, 0, static_cast<size_t>(n_g) * sizeof(double));
					continue;
				}
				const double wr = wr_atom_ptr[j];
				const double* __restrict gate_ot_row = gate_type_t + static_cast<size_t>(nbh.types[j]) * K_mu;
				const double* __restrict mu_v = g_mu_v_base + static_cast<size_t>(j) * n_g;
				const double* __restrict mu_d = g_mu_d_base + static_cast<size_t>(j) * n_g;
				for (int dm = 0; dm < n_g; ++dm) {
					const int mu = req_mus[dm];
					const double ts = gate_ct_row[mu] * gate_ot_row[mu];
					wv_j[dm] = ts * mu_v[dm];
					wd_j[dm] = ts * mu_d[dm] * wr;
				}
			}
		}
		double T_raw[kFastMaxMu * kFastMaxSHComp];
		cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
		            n_g, sh_count, n_nbh,
		            1.0, wd_all, n_g,
		            sh_v_all + base_edge * sh_count, sh_count,
		            0.0, T_raw, sh_count);
		cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
		            n_g, sh_count, n_nbh,
		            1.0, wv_all, n_g,
		            wdy_atom_ptr, sh_count,
		            1.0, T_raw, sh_count);
		for (int dm = 0; dm < n_g; ++dm) {
			const int mu = use_gate_radial ? two_layer_gate_required_mu_indices_[dm] : dm;
			const int beg = fast_sh_.gate_mu_offsets[mu];
			const int end = fast_sh_.gate_mu_offsets[mu + 1];
			const double* __restrict trow = T_raw + static_cast<size_t>(dm) * sh_count;
			for (int cur = beg; cur < end; ++cur)
				dsend[fast_sh_.gate_mu_basic_indices[cur]] += trow[fast_sh_.gate_mu_sh_indices[cur]];
		}
	}

	aux.ContractGateKRank(dsend);
	const CompactSHProduct* __restrict gprods = fast_sh_.compact_gate_products.data();
	const int n_gprods = static_cast<int>(fast_sh_.compact_gate_products.size());
	for (int p = 0; p < n_gprods; ++p)
		dsend[gprods[p].target] += gprods[p].coeff * (
			dsend[gprods[p].left] * mv[gprods[p].right]
			+ mv[gprods[p].left] * dsend[gprods[p].right]);

	if (gate_moment_tangents != nullptr)
		gate_moment_tangents->assign(grad_dloss_dsenders_.begin(), grad_dloss_dsenders_.end());

	const int gate_count = aux.gate_scalar_count;
	const uint16_t* __restrict gs_nodes = aux.gate_scalar_nodes.data();
	gate_scalar_tangents.resize(gate_count);
	for (int q = 0; q < gate_count; ++q)
		gate_scalar_tangents[q] = dsend[gs_nodes[q]];
	return true;
}

bool MLMTPR::AccumulateSHGateTangentGradFast(
	const Neighborhood& nbh,
	std::vector<double>& out_grad_accumulator,
	const std::vector<double>& neighbor_gate_tangent,
	const double* center_gate_tangent,
	int cache_atom_index)
{
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !fast_sh_.aux
	    || fast_sh_.active_geom_cache == nullptr
	    || !two_layer_gate_enabled_
	    || cache_atom_index < 0
	    || !HasTwoLayerEdgePrimitiveCache(cache_atom_index, true, true)
	    || TwoLayerGateRadialMixingEnabled()
	    || OuterUsesPureRadialMatrix()
	    || TwoLayerGateUsesCenterGate()
	    || center_gate_tangent != nullptr
	    || TwoLayerGateEdgeL1Enabled()
	    || HasNonzeroTwoLayerGateEdgeL1Weights()
	    || RDM0Angular::Enabled())
		return false;

	const auto* geom = fast_sh_.active_geom_cache;
	FastSHAux& aux = *fast_sh_.aux;
	if (cache_atom_index >= static_cast<int>(geom->edge_offsets.size()) - 1)
		return false;
	const size_t base_edge = geom->edge_offsets[cache_atom_index];
	const int n_nbh = nbh.count;
	if (geom->edge_offsets[cache_atom_index + 1] - base_edge != static_cast<size_t>(n_nbh))
		return false;
	if (aux.edge_sb_rb_edge_count != geom->edge_offsets.back())
		return false;

	const int K_mu = radial_func_count;
	if (neighbor_gate_tangent.size() != static_cast<size_t>(n_nbh) * K_mu)
		return false;
	bool has_tangent = false;
	for (double v : neighbor_gate_tangent) {
		if (v != 0.0) { has_tangent = true; break; }
	}
	if (!has_tangent)
		return true;

	const size_t fm_off = static_cast<size_t>(cache_atom_index) * alpha_moments_count;
	if (fm_off + alpha_moments_count > two_layer_final_moment_values_cache_.size()
	    || fm_off + alpha_moments_count > two_layer_final_moment_ders_cache_.size())
		return false;

	out_grad_accumulator.resize(CoeffCount());
	g_sp.tang_calls++;
	double sp_t0 = sp_now();

	const int C = species_count;
	const int R = p_RadialBasis->rb_size;
	const int M = aux.M;
	const int sh_count = geom->sh_count;
	const int sb_cnt = aux.sb_count;
	const int sb_val_stride = sb_cnt * R;
	const int radial_coeff_base = aux.radial_coeff_base;
	const int outer_type_coeff_offset = aux.outer_type_coeff_offset;
	const int outer_type_coeff_stride = aux.outer_type_coeff_stride;
	const int additive_coeff_offset = aux.additive_coeff_offset;
	const int lin_off = aux.lin_off;
	const int type_central = nbh.my_type;
	const double center_linear = aux.species_readout ? 1.0 : linear_coeffs[type_central];
	const bool use_basic_mu_groups =
		static_cast<int>(basic_mu_offsets_.size()) == K_mu + 1
		&& static_cast<int>(basic_indices_by_mu_.size()) == alpha_index_basic_count;

	const double* __restrict outer_type_t = fast_sh_.outer_type_coeff_t.data();
	const double* __restrict center_type_row = outer_type_t + static_cast<size_t>(type_central) * K_mu;
	const double* __restrict gate_add_t = fast_sh_.gate_additive_coeff_t.data();
	const double* __restrict gate_vals_all =
		active_two_layer_gate_values_ != nullptr ? active_two_layer_gate_values_->data() : nullptr;
	double* __restrict gate_adj_all =
		active_two_layer_gate_adjoints_ != nullptr ? active_two_layer_gate_adjoints_->data() : nullptr;
	const double* __restrict sh_v_all = geom->sh_values.data();
	const CompactSHProduct* __restrict prods = fast_sh_.compact_outer_products.data();
	const int n_prods = static_cast<int>(fast_sh_.compact_outer_products.size());
	const uint16_t* __restrict snodes = aux.scalar_nodes.data();
	const double* __restrict mc_row = aux.readout_mc.data() + static_cast<size_t>(type_central) * M;
	const int* __restrict ro_idx_row = aux.readout_coeff_idx.data() + static_cast<size_t>(type_central) * M;

	site_energy_ders_wrt_moments_.resize(alpha_moments_count);
	grad_dloss_dsenders_.resize(alpha_moments_count);
	grad_dloss_dmom_.resize(alpha_moments_count);
	double* __restrict mv = moment_vals;
	double* __restrict sed = site_energy_ders_wrt_moments_.data();
	double* __restrict dsend = grad_dloss_dsenders_.data();
	double* __restrict dmom = grad_dloss_dmom_.data();
	double* __restrict grad_out = out_grad_accumulator.data();

	std::memcpy(mv, two_layer_final_moment_values_cache_.data() + fm_off,
	            static_cast<size_t>(alpha_moments_count) * sizeof(double));
	std::memcpy(sed, two_layer_final_moment_ders_cache_.data() + fm_off,
	            static_cast<size_t>(alpha_moments_count) * sizeof(double));
	std::memset(dsend, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
	std::memset(dmom, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));

	if (n_nbh > 0) {
		aux.fwd_w_v.resize(static_cast<size_t>(n_nbh) * K_mu);
		double* __restrict wt_all = aux.fwd_w_v.data();
		const double* __restrict mu_v_base = two_layer_edge_mu_vals_cache_.data() + base_edge * K_mu;
		for (int j = 0; j < n_nbh; ++j) {
			const double* __restrict tang = neighbor_gate_tangent.data() + static_cast<size_t>(j) * K_mu;
			const double* __restrict add_row = gate_add_t + static_cast<size_t>(nbh.types[j]) * K_mu;
			const double* __restrict mu_v = mu_v_base + static_cast<size_t>(j) * K_mu;
			double* __restrict wt_j = wt_all + static_cast<size_t>(j) * K_mu;
#pragma omp simd
			for (int mu = 0; mu < K_mu; ++mu)
				wt_j[mu] = center_type_row[mu] * add_row[mu] * tang[mu] * mu_v[mu];
		}
		double T_raw[kFastMaxMu * kFastMaxSHComp];
		cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
		            K_mu, sh_count, n_nbh,
		            1.0, wt_all, K_mu,
		            sh_v_all + base_edge * sh_count, sh_count,
		            0.0, T_raw, sh_count);
		for (int bi = 0; bi < alpha_index_basic_count; ++bi)
			dsend[bi] = T_raw[basic_mu_cache_[bi] * sh_count + basic_sh_index_cache_[bi]];
	}
	g_sp.t_tang_e += sp_now() - sp_t0;

	double sp_t1 = sp_now();
	aux.ContractOuterKRank(dsend);
	for (int p = 0; p < n_prods; ++p)
		dsend[prods[p].target] += prods[p].coeff * (
			dsend[prods[p].left] * mv[prods[p].right]
			+ mv[prods[p].left] * dsend[prods[p].right]);

	for (int p = n_prods - 1; p >= 0; --p) {
		const int t = prods[p].target;
		const double adj_t = sed[t];
		const double hvt_t = dmom[t];
		if (adj_t == 0.0 && hvt_t == 0.0)
			continue;
		const int l = prods[p].left;
		const int r = prods[p].right;
		const double c = prods[p].coeff;
		dmom[l] += c * (mv[r] * hvt_t + dsend[r] * adj_t);
		dmom[r] += c * (mv[l] * hvt_t + dsend[l] * adj_t);
	}

	aux.AccumOuterKRankWeightGrad(grad_out, center_linear, dmom, mv, sed, dsend);
	aux.BackpropOuterKRank(dmom);

	double center_linear_grad = 0.0;
	for (int i = 0; i < M; ++i) {
		const int node = snodes[i];
		const double ds = dsend[node];
		center_linear_grad += mc_row[i] * ds;
		grad_out[ro_idx_row[i]] += center_linear * linear_mults[i] * ds;
	}
	if (!aux.species_readout)
		grad_out[lin_off + type_central] += center_linear_grad;
	g_sp.t_tang_prod += sp_now() - sp_t1;

	// Matrixized parameter & gate adjoint accumulation (zero-copy DGEMM!)
	double sp_t2 = sp_now();
	if (n_nbh > 0) {
		double D_both[2 * kFastMaxMu * kFastMaxSHComp];
		const size_t dk_sz = static_cast<size_t>(K_mu) * sh_count;
		double* __restrict D_dmom = D_both;
		double* __restrict D_sed = D_both + dk_sz;
		std::memset(D_both, 0, 2 * dk_sz * sizeof(double));
		for (int bi = 0; bi < alpha_index_basic_count; ++bi) {
			const int idx = basic_mu_cache_[bi] * sh_count + basic_sh_index_cache_[bi];
			D_dmom[idx] += center_linear * dmom[bi];
			D_sed[idx] += center_linear * sed[bi];
		}

		const int vc_stride = PadLdNo4KAlias(2 * K_mu);
		aux.bwd_val_accum.resize(static_cast<size_t>(n_nbh) * vc_stride);
		double* __restrict vc_mat = aux.bwd_val_accum.data();

		ComputeAtomMuAccum(
			MuAccumMode::kValAndSaNoWdy,
			n_nbh, K_mu, sh_count,
			sh_v_all + base_edge * sh_count,
			nullptr,
			D_both,
			aux.outer_mu_h_beg.data(), aux.outer_mu_h_end.data(),
			vc_mat, vc_stride);

		aux.bwd_w_v.resize(static_cast<size_t>(n_nbh) * K_mu);
		double* __restrict wv_all = aux.bwd_w_v.data();
		double ct_grad_local[kFastMaxMu];
		std::memset(ct_grad_local, 0, static_cast<size_t>(K_mu) * sizeof(double));
		if (static_cast<int>(aux.bwd_type_to_slot.size()) < C)
			aux.bwd_type_to_slot.assign(C, -1);
		if (static_cast<int>(aux.bwd_uniq_types.size()) < C)
			aux.bwd_uniq_types.resize(C);
		if (aux.bwd_ot_acc.size() < static_cast<size_t>(C) * K_mu)
			aux.bwd_ot_acc.resize(static_cast<size_t>(C) * K_mu);
		if (aux.bwd_add_acc.size() < static_cast<size_t>(C) * K_mu)
			aux.bwd_add_acc.resize(static_cast<size_t>(C) * K_mu);
		if (aux.bwd_sig_acc.size() < static_cast<size_t>(C) * sb_cnt)
			aux.bwd_sig_acc.resize(static_cast<size_t>(C) * sb_cnt);
		if (aux.bwd_shf_acc.size() < static_cast<size_t>(C) * sb_cnt)
			aux.bwd_shf_acc.resize(static_cast<size_t>(C) * sb_cnt);
		int n_uniq = 0;
		int* __restrict type_to_slot = aux.bwd_type_to_slot.data();
		int* __restrict uniq_types = aux.bwd_uniq_types.data();
		double* __restrict ot_acc_all = aux.bwd_ot_acc.data();
		double* __restrict add_acc_all = aux.bwd_add_acc.data();
		double* __restrict sig_acc_all = aux.bwd_sig_acc.data();
		double* __restrict shf_acc_all = aux.bwd_shf_acc.data();
		const bool has_gsig = (gate_vals_all != nullptr);
		const bool has_gadj = (gate_adj_all != nullptr);

		const double* __restrict mu_v_all = two_layer_edge_mu_vals_cache_.data();
		const double* __restrict mu_s_all = two_layer_edge_mu_ders_s_cache_.data();
		const double* __restrict mu_ss_all = two_layer_edge_mu_ders_ss_cache_.data();

		for (int j = 0; j < n_nbh; ++j) {
			const size_t e = base_edge + static_cast<size_t>(j);
			const int type_outer = nbh.types[j];
			const int nj = nbh.inds[j];
			int slot = type_to_slot[type_outer];
			if (slot < 0) {
				slot = n_uniq++;
				type_to_slot[type_outer] = slot;
				uniq_types[slot] = type_outer;
				std::memset(ot_acc_all + static_cast<size_t>(slot) * K_mu, 0,
				            static_cast<size_t>(K_mu) * sizeof(double));
				std::memset(add_acc_all + static_cast<size_t>(slot) * K_mu, 0,
				            static_cast<size_t>(K_mu) * sizeof(double));
				std::memset(sig_acc_all + static_cast<size_t>(slot) * sb_cnt, 0,
				            static_cast<size_t>(sb_cnt) * sizeof(double));
				std::memset(shf_acc_all + static_cast<size_t>(slot) * sb_cnt, 0,
				            static_cast<size_t>(sb_cnt) * sizeof(double));
			}
			double* __restrict ot_slot = ot_acc_all + static_cast<size_t>(slot) * K_mu;
			double* __restrict add_slot = add_acc_all + static_cast<size_t>(slot) * K_mu;
			double* __restrict sig_slot = sig_acc_all + static_cast<size_t>(slot) * sb_cnt;
			double* __restrict shf_slot = shf_acc_all + static_cast<size_t>(slot) * sb_cnt;

			const double* __restrict tang = neighbor_gate_tangent.data() + static_cast<size_t>(j) * K_mu;
			const double* __restrict va_row = vc_mat + static_cast<size_t>(j) * vc_stride;
			const double* __restrict sa_row = va_row + K_mu;
			const double* __restrict mu_v = mu_v_all + e * K_mu;
			const double* __restrict mu_s = mu_s_all + e * K_mu;
			const double* __restrict mu_ss = mu_ss_all + e * K_mu;
			const double* __restrict outer_row = outer_type_t + static_cast<size_t>(type_outer) * K_mu;
			const double* __restrict add_row = gate_add_t + static_cast<size_t>(type_outer) * K_mu;
			const double* __restrict gsig = has_gsig ? (gate_vals_all + static_cast<size_t>(nj) * K_mu) : nullptr;
			double* __restrict gadj_dst = has_gadj ? (gate_adj_all + static_cast<size_t>(nj) * K_mu) : nullptr;
			double* __restrict wv_j = wv_all + static_cast<size_t>(j) * K_mu;

			for (int sb = 0; sb < sb_cnt; ++sb) {
				const int m_beg = aux.sb_outer_mu_offsets[sb];
				const int m_end = aux.sb_outer_mu_offsets[sb + 1];
				const int n_mu = m_end - m_beg;
				if (n_mu == 0)
					continue;
				double g_sig = 0.0, g_shf = 0.0;
				if (aux.sb_outer_mu_contiguous[sb] && has_gsig) {
					const int mu0 = aux.sb_outer_mus[m_beg];
					double* __restrict wv_s = wv_j + m_beg;
					if (has_gadj) {
#pragma omp simd reduction(+:g_sig, g_shf)
						for (int k = 0; k < n_mu; ++k) {
							const int mu = mu0 + k;
							const double va = va_row[mu];
							const double da = sa_row[mu] * tang[mu];
							const double dot_val = mu_v[mu];
							const double val_contrib = dot_val * va;
							const double dir_contrib = dot_val * da;
							const double ct = center_type_row[mu];
							const double ot = outer_row[mu];
							const double add_c = add_row[mu];
							const double gs = gsig[mu];
							const double gate_outer = ot + add_c * gs;
							const double ts = ct * gate_outer;
							ct_grad_local[mu] += gate_outer * val_contrib + add_c * dir_contrib;
							ot_slot[mu] += ct * val_contrib;
							gadj_dst[mu] += ct * add_c * val_contrib;
							add_slot[mu] += ct * (gs * val_contrib + dir_contrib);
							const double sig_acc = ts * va + ct * add_c * da;
							g_sig += mu_s[mu] * sig_acc;
							g_shf += mu_ss[mu] * sig_acc;
							wv_s[k] = sig_acc;
						}
					} else {
#pragma omp simd reduction(+:g_sig, g_shf)
						for (int k = 0; k < n_mu; ++k) {
							const int mu = mu0 + k;
							const double va = va_row[mu];
							const double da = sa_row[mu] * tang[mu];
							const double dot_val = mu_v[mu];
							const double val_contrib = dot_val * va;
							const double dir_contrib = dot_val * da;
							const double ct = center_type_row[mu];
							const double ot = outer_row[mu];
							const double add_c = add_row[mu];
							const double gs = gsig[mu];
							const double gate_outer = ot + add_c * gs;
							const double ts = ct * gate_outer;
							ct_grad_local[mu] += gate_outer * val_contrib + add_c * dir_contrib;
							ot_slot[mu] += ct * val_contrib;
							add_slot[mu] += ct * (gs * val_contrib + dir_contrib);
							const double sig_acc = ts * va + ct * add_c * da;
							g_sig += mu_s[mu] * sig_acc;
							g_shf += mu_ss[mu] * sig_acc;
							wv_s[k] = sig_acc;
						}
					}
				} else {
					for (int mi = m_beg; mi < m_end; ++mi) {
						const int mu = aux.sb_outer_mus[mi];
						const double va = va_row[mu];
						const double da = sa_row[mu] * tang[mu];
						const double dot_val = mu_v[mu];
						const double val_contrib = dot_val * va;
						const double dir_contrib = dot_val * da;
						const double ct = center_type_row[mu];
						const double ot = outer_row[mu];
						const double add_c = add_row[mu];
						const double gs = has_gsig ? gsig[mu] : 0.0;
						const double gate_outer = ot + add_c * gs;
						const double ts = ct * gate_outer;
						ct_grad_local[mu] += gate_outer * val_contrib + add_c * dir_contrib;
						ot_slot[mu] += ct * val_contrib;
						if (has_gadj)
							gadj_dst[mu] += ct * add_c * val_contrib;
						add_slot[mu] += ct * (gs * val_contrib + dir_contrib);
						const double sig_acc = ts * va + ct * add_c * da;
						g_sig += mu_s[mu] * sig_acc;
						g_shf += mu_ss[mu] * sig_acc;
						wv_j[mi] = sig_acc;
					}
				}
				sig_slot[sb] += g_sig;
				shf_slot[sb] += g_shf;
			}
		}

		for (int sb = 0; sb < sb_cnt; ++sb) {
			const int m_beg = aux.sb_outer_mu_offsets[sb];
			const int m_end = aux.sb_outer_mu_offsets[sb + 1];
			const int n_mu = m_end - m_beg;
			if (n_mu == 0)
				continue;
			AccumRadialGradGemmSB(
				n_mu, R, n_nbh,
				wv_all + m_beg,
				nullptr,
				K_mu,
				aux.edge_sb_rb_vals.data() + base_edge * sb_val_stride + sb * R,
				nullptr,
				sb_val_stride,
				aux.sb_outer_mu_contiguous[sb] != 0,
				aux.sb_outer_mus.data() + m_beg,
				grad_out,
				radial_coeff_base,
				R + C);
		}
		const int ct_base = outer_type_coeff_offset + R + type_central;
		for (int mu = 0; mu < K_mu; ++mu)
			grad_out[ct_base + mu * outer_type_coeff_stride] += ct_grad_local[mu];
		for (int u = 0; u < n_uniq; ++u) {
			const int type_outer = uniq_types[u];
			type_to_slot[type_outer] = -1;
			const double* __restrict ot_slot = ot_acc_all + static_cast<size_t>(u) * K_mu;
			const double* __restrict add_slot = add_acc_all + static_cast<size_t>(u) * K_mu;
			const int ot_base = outer_type_coeff_offset + R + type_outer;
			const int add_outer_base = additive_coeff_offset + type_outer * K_mu;
			for (int mu = 0; mu < K_mu; ++mu) {
				grad_out[ot_base + mu * outer_type_coeff_stride] += ot_slot[mu];
				grad_out[add_outer_base + mu] += add_slot[mu];
			}
			const double* __restrict sig_slot = sig_acc_all + static_cast<size_t>(u) * sb_cnt;
			const double* __restrict shf_slot = shf_acc_all + static_cast<size_t>(u) * sb_cnt;
			const int pair_off = type_central * C + type_outer;
			for (int sb = 0; sb < sb_cnt; ++sb) {
				grad_out[aux.sb_outer_slope_base[sb] + pair_off] += sig_slot[sb];
				grad_out[aux.sb_outer_shift_base[sb] + pair_off] += shf_slot[sb];
			}
		}
	}
	g_sp.t_tang_param += sp_now() - sp_t2;
	return true;
}

bool MLMTPR::AccumulateTwoLayerGateScalarParamGradForScalarSeedsFast(
	const Neighborhood& nbh,
	std::vector<double>& out_grad_accumulator,
	const double* gate_scalar_seeds,
	const Vector3* gate_der_weights,
	int cache_atom_index,
	const double* gate_moment_tangents,
	const double* energy_scalar_seeds,
	const std::vector<double>* second_gate_directional_values,
	const double* raw_energy_moment_seeds,
	const double* raw_value_moment_seeds)
{
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !fast_sh_.aux
	    || fast_sh_.active_geom_cache == nullptr
	    || cache_atom_index < 0
	    || !HasTwoLayerEdgePrimitiveCache(cache_atom_index, true, true)
	    || multi_layer_gate_enabled_
	    || second_gate_directional_values != nullptr
	    || raw_energy_moment_seeds != nullptr
	    || raw_value_moment_seeds != nullptr
	    || RDM0Angular::Enabled()
	    || gate_scalar_seeds == nullptr)
		return false;

	const auto* geom = fast_sh_.active_geom_cache;
	FastSHAux& aux = *fast_sh_.aux;
	if (cache_atom_index >= static_cast<int>(geom->edge_offsets.size()) - 1)
		return false;
	const size_t base_edge = geom->edge_offsets[cache_atom_index];
	const int n_nbh = nbh.count;
	if (geom->edge_offsets[cache_atom_index + 1] - base_edge != static_cast<size_t>(n_nbh))
		return false;

	const bool use_gate_radial = TwoLayerGateUsesSharedRadial();
	const bool decoupled = use_gate_radial && TwoLayerGateUsesDecoupledScaling();
	if (!decoupled && aux.edge_sb_rb_edge_count != geom->edge_offsets.back())
		return false;
	if (decoupled && aux.edge_gate_sb_rb_edge_count != geom->edge_offsets.back())
		return false;

	const int gate_count = aux.gate_scalar_count;
	if (gate_count == 0)
		return true;
	const int cached_mc = static_cast<int>(two_layer_gate_required_moment_indices_.size());
	const size_t moff = static_cast<size_t>(cache_atom_index) * cached_mc;
	if (cached_mc <= 0 || moff + cached_mc > two_layer_gate_moment_values_cache_.size())
		return false;

	bool has_gate_seed = false;
	for (int q = 0; q < gate_count; ++q)
		if (gate_scalar_seeds[q] != 0.0) { has_gate_seed = true; break; }
	bool has_energy_seed = false;
	if (energy_scalar_seeds != nullptr)
		for (int q = 0; q < gate_count; ++q)
			if (energy_scalar_seeds[q] != 0.0) { has_energy_seed = true; break; }
	const bool has_der_weights = (gate_der_weights != nullptr) && has_energy_seed;
	if (!has_gate_seed && !has_der_weights)
		return true;
	if (has_der_weights && gate_moment_tangents == nullptr)
		return false;

	out_grad_accumulator.resize(CoeffCount());
	g_sp.sp_calls++;
	double sp_s0 = sp_now();

	double* __restrict mv = moment_vals;
	const double* __restrict cached_m = two_layer_gate_moment_values_cache_.data() + moff;
	for (int i = 0; i < cached_mc; ++i)
		mv[two_layer_gate_required_moment_indices_[i]] = cached_m[i];

	site_energy_ders_wrt_moments_.resize(alpha_moments_count);
	sh_gate_energy_ders_wrt_moments_.resize(alpha_moments_count);
	grad_dloss_dmom_.resize(alpha_moments_count);
	double* __restrict sed = site_energy_ders_wrt_moments_.data();
	double* __restrict gsed = sh_gate_energy_ders_wrt_moments_.data();
	double* __restrict dmom = grad_dloss_dmom_.data();
	double* __restrict grad_out = out_grad_accumulator.data();
	const uint16_t* __restrict gs_nodes = aux.gate_scalar_nodes.data();
	const CompactSHProduct* __restrict gprods = fast_sh_.compact_gate_products.data();
	const int n_gprods = static_cast<int>(fast_sh_.compact_gate_products.size());

	if (!has_der_weights) {
		// Fast path for value-only calls (100% of AddTwoLayerGateX2Penalty & no-force configs!)
		for (int mi : two_layer_gate_required_moment_indices_)
			dmom[mi] = 0.0;
		for (int q = 0; q < gate_count; ++q)
			dmom[gs_nodes[q]] += gate_scalar_seeds[q];
		for (int p = n_gprods - 1; p >= 0; --p) {
			const double adj_t = dmom[gprods[p].target];
			if (adj_t == 0.0)
				continue;
			const double ca = gprods[p].coeff * adj_t;
			dmom[gprods[p].left] += ca * mv[gprods[p].right];
			dmom[gprods[p].right] += ca * mv[gprods[p].left];
		}
		aux.AccumGateKRankWeightGrad(grad_out, dmom, mv, nullptr, nullptr);
		aux.BackpropGateKRank(dmom);
	} else {
		for (int mi : two_layer_gate_required_moment_indices_) {
			sed[mi] = 0.0;
			gsed[mi] = 0.0;
			dmom[mi] = 0.0;
		}
		if (has_gate_seed) {
			for (int q = 0; q < gate_count; ++q)
				sed[gs_nodes[q]] += gate_scalar_seeds[q];
			for (int p = n_gprods - 1; p >= 0; --p) {
				const double adj_t = sed[gprods[p].target];
				if (adj_t == 0.0)
					continue;
				const double ca = gprods[p].coeff * adj_t;
				sed[gprods[p].left] += ca * mv[gprods[p].right];
				sed[gprods[p].right] += ca * mv[gprods[p].left];
			}
		}
		for (int q = 0; q < gate_count; ++q)
			gsed[gs_nodes[q]] += energy_scalar_seeds[q];
		const double* __restrict gmt = gate_moment_tangents;
		for (int p = n_gprods - 1; p >= 0; --p) {
			const int t = gprods[p].target;
			const double e_adj_t = gsed[t];
			const double hvt_t = dmom[t];
			if (e_adj_t == 0.0 && hvt_t == 0.0)
				continue;
			const int l = gprods[p].left;
			const int r = gprods[p].right;
			const double c = gprods[p].coeff;
			if (e_adj_t != 0.0) {
				const double ce = c * e_adj_t;
				gsed[l] += ce * mv[r];
				gsed[r] += ce * mv[l];
			}
			dmom[l] += c * (mv[r] * hvt_t + gmt[r] * e_adj_t);
			dmom[r] += c * (mv[l] * hvt_t + gmt[l] * e_adj_t);
		}
		if (has_gate_seed) {
			if (aux.gate_krank_enabled) {
				const int n_ok = aux.gate_krank_rank * aux.gate_krank_sh_count;
				const uint16_t* __restrict oidx = aux.gate_krank_outer_idx.data();
				for (int i = 0; i < n_ok; ++i)
					dmom[oidx[i]] += sed[oidx[i]];
			} else {
				for (int bi : two_layer_gate_required_basic_indices_)
					dmom[bi] += sed[bi];
			}
		}
		aux.AccumGateKRankWeightGrad(grad_out, dmom, mv, gsed, gmt);
		aux.BackpropGateKRank(dmom);
		aux.BackpropGateKRank(gsed);
	}
	g_sp.t_sp_prod += sp_now() - sp_s0;

	// Matrixized, zero-copy DGEMM gate edge parameter gradient accumulation!
	double sp_s1 = sp_now();
	const int C = species_count;
	const int R = p_RadialBasis->rb_size;
	const int K_mu = radial_func_count;
	const int sh_count = geom->sh_count;
	const int sb_cnt = aux.sb_count;
	const int sb_val_stride = sb_cnt * R;
	const int gate_mu_stride =
		use_gate_radial ? static_cast<int>(two_layer_gate_required_mu_indices_.size()) : K_mu;
	const int type_central = nbh.my_type;
	const bool use_precomp_wdy =
		has_der_weights && fast_sh_.cfg_wdy_ready && cache_atom_index < fast_sh_.cfg_atom_count;
	const int n_gate_tot = static_cast<int>(aux.sb_gate_mus.size());

	if (n_nbh > 0 && n_gate_tot > 0) {
		const double* __restrict g_mu_v_all = use_gate_radial
			? two_layer_edge_gate_mu_vals_cache_.data() : two_layer_edge_mu_vals_cache_.data();
		const double* __restrict g_mu_d_all = use_gate_radial
			? two_layer_edge_gate_mu_ders_cache_.data() : two_layer_edge_mu_ders_cache_.data();
		const double* __restrict g_mu_s_all = use_gate_radial
			? two_layer_edge_gate_mu_ders_s_cache_.data() : two_layer_edge_mu_ders_s_cache_.data();
		const double* __restrict g_mu_ss_all = use_gate_radial
			? two_layer_edge_gate_mu_ders_ss_cache_.data() : two_layer_edge_mu_ders_ss_cache_.data();
		const double* __restrict g_mu_cs_all = use_gate_radial
			? two_layer_edge_gate_mu_coord_ders_s_cache_.data() : two_layer_edge_mu_coord_ders_s_cache_.data();
		const double* __restrict g_mu_css_all = use_gate_radial
			? two_layer_edge_gate_mu_coord_ders_ss_cache_.data() : two_layer_edge_mu_coord_ders_ss_cache_.data();
		const double* __restrict rb_v_all = decoupled
			? aux.edge_gate_sb_rb_vals.data() : aux.edge_sb_rb_vals.data();
		const double* __restrict rb_d_all = decoupled
			? aux.edge_gate_sb_rb_dr.data() : aux.edge_sb_rb_dr.data();

		const double* __restrict gate_type_t = fast_sh_.gate_type_coeff_t.data();
		const double* __restrict gate_ct_row = gate_type_t + static_cast<size_t>(type_central) * K_mu;
		const double* __restrict sh_v_all = geom->sh_values.data();
		const double* __restrict sh_dx_all = geom->sh_ders_x.data();
		const double* __restrict sh_dy_all = geom->sh_ders_y.data();
		const double* __restrict sh_dz_all = geom->sh_ders_z.data();
		const double* __restrict rx_hat_all = geom->rx_hat.data();
		const double* __restrict ry_hat_all = geom->ry_hat.data();
		const double* __restrict rz_hat_all = geom->rz_hat.data();

		const double* wr_atom_ptr = nullptr;
		const double* wdy_atom_ptr = nullptr;
		if (has_der_weights) {
			if (use_precomp_wdy) {
				wr_atom_ptr = fast_sh_.cfg_edge_wr.data() + base_edge;
				wdy_atom_ptr = fast_sh_.cfg_edge_wdy.data() + base_edge * sh_count;
			} else {
				aux.bwd_scratch_wr.resize(static_cast<size_t>(n_nbh));
				aux.bwd_scratch_wdy.resize(static_cast<size_t>(n_nbh) * sh_count);
				for (int j = 0; j < n_nbh; ++j) {
					const size_t e = base_edge + static_cast<size_t>(j);
					const double wx = gate_der_weights[j][0];
					const double wy = gate_der_weights[j][1];
					const double wz = gate_der_weights[j][2];
					aux.bwd_scratch_wr[j] = wx * rx_hat_all[e] + wy * ry_hat_all[e] + wz * rz_hat_all[e];
					const double* __restrict dx = sh_dx_all + e * sh_count;
					const double* __restrict dy = sh_dy_all + e * sh_count;
					const double* __restrict dz = sh_dz_all + e * sh_count;
					double* __restrict wdy_j = aux.bwd_scratch_wdy.data() + static_cast<size_t>(j) * sh_count;
#pragma omp simd
					for (int h = 0; h < sh_count; ++h)
						wdy_j[h] = wx * dx[h] + wy * dy[h] + wz * dz[h];
				}
				wr_atom_ptr = aux.bwd_scratch_wr.data();
				wdy_atom_ptr = aux.bwd_scratch_wdy.data();
			}
		}

		double D_both[2 * kFastMaxMu * kFastMaxSHComp];
		const size_t dk_sz = static_cast<size_t>(K_mu) * sh_count;
		double* __restrict D_dmom = D_both;
		double* __restrict D_gsed = D_both + dk_sz;
		std::memset(D_both, 0, (has_der_weights ? 2 * dk_sz : dk_sz) * sizeof(double));
		for (int mu = 0; mu < K_mu; ++mu) {
			const int beg = fast_sh_.gate_mu_offsets[mu];
			const int end = fast_sh_.gate_mu_offsets[mu + 1];
			if (beg == end)
				continue;
			double* __restrict dm_row = D_dmom + static_cast<size_t>(mu) * sh_count;
			if (has_der_weights) {
				double* __restrict gs_row = D_gsed + static_cast<size_t>(mu) * sh_count;
				for (int cur = beg; cur < end; ++cur) {
					const int bi = fast_sh_.gate_mu_basic_indices[cur];
					const int h = fast_sh_.gate_mu_sh_indices[cur];
					dm_row[h] += dmom[bi];
					gs_row[h] += gsed[bi];
				}
			} else {
				for (int cur = beg; cur < end; ++cur) {
					const int bi = fast_sh_.gate_mu_basic_indices[cur];
					const int h = fast_sh_.gate_mu_sh_indices[cur];
					dm_row[h] += dmom[bi];
				}
			}
		}

		const int vc_stride = PadLdNo4KAlias(has_der_weights ? (2 * K_mu) : K_mu);
		aux.bwd_val_accum.resize(static_cast<size_t>(n_nbh) * vc_stride);
		double* __restrict vc_mat = aux.bwd_val_accum.data();

		ComputeAtomMuAccum(
			has_der_weights ? MuAccumMode::kValAndCoordWdy : MuAccumMode::kValOnly,
			n_nbh, K_mu, sh_count,
			sh_v_all + base_edge * sh_count,
			has_der_weights ? wdy_atom_ptr : nullptr,
			D_both,
			aux.gate_mu_h_beg.data(), aux.gate_mu_h_end.data(),
			vc_mat, vc_stride);

		aux.bwd_w_v.resize(static_cast<size_t>(n_nbh) * n_gate_tot);
		if (has_der_weights)
			aux.bwd_w_d.resize(static_cast<size_t>(n_nbh) * n_gate_tot);
		double* __restrict wv_all = aux.bwd_w_v.data();
		double* __restrict wd_all = has_der_weights ? aux.bwd_w_d.data() : nullptr;

		double ct_grad_local[kFastMaxMu];
		std::memset(ct_grad_local, 0, static_cast<size_t>(K_mu) * sizeof(double));
		const int gt_ct_base = aux.gate_type_coeff_offset + type_central * K_mu;
		if (static_cast<int>(aux.bwd_type_to_slot.size()) < C)
			aux.bwd_type_to_slot.assign(C, -1);
		if (static_cast<int>(aux.bwd_uniq_types.size()) < C)
			aux.bwd_uniq_types.resize(C);
		if (aux.bwd_ot_acc.size() < static_cast<size_t>(C) * K_mu)
			aux.bwd_ot_acc.resize(static_cast<size_t>(C) * K_mu);
		if (aux.bwd_sig_acc.size() < static_cast<size_t>(C) * sb_cnt)
			aux.bwd_sig_acc.resize(static_cast<size_t>(C) * sb_cnt);
		if (aux.bwd_shf_acc.size() < static_cast<size_t>(C) * sb_cnt)
			aux.bwd_shf_acc.resize(static_cast<size_t>(C) * sb_cnt);
		int n_uniq = 0;
		int* __restrict type_to_slot = aux.bwd_type_to_slot.data();
		int* __restrict uniq_types = aux.bwd_uniq_types.data();
		double* __restrict ot_acc_all = aux.bwd_ot_acc.data();
		double* __restrict sig_acc_all = aux.bwd_sig_acc.data();
		double* __restrict shf_acc_all = aux.bwd_shf_acc.data();

		if (!has_der_weights) {
			for (int j = 0; j < n_nbh; ++j) {
				const size_t e = base_edge + static_cast<size_t>(j);
				const int type_outer = nbh.types[j];
				int slot = type_to_slot[type_outer];
				if (slot < 0) {
					slot = n_uniq++;
					type_to_slot[type_outer] = slot;
					uniq_types[slot] = type_outer;
					std::memset(ot_acc_all + static_cast<size_t>(slot) * K_mu, 0,
					            static_cast<size_t>(K_mu) * sizeof(double));
					std::memset(sig_acc_all + static_cast<size_t>(slot) * sb_cnt, 0,
					            static_cast<size_t>(sb_cnt) * sizeof(double));
					std::memset(shf_acc_all + static_cast<size_t>(slot) * sb_cnt, 0,
					            static_cast<size_t>(sb_cnt) * sizeof(double));
				}
				double* __restrict ot_slot = ot_acc_all + static_cast<size_t>(slot) * K_mu;
				double* __restrict sig_slot = sig_acc_all + static_cast<size_t>(slot) * sb_cnt;
				double* __restrict shf_slot = shf_acc_all + static_cast<size_t>(slot) * sb_cnt;

				const double* __restrict va_row = vc_mat + static_cast<size_t>(j) * vc_stride;
				const double* __restrict gate_ot_row = gate_type_t + static_cast<size_t>(type_outer) * K_mu;
				const double* __restrict mu_v = g_mu_v_all + e * gate_mu_stride;
				const double* __restrict mu_s = g_mu_s_all + e * gate_mu_stride;
				const double* __restrict mu_ss = g_mu_ss_all + e * gate_mu_stride;
				double* __restrict wv_j = wv_all + static_cast<size_t>(j) * n_gate_tot;

				for (int sb = 0; sb < sb_cnt; ++sb) {
					const int g_beg = aux.sb_gate_dm_offsets[sb];
					const int g_end = aux.sb_gate_dm_offsets[sb + 1];
					const int n_g = g_end - g_beg;
					if (n_g == 0)
						continue;
					double g_sig = 0.0, g_shf = 0.0;
					const bool sb_contig =
						aux.sb_gate_mu_contiguous[sb] && (!use_gate_radial || aux.sb_gate_dm_contiguous[sb]);
					if (sb_contig) {
						const int mu0 = aux.sb_gate_mus[g_beg];
						const int dm0 = use_gate_radial ? aux.sb_gate_dms[g_beg] : mu0;
						double* __restrict wv_s = wv_j + g_beg;
#pragma omp simd reduction(+:g_sig, g_shf)
						for (int k = 0; k < n_g; ++k) {
							const int mu = mu0 + k;
							const int dm = dm0 + k;
							const double va = va_row[mu];
							const double ct = gate_ct_row[mu];
							const double ot = gate_ot_row[mu];
							const double ts = ct * ot;
							const double endpoint = mu_v[dm] * va;
							ct_grad_local[mu] += ot * endpoint;
							ot_slot[mu] += ct * endpoint;
							const double ts_va = ts * va;
							g_sig += ts_va * mu_s[dm];
							g_shf += ts_va * mu_ss[dm];
							wv_s[k] = ts_va;
						}
					} else {
						for (int gi = g_beg; gi < g_end; ++gi) {
							const int dm = use_gate_radial ? aux.sb_gate_dms[gi] : aux.sb_gate_mus[gi];
							const int mu = aux.sb_gate_mus[gi];
							const double va = va_row[mu];
							const double ct = gate_ct_row[mu];
							const double ot = gate_ot_row[mu];
							const double ts = ct * ot;
							const double endpoint = mu_v[dm] * va;
							ct_grad_local[mu] += ot * endpoint;
							ot_slot[mu] += ct * endpoint;
							const double ts_va = ts * va;
							g_sig += ts_va * mu_s[dm];
							g_shf += ts_va * mu_ss[dm];
							wv_j[gi] = ts_va;
						}
					}
					sig_slot[sb] += g_sig;
					shf_slot[sb] += g_shf;
				}
			}
		} else {
			for (int j = 0; j < n_nbh; ++j) {
				const size_t e = base_edge + static_cast<size_t>(j);
				const int type_outer = nbh.types[j];
				int slot = type_to_slot[type_outer];
				if (slot < 0) {
					slot = n_uniq++;
					type_to_slot[type_outer] = slot;
					uniq_types[slot] = type_outer;
					std::memset(ot_acc_all + static_cast<size_t>(slot) * K_mu, 0,
					            static_cast<size_t>(K_mu) * sizeof(double));
					std::memset(sig_acc_all + static_cast<size_t>(slot) * sb_cnt, 0,
					            static_cast<size_t>(sb_cnt) * sizeof(double));
					std::memset(shf_acc_all + static_cast<size_t>(slot) * sb_cnt, 0,
					            static_cast<size_t>(sb_cnt) * sizeof(double));
				}
				double* __restrict ot_slot = ot_acc_all + static_cast<size_t>(slot) * K_mu;
				double* __restrict sig_slot = sig_acc_all + static_cast<size_t>(slot) * sb_cnt;
				double* __restrict shf_slot = shf_acc_all + static_cast<size_t>(slot) * sb_cnt;

				const double wr = wr_atom_ptr[j];
				const double* __restrict va_row = vc_mat + static_cast<size_t>(j) * vc_stride;
				const double* __restrict ca_row = va_row + K_mu;
				const double* __restrict gate_ot_row = gate_type_t + static_cast<size_t>(type_outer) * K_mu;
				const double* __restrict mu_v = g_mu_v_all + e * gate_mu_stride;
				const double* __restrict mu_d = g_mu_d_all + e * gate_mu_stride;
				const double* __restrict mu_s = g_mu_s_all + e * gate_mu_stride;
				const double* __restrict mu_ss = g_mu_ss_all + e * gate_mu_stride;
				const double* __restrict mu_cs = g_mu_cs_all + e * gate_mu_stride;
				const double* __restrict mu_css = g_mu_css_all + e * gate_mu_stride;
				double* __restrict wv_j = wv_all + static_cast<size_t>(j) * n_gate_tot;
				double* __restrict wd_j = wd_all + static_cast<size_t>(j) * n_gate_tot;

				for (int sb = 0; sb < sb_cnt; ++sb) {
					const int g_beg = aux.sb_gate_dm_offsets[sb];
					const int g_end = aux.sb_gate_dm_offsets[sb + 1];
					const int n_g = g_end - g_beg;
					if (n_g == 0)
						continue;
					double g_sig = 0.0, g_shf = 0.0;
					const bool sb_contig =
						aux.sb_gate_mu_contiguous[sb] && (!use_gate_radial || aux.sb_gate_dm_contiguous[sb]);
					if (sb_contig) {
						const int mu0 = aux.sb_gate_mus[g_beg];
						const int dm0 = use_gate_radial ? aux.sb_gate_dms[g_beg] : mu0;
						double* __restrict wv_s = wv_j + g_beg;
						double* __restrict wd_s = wd_j + g_beg;
#pragma omp simd reduction(+:g_sig, g_shf)
						for (int k = 0; k < n_g; ++k) {
							const int mu = mu0 + k;
							const int dm = dm0 + k;
							const double va = va_row[mu];
							const double wca = wr * ca_row[mu];
							const double ct = gate_ct_row[mu];
							const double ot = gate_ot_row[mu];
							const double ts = ct * ot;
							const double endpoint = mu_v[dm] * va + mu_d[dm] * wca;
							ct_grad_local[mu] += ot * endpoint;
							ot_slot[mu] += ct * endpoint;
							g_sig += ts * (mu_s[dm] * va + mu_cs[dm] * wca);
							g_shf += ts * (mu_ss[dm] * va + mu_css[dm] * wca);
							wv_s[k] = ts * va;
							wd_s[k] = ts * wca;
						}
					} else {
						for (int gi = g_beg; gi < g_end; ++gi) {
							const int dm = use_gate_radial ? aux.sb_gate_dms[gi] : aux.sb_gate_mus[gi];
							const int mu = aux.sb_gate_mus[gi];
							const double va = va_row[mu];
							const double wca = wr * ca_row[mu];
							const double ct = gate_ct_row[mu];
							const double ot = gate_ot_row[mu];
							const double ts = ct * ot;
							const double endpoint = mu_v[dm] * va + mu_d[dm] * wca;
							ct_grad_local[mu] += ot * endpoint;
							ot_slot[mu] += ct * endpoint;
							g_sig += ts * (mu_s[dm] * va + mu_cs[dm] * wca);
							g_shf += ts * (mu_ss[dm] * va + mu_css[dm] * wca);
							wv_j[gi] = ts * va;
							wd_j[gi] = ts * wca;
						}
					}
					sig_slot[sb] += g_sig;
					shf_slot[sb] += g_shf;
				}
			}
		}

		for (int sb = 0; sb < sb_cnt; ++sb) {
			const int g_beg = aux.sb_gate_dm_offsets[sb];
			const int g_end = aux.sb_gate_dm_offsets[sb + 1];
			const int n_g = g_end - g_beg;
			if (n_g == 0)
				continue;
			AccumRadialGradGemmSB(
				n_g, R, n_nbh,
				wv_all + g_beg,
				has_der_weights ? (wd_all + g_beg) : nullptr,
				n_gate_tot,
				rb_v_all + base_edge * sb_val_stride + sb * R,
				rb_d_all + base_edge * sb_val_stride + sb * R,
				sb_val_stride,
				aux.sb_gate_mu_contiguous[sb] != 0,
				aux.sb_gate_mus.data() + g_beg,
				grad_out,
				aux.gate_rad_coeff_offset,
				aux.gate_rad_coeff_stride);
		}
		for (int mu : two_layer_gate_required_mu_indices_)
			grad_out[gt_ct_base + mu] += ct_grad_local[mu];
		for (int u = 0; u < n_uniq; ++u) {
			const int type_outer = uniq_types[u];
			type_to_slot[type_outer] = -1;
			const double* __restrict ot_slot = ot_acc_all + static_cast<size_t>(u) * K_mu;
			const int gt_ot_base = aux.gate_type_coeff_offset + type_outer * K_mu;
			for (int mu : two_layer_gate_required_mu_indices_)
				grad_out[gt_ot_base + mu] += ot_slot[mu];
			const double* __restrict sig_slot = sig_acc_all + static_cast<size_t>(u) * sb_cnt;
			const double* __restrict shf_slot = shf_acc_all + static_cast<size_t>(u) * sb_cnt;
			const int pair_off = type_central * C + type_outer;
			for (int sb = 0; sb < sb_cnt; ++sb) {
				grad_out[aux.sb_gate_slope_base[sb] + pair_off] += sig_slot[sb];
				grad_out[aux.sb_gate_shift_base[sb] + pair_off] += shf_slot[sb];
			}
		}
	}
	g_sp.t_sp_param += sp_now() - sp_s1;
	return true;
}

// ============================================================================
// 7. Kernel 4: Batched Reverse-Mode TrainLinear / Rescale Warmup Kernels
// ============================================================================
bool MLMTPR::CalcSHBasisFuncsDersFast(const Neighborhood& nbh)
{
	fast_sh_.basis_adj_valid = false;
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !fast_sh_.aux
	    || FastIsLmpTable(p_RadialBasis)
	    || RDM0Angular::Enabled()
	    || OuterUsesPureRadialMatrix()
	    || OuterUsesAdaptiveRadialCoefficients()
	    || TwoLayerGateRadialMixingEnabled()
	    || TwoLayerGateUsesCenterGate()
	    || TwoLayerGateEdgeL1Enabled()
	    || HasNonzeroTwoLayerGateEdgeL1Weights()
	    || alpha_scalar_moments <= 0
	    || p_RadialBasis->rb_size > kFastMaxRBSize)
		return false;

	const auto* geom = fast_sh_.active_geom_cache;
	const FastSHAux& aux = *fast_sh_.aux;
	const int atom_idx = active_two_layer_edge_cache_atom_index_;
	const bool have_geom =
		geom != nullptr && atom_idx >= 0
		&& atom_idx < static_cast<int>(geom->edge_offsets.size()) - 1
		&& (geom->edge_offsets[atom_idx + 1] - geom->edge_offsets[atom_idx])
		       == static_cast<size_t>(nbh.count);
	if (!have_geom)
		return false;

	const bool use_edge_cache = HasTwoLayerEdgePrimitiveCache(-1, true, false);
	if (!use_edge_cache && !(fast_sh_.is_chebyshev_sss || fast_sh_.is_chebyshev_sss_rational))
		return false;

	const size_t base_edge = geom->edge_offsets[atom_idx];
	const int n_nbh = nbh.count;
	const int C = species_count;
	const int R = p_RadialBasis->rb_size;
	const int K_mu = radial_func_count;
	const int sh_count = geom->sh_count;
	const int M = aux.M;
	const int B = alpha_index_basic_count;
	const int type_central = nbh.my_type;
	if (type_central < 0 || type_central >= C)
		throw MlipException("Too few species count in the MTP potential!");

	const double* mu_v_base = nullptr;
	const double* mu_d_base = nullptr;
	if (use_edge_cache) {
		mu_v_base = two_layer_edge_mu_vals_cache_.data() + base_edge * K_mu;
		mu_d_base = two_layer_edge_mu_ders_cache_.data() + base_edge * K_mu;
	} else {
		fast_sh_.scratch_edge_rb_vals.resize(static_cast<size_t>(n_nbh) * K_mu);
		fast_sh_.scratch_edge_rb_ders.resize(static_cast<size_t>(n_nbh) * K_mu);
		const int sb_cnt = aux.sb_count;
		const double scale_total = p_RadialBasis->scaling * scaling;
		const double* __restrict rc_data = regression_coeffs.data();
		const double* __restrict outer_rad_c = fast_sh_.outer_radial_coeffs.data();
		const bool is_sss = fast_sh_.is_chebyshev_sss;
		double b_v[kFastMaxRBSize * 8], b_d0[kFastMaxRBSize * 8];
		for (int j0 = 0; j0 < n_nbh; j0 += 8) {
			const int cnt = std::min(8, n_nbh - j0);
			double r8[8], cf8[8], cd8[8];
			int tout8[8];
			for (int lane = 0; lane < cnt; ++lane) {
				const size_t e = base_edge + static_cast<size_t>(j0 + lane);
				r8[lane] = geom->r_vals[e];
				cf8[lane] = geom->cutoff_f[e];
				cd8[lane] = geom->cutoff_der[e];
				tout8[lane] = nbh.types[j0 + lane];
			}
			for (int lane = cnt; lane < 8; ++lane) {
				r8[lane] = r8[0]; cf8[lane] = cf8[0]; cd8[lane] = cd8[0]; tout8[lane] = tout8[0];
			}
			for (int sb = 0; sb < sb_cnt; ++sb) {
				const int m_beg = aux.sb_outer_mu_offsets[sb];
				const int m_end = aux.sb_outer_mu_offsets[sb + 1];
				if (m_beg == m_end)
					continue;
				const int slope_row = aux.sb_outer_slope_base[sb] + C * type_central;
				const int shift_row = aux.sb_outer_shift_base[sb] + C * type_central;
				double sc8[8], sh8[8];
				for (int lane = 0; lane < 8; ++lane) {
					sc8[lane] = rc_data[slope_row + tout8[lane]];
					sh8[lane] = rc_data[shift_row + tout8[lane]];
				}
				if (aux.mapped_basis)
					EvalMappedLane8<1>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
					                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v,b_d0);
				else if (is_sss)
					EvalRBChebyshevSSS_Lane8_RDer(R, scale_total, r8, cf8, cd8, sc8, sh8, b_v, b_d0);
				else
					EvalRBChebyshevSSSRational_Lane8_RDer(R, scale_total, r8, cf8, cd8, sc8, sh8, b_v, b_d0);
				for (int mi = m_beg; mi < m_end; ++mi) {
					const int mu = aux.sb_outer_mus[mi];
					const double* __restrict c_mu = outer_rad_c + static_cast<size_t>(mu) * R;
					double sv[8] = {}, sd0[8] = {};
					for (int xi = 0; xi < R; ++xi) {
						const double c = c_mu[xi];
						const int off = xi * 8;
#pragma omp simd
						for (int lane = 0; lane < 8; ++lane) {
							sv[lane] += c * b_v[off + lane];
							sd0[lane] += c * b_d0[off + lane];
						}
					}
					for (int lane = 0; lane < cnt; ++lane) {
						const size_t idx = static_cast<size_t>(j0 + lane) * K_mu + mu;
						fast_sh_.scratch_edge_rb_vals[idx] = sv[lane];
						fast_sh_.scratch_edge_rb_ders[idx] = sd0[lane];
					}
				}
			}
		}
		mu_v_base = fast_sh_.scratch_edge_rb_vals.data();
		mu_d_base = fast_sh_.scratch_edge_rb_ders.data();
	}

	const bool use_gate = (active_two_layer_gate_values_ != nullptr);
	const double* __restrict gate_vals_all = use_gate ? active_two_layer_gate_values_->data() : nullptr;
	const double* __restrict gate_add_t = use_gate ? fast_sh_.gate_additive_coeff_t.data() : nullptr;
	const double* __restrict outer_type_t = fast_sh_.outer_type_coeff_t.data();
	const double* __restrict center_type_row = outer_type_t + static_cast<size_t>(type_central) * K_mu;
	const double* __restrict sh_v_all = geom->sh_values.data();
	const double* __restrict sh_dx_all = geom->sh_ders_x.data();
	const double* __restrict sh_dy_all = geom->sh_ders_y.data();
	const double* __restrict sh_dz_all = geom->sh_ders_z.data();
	const double* __restrict rx_hat_all = geom->rx_hat.data();
	const double* __restrict ry_hat_all = geom->ry_hat.data();
	const double* __restrict rz_hat_all = geom->rz_hat.data();

	double* __restrict mv = moment_vals;
	std::memset(mv, 0, static_cast<size_t>(alpha_moments_count) * sizeof(double));
	const int coord_count = 3 * n_nbh;
	fast_sh_.basis_edge_d.resize(static_cast<size_t>(B) * coord_count);
	double* __restrict d_edge = fast_sh_.basis_edge_d.data();

	for (int j = 0; j < n_nbh; ++j) {
		const size_t e = base_edge + static_cast<size_t>(j);
		const int to = nbh.types[j];
		const double* __restrict outer_row = outer_type_t + static_cast<size_t>(to) * K_mu;
		const double* __restrict add_row = use_gate ? (gate_add_t + static_cast<size_t>(to) * K_mu) : nullptr;
		const double* __restrict gsig = use_gate
			? (gate_vals_all + static_cast<size_t>(nbh.inds[j]) * K_mu) : nullptr;
		const double* __restrict mu_v = mu_v_base + static_cast<size_t>(j) * K_mu;
		const double* __restrict mu_d = mu_d_base + static_cast<size_t>(j) * K_mu;
		const double* __restrict y = sh_v_all + e * sh_count;
		const double* __restrict dx = sh_dx_all + e * sh_count;
		const double* __restrict dy = sh_dy_all + e * sh_count;
		const double* __restrict dz = sh_dz_all + e * sh_count;
		const double rxh = rx_hat_all[e], ryh = ry_hat_all[e], rzh = rz_hat_all[e];

		for (int mu = 0; mu < K_mu; ++mu) {
			const double go = use_gate ? (outer_row[mu] + add_row[mu] * gsig[mu]) : outer_row[mu];
			const double ts = center_type_row[mu] * go;
			const double srv = ts * mu_v[mu];
			const double srd = ts * mu_d[mu];
			const int beg = basic_mu_offsets_[mu];
			const int end = basic_mu_offsets_[mu + 1];
			for (int cur = beg; cur < end; ++cur) {
				const int bi = basic_indices_by_mu_[cur];
				const int h = basic_sh_index_cache_[bi];
				const double yh = y[h];
				mv[bi] += srv * yh;
				const double rd_y = srd * yh;
				double* dst = d_edge + static_cast<size_t>(bi) * coord_count + 3 * j;
				dst[0] = rd_y * rxh + srv * dx[h];
				dst[1] = rd_y * ryh + srv * dy[h];
				dst[2] = rd_y * rzh + srv * dz[h];
			}
		}
	}

	aux.ContractOuterKRank(mv);
	const CompactSHProduct* __restrict prods = fast_sh_.compact_outer_products.data();
	const int n_prods = static_cast<int>(fast_sh_.compact_outer_products.size());
	for (int p = 0; p < n_prods; ++p)
		mv[prods[p].target] += prods[p].coeff * mv[prods[p].left] * mv[prods[p].right];

	const uint16_t* __restrict snodes = aux.scalar_nodes.data();
	basis_vals[0] = 1.0;
	for (int i = 0; i < M; ++i)
		basis_vals[1 + i] = mv[snodes[i]];

	if (basis_ders.size1 != alpha_count || basis_ders.size2 != n_nbh)
		basis_ders.resize(alpha_count, n_nbh, 3);
	if (n_nbh > 0)
		std::memset(&basis_ders(0, 0, 0), 0, static_cast<size_t>(coord_count) * sizeof(double));
	if (n_nbh == 0)
		return true;

	// Batched reverse-mode over all M scalar moments simultaneously (with safe l==r branch!)
	fast_sh_.basis_adj_moments.assign(static_cast<size_t>(alpha_moments_count) * M, 0.0);
	double* __restrict adj = fast_sh_.basis_adj_moments.data();
	for (int i = 0; i < M; ++i)
		adj[static_cast<size_t>(snodes[i]) * M + i] = 1.0;

	for (int p = n_prods - 1; p >= 0; --p) {
		const int l = prods[p].left;
		const int r = prods[p].right;
		const double* __restrict adj_t = adj + static_cast<size_t>(prods[p].target) * M;
		if (l == r) {
			double* __restrict adj_lr = adj + static_cast<size_t>(l) * M;
			const double c2 = 2.0 * prods[p].coeff * mv[l];
#pragma omp simd
			for (int i = 0; i < M; ++i)
				adj_lr[i] += c2 * adj_t[i];
		} else {
			double* __restrict adj_l = adj + static_cast<size_t>(l) * M;
			double* __restrict adj_r = adj + static_cast<size_t>(r) * M;
			const double cr = prods[p].coeff * mv[r];
			const double cl = prods[p].coeff * mv[l];
#pragma omp simd
			for (int i = 0; i < M; ++i) {
				const double at = adj_t[i];
				adj_l[i] += cr * at;
				adj_r[i] += cl * at;
			}
		}
	}

	// Inline Backprop OuterKRank for all M columns simultaneously
	if (aux.outer_krank_enabled) {
		const int H = aux.outer_krank_sh_count;
		const int K = aux.outer_krank_k_max;
		const uint16_t* __restrict oidx = aux.outer_krank_outer_idx.data();
		const uint16_t* __restrict ridx = aux.outer_krank_raw_idx.data();
		if (aux.outer_krank_direct) {
			for (int h = 0; h < H; ++h) {
				const double* __restrict ao = adj + static_cast<size_t>(oidx[h]) * M;
				const uint16_t* __restrict rrow = ridx + h * K;
				for (int k = 0; k < K; ++k) {
					double* __restrict ar = adj + static_cast<size_t>(rrow[k]) * M;
#pragma omp simd
					for (int i = 0; i < M; ++i)
						ar[i] += ao[i];
				}
			}
		} else {
			const double* __restrict w = aux.outer_krank_w.data();
			for (int ch = 0; ch < aux.outer_krank_rank; ++ch) {
				const uint16_t* __restrict och = oidx + ch * H;
				const double* __restrict wch = w + ch * H * K;
				for (int h = 0; h < H; ++h) {
					const double* __restrict ao = adj + static_cast<size_t>(och[h]) * M;
					const uint16_t* __restrict rrow = ridx + h * K;
					const double* __restrict wrow = wch + h * K;
					for (int k = 0; k < K; ++k) {
						const double wk = wrow[k];
						double* __restrict ar = adj + static_cast<size_t>(rrow[k]) * M;
#pragma omp simd
						for (int i = 0; i < M; ++i)
							ar[i] += wk * ao[i];
					}
				}
			}
		}
	}

	fast_sh_.basis_adj_valid = true;
	fast_sh_.basis_adj_atom_index = atom_idx;
	fast_sh_.basis_adj_nbh_count = n_nbh;
	fast_sh_.basis_adj_gated = use_gate;

	// Write DGEMM directly into contiguous basis_ders(1..M, 0..n_nbh-1, 0..2)!
	cblas_dgemm(CblasRowMajor,
	            CblasTrans,
	            CblasNoTrans,
	            M,
	            coord_count,
	            B,
	            1.0,
	            adj,
	            M,
	            d_edge,
	            coord_count,
	            0.0,
	            &basis_ders(1, 0, 0),
	            coord_count);
	return true;
}

bool MLMTPR::AccumulateSHBasisGateDersFast(
	const Neighborhood& nbh,
	int center_atom_index,
	bool need_forces,
	bool need_stress,
	std::vector<double>& gate_linear_adjoints,
	std::vector<double>& edge_l1_projection_linear_adjoints)
{
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !fast_sh_.aux
	    || !fast_sh_.basis_adj_valid
	    || fast_sh_.basis_adj_atom_index != center_atom_index
	    || fast_sh_.basis_adj_nbh_count != nbh.count
	    || !fast_sh_.basis_adj_gated
	    || fast_sh_.active_geom_cache == nullptr
	    || !HasTwoLayerEdgePrimitiveCache(-1, false, false)
	    || OuterUsesPureRadialMatrix()
	    || TwoLayerGateUsesCenterGate()
	    || TwoLayerGateEdgeL1Enabled()
	    || HasNonzeroTwoLayerGateEdgeL1Weights()
	    || RDM0Angular::Enabled())
		return false;

	if ((!need_forces && !need_stress) || alpha_scalar_moments == 0)
		return true;

	const auto* geom = fast_sh_.active_geom_cache;
	const FastSHAux& aux = *fast_sh_.aux;
	const size_t base_edge = geom->edge_offsets[center_atom_index];
	const int n_nbh = nbh.count;
	const int K_mu = radial_func_count;
	const int M = aux.M;
	const int sh_count = geom->sh_count;
	const int type_central = nbh.my_type;
	const size_t atom_stride = static_cast<size_t>(ScalarReadoutCoeffCount()) * K_mu;
	const int col_offset = aux.species_readout ? (type_central * M) : 0;

	const double* __restrict adj = fast_sh_.basis_adj_moments.data();
	const double* __restrict center_type_row =
		fast_sh_.outer_type_coeff_t.data() + static_cast<size_t>(type_central) * K_mu;
	const double* __restrict gate_add_t = fast_sh_.gate_additive_coeff_t.data();
	const double* __restrict sh_v_all = geom->sh_values.data();

	for (int j = 0; j < n_nbh; ++j) {
		const size_t e = base_edge + static_cast<size_t>(j);
		const int nj = nbh.inds[j];
		const int to = nbh.types[j];
		const double* __restrict add_row = gate_add_t + static_cast<size_t>(to) * K_mu;
		const double* __restrict mu_v = two_layer_edge_mu_vals_cache_.data() + e * K_mu;
		const double* __restrict y = sh_v_all + e * sh_count;
		double* __restrict gadj_atom = gate_linear_adjoints.data()
			+ static_cast<size_t>(nj) * atom_stride
			+ static_cast<size_t>(col_offset) * K_mu;

		for (int mu = 0; mu < K_mu; ++mu) {
			const double scale_j_mu = center_type_row[mu] * add_row[mu] * mu_v[mu];
			if (scale_j_mu == 0.0)
				continue;
			const int beg = basic_mu_offsets_[mu];
			const int end = basic_mu_offsets_[mu + 1];
			for (int cur = beg; cur < end; ++cur) {
				const int bi = basic_indices_by_mu_[cur];
				const double factor = scale_j_mu * y[basic_sh_index_cache_[bi]];
				const double* __restrict b_row = adj + static_cast<size_t>(bi) * M;
				for (int i = 0; i < M; ++i)
					gadj_atom[static_cast<size_t>(i) * K_mu + mu] += factor * b_row[i];
			}
		}
	}
	(void)edge_l1_projection_linear_adjoints;
	return true;
}

bool MLMTPR::ApplySHGateLinearComponentChainFast(
	Configuration& cfg,
	const Neighborhoods& neighborhoods,
	bool need_forces,
	bool need_stress)
{
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !fast_sh_.aux
	    || fast_sh_.active_geom_cache == nullptr
	    || multi_layer_gate_enabled_
	    || TwoLayerGateEdgeL1Enabled()
	    || HasNonzeroTwoLayerGateEdgeL1Weights()
	    || RDM0Angular::Enabled()
	    || !HasTwoLayerEdgePrimitiveCache(0, true, false))
		return false;

	const auto* geom = fast_sh_.active_geom_cache;
	const FastSHAux& aux = *fast_sh_.aux;
	const int atom_count = cfg.size();
	if (static_cast<int>(geom->edge_offsets.size()) != atom_count + 1)
		return false;

	const int K_mu = radial_func_count;
	const int gate_count = aux.gate_scalar_count;
	const int readout_count = ScalarReadoutCoeffCount();
	if (gate_count == 0 || readout_count == 0)
		return true;

	sh_gate_linear_weight_matrix_.resize(static_cast<size_t>(K_mu) * gate_count);
	bool has_gate_weight = false;
	for (int mu = 0; mu < K_mu; ++mu) {
		for (int q = 0; q < gate_count; ++q) {
			const double w = TwoLayerGateWeight(mu, q);
			sh_gate_linear_weight_matrix_[static_cast<size_t>(mu) * gate_count + q] = w;
			if (w != 0.0)
				has_gate_weight = true;
		}
	}
	if (!has_gate_weight)
		return true;

	const int cached_mc = static_cast<int>(two_layer_gate_required_moment_indices_.size());
	if (cached_mc <= 0
	    || two_layer_gate_moment_values_cache_.size()
	           < static_cast<size_t>(atom_count) * cached_mc)
		return false;

	const bool use_gate_radial = TwoLayerGateUsesSharedRadial();
	const int gate_mu_stride =
		use_gate_radial ? static_cast<int>(two_layer_gate_required_mu_indices_.size()) : K_mu;
	const double* __restrict g_mu_v_all = use_gate_radial
		? two_layer_edge_gate_mu_vals_cache_.data() : two_layer_edge_mu_vals_cache_.data();
	const double* __restrict g_mu_d_all = use_gate_radial
		? two_layer_edge_gate_mu_ders_cache_.data() : two_layer_edge_mu_ders_cache_.data();
	const double* __restrict gate_type_t = fast_sh_.gate_type_coeff_t.data();
	const double* __restrict sh_v_all = geom->sh_values.data();
	const double* __restrict sh_dx_all = geom->sh_ders_x.data();
	const double* __restrict sh_dy_all = geom->sh_ders_y.data();
	const double* __restrict sh_dz_all = geom->sh_ders_z.data();
	const double* __restrict rx_hat_all = geom->rx_hat.data();
	const double* __restrict ry_hat_all = geom->ry_hat.data();
	const double* __restrict rz_hat_all = geom->rz_hat.data();
	const int sh_count = geom->sh_count;
	const CompactSHProduct* __restrict gprods = fast_sh_.compact_gate_products.data();
	const int n_gprods = static_cast<int>(fast_sh_.compact_gate_products.size());
	const uint16_t* __restrict gs_nodes = aux.gate_scalar_nodes.data();

	fast_sh_.gate_chain_adj.resize(static_cast<size_t>(alpha_moments_count) * K_mu);
	double* __restrict gadj = fast_sh_.gate_chain_adj.data();

	for (int ind = 0; ind < atom_count; ++ind) {
		const double* gate_adjoints = sh_gate_linear_adjoints_.data()
			+ static_cast<size_t>(ind) * readout_count * K_mu;
		bool has_adj = false;
		for (int i = 0; i < readout_count * K_mu; ++i)
			if (gate_adjoints[i] != 0.0) { has_adj = true; break; }
		if (!has_adj)
			continue;

		const Neighborhood& nbh = neighborhoods[ind];
		const int n_nbh = nbh.count;
		const int coord_count = 3 * n_nbh;
		if (coord_count == 0)
			continue;
		const size_t base_edge = geom->edge_offsets[ind];

		double* __restrict mv = moment_vals;
		const double* __restrict cached_m = two_layer_gate_moment_values_cache_.data()
			+ static_cast<size_t>(ind) * cached_mc;
		for (int i = 0; i < cached_mc; ++i)
			mv[two_layer_gate_required_moment_indices_[i]] = cached_m[i];

		for (int mi : two_layer_gate_required_moment_indices_)
			std::memset(gadj + static_cast<size_t>(mi) * K_mu, 0,
			            static_cast<size_t>(K_mu) * sizeof(double));
		for (int q = 0; q < gate_count; ++q) {
			double* dst = gadj + static_cast<size_t>(gs_nodes[q]) * K_mu;
			for (int mu = 0; mu < K_mu; ++mu)
				dst[mu] += sh_gate_linear_weight_matrix_[static_cast<size_t>(mu) * gate_count + q];
		}

		for (int p = n_gprods - 1; p >= 0; --p) {
			const int l = gprods[p].left;
			const int r = gprods[p].right;
			const double* __restrict adj_t = gadj + static_cast<size_t>(gprods[p].target) * K_mu;
			if (l == r) {
				double* __restrict adj_lr = gadj + static_cast<size_t>(l) * K_mu;
				const double c2 = 2.0 * gprods[p].coeff * mv[l];
#pragma omp simd
				for (int mu = 0; mu < K_mu; ++mu)
					adj_lr[mu] += c2 * adj_t[mu];
			} else {
				double* __restrict adj_l = gadj + static_cast<size_t>(l) * K_mu;
				double* __restrict adj_r = gadj + static_cast<size_t>(r) * K_mu;
				const double cr = gprods[p].coeff * mv[r];
				const double cl = gprods[p].coeff * mv[l];
#pragma omp simd
				for (int mu = 0; mu < K_mu; ++mu) {
					const double at = adj_t[mu];
					adj_l[mu] += cr * at;
					adj_r[mu] += cl * at;
				}
			}
		}

		if (aux.gate_krank_enabled) {
			const int H = aux.gate_krank_sh_count;
			const int K = aux.gate_krank_k_max;
			const uint16_t* __restrict oidx = aux.gate_krank_outer_idx.data();
			const uint16_t* __restrict ridx = aux.gate_krank_raw_idx.data();
			const double* __restrict w = aux.gate_krank_w.data();
			for (int ch = 0; ch < aux.gate_krank_rank; ++ch) {
				const uint16_t* __restrict och = oidx + ch * H;
				const double* __restrict wch = w + ch * H * K;
				for (int h = 0; h < H; ++h) {
					const double* __restrict ao = gadj + static_cast<size_t>(och[h]) * K_mu;
					const uint16_t* __restrict rrow = ridx + h * K;
					const double* __restrict wrow = wch + h * K;
					for (int k = 0; k < K; ++k) {
						const double wk = wrow[k];
						double* __restrict ar = gadj + static_cast<size_t>(rrow[k]) * K_mu;
#pragma omp simd
						for (int mu = 0; mu < K_mu; ++mu)
							ar[mu] += wk * ao[mu];
					}
				}
			}
		}

		sh_gate_linear_mu_coord_ders_.assign(static_cast<size_t>(K_mu) * coord_count, 0.0);
		double* __restrict wd = sh_gate_linear_mu_coord_ders_.data();
		const double* __restrict gate_ct_row = gate_type_t + static_cast<size_t>(nbh.my_type) * K_mu;

		for (int j = 0; j < n_nbh; ++j) {
			const size_t e = base_edge + static_cast<size_t>(j);
			const double* __restrict gate_ot_row = gate_type_t + static_cast<size_t>(nbh.types[j]) * K_mu;
			const double* __restrict mu_v = g_mu_v_all + e * gate_mu_stride;
			const double* __restrict mu_d = g_mu_d_all + e * gate_mu_stride;
			const double* __restrict y = sh_v_all + e * sh_count;
			const double* __restrict dx = sh_dx_all + e * sh_count;
			const double* __restrict dy = sh_dy_all + e * sh_count;
			const double* __restrict dz = sh_dz_all + e * sh_count;
			const double rxh = rx_hat_all[e], ryh = ry_hat_all[e], rzh = rz_hat_all[e];

			for (int g_mu = 0; g_mu < K_mu; ++g_mu) {
				const int beg = fast_sh_.gate_mu_offsets[g_mu];
				const int end = fast_sh_.gate_mu_offsets[g_mu + 1];
				if (beg == end)
					continue;
				const int dm = use_gate_radial ? fast_sh_.gate_mu_dense_of_mu[g_mu] : g_mu;
				const double ts = gate_ct_row[g_mu] * gate_ot_row[g_mu];
				const double srv = ts * mu_v[dm];
				const double srd = ts * mu_d[dm];
				for (int cur = beg; cur < end; ++cur) {
					const int bi = fast_sh_.gate_mu_basic_indices[cur];
					const int h = fast_sh_.gate_mu_sh_indices[cur];
					const double rd_y = srd * y[h];
					const double gx = rd_y * rxh + srv * dx[h];
					const double gy = rd_y * ryh + srv * dy[h];
					const double gz = rd_y * rzh + srv * dz[h];
					const double* __restrict b_adj = gadj + static_cast<size_t>(bi) * K_mu;
					for (int out_mu = 0; out_mu < K_mu; ++out_mu) {
						const double a = b_adj[out_mu];
						double* dst = wd + static_cast<size_t>(out_mu) * coord_count + 3 * j;
						dst[0] += a * gx;
						dst[1] += a * gy;
						dst[2] += a * gz;
					}
				}
			}
		}

		sh_gate_linear_component_ders_.resize(static_cast<size_t>(readout_count) * coord_count);
		cblas_dgemm(CblasRowMajor,
		            CblasNoTrans,
		            CblasNoTrans,
		            readout_count,
		            coord_count,
		            K_mu,
		            1.0,
		            gate_adjoints,
		            K_mu,
		            wd,
		            coord_count,
		            0.0,
		            sh_gate_linear_component_ders_.data(),
		            coord_count);

		for (int i = 0; i < readout_count; ++i) {
			const int column = species_count + i;
			const double* __restrict cd_ptr =
				sh_gate_linear_component_ders_.data() + static_cast<size_t>(i) * coord_count;
			for (int j = 0; j < n_nbh; ++j) {
				const double d0 = cd_ptr[3 * j + 0];
				const double d1 = cd_ptr[3 * j + 1];
				const double d2 = cd_ptr[3 * j + 2];
				if (need_forces) {
					forces_cmpnts(ind, column, 0) += d0;
					forces_cmpnts(ind, column, 1) += d1;
					forces_cmpnts(ind, column, 2) += d2;
					const int nj = nbh.inds[j];
					forces_cmpnts(nj, column, 0) -= d0;
					forces_cmpnts(nj, column, 1) -= d1;
					forces_cmpnts(nj, column, 2) -= d2;
				}
				if (need_stress) {
					const Vector3& v = nbh.vecs[j];
					stress_cmpnts[column][0][0] -= d0 * v[0];
					stress_cmpnts[column][0][1] -= d0 * v[1];
					stress_cmpnts[column][0][2] -= d0 * v[2];
					stress_cmpnts[column][1][0] -= d1 * v[0];
					stress_cmpnts[column][1][1] -= d1 * v[1];
					stress_cmpnts[column][1][2] -= d1 * v[2];
					stress_cmpnts[column][2][0] -= d2 * v[0];
					stress_cmpnts[column][2][1] -= d2 * v[1];
					stress_cmpnts[column][2][2] -= d2 * v[2];
				}
			}
		}
	}
	return true;
}

// ============================================================================
// 8. Kernel 5: MPI-Sharded + Deduplicated + SIMD AddRadialSmoothnessPenalty
// ============================================================================
void MLMTPR::AddRadialSmoothnessPenaltySharded(
	const double coeff,
	const int grid_size,
	double& out_penalty_accumulator,
	Array1D* out_penalty_grad_accumulator,
	int shard_rank,
	int shard_size)
{
	if (coeff == 0.0)
		return;
	if (coeff < 0.0)
		ERROR("Radial smoothness penalty coefficient should be >= 0");
	if (grid_size <= 0)
		ERROR("Radial smoothness grid size should be positive");
	if (shard_size <= 0)
		shard_size = 1;
	if (shard_rank < 0 || shard_rank >= shard_size)
		shard_rank = 0;

	// Mixed matrices use the training evaluator for the actual warp, basis-k
	// and cutoff. Assign complete rows to ranks, preserving the global norm.
	const char* reuse = std::getenv("SUS2_SL_SMOOTH_REUSE");
	if (!FastSHDisabledByEnv() && (!reuse || std::strcmp(reuse, "0")) &&
	    is_sh_potential_ && p_RadialBasis && species_count > 0 && radial_func_count > 0 &&
	    p_RadialBasis->max_dist > 0.0 &&
	    p_RadialBasis->GetRBTypeString().find("_lmp") == std::string::npos) {
		if (OuterUsesAdaptiveRadialCoefficients()) {
			AddAdaptiveRadialSmoothnessPenalty(coeff, grid_size, out_penalty_accumulator,
			                                  out_penalty_grad_accumulator, shard_rank, shard_size);
			return;
		}
		if (OuterUsesPureRadialMatrix() && EffectUsesMixBasis() &&
		    static_cast<int>(mu_to_radial_eval_block_.size()) == sh_k_max_*(sh_l_max_+1) &&
		    !radial_eval_to_scaling_block_.empty()) {
			if (out_penalty_grad_accumulator)
				out_penalty_grad_accumulator->resize(CoeffCount());
			AddDirectionalMatrixSmoothness(coeff, grid_size, out_penalty_accumulator,
			                               out_penalty_grad_accumulator, shard_rank, shard_size);
			return;
		}
	}
	if (!is_sh_potential_ || species_count <= 0 || radial_func_count <= 0)
		return;
	if (FastSHDisabledByEnv() || EffectUsesMixBasis() || OuterUsesPureRadialMatrix()
	    || OuterUsesAdaptiveRadialCoefficients()
	    || p_RadialBasis == nullptr
	    || p_RadialBasis->rb_size > kFastMaxRBSize) {
		if (shard_rank == 0)
			AddRadialSmoothnessPenalty(coeff, grid_size, out_penalty_accumulator,
			                           out_penalty_grad_accumulator);
		return;
	}

	const std::string rb_type = p_RadialBasis->GetRBTypeString();
	const bool is_sss = (rb_type == "RBChebyshev_sss");
	const bool is_rat = (rb_type == "RBChebyshev_sss_rational");
	const bool mapped = rb_type=="RBChebyshev_sss_asym" || AngularCutoffActive();
	if ((!is_sss && !is_rat && rb_type!="RBChebyshev_sss_asym") ||
	    (mapped && (mu_to_radial_eval_block_.size()!=std::size_t(radial_func_count) ||
	                radial_eval_to_scaling_block_.empty()))) {
		if (shard_rank == 0)
			AddRadialSmoothnessPenalty(coeff, grid_size, out_penalty_accumulator,
			                           out_penalty_grad_accumulator);
		return;
	}

	if (out_penalty_grad_accumulator != nullptr)
		out_penalty_grad_accumulator->resize(CoeffCount());

	const int C = species_count;
	const int R = p_RadialBasis->rb_size;
	const int K_mu = radial_func_count;
	const int sb_cnt = mapped ? int(radial_eval_to_scaling_block_.size()) : std::max(1,K_);
	std::vector<int> sb_mu_offsets(sb_cnt + 1, 0);
	std::vector<int> sb_mus;
	sb_mus.reserve(K_mu);
	for (int sb = 0; sb < sb_cnt; ++sb) {
		sb_mu_offsets[sb] = static_cast<int>(sb_mus.size());
		for (int mu = 0; mu < K_mu; ++mu) {
			const int mu_sb = mapped ? mu_to_radial_eval_block_[mu] : mu_to_K[mu];
			if (mu_sb == sb)
				sb_mus.push_back(mu);
		}
	}
	sb_mu_offsets[sb_cnt] = static_cast<int>(sb_mus.size());
	const int radial_begin = RadialCoeffOffset();
	const int block_size = RadialCoeffBlockSize();
	const double cutoff = p_RadialBasis->max_dist;
	const double scale_total = p_RadialBasis->scaling * scaling;
	const double base_weight = coeff * cutoff
		/ (static_cast<double>(grid_size) * static_cast<double>(K_mu)
		   * static_cast<double>(C) * static_cast<double>(C));
	const bool need_grad = (out_penalty_grad_accumulator != nullptr);

	std::vector<double> r_grid(grid_size), cf_grid(grid_size), cd_grid(grid_size);
	for (int q = 0; q < grid_size; ++q) {
		const double r = cutoff * (static_cast<double>(q) + 0.5) / static_cast<double>(grid_size);
		r_grid[q] = r;
		p_RadialBasis->CalcRadialCutoff(r, cf_grid[q], cd_grid[q]);
	}

	double b_v[kFastMaxRBSize * 8], b_d0[kFastMaxRBSize * 8], b_d1[kFastMaxRBSize * 8];
	double b_d2[kFastMaxRBSize * 8], b_d3[kFastMaxRBSize * 8], b_d4[kFastMaxRBSize * 8];

	const int total_pairs = C * C;
	for (int pair_idx = shard_rank; pair_idx < total_pairs; pair_idx += shard_size) {
		const int tc = pair_idx / C;
		const int to = pair_idx % C;
		for (int sb = 0; sb < sb_cnt; ++sb) {
			const int m_beg = sb_mu_offsets[sb];
			const int m_end = sb_mu_offsets[sb + 1];
			if (m_beg == m_end)
				continue;
			const int block = mapped ? radial_eval_to_scaling_block_[sb] : sb;
			const double rc = mapped ? RadialCutoffForEval(sb) : cutoff;
			const double weight = rc==cutoff ? base_weight : base_weight*rc/cutoff;
			const int slope_off = ScalingSlopeOffset(block, tc, to);
			const int shift_off = ScalingShiftOffset(block, tc, to);
			const double sc_val = regression_coeffs[slope_off];
			const double sh_val = regression_coeffs[shift_off];
			double sc8[8] = { sc_val, sc_val, sc_val, sc_val, sc_val, sc_val, sc_val, sc_val };
			double sh8[8] = { sh_val, sh_val, sh_val, sh_val, sh_val, sh_val, sh_val, sh_val };

			double g_slope = 0.0, g_shift = 0.0;
			for (int q0 = 0; q0 < grid_size; q0 += 8) {
				const int cnt = std::min(8, grid_size - q0);
				double r8[8], cf8[8], cd8[8];
				for (int lane = 0; lane < cnt; ++lane) {
					r8[lane] = rc==cutoff ? r_grid[q0+lane] : rc*(q0+lane+0.5)/grid_size;
					cf8[lane] = cf_grid[q0 + lane];
					cd8[lane] = cd_grid[q0 + lane];
				}
				for (int lane = cnt; lane < 8; ++lane) {
					r8[lane] = r8[0]; cf8[lane] = cf8[0]; cd8[lane] = cd8[0];
				}
				if (need_grad) {
					if (mapped)
						EvalMappedLane8<2>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
						                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v,b_d0,b_d1,b_d2,b_d3,b_d4);
					else if (is_sss)
						EvalRBChebyshevSSS_Lane8_Full(R, scale_total, r8, cf8, cd8, sc8, sh8,
						                              b_v, b_d0, b_d1, b_d2, b_d3, b_d4);
					else
						EvalRBChebyshevSSSRational_Lane8_Full(R, scale_total, r8, cf8, cd8, sc8, sh8,
						                                      b_v, b_d0, b_d1, b_d2, b_d3, b_d4);
				} else {
					if (mapped)
						EvalMappedLane8<1>(*p_RadialBasis,radial_eval_to_basis_k_[sb],
						                   RadialCutoffForEval(sb),scaling,r8,sc8,sh8,b_v,b_d0);
					else if (is_sss)
						EvalRBChebyshevSSS_Lane8_RDer(R, scale_total, r8, cf8, cd8, sc8, sh8, b_v, b_d0);
					else
						EvalRBChebyshevSSSRational_Lane8_RDer(R, scale_total, r8, cf8, cd8, sc8, sh8, b_v, b_d0);
				}

				for (int mi = m_beg; mi < m_end; ++mi) {
					const int mu = sb_mus[mi];
					const int rad_off = radial_begin + mu * block_size;
					const double ct = OuterTypeCoeff(tc, mu);
					const double ot = OuterTypeCoeff(to, mu);
					const double ts = ct * ot;
					const int ct_idx = OuterTypeCoeffIndex(tc, mu);
					const int ot_idx = OuterTypeCoeffIndex(to, mu);

					double dot_der[8] = {}, dot_sl[8] = {}, dot_sh[8] = {};
					for (int xi = 0; xi < R; ++xi) {
						const double c = regression_coeffs[rad_off + xi];
						const int off = xi * 8;
						if (need_grad) {
#pragma omp simd
							for (int lane = 0; lane < 8; ++lane) {
								dot_der[lane] += c * b_d0[off + lane];
								dot_sl[lane] += c * b_d2[off + lane];
								dot_sh[lane] += c * b_d4[off + lane];
							}
						} else {
#pragma omp simd
							for (int lane = 0; lane < 8; ++lane)
								dot_der[lane] += c * b_d0[off + lane];
						}
					}

					double cg8[8] = {};
					double sum_cg_dot = 0.0;
					for (int lane = 0; lane < cnt; ++lane) {
						const double rder = ts * dot_der[lane];
						out_penalty_accumulator += weight * rder * rder;
						if (need_grad) {
							const double cg = 2.0 * weight * rder;
							cg8[lane] = cg;
							sum_cg_dot += cg * dot_der[lane];
							g_slope += cg * ts * dot_sl[lane];
							g_shift += cg * ts * dot_sh[lane];
						}
					}
					if (need_grad) {
						(*out_penalty_grad_accumulator)[ct_idx] += ot * sum_cg_dot;
						(*out_penalty_grad_accumulator)[ot_idx] += ct * sum_cg_dot;
						double* __restrict g_rad = out_penalty_grad_accumulator->data() + rad_off;
						for (int xi = 0; xi < R; ++xi) {
							const int off = xi * 8;
							double acc = 0.0;
							for (int lane = 0; lane < cnt; ++lane)
								acc += cg8[lane] * b_d0[off + lane];
							g_rad[xi] += ts * acc;
						}
					}
				}
			}
			if (need_grad) {
				(*out_penalty_grad_accumulator)[slope_off] += g_slope;
				(*out_penalty_grad_accumulator)[shift_off] += g_shift;
			}
		}
	}
}

// ============================================================================
// 9. Kernel 6: Fused AddTwoLayerGateX2Penalty into AccumulateEFSCombinationGrad
// Eliminates the redundant 2nd full-graph SP pass per config (~12% BFGS speedup!)
// Mathematically identical: SP(s_efs + s_x2, der_w) == SP(s_efs, der_w) + SP(s_x2, 0).
// ============================================================================
void MLMTPR::BeginFusedGateX2Penalty(double coeff, double* loss_acc)
{
	fast_sh_.pending_x2_coeff = coeff;
	fast_sh_.pending_x2_loss = loss_acc;
	fast_sh_.pending_x2_consumed = false;
}

bool MLMTPR::EndFusedGateX2Penalty()
{
	const bool consumed = fast_sh_.pending_x2_consumed;
	fast_sh_.pending_x2_coeff = 0.0;
	fast_sh_.pending_x2_loss = nullptr;
	fast_sh_.pending_x2_consumed = false;
	return consumed;
}

void MLMTPR::ApplyPendingFusedGateX2PenaltyIntoAdjoints(
	const Configuration& cfg,
	const Neighborhoods& neighborhoods,
	std::vector<double>& out_grad_accumulator)
{
	if (fast_sh_.pending_x2_coeff <= 0.0 || fast_sh_.pending_x2_loss == nullptr)
		return;
	if (FastSHDisabledByEnv() || !fast_sh_.caches_built || !fast_sh_.aux
	    || !two_layer_gate_enabled_
	    || OuterUsesAdaptiveRadialCoefficients()
	    || TwoLayerGateEdgeL1Enabled()
	    || HasNonzeroTwoLayerGateEdgeL1Weights()
	    || multi_layer_gate_enabled_
	    || TwoLayerGateUsesCenterGate()
	    || TwoLayerGateSiteMode() != "neighbor"
	    || radial_func_count <= 0)
		return;

	const int atom_count = cfg.size();
	const int C = species_count;
	const int K_mu = radial_func_count;
	if (two_layer_gate_values_.size() != static_cast<size_t>(atom_count) * K_mu
	    || two_layer_gate_adjoints_.size() != static_cast<size_t>(atom_count) * K_mu
	    || static_cast<int>(out_grad_accumulator.size()) < CoeffCount())
		return;

	std::vector<size_t> edge_count_by_type(static_cast<size_t>(C), 0);
	for (int ind = 0; ind < neighborhoods.size(); ++ind) {
		const Neighborhood& nbh = neighborhoods[ind];
		for (int j = 0; j < nbh.count; ++j) {
			const int to = nbh.types[j];
			if (to >= C)
				throw MlipException("Too few species count in the MTP potential!");
			if (to >= 0)
				++edge_count_by_type[static_cast<size_t>(to)];
		}
	}
	int active_type_count = 0;
	for (int t = 0; t < C; ++t)
		if (edge_count_by_type[static_cast<size_t>(t)] > 0)
			++active_type_count;
	if (active_type_count == 0) {
		fast_sh_.pending_x2_consumed = true;
		return;
	}

	const FastSHAux& aux = *fast_sh_.aux;
	const double channel_norm =
		fast_sh_.pending_x2_coeff
		/ (static_cast<double>(active_type_count) * static_cast<double>(K_mu));
	std::vector<double> norm_by_type(static_cast<size_t>(C), 0.0);
	for (int t = 0; t < C; ++t)
		if (edge_count_by_type[static_cast<size_t>(t)] > 0)
			norm_by_type[static_cast<size_t>(t)] =
				channel_norm / static_cast<double>(edge_count_by_type[static_cast<size_t>(t)]);

	const double* __restrict gate_vals = two_layer_gate_values_.data();
	double* __restrict gate_adjs = two_layer_gate_adjoints_.data();
	const double* __restrict add_t = fast_sh_.gate_additive_coeff_t.data();
	double* __restrict grad_out = out_grad_accumulator.data();
	const int add_off = aux.additive_coeff_offset;

	double penalty_acc = 0.0;
	for (int ind = 0; ind < atom_count; ++ind) {
		const Neighborhood& nbh = neighborhoods[ind];
		for (int j = 0; j < nbh.count; ++j) {
			const int to = nbh.types[j];
			if (to < 0 || edge_count_by_type[static_cast<size_t>(to)] == 0)
				continue;
			const double norm = norm_by_type[static_cast<size_t>(to)];
			const int nj = nbh.inds[j];
			const double* __restrict gsig = gate_vals + static_cast<size_t>(nj) * K_mu;
			double* __restrict gadj = gate_adjs + static_cast<size_t>(nj) * K_mu;
			const double* __restrict add_row = add_t + static_cast<size_t>(to) * K_mu;
			double* __restrict g_add_dst = grad_out + add_off + to * K_mu;
			for (int mu = 0; mu < K_mu; ++mu) {
				const double gs = gsig[mu];
				const double ac = add_row[mu];
				const double x = ac * gs;
				penalty_acc += norm * x * x;
				const double x_adj = 2.0 * norm * x;
				g_add_dst[mu] += x_adj * gs;
				gadj[mu] += x_adj * ac;
			}
		}
	}
	*(fast_sh_.pending_x2_loss) += penalty_acc;
	fast_sh_.pending_x2_consumed = true;
}
