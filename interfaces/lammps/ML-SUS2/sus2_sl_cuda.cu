#include "sus2_sl_cuda.h"
#if __has_include("sus2_sl_warp.h")
#include "sus2_sl_warp.h"
#else
#include "../../../src/sus2_sl_warp.h"
#endif

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

namespace LAMMPS_NS {
namespace SUS2SL {

namespace {

constexpr int kMaxL = 4;
constexpr int kMaxL1 = kMaxL + 1;
constexpr int kMaxH = kMaxL1 * kMaxL1; // 25
constexpr int kMaxK = 16;
constexpr int kMaxF = 64;
constexpr int kMaxR = 64;
constexpr int kMaxRank = 8;
constexpr int kConstBufDoubles = 6144; // 48 KB constant-cache weight pool

inline void set_err(char* buf, std::size_t cap, const char* msg) {
  if (!buf || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg ? msg : "unknown CUDA error");
}

inline bool check_cuda(cudaError_t err, const char* where, char* err_buf, std::size_t err_cap) {
  if (err == cudaSuccess) return true;
  if (err_buf && err_cap > 0) {
    std::snprintf(err_buf, err_cap, "CUDA error at %s: %s", where, cudaGetErrorString(err));
  }
  return false;
}

template <typename T>
inline bool cuda_alloc_copy(T** d_ptr, const T* h_src, std::size_t count,
                            std::size_t& bytes_acc, const char* tag,
                            char* err_buf, std::size_t err_cap) {
  *d_ptr = nullptr;
  if (!h_src || count == 0) return true;
  const std::size_t bytes = count * sizeof(T);
  if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(d_ptr), bytes), tag, err_buf, err_cap))
    return false;
  if (!check_cuda(cudaMemcpy(*d_ptr, h_src, bytes, cudaMemcpyHostToDevice), tag, err_buf, err_cap))
    return false;
  bytes_acc += bytes;
  return true;
}

constexpr double kPi = 3.141592653589793238462643383279502884;

// Device-side immutable model descriptor in __constant__ memory (zero arg registers!)
struct DevModel {
  CudaMixPlan mix;
  int C, lmax, L, H, K, F, R, M, nb, S;
  int rb_type, cutoff_type, cutoff_p, scaling_mode, bank_width;
  double rc, rc2, scaling;
  bool gated, mix_basis, mix_tanh, species_readout, gate_readout_enabled, zbl_enabled;
  bool rank_fused_gate, rank_fused_outer, gate_type_all_ones, single_species_static;
  int gate_rank, outer_rank, gate_begin, outer_begin;
  int gate_prod_begin, gate_prod_end, outer_prod_begin, prod_count;
  int Q;
  int scal_size, gate_scal_size;
  int gate_contr_count, outer_contr_count;
  // Constant-buffer offsets (-1 if stored in global memory only)
  int coff_outer_rad, coff_gate_rad, coff_gate_fused, coff_static_fused;
  int coff_outer_rw, coff_gate_rw, coff_mix_in, coff_mix_out;

  const double* scal;
  const double* gate_scal;
  const double* outer_rad_c;
  const double* gate_rad_c;
  const double* gate_fused_rad_c;
  const double* static_fused_rad_c;
  const double* effect_outer_type;
  const double* effect_gate_type;
  const double* effect_gate_add;
  const double* gate_rank_w;
  const double* outer_rank_w;
  const double* mix_inner_c;
  const double* mix_outer_c;
  const double* gate_weights_T;
  const int* gate_nodes;
  const double* gate_readout;
  const double* species_coeffs;
  const double* shift_coeffs;
  const double* linear_coeffs;
  const int* scalar_mapping;
  const std::int16_t* mu_m_to_basic;
  const CudaProd* products;
  const CudaContraction* gate_contr;
  const CudaContraction* outer_contr;
  const CudaZBLConst* zbl_consts;
  const double* zbl_inner;
  const double* zbl_outer;
};

__constant__ DevModel c_dm;
__constant__ double c_wbuf[kConstBufDoubles];

__device__ __forceinline__ const double* cptr_or(int coff, const double* gptr) {
  return (coff >= 0) ? (c_wbuf + coff) : gptr;
}

// Strict IEEE-754 FP64 real solid harmonics (L=3)
__device__ __forceinline__ void eval_real_sh_L3_dev(
    double x, double yv, double z, double y[16]) {
  const double c00 = 0.282094791773878143474039725780386293;
  const double c10 = 0.488602511902919921586384622838347005;
  const double c11 = 0.488602511902919921586384622838347005;
  const double c20 = 0.315391565252520006030893690295712119;
  const double c21 = 1.092548430592079070543385705802683568;
  const double c22 = 0.546274215296039535271692852901341784;
  const double c30 = 0.373176332590115391414395913198996215;
  const double c31 = 0.457045799464465736158020696916808993;
  const double c32 = 1.445305721320277027694690077199016342;
  const double c33 = 0.590043589926643510345610277541033315;

  const double x2 = x * x, y2 = yv * yv, z2 = z * z;
  const double rxy2 = x2 + y2;
  const double c2 = x2 - y2;
  const double s2 = 2.0 * x * yv;
  const double q31 = 4.0 * z2 - rxy2;
  const double c21z = c21 * z;
  const double c31q = c31 * q31;
  const double c32z = c32 * z;

  y[0]  = c00;
  y[1]  = c11 * yv;
  y[2]  = c10 * z;
  y[3]  = c11 * x;
  y[4]  = c22 * s2;
  y[5]  = c21z * yv;
  y[6]  = c20 * (2.0 * z2 - rxy2);
  y[7]  = c21z * x;
  y[8]  = c22 * c2;
  y[9]  = c33 * yv * (3.0 * x2 - y2);
  y[10] = c32z * s2;
  y[11] = c31q * yv;
  y[12] = c30 * z * (2.0 * z2 - 3.0 * rxy2);
  y[13] = c31q * x;
  y[14] = c32z * c2;
  y[15] = c33 * x * (x2 - 3.0 * y2);
}

__device__ __forceinline__ void eval_real_sh_Lmax_dev(
    double x, double yv, double z, int lmax, double y[25]) {
  const double c00 = 0.282094791773878143474039725780386293;
  y[0] = c00;
  if (lmax == 0) return;

  const double c10 = 0.488602511902919921586384622838347005;
  const double c11 = 0.488602511902919921586384622838347005;
  y[1] = c11 * yv;
  y[2] = c10 * z;
  y[3] = c11 * x;
  if (lmax == 1) return;

  const double c20 = 0.315391565252520006030893690295712119;
  const double c21 = 1.092548430592079070543385705802683568;
  const double c22 = 0.546274215296039535271692852901341784;
  const double x2 = x * x, y2 = yv * yv, z2 = z * z;
  const double rxy2 = x2 + y2;
  const double c2 = x2 - y2;
  const double s2 = 2.0 * x * yv;
  const double c21z = c21 * z;
  y[4] = c22 * s2;
  y[5] = c21z * yv;
  y[6] = c20 * (2.0 * z2 - rxy2);
  y[7] = c21z * x;
  y[8] = c22 * c2;
  if (lmax == 2) return;

  const double c30 = 0.373176332590115391414395913198996215;
  const double c31 = 0.457045799464465736158020696916808993;
  const double c32 = 1.445305721320277027694690077199016342;
  const double c33 = 0.590043589926643510345610277541033315;
  const double q31 = 4.0 * z2 - rxy2;
  const double c31q = c31 * q31;
  const double c32z = c32 * z;
  const double C3 = x * (x2 - 3.0 * y2);
  const double S3 = yv * (3.0 * x2 - y2);
  y[9]  = c33 * S3;
  y[10] = c32z * s2;
  y[11] = c31q * yv;
  y[12] = c30 * z * (2.0 * z2 - 3.0 * rxy2);
  y[13] = c31q * x;
  y[14] = c32z * c2;
  y[15] = c33 * C3;
  if (lmax == 3) return;

  const double c40 = 0.105785546915204303802764897167644860;
  const double c41 = 0.669046543557289179545861731572512849;
  const double c42 = 0.473087347878780009046340535443568178;
  const double c43 = 1.770130769779930531036830832623099945;
  const double c44 = 0.625835735449176134329444042371642934;
  const double C4 = c2 * c2 - s2 * s2;
  const double S4 = 2.0 * c2 * s2;
  const double q41 = z * (4.0 * z2 - 3.0 * rxy2);
  const double q42 = 6.0 * z2 - rxy2;
  y[16] = c44 * S4;
  y[17] = c43 * z * S3;
  y[18] = c42 * s2 * q42;
  y[19] = c41 * yv * q41;
  y[20] = c40 * (8.0 * z2 * z2 - 24.0 * z2 * rxy2 + 3.0 * rxy2 * rxy2);
  y[21] = c41 * x * q41;
  y[22] = c42 * c2 * q42;
  y[23] = c43 * z * C3;
  y[24] = c44 * C4;
}

// Register-only Euler-identity adjoint VJP for L=3 (recomputes y on-the-fly to save 32 live regs!)
__device__ __forceinline__ void backprop_real_sh_L3_no_y_dev(
    double x, double yv, double z, double ir, double dE_dr,
    const double ya[16],
    double& gx, double& gy, double& gz) {
  const double c10 = 0.488602511902919921586384622838347005;
  const double c11 = 0.488602511902919921586384622838347005;
  const double c20 = 0.315391565252520006030893690295712119;
  const double c21 = 1.092548430592079070543385705802683568;
  const double c22 = 0.546274215296039535271692852901341784;
  const double c30 = 0.373176332590115391414395913198996215;
  const double c31 = 0.457045799464465736158020696916808993;
  const double c32 = 1.445305721320277027694690077199016342;
  const double c33 = 0.590043589926643510345610277541033315;

  const double x2 = x * x, y2 = yv * yv, z2 = z * z;
  const double rxy2 = x2 + y2;
  const double c2 = x2 - y2;
  const double s2 = 2.0 * x * yv;
  const double xy = x * yv, xz = x * z, yz = yv * z;
  const double q31 = 4.0 * z2 - rxy2;

  const double a1 = ya[1],  a2 = ya[2],  a3 = ya[3];
  const double a4 = ya[4],  a5 = ya[5],  a6 = ya[6],  a7 = ya[7],  a8 = ya[8];
  const double a9 = ya[9],  a10 = ya[10], a11 = ya[11], a12 = ya[12];
  const double a13 = ya[13], a14 = ya[14], a15 = ya[15];

  const double dot1 = a1 * (c11 * yv) + a2 * (c10 * z) + a3 * (c11 * x);
  const double dot2 = a4 * (c22 * s2) + a5 * (c21 * yz) + a6 * (c20 * (2.0 * z2 - rxy2))
                    + a7 * (c21 * xz) + a8 * (c22 * c2);
  const double dot3 = a9 * (c33 * yv * (3.0 * x2 - y2)) + a10 * (c32 * z * s2)
                    + a11 * (c31 * q31 * yv) + a12 * (c30 * z * (2.0 * z2 - 3.0 * rxy2))
                    + a13 * (c31 * q31 * x) + a14 * (c32 * z * c2)
                    + a15 * (c33 * x * (x2 - 3.0 * y2));
  const double y_dot = dot1 + 2.0 * dot2 + 3.0 * dot3;

  const double gx_u = c11 * a3
                    + c21 * z * a7
                    + (2.0 * c22) * (x * a8 + yv * a4)
                    - (2.0 * c20) * x * a6
                    - (6.0 * c30) * xz * a12
                    + c31 * ((q31 - 2.0 * x2) * a13 - 2.0 * xy * a11)
                    + (2.0 * c32) * (xz * a14 + yz * a10)
                    + (3.0 * c33) * (c2 * a15 + s2 * a9);

  const double gy_u = c11 * a1
                    + c21 * z * a5
                    + (2.0 * c22) * (x * a4 - yv * a8)
                    - (2.0 * c20) * yv * a6
                    - (6.0 * c30) * yz * a12
                    + c31 * (-2.0 * xy * a13 + (q31 - 2.0 * y2) * a11)
                    + (2.0 * c32) * (xz * a10 - yz * a14)
                    + (3.0 * c33) * (c2 * a9 - s2 * a15);

  const double gz_u = c10 * a2
                    + c21 * (x * a7 + yv * a5)
                    + (4.0 * c20) * z * a6
                    + c30 * (6.0 * z2 - 3.0 * rxy2) * a12
                    + (8.0 * c31) * (xz * a13 + yz * a11)
                    + c32 * (c2 * a14 + s2 * a10);

  const double rad = dE_dr - ir * y_dot;
  gx = rad * x + ir * gx_u;
  gy = rad * yv + ir * gy_u;
  gz = rad * z + ir * gz_u;
}

__device__ __forceinline__ void backprop_real_sh_Lmax_dev(
    double x, double yv, double z, double ir, int lmax, double dE_dr,
    const double y[25], const double ya[25],
    double& gx, double& gy, double& gz) {
  if (lmax == 0) {
    gx = dE_dr * x; gy = dE_dr * yv; gz = dE_dr * z;
    return;
  }
  const double c10 = 0.488602511902919921586384622838347005;
  const double c11 = 0.488602511902919921586384622838347005;
  double y_dot = ya[1] * y[1] + ya[2] * y[2] + ya[3] * y[3];
  double gx_u = c11 * ya[3];
  double gy_u = c11 * ya[1];
  double gz_u = c10 * ya[2];

  if (lmax >= 2) {
    const double c20 = 0.315391565252520006030893690295712119;
    const double c21 = 1.092548430592079070543385705802683568;
    const double c22 = 0.546274215296039535271692852901341784;
    const double dot2 = ya[4] * y[4] + ya[5] * y[5] + ya[6] * y[6] + ya[7] * y[7] + ya[8] * y[8];
    y_dot += 2.0 * dot2;
    gx_u += c21 * z * ya[7] + (2.0 * c22) * (x * ya[8] + yv * ya[4]) - (2.0 * c20) * x * ya[6];
    gy_u += c21 * z * ya[5] + (2.0 * c22) * (x * ya[4] - yv * ya[8]) - (2.0 * c20) * yv * ya[6];
    gz_u += c21 * (x * ya[7] + yv * ya[5]) + (4.0 * c20) * z * ya[6];
  }
  if (lmax >= 3) {
    const double c30 = 0.373176332590115391414395913198996215;
    const double c31 = 0.457045799464465736158020696916808993;
    const double c32 = 1.445305721320277027694690077199016342;
    const double c33 = 0.590043589926643510345610277541033315;
    const double x2 = x * x, y2 = yv * yv, z2 = z * z;
    const double rxy2 = x2 + y2, c2 = x2 - y2, s2 = 2.0 * x * yv;
    const double xy = x * yv, xz = x * z, yz = yv * z;
    const double q31 = 4.0 * z2 - rxy2;
    const double dot3 = ya[9] * y[9] + ya[10] * y[10] + ya[11] * y[11] + ya[12] * y[12]
                      + ya[13] * y[13] + ya[14] * y[14] + ya[15] * y[15];
    y_dot += 3.0 * dot3;
    gx_u += -(6.0 * c30) * xz * ya[12]
            + c31 * ((q31 - 2.0 * x2) * ya[13] - 2.0 * xy * ya[11])
            + (2.0 * c32) * (xz * ya[14] + yz * ya[10])
            + (3.0 * c33) * (c2 * ya[15] + s2 * ya[9]);
    gy_u += -(6.0 * c30) * yz * ya[12]
            + c31 * (-2.0 * xy * ya[13] + (q31 - 2.0 * y2) * ya[11])
            + (2.0 * c32) * (xz * ya[10] - yz * ya[14])
            + (3.0 * c33) * (c2 * ya[9] - s2 * ya[15]);
    gz_u += c30 * (6.0 * z2 - 3.0 * rxy2) * ya[12]
          + (8.0 * c31) * (xz * ya[13] + yz * ya[11])
          + c32 * (c2 * ya[14] + s2 * ya[10]);

    if (lmax >= 4) {
      const double c40 = 0.105785546915204303802764897167644860;
      const double c41 = 0.669046543557289179545861731572512849;
      const double c42 = 0.473087347878780009046340535443568178;
      const double c43 = 1.770130769779930531036830832623099945;
      const double c44 = 0.625835735449176134329444042371642934;
      const double C3 = x * (x2 - 3.0 * y2);
      const double S3 = yv * (3.0 * x2 - y2);
      const double q41 = z * (4.0 * z2 - 3.0 * rxy2);
      const double q42 = 6.0 * z2 - rxy2;
      const double a16 = ya[16], a17 = ya[17], a18 = ya[18], a19 = ya[19];
      const double a20 = ya[20], a21 = ya[21], a22 = ya[22], a23 = ya[23], a24 = ya[24];
      const double dot4 = a16 * y[16] + a17 * y[17] + a18 * y[18] + a19 * y[19]
                        + a20 * y[20] + a21 * y[21] + a22 * y[22] + a23 * y[23] + a24 * y[24];
      y_dot += 4.0 * dot4;
      gx_u += (12.0 * c40) * x * (rxy2 - 4.0 * z2) * a20
            + c41 * ((q41 - 6.0 * x2 * z) * a21 - 6.0 * xy * z * a19)
            + c42 * (2.0 * x * (q42 - c2) * a22 + (2.0 * yv * q42 - 2.0 * x * s2) * a18)
            + (3.0 * c43) * z * (c2 * a23 + s2 * a17)
            + (4.0 * c44) * (C3 * a24 + S3 * a16);
      gy_u += (12.0 * c40) * yv * (rxy2 - 4.0 * z2) * a20
            + c41 * (-6.0 * xy * z * a21 + (q41 - 6.0 * y2 * z) * a19)
            + c42 * (-2.0 * yv * (q42 + c2) * a22 + (2.0 * x * q42 - 2.0 * yv * s2) * a18)
            + (3.0 * c43) * z * (-s2 * a23 + c2 * a17)
            + (4.0 * c44) * (-S3 * a24 + C3 * a16);
      gz_u += (16.0 * c40) * z * (2.0 * z2 - 3.0 * rxy2) * a20
            + (3.0 * c41) * (4.0 * z2 - rxy2) * (x * a21 + yv * a19)
            + (12.0 * c42) * z * (c2 * a22 + s2 * a18)
            + c43 * (C3 * a23 + S3 * a17);
    }
  }
  const double rad = dE_dr - ir * y_dot;
  gx = rad * x + ir * gx_u;
  gy = rad * yv + ir * gy_u;
  gz = rad * z + ir * gz_u;
}

__device__ __forceinline__ void eval_cutoff_dev(
    double r, double rc, int cutoff_type, int cutoff_p,
    double& cf, double& cd) {
  if (cutoff_type == 0) {
    const double dr = r - rc;
    cf = dr * dr;
    cd = 2.0 * dr;
  } else {
    const double x = r / rc;
    const double omx = 1.0 - x;
    double poly = 0.0;
    for (int k = cutoff_p - 1; k >= 0; --k) {
      poly = poly * x + 0.5 * static_cast<double>((k + 1) * (k + 2));
    }
    cf = omx * omx * omx * poly;
    double xp1 = 1.0;
    if (cutoff_p > 1) {
      double base = x;
      int e = cutoff_p - 1;
      while (e > 0) {
        if (e & 1) xp1 *= base;
        e >>= 1;
        if (e > 0) base *= base;
      }
    }
    const double p = static_cast<double>(cutoff_p);
    cd = -0.5 * p * (p + 1.0) * (p + 2.0) * xp1 * omx * omx / rc;
  }
}

// Compute Chebyshev basis from precomputed (ksi, slope) — ZERO tanh()!
template <bool NEED_D>
__device__ __forceinline__ void eval_cheb_from_ksi_dev(
    double r, double ksi, double slope, double rc, double scaling, int R,
    int cutoff_type, int cutoff_p,
    double* rb, double* dr) {
  const double mult = NEED_D ? ((1.0 - ksi * ksi) * slope * 0.5) : 0.0;
  double cf = 0.0, cd = 0.0;
  eval_cutoff_dev(r, rc, cutoff_type, cutoff_p, cf, cd);

  double vp2 = scaling * cf;
  double dp2 = NEED_D ? (scaling * cd) : 0.0;
  rb[0] = vp2;
  if (NEED_D) dr[0] = dp2;
  if (R <= 1) return;

  double vp1 = scaling * (ksi * cf);
  double dp1 = NEED_D ? (scaling * (mult * cf + ksi * cd)) : 0.0;
  rb[1] = vp1;
  if (NEED_D) dr[1] = dp1;

  for (int b = 2; b < R; ++b) {
    const double vcur = 2.0 * ksi * vp1 - vp2;
    rb[b] = vcur;
    if (NEED_D) {
      const double dcur = 2.0 * (mult * vp1 + ksi * dp1) - dp2;
      dr[b] = dcur;
      dp2 = dp1;
      dp1 = dcur;
    }
    vp2 = vp1;
    vp1 = vcur;
  }
}

template <bool NEED_D, bool CHANNEL_WARP = false>
__device__ __forceinline__ void eval_cheb_dev(
    double r, double slope, double shift, double rc, double scaling, int R,
    int rb_type, int cutoff_type, int cutoff_p,
    double* rb, double* dr, int channel=0) {
  const double x = slope * (r - shift) * 0.5;
  double ksi, der = 0.0;
  if (CHANNEL_WARP && rb_type==2) {
    const auto eta=sus2_sl_warp::channel_eta(channel,c_dm.K);
    const auto w=sus2_sl_warp::evaluate<NEED_D?1:0>(x,eta);
    ksi=w.x;
    if (NEED_D) der=w.first;
  } else if (rb_type == 0) {
    ksi = tanh(x);
    if (NEED_D) der = 1.0 - ksi * ksi;
  } else {
    const double inv = 1.0 / sqrt(1.0 + x * x);
    ksi = x * inv;
    if (NEED_D) der = inv * inv * inv;
  }
  const double mult = NEED_D ? (der * slope * 0.5) : 0.0;
  double cf = 0.0, cd = 0.0;
  eval_cutoff_dev(r, rc, cutoff_type, cutoff_p, cf, cd);

  double vp2 = scaling * cf;
  double dp2 = NEED_D ? (scaling * cd) : 0.0;
  rb[0] = vp2;
  if (NEED_D) dr[0] = dp2;
  if (R <= 1) return;

  double vp1 = scaling * (ksi * cf);
  double dp1 = NEED_D ? (scaling * (mult * cf + ksi * cd)) : 0.0;
  rb[1] = vp1;
  if (NEED_D) dr[1] = dp1;

  for (int b = 2; b < R; ++b) {
    const double vcur = 2.0 * ksi * vp1 - vp2;
    rb[b] = vcur;
    if (NEED_D) {
      const double dcur = 2.0 * (mult * vp1 + ksi * dp1) - dp2;
      dr[b] = dcur;
      dp2 = dp1;
      dp1 = dcur;
    }
    vp2 = vp1;
    vp1 = vcur;
  }
}

__device__ __forceinline__ double rad_dot_dev(int R, const double* __restrict__ crow, const double* __restrict__ rb) {
  double s = 0.0;
  if (R == 8) {
    s = crow[0]*rb[0] + crow[1]*rb[1] + crow[2]*rb[2] + crow[3]*rb[3]
      + crow[4]*rb[4] + crow[5]*rb[5] + crow[6]*rb[6] + crow[7]*rb[7];
  } else if (R == 10) {
    s = crow[0]*rb[0] + crow[1]*rb[1] + crow[2]*rb[2] + crow[3]*rb[3] + crow[4]*rb[4]
      + crow[5]*rb[5] + crow[6]*rb[6] + crow[7]*rb[7] + crow[8]*rb[8] + crow[9]*rb[9];
  } else {
    for (int b = 0; b < R; ++b) s += crow[b] * rb[b];
  }
  return s;
}

__device__ __forceinline__ void load_scale_dev(
    const double* __restrict__ scale_ptr, int scale_sz, int C,
    int sb, int ti, int tj, double& slope, double& shift) {
  const int C2 = C * C;
  const int idx = 2 * sb * C2 + ti * C + tj;
  slope = (idx < scale_sz) ? scale_ptr[idx] : 1.0;
  shift = (idx + C2 < scale_sz) ? scale_ptr[idx + C2] : 0.0;
}

template <int G>
__device__ __forceinline__ double subwarp_sum(double v) {
  #pragma unroll
  for (int off = G >> 1; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off, G);
  }
  return v;
}

__device__ __forceinline__ double warp_sum(double v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

// Accumulate wa[0..RANK_C-1] into m_loc[RANK_C*16] computing SH on-the-fly (saves 32 live regs!)
template <int RANK_C>
__device__ __forceinline__ void accum_l3_rank_on_the_fly(
    double x, double yv, double z,
    const double wa0[RANK_C],
    const double wa1[RANK_C],
    const double wa2[RANK_C],
    const double wa3[RANK_C],
    double m_loc[RANK_C * 16]) {
  const double c00 = 0.282094791773878143474039725780386293;
  const double c10 = 0.488602511902919921586384622838347005;
  const double c11 = 0.488602511902919921586384622838347005;
  const double c20 = 0.315391565252520006030893690295712119;
  const double c21 = 1.092548430592079070543385705802683568;
  const double c22 = 0.546274215296039535271692852901341784;
  const double c30 = 0.373176332590115391414395913198996215;
  const double c31 = 0.457045799464465736158020696916808993;
  const double c32 = 1.445305721320277027694690077199016342;
  const double c33 = 0.590043589926643510345610277541033315;

  const double x2 = x * x, y2 = yv * yv, z2 = z * z;
  const double rxy2 = x2 + y2;
  const double c2 = x2 - y2;
  const double s2 = 2.0 * x * yv;

  // l = 0
  #pragma unroll
  for (int a = 0; a < RANK_C; ++a) {
    m_loc[RANK_C * 15 + (RANK_C - 1 - a)] += wa0[a] * c00;
  }
  // l = 1
  {
    const double y1 = c11 * yv, y2v = c10 * z, y3 = c11 * x;
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const int off = RANK_C * 12 + (RANK_C - 1 - a) * 3;
      const double w = wa1[a];
      m_loc[off + 0] += w * y1;
      m_loc[off + 1] += w * y2v;
      m_loc[off + 2] += w * y3;
    }
  }
  // l = 2
  {
    const double c21z = c21 * z;
    const double y4 = c22 * s2, y5 = c21z * yv, y6 = c20 * (2.0 * z2 - rxy2), y7 = c21z * x, y8 = c22 * c2;
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const int off = RANK_C * 7 + (RANK_C - 1 - a) * 5;
      const double w = wa2[a];
      m_loc[off + 0] += w * y4;
      m_loc[off + 1] += w * y5;
      m_loc[off + 2] += w * y6;
      m_loc[off + 3] += w * y7;
      m_loc[off + 4] += w * y8;
    }
  }
  // l = 3
  {
    const double q31 = c31 * (4.0 * z2 - rxy2);
    const double c32z = c32 * z;
    const double y9  = c33 * yv * (3.0 * x2 - y2);
    const double y10 = c32z * s2;
    const double y11 = q31 * yv;
    const double y12 = c30 * z * (2.0 * z2 - 3.0 * rxy2);
    const double y13 = q31 * x;
    const double y14 = c32z * c2;
    const double y15 = c33 * x * (x2 - 3.0 * y2);
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const int off = (RANK_C - 1 - a) * 7;
      const double w = wa3[a];
      m_loc[off + 0] += w * y9;
      m_loc[off + 1] += w * y10;
      m_loc[off + 2] += w * y11;
      m_loc[off + 3] += w * y12;
      m_loc[off + 4] += w * y13;
      m_loc[off + 5] += w * y14;
      m_loc[off + 6] += w * y15;
    }
  }
}

// =========================================================================
// WARP-COMPACTING ACTIVE EDGE GEOMETRY + KSI CACHE KERNEL
// Eliminates skin warp divergence + redundant sqrt/1/r/tanh across passes!
// ksi_mode: 0 = none, 1 = single ksi (scaling_mode==0), 2 = K ksi's (scaling_mode==2)
// =========================================================================

template <int KSI_MODE>
__global__ void __launch_bounds__(128, 8) k_build_active_edges(
    int nlocal, std::size_t edge_stride,
    const double* __restrict__ d_x,
    const int* __restrict__ d_type,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_col_idx,
    int* __restrict__ d_act_end,
    int* __restrict__ d_act_j,
    int* __restrict__ d_act_tj,
    double* __restrict__ d_act_dx,
    double* __restrict__ d_act_dy,
    double* __restrict__ d_act_dz,
    double* __restrict__ d_act_r,
    double* __restrict__ d_act_ksi,
    double* __restrict__ d_act_slope,
    double* __restrict__ d_ev_scalar) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * 4 + warp_in_blk;
  const bool valid = (i < nlocal);

  double xi = 0.0, yi = 0.0, zi = 0.0;
  int ti = 0, e_beg = 0, e_end = 0;
  if (valid) {
    xi = d_x[3 * i + 0]; yi = d_x[3 * i + 1]; zi = d_x[3 * i + 2];
    ti = d_type[i];
    e_beg = d_row_ptr[i]; e_end = d_row_ptr[i + 1];
  }

  const double rc = c_dm.rc, rc2 = c_dm.rc2;
  const int C = c_dm.C, K = c_dm.K;
  const double* __restrict__ scal = c_dm.scal;
  const int scal_sz = c_dm.scal_size;

  int out_pos = e_beg;
  bool bad_edge = false;

  for (int e_base = e_beg; e_base < e_end; e_base += 32) {
    const int e = e_base + lane;
    bool active = false;
    int j = 0, tj = 0;
    double dx = 0.0, dy = 0.0, dz = 0.0, r = 0.0;
    if (e < e_end) {
      j = d_col_idx[e];
      dx = d_x[3 * j + 0] - xi;
      dy = d_x[3 * j + 1] - yi;
      dz = d_x[3 * j + 2] - zi;
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < rc2) {
        if (!(r2 > 0.0)) {
          bad_edge = true;
        } else {
          r = sqrt(r2);
          if (r < rc) {
            active = true;
            tj = d_type[j];
          }
        }
      } else if (!isfinite(r2)) {
        bad_edge = true;
      }
    }
    const unsigned mask = __ballot_sync(0xffffffffu, active);
    const int rank_in_warp = __popc(mask & ((1u << lane) - 1u));
    if (active) {
      const int dst = out_pos + rank_in_warp;
      d_act_j[dst]  = j;
      d_act_tj[dst] = tj;
      d_act_dx[dst] = dx;
      d_act_dy[dst] = dy;
      d_act_dz[dst] = dz;
      d_act_r[dst]  = r;
      if (KSI_MODE == 1) {
        double slope, shift;
        load_scale_dev(scal, scal_sz, C, 0, ti, tj, slope, shift);
        d_act_ksi[dst] = tanh(slope * (r - shift) * 0.5);
        d_act_slope[dst] = slope;
      } else if (KSI_MODE == 2) {
        for (int k = 0; k < K; ++k) {
          double slope, shift;
          load_scale_dev(scal, scal_sz, C, k, ti, tj, slope, shift);
          d_act_ksi[static_cast<std::size_t>(k) * edge_stride + dst] = tanh(slope * (r - shift) * 0.5);
        }
      }
    }
    out_pos += __popc(mask);
  }

  if (bad_edge) atomicAdd(&d_ev_scalar[7], 1.0);
  if (lane == 0 && valid) d_act_end[i] = out_pos;
}

// =========================================================================
// Helper Kernels: source signal, 1-rank ghost sync, force fold
// =========================================================================

__global__ void k_eval_source_signal(
    int nall, int F,
    const int* __restrict__ d_type,
    const double* __restrict__ d_gate,
    const double* __restrict__ d_outer_type,
    const double* __restrict__ d_gate_add,
    double* __restrict__ d_source_signal) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(nall) * static_cast<std::size_t>(F);
  if (tid >= total) return;
  const int j = static_cast<int>(tid / F);
  const int mu = static_cast<int>(tid - static_cast<std::size_t>(j) * F);
  const std::size_t toff = static_cast<std::size_t>(d_type[j]) * F + mu;
  d_source_signal[tid] = d_outer_type[toff] + d_gate_add[toff] * d_gate[tid];
}

__global__ void k_ghost_forward_gate(
    int nlocal, int nghost, int F,
    const int* __restrict__ d_ghost_src,
    double* __restrict__ d_gate) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(nghost) * static_cast<std::size_t>(F);
  if (tid >= total) return;
  const int g = static_cast<int>(tid / F);
  const int mu = static_cast<int>(tid - static_cast<std::size_t>(g) * F);
  const int src = d_ghost_src[g];
  d_gate[static_cast<std::size_t>(nlocal + g) * F + mu] = d_gate[static_cast<std::size_t>(src) * F + mu];
}

__global__ void k_ghost_reverse_gate(
    int nlocal, int nghost, int F,
    const int* __restrict__ d_ghost_src,
    double* __restrict__ d_gate_adj) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(nghost) * static_cast<std::size_t>(F);
  if (tid >= total) return;
  const int g = static_cast<int>(tid / F);
  const int mu = static_cast<int>(tid - static_cast<std::size_t>(g) * F);
  const int src = d_ghost_src[g];
  const double v = d_gate_adj[static_cast<std::size_t>(nlocal + g) * F + mu];
  if (v != 0.0) atomicAdd(&d_gate_adj[static_cast<std::size_t>(src) * F + mu], v);
}

__global__ void k_add_owned_gate_adj(
    int nlocal, int F,
    const double* __restrict__ d_delta,
    double* __restrict__ d_gate_adj) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(nlocal) * static_cast<std::size_t>(F);
  if (tid >= total) return;
  d_gate_adj[tid] += d_delta[tid];
}

__global__ void k_fold_ghost_forces(
    int nlocal, int nghost,
    const int* __restrict__ d_ghost_src,
    double* __restrict__ d_f) {
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= nghost) return;
  const int src = d_ghost_src[g];
  const std::size_t goff = static_cast<std::size_t>(nlocal + g) * 3;
  const std::size_t soff = static_cast<std::size_t>(src) * 3;
  atomicAdd(&d_f[soff + 0], d_f[goff + 0]);
  atomicAdd(&d_f[soff + 1], d_f[goff + 1]);
  atomicAdd(&d_f[soff + 2], d_f[goff + 2]);
}

// =========================================================================
// V2 FAST SPECIALIZED KERNELS (using compacted active edges + precomputed ksi
// + __constant__ weights + on-the-fly Chebyshev/SH for ZERO spills & 2x occupancy!)
// =========================================================================

// 1. Static L=3 Forward (static_c: RANK_C=2, R_STATIC=10, ZERO tanh when KSI_MODE==2!)
template <int G, int RANK_C, int R_STATIC, bool USE_KSI>
__global__ void __launch_bounds__(128, 2) k_static_l3_forward_v2(
    int nlocal, std::size_t N_stride, std::size_t edge_stride,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_act_end,
    const double* __restrict__ d_act_dx,
    const double* __restrict__ d_act_dy,
    const double* __restrict__ d_act_dz,
    const double* __restrict__ d_act_r,
    const double* __restrict__ d_act_ksi,
    double* __restrict__ d_moments) {
  constexpr int ATOMS_PER_BLK = 128 / G;
  const int atom_in_blk = threadIdx.x / G;
  const int lane = threadIdx.x & (G - 1);
  const int i = blockIdx.x * ATOMS_PER_BLK + atom_in_blk;
  const bool valid = (i < nlocal);

  const int e_beg = valid ? d_row_ptr[i] : 0;
  const int e_end = valid ? d_act_end[i] : 0;

  double m_loc[RANK_C * 16];
  #pragma unroll
  for (int b = 0; b < RANK_C * 16; ++b) m_loc[b] = 0.0;

  const int K = c_dm.K;
  const int R = (R_STATIC > 0) ? R_STATIC : c_dm.R;
  const double rc = c_dm.rc, sc_val = c_dm.scaling;
  const double* __restrict__ sf_c = cptr_or(c_dm.coff_static_fused, c_dm.static_fused_rad_c);
  const double* __restrict__ scal = c_dm.scal;
  const int scal_sz = c_dm.scal_size;
  const int smode = c_dm.scaling_mode;

  for (int e = e_beg + lane; e < e_end; e += G) {
    const double dx = d_act_dx[e];
    const double dy = d_act_dy[e];
    const double dz = d_act_dz[e];
    const double r = d_act_r[e];
    const double ir = 1.0 / r;

    double wa0[RANK_C], wa1[RANK_C], wa2[RANK_C], wa3[RANK_C];
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      wa0[a] = 0.0; wa1[a] = 0.0; wa2[a] = 0.0; wa3[a] = 0.0;
    }

    double cf = 0.0, cd = 0.0;
    eval_cutoff_dev(r, rc, c_dm.cutoff_type, c_dm.cutoff_p, cf, cd);
    const double v0_base = sc_val * cf;

    if constexpr (USE_KSI) {
      for (int k = 0; k < K; ++k) {
        const double ksi = d_act_ksi[static_cast<std::size_t>(k) * edge_stride + e];
        const double* __restrict__ bk = sf_c + static_cast<std::size_t>(k) * (4 * RANK_C * R);
        double vp2 = v0_base;
        double vp1 = sc_val * (ksi * cf);
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          wa0[a] += bk[(0 * RANK_C + a) * R + 0] * vp2;
          wa1[a] += bk[(1 * RANK_C + a) * R + 0] * vp2;
          wa2[a] += bk[(2 * RANK_C + a) * R + 0] * vp2;
          wa3[a] += bk[(3 * RANK_C + a) * R + 0] * vp2;
          if (R > 1) {
            wa0[a] += bk[(0 * RANK_C + a) * R + 1] * vp1;
            wa1[a] += bk[(1 * RANK_C + a) * R + 1] * vp1;
            wa2[a] += bk[(2 * RANK_C + a) * R + 1] * vp1;
            wa3[a] += bk[(3 * RANK_C + a) * R + 1] * vp1;
          }
        }
        for (int b = 2; b < R; ++b) {
          const double vcur = 2.0 * ksi * vp1 - vp2;
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) {
            wa0[a] += bk[(0 * RANK_C + a) * R + b] * vcur;
            wa1[a] += bk[(1 * RANK_C + a) * R + b] * vcur;
            wa2[a] += bk[(2 * RANK_C + a) * R + b] * vcur;
            wa3[a] += bk[(3 * RANK_C + a) * R + b] * vcur;
          }
          vp2 = vp1;
          vp1 = vcur;
        }
      }
    } else if (smode == 2) {
      for (int k = 0; k < K; ++k) {
        double slope, shift;
        load_scale_dev(scal, scal_sz, 1, k, 0, 0, slope, shift);
        const double x = slope * (r - shift) * 0.5;
        const double ksi = (c_dm.rb_type == 0) ? tanh(x) : (x / sqrt(1.0 + x * x));
        const double* __restrict__ bk = sf_c + static_cast<std::size_t>(k) * (4 * RANK_C * R);
        double vp2 = v0_base;
        double vp1 = sc_val * (ksi * cf);
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          wa0[a] += bk[(0 * RANK_C + a) * R + 0] * vp2;
          wa1[a] += bk[(1 * RANK_C + a) * R + 0] * vp2;
          wa2[a] += bk[(2 * RANK_C + a) * R + 0] * vp2;
          wa3[a] += bk[(3 * RANK_C + a) * R + 0] * vp2;
          if (R > 1) {
            wa0[a] += bk[(0 * RANK_C + a) * R + 1] * vp1;
            wa1[a] += bk[(1 * RANK_C + a) * R + 1] * vp1;
            wa2[a] += bk[(2 * RANK_C + a) * R + 1] * vp1;
            wa3[a] += bk[(3 * RANK_C + a) * R + 1] * vp1;
          }
        }
        for (int b = 2; b < R; ++b) {
          const double vcur = 2.0 * ksi * vp1 - vp2;
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) {
            wa0[a] += bk[(0 * RANK_C + a) * R + b] * vcur;
            wa1[a] += bk[(1 * RANK_C + a) * R + b] * vcur;
            wa2[a] += bk[(2 * RANK_C + a) * R + b] * vcur;
            wa3[a] += bk[(3 * RANK_C + a) * R + b] * vcur;
          }
          vp2 = vp1;
          vp1 = vcur;
        }
      }
    } else {
      double rb[R_STATIC > 0 ? R_STATIC : kMaxR];
      if (smode == 0) {
        double slope, shift;
        load_scale_dev(scal, scal_sz, 1, 0, 0, 0, slope, shift);
        eval_cheb_dev<false>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
        for (int k = 0; k < K; ++k) {
          const double* __restrict__ bk = sf_c + static_cast<std::size_t>(k) * (4 * RANK_C * R);
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) {
            wa0[a] += rad_dot_dev(R, bk + (0 * RANK_C + a) * R, rb);
            wa1[a] += rad_dot_dev(R, bk + (1 * RANK_C + a) * R, rb);
            wa2[a] += rad_dot_dev(R, bk + (2 * RANK_C + a) * R, rb);
            wa3[a] += rad_dot_dev(R, bk + (3 * RANK_C + a) * R, rb);
          }
        }
      } else {
        for (int k = 0; k < K; ++k) {
          const double* __restrict__ bk = sf_c + static_cast<std::size_t>(k) * (4 * RANK_C * R);
          for (int l = 0; l < 4; ++l) {
            const int sb = (smode == 1) ? l : (k * 4 + l);
            double slope, shift;
            load_scale_dev(scal, scal_sz, 1, sb, 0, 0, slope, shift);
            eval_cheb_dev<false>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
            #pragma unroll
            for (int a = 0; a < RANK_C; ++a) {
              const double v = rad_dot_dev(R, bk + (l * RANK_C + a) * R, rb);
              if (l == 0) wa0[a] += v; else if (l == 1) wa1[a] += v; else if (l == 2) wa2[a] += v; else wa3[a] += v;
            }
          }
        }
      }
    }

    accum_l3_rank_on_the_fly<RANK_C>(dx * ir, dy * ir, dz * ir, wa0, wa1, wa2, wa3, m_loc);
  }

  const int begin = c_dm.outer_begin;
  #pragma unroll
  for (int b = 0; b < RANK_C * 16; ++b) {
    const double sum = subwarp_sum<G>(m_loc[b]);
    if (lane == 0 && valid) {
      d_moments[static_cast<std::size_t>(begin + b) * N_stride + i] = sum;
    }
  }
}

// 2. Static L=3 Reverse (on-the-fly Chebyshev dot -> <= 128 regs, 50%+ occupancy, ZERO tanh!)
template <int G, int RANK_C, int R_STATIC, bool USE_KSI>
__global__ void __launch_bounds__(128, 2) k_static_l3_reverse_v2(
    int nlocal, std::size_t N_stride, std::size_t edge_stride,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_act_end,
    const int* __restrict__ d_act_j,
    const double* __restrict__ d_act_dx,
    const double* __restrict__ d_act_dy,
    const double* __restrict__ d_act_dz,
    const double* __restrict__ d_act_r,
    const double* __restrict__ d_act_ksi,
    const double* __restrict__ d_adj,
    double* __restrict__ d_f,
    double* __restrict__ d_ev_scalar) {
  constexpr int ATOMS_PER_BLK = 128 / G;
  constexpr int OUT_C = RANK_C * 16;
  __shared__ double smem_adj[ATOMS_PER_BLK][OUT_C];
  __shared__ double smem_vir[4][6];

  const int atom_in_blk = threadIdx.x / G;
  const int lane = threadIdx.x & (G - 1);
  const int i = blockIdx.x * ATOMS_PER_BLK + atom_in_blk;
  const bool valid = (i < nlocal);

  const int begin = c_dm.outer_begin;
  constexpr int total_adj = ATOMS_PER_BLK * OUT_C;
  for (int idx = threadIdx.x; idx < total_adj; idx += 128) {
    const int a = idx & (ATOMS_PER_BLK - 1);
    const int b = idx / ATOMS_PER_BLK;
    const int gi = blockIdx.x * ATOMS_PER_BLK + a;
    smem_adj[a][b] = (gi < nlocal) ? d_adj[static_cast<std::size_t>(begin + b) * N_stride + gi] : 0.0;
  }
  __syncthreads();

  const int e_beg = valid ? d_row_ptr[i] : 0;
  const int e_end = valid ? d_act_end[i] : 0;

  const int K = c_dm.K;
  const int R = (R_STATIC > 0) ? R_STATIC : c_dm.R;
  const double rc = c_dm.rc, sc_val = c_dm.scaling;
  const double* __restrict__ sf_c = cptr_or(c_dm.coff_static_fused, c_dm.static_fused_rad_c);
  const double* __restrict__ scal = c_dm.scal;
  const int scal_sz = c_dm.scal_size;
  const int smode = c_dm.scaling_mode;
  const double* __restrict__ adj_i = smem_adj[atom_in_blk];

  double fix = 0.0, fiy = 0.0, fiz = 0.0;
  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;

  for (int e = e_beg + lane; e < e_end; e += G) {
    const int j = d_act_j[e];
    const double dx = d_act_dx[e];
    const double dy = d_act_dy[e];
    const double dz = d_act_dz[e];
    const double r = d_act_r[e];
    const double ir = 1.0 / r;
    const double ux = dx * ir, uy = dy * ir, uz = dz * ir;

    double rv0[RANK_C], rv1[RANK_C], rv2[RANK_C], rv3[RANK_C];
    double rd0[RANK_C], rd1[RANK_C], rd2[RANK_C], rd3[RANK_C];
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      rv0[a] = 0.0; rv1[a] = 0.0; rv2[a] = 0.0; rv3[a] = 0.0;
      rd0[a] = 0.0; rd1[a] = 0.0; rd2[a] = 0.0; rd3[a] = 0.0;
    }

    double cf = 0.0, cd = 0.0;
    eval_cutoff_dev(r, rc, c_dm.cutoff_type, c_dm.cutoff_p, cf, cd);
    const double v0_base = sc_val * cf;
    const double d0_base = sc_val * cd;

    if constexpr (USE_KSI) {
      for (int k = 0; k < K; ++k) {
        double slope, shift;
        load_scale_dev(scal, scal_sz, 1, k, 0, 0, slope, shift);
        const double ksi = d_act_ksi[static_cast<std::size_t>(k) * edge_stride + e];
        const double der = 1.0 - ksi * ksi;
        const double mult = der * slope * 0.5;
        const double* __restrict__ bk = sf_c + static_cast<std::size_t>(k) * (4 * RANK_C * R);
        double vp2 = v0_base, dp2 = d0_base;
        double vp1 = sc_val * (ksi * cf), dp1 = sc_val * (mult * cf + ksi * cd);
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          const double c0_0 = bk[(0 * RANK_C + a) * R + 0];
          const double c1_0 = bk[(1 * RANK_C + a) * R + 0];
          const double c2_0 = bk[(2 * RANK_C + a) * R + 0];
          const double c3_0 = bk[(3 * RANK_C + a) * R + 0];
          rv0[a] += c0_0 * vp2; rd0[a] += c0_0 * dp2;
          rv1[a] += c1_0 * vp2; rd1[a] += c1_0 * dp2;
          rv2[a] += c2_0 * vp2; rd2[a] += c2_0 * dp2;
          rv3[a] += c3_0 * vp2; rd3[a] += c3_0 * dp2;
          if (R > 1) {
            const double c0_1 = bk[(0 * RANK_C + a) * R + 1];
            const double c1_1 = bk[(1 * RANK_C + a) * R + 1];
            const double c2_1 = bk[(2 * RANK_C + a) * R + 1];
            const double c3_1 = bk[(3 * RANK_C + a) * R + 1];
            rv0[a] += c0_1 * vp1; rd0[a] += c0_1 * dp1;
            rv1[a] += c1_1 * vp1; rd1[a] += c1_1 * dp1;
            rv2[a] += c2_1 * vp1; rd2[a] += c2_1 * dp1;
            rv3[a] += c3_1 * vp1; rd3[a] += c3_1 * dp1;
          }
        }
        for (int b = 2; b < R; ++b) {
          const double vcur = 2.0 * ksi * vp1 - vp2;
          const double dcur = 2.0 * (mult * vp1 + ksi * dp1) - dp2;
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) {
            const double c0 = bk[(0 * RANK_C + a) * R + b];
            const double c1 = bk[(1 * RANK_C + a) * R + b];
            const double c2 = bk[(2 * RANK_C + a) * R + b];
            const double c3 = bk[(3 * RANK_C + a) * R + b];
            rv0[a] += c0 * vcur; rd0[a] += c0 * dcur;
            rv1[a] += c1 * vcur; rd1[a] += c1 * dcur;
            rv2[a] += c2 * vcur; rd2[a] += c2 * dcur;
            rv3[a] += c3 * vcur; rd3[a] += c3 * dcur;
          }
          vp2 = vp1; vp1 = vcur;
          dp2 = dp1; dp1 = dcur;
        }
      }
    } else if (smode == 2) {
      for (int k = 0; k < K; ++k) {
        double slope, shift;
        load_scale_dev(scal, scal_sz, 1, k, 0, 0, slope, shift);
        const double x = slope * (r - shift) * 0.5;
        double ksi, der;
        if (c_dm.rb_type == 0) {
          ksi = tanh(x);
          der = 1.0 - ksi * ksi;
        } else {
          const double inv = 1.0 / sqrt(1.0 + x * x);
          ksi = x * inv;
          der = inv * inv * inv;
        }
        const double mult = der * slope * 0.5;
        const double* __restrict__ bk = sf_c + static_cast<std::size_t>(k) * (4 * RANK_C * R);
        double vp2 = v0_base, dp2 = d0_base;
        double vp1 = sc_val * (ksi * cf), dp1 = sc_val * (mult * cf + ksi * cd);
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          const double c0_0 = bk[(0 * RANK_C + a) * R + 0];
          const double c1_0 = bk[(1 * RANK_C + a) * R + 0];
          const double c2_0 = bk[(2 * RANK_C + a) * R + 0];
          const double c3_0 = bk[(3 * RANK_C + a) * R + 0];
          rv0[a] += c0_0 * vp2; rd0[a] += c0_0 * dp2;
          rv1[a] += c1_0 * vp2; rd1[a] += c1_0 * dp2;
          rv2[a] += c2_0 * vp2; rd2[a] += c2_0 * dp2;
          rv3[a] += c3_0 * vp2; rd3[a] += c3_0 * dp2;
          if (R > 1) {
            const double c0_1 = bk[(0 * RANK_C + a) * R + 1];
            const double c1_1 = bk[(1 * RANK_C + a) * R + 1];
            const double c2_1 = bk[(2 * RANK_C + a) * R + 1];
            const double c3_1 = bk[(3 * RANK_C + a) * R + 1];
            rv0[a] += c0_1 * vp1; rd0[a] += c0_1 * dp1;
            rv1[a] += c1_1 * vp1; rd1[a] += c1_1 * dp1;
            rv2[a] += c2_1 * vp1; rd2[a] += c2_1 * dp1;
            rv3[a] += c3_1 * vp1; rd3[a] += c3_1 * dp1;
          }
        }
        for (int b = 2; b < R; ++b) {
          const double vcur = 2.0 * ksi * vp1 - vp2;
          const double dcur = 2.0 * (mult * vp1 + ksi * dp1) - dp2;
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) {
            const double c0 = bk[(0 * RANK_C + a) * R + b];
            const double c1 = bk[(1 * RANK_C + a) * R + b];
            const double c2 = bk[(2 * RANK_C + a) * R + b];
            const double c3 = bk[(3 * RANK_C + a) * R + b];
            rv0[a] += c0 * vcur; rd0[a] += c0 * dcur;
            rv1[a] += c1 * vcur; rd1[a] += c1 * dcur;
            rv2[a] += c2 * vcur; rd2[a] += c2 * dcur;
            rv3[a] += c3 * vcur; rd3[a] += c3 * dcur;
          }
          vp2 = vp1; vp1 = vcur;
          dp2 = dp1; dp1 = dcur;
        }
      }
    } else {
      double rb[R_STATIC > 0 ? R_STATIC : kMaxR];
      double dr[R_STATIC > 0 ? R_STATIC : kMaxR];
      if (smode == 0) {
        double slope, shift;
        load_scale_dev(scal, scal_sz, 1, 0, 0, 0, slope, shift);
        eval_cheb_dev<true>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
        for (int k = 0; k < K; ++k) {
          const double* __restrict__ bk = sf_c + static_cast<std::size_t>(k) * (4 * RANK_C * R);
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) {
            rv0[a] += rad_dot_dev(R, bk + (0*RANK_C+a)*R, rb); rd0[a] += rad_dot_dev(R, bk + (0*RANK_C+a)*R, dr);
            rv1[a] += rad_dot_dev(R, bk + (1*RANK_C+a)*R, rb); rd1[a] += rad_dot_dev(R, bk + (1*RANK_C+a)*R, dr);
            rv2[a] += rad_dot_dev(R, bk + (2*RANK_C+a)*R, rb); rd2[a] += rad_dot_dev(R, bk + (2*RANK_C+a)*R, dr);
            rv3[a] += rad_dot_dev(R, bk + (3*RANK_C+a)*R, rb); rd3[a] += rad_dot_dev(R, bk + (3*RANK_C+a)*R, dr);
          }
        }
      } else {
        for (int k = 0; k < K; ++k) {
          const double* __restrict__ bk = sf_c + static_cast<std::size_t>(k) * (4 * RANK_C * R);
          for (int l = 0; l < 4; ++l) {
            const int sb = (smode == 1) ? l : (k * 4 + l);
            double slope, shift;
            load_scale_dev(scal, scal_sz, 1, sb, 0, 0, slope, shift);
            eval_cheb_dev<true>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
            #pragma unroll
            for (int a = 0; a < RANK_C; ++a) {
              const double* cl = bk + (l * RANK_C + a) * R;
              const double vv = rad_dot_dev(R, cl, rb), dd = rad_dot_dev(R, cl, dr);
              if (l == 0) { rv0[a] += vv; rd0[a] += dd; }
              else if (l == 1) { rv1[a] += vv; rd1[a] += dd; }
              else if (l == 2) { rv2[a] += vv; rd2[a] += dd; }
              else { rv3[a] += vv; rd3[a] += dd; }
            }
          }
        }
      }
    }

    double y[16];
    eval_real_sh_L3_dev(ux, uy, uz, y);

    double ya[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) ya[h] = 0.0;
    double dE_dr = 0.0;

    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const int off0 = RANK_C * 15 + (RANK_C - 1 - a);
      const double a0 = adj_i[off0];
      dE_dr += rd0[a] * (a0 * y[0]);
      ya[0] += rv0[a] * a0;
    }
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const int off = RANK_C * 12 + (RANK_C - 1 - a) * 3;
      const double a0 = adj_i[off+0], a1 = adj_i[off+1], a2 = adj_i[off+2];
      dE_dr += rd1[a] * (a0*y[1] + a1*y[2] + a2*y[3]);
      ya[1] += rv1[a]*a0; ya[2] += rv1[a]*a1; ya[3] += rv1[a]*a2;
    }
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const int off = RANK_C * 7 + (RANK_C - 1 - a) * 5;
      const double a0 = adj_i[off+0], a1 = adj_i[off+1], a2 = adj_i[off+2], a3 = adj_i[off+3], a4 = adj_i[off+4];
      dE_dr += rd2[a] * (a0*y[4] + a1*y[5] + a2*y[6] + a3*y[7] + a4*y[8]);
      ya[4] += rv2[a]*a0; ya[5] += rv2[a]*a1; ya[6] += rv2[a]*a2; ya[7] += rv2[a]*a3; ya[8] += rv2[a]*a4;
    }
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const int off = (RANK_C - 1 - a) * 7;
      const double a0 = adj_i[off+0], a1 = adj_i[off+1], a2 = adj_i[off+2], a3 = adj_i[off+3];
      const double a4 = adj_i[off+4], a5 = adj_i[off+5], a6 = adj_i[off+6];
      dE_dr += rd3[a] * (a0*y[9] + a1*y[10] + a2*y[11] + a3*y[12] + a4*y[13] + a5*y[14] + a6*y[15]);
      ya[9]  += rv3[a]*a0; ya[10] += rv3[a]*a1; ya[11] += rv3[a]*a2; ya[12] += rv3[a]*a3;
      ya[13] += rv3[a]*a4; ya[14] += rv3[a]*a5; ya[15] += rv3[a]*a6;
    }

    double gx, gy, gz;
    backprop_real_sh_L3_no_y_dev(ux, uy, uz, ir, dE_dr, ya, gx, gy, gz);
    fix += gx; fiy += gy; fiz += gz;
    atomicAdd(&d_f[3 * j + 0], -gx);
    atomicAdd(&d_f[3 * j + 1], -gy);
    atomicAdd(&d_f[3 * j + 2], -gz);
    v0 -= dx * gx; v1 -= dy * gy; v2 -= dz * gz;
    v3 -= dx * gy; v4 -= dx * gz; v5 -= dy * gz;
  }

  fix = subwarp_sum<G>(fix);
  fiy = subwarp_sum<G>(fiy);
  fiz = subwarp_sum<G>(fiz);
  if (lane == 0 && valid) {
    atomicAdd(&d_f[3 * i + 0], fix);
    atomicAdd(&d_f[3 * i + 1], fiy);
    atomicAdd(&d_f[3 * i + 2], fiz);
  }

  v0 = warp_sum(v0); v1 = warp_sum(v1); v2 = warp_sum(v2);
  v3 = warp_sum(v3); v4 = warp_sum(v4); v5 = warp_sum(v5);
  const int wid = threadIdx.x >> 5, wlane = threadIdx.x & 31;
  if (wlane == 0) {
    smem_vir[wid][0] = v0; smem_vir[wid][1] = v1; smem_vir[wid][2] = v2;
    smem_vir[wid][3] = v3; smem_vir[wid][4] = v4; smem_vir[wid][5] = v5;
  }
  __syncthreads();
  if (threadIdx.x < 6) {
    const double vs = smem_vir[0][threadIdx.x] + smem_vir[1][threadIdx.x]
                    + smem_vir[2][threadIdx.x] + smem_vir[3][threadIdx.x];
    atomicAdd(&d_ev_scalar[1 + threadIdx.x], vs);
  }
}

// 3. Inner Gate Prefused L=3 Forward (eff84: ZERO tanh, on-the-fly Cheb + on-the-fly SH!)
template <int G, int RANK_C, bool USE_KSI>
__global__ void __launch_bounds__(128, 3) k_gate_prefused_l3_forward_v2(
    int nlocal, std::size_t N_stride,
    const int* __restrict__ d_type,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_act_end,
    const int* __restrict__ d_act_tj,
    const double* __restrict__ d_act_dx,
    const double* __restrict__ d_act_dy,
    const double* __restrict__ d_act_dz,
    const double* __restrict__ d_act_r,
    const double* __restrict__ d_act_ksi,
    double* __restrict__ d_moments) {
  constexpr int ATOMS_PER_BLK = 128 / G;
  const int atom_in_blk = threadIdx.x / G;
  const int lane = threadIdx.x & (G - 1);
  const int i = blockIdx.x * ATOMS_PER_BLK + atom_in_blk;
  const bool valid = (i < nlocal);

  const int ti = valid ? d_type[i] : 0;
  const int e_beg = valid ? d_row_ptr[i] : 0;
  const int e_end = valid ? d_act_end[i] : 0;

  double m_loc[RANK_C * 16];
  #pragma unroll
  for (int b = 0; b < RANK_C * 16; ++b) m_loc[b] = 0.0;

  const int C = c_dm.C, R = c_dm.R;
  const double rc = c_dm.rc, sc_val = c_dm.scaling;
  const double* __restrict__ gf_c = cptr_or(c_dm.coff_gate_fused, c_dm.gate_fused_rad_c);
  const double* __restrict__ scal = (c_dm.gate_scal_size > 0) ? c_dm.gate_scal : c_dm.scal;
  const int scal_sz = (c_dm.gate_scal_size > 0) ? c_dm.gate_scal_size : c_dm.scal_size;

  for (int e = e_beg + lane; e < e_end; e += G) {
    const double dx = d_act_dx[e];
    const double dy = d_act_dy[e];
    const double dz = d_act_dz[e];
    const double r = d_act_r[e];
    const double ir = 1.0 / r;

    double ksi;
    if (USE_KSI) {
      ksi = d_act_ksi[e];
    } else {
      double slope, shift;
      load_scale_dev(scal, scal_sz, C, 0, ti, d_act_tj[e], slope, shift);
      const double x = slope * (r - shift) * 0.5;
      ksi = (c_dm.rb_type == 0) ? tanh(x) : (x / sqrt(1.0 + x * x));
    }

    double cf = 0.0, cd = 0.0;
    eval_cutoff_dev(r, rc, c_dm.cutoff_type, c_dm.cutoff_p, cf, cd);
    double vp2 = sc_val * cf;
    double vp1 = sc_val * (ksi * cf);

    double wa0[RANK_C], wa1[RANK_C], wa2[RANK_C], wa3[RANK_C];
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      wa0[a] = gf_c[(0 * RANK_C + a) * R + 0] * vp2;
      wa1[a] = gf_c[(1 * RANK_C + a) * R + 0] * vp2;
      wa2[a] = gf_c[(2 * RANK_C + a) * R + 0] * vp2;
      wa3[a] = gf_c[(3 * RANK_C + a) * R + 0] * vp2;
      if (R > 1) {
        wa0[a] += gf_c[(0 * RANK_C + a) * R + 1] * vp1;
        wa1[a] += gf_c[(1 * RANK_C + a) * R + 1] * vp1;
        wa2[a] += gf_c[(2 * RANK_C + a) * R + 1] * vp1;
        wa3[a] += gf_c[(3 * RANK_C + a) * R + 1] * vp1;
      }
    }
    for (int b = 2; b < R; ++b) {
      const double vcur = 2.0 * ksi * vp1 - vp2;
      #pragma unroll
      for (int a = 0; a < RANK_C; ++a) {
        wa0[a] += gf_c[(0 * RANK_C + a) * R + b] * vcur;
        wa1[a] += gf_c[(1 * RANK_C + a) * R + b] * vcur;
        wa2[a] += gf_c[(2 * RANK_C + a) * R + b] * vcur;
        wa3[a] += gf_c[(3 * RANK_C + a) * R + b] * vcur;
      }
      vp2 = vp1;
      vp1 = vcur;
    }

    accum_l3_rank_on_the_fly<RANK_C>(dx * ir, dy * ir, dz * ir, wa0, wa1, wa2, wa3, m_loc);
  }

  const int begin = c_dm.gate_begin;
  #pragma unroll
  for (int b = 0; b < RANK_C * 16; ++b) {
    const double sum = subwarp_sum<G>(m_loc[b]);
    if (lane == 0 && valid) {
      d_moments[static_cast<std::size_t>(begin + b) * N_stride + i] = sum;
    }
  }
}

// 4. Inner Gate Prefused L=3 Reverse (eff84: ZERO tanh, on-the-fly Cheb -> <= 140 regs, ZERO spills!)
template <int G, int RANK_C, bool USE_KSI>
__global__ void __launch_bounds__(128, 2) k_gate_prefused_l3_reverse_v2(
    int nlocal, std::size_t N_stride,
    const int* __restrict__ d_type,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_act_end,
    const int* __restrict__ d_act_j,
    const int* __restrict__ d_act_tj,
    const double* __restrict__ d_act_dx,
    const double* __restrict__ d_act_dy,
    const double* __restrict__ d_act_dz,
    const double* __restrict__ d_act_r,
    const double* __restrict__ d_act_ksi,
    const double* __restrict__ d_act_slope,
    const double* __restrict__ d_adj,
    double* __restrict__ d_f,
    double* __restrict__ d_ev_scalar) {
  constexpr int ATOMS_PER_BLK = 128 / G;
  constexpr int OUT_C = RANK_C * 16;
  __shared__ double smem_adj[ATOMS_PER_BLK][OUT_C];
  __shared__ double smem_vir[4][6];

  const int atom_in_blk = threadIdx.x / G;
  const int lane = threadIdx.x & (G - 1);
  const int i = blockIdx.x * ATOMS_PER_BLK + atom_in_blk;
  const bool valid = (i < nlocal);

  const int begin = c_dm.gate_begin;
  constexpr int total_adj = ATOMS_PER_BLK * OUT_C;
  for (int idx = threadIdx.x; idx < total_adj; idx += 128) {
    const int a = idx & (ATOMS_PER_BLK - 1);
    const int b = idx / ATOMS_PER_BLK;
    const int gi = blockIdx.x * ATOMS_PER_BLK + a;
    smem_adj[a][b] = (gi < nlocal) ? d_adj[static_cast<std::size_t>(begin + b) * N_stride + gi] : 0.0;
  }
  __syncthreads();

  const int ti = valid ? d_type[i] : 0;
  const int e_beg = valid ? d_row_ptr[i] : 0;
  const int e_end = valid ? d_act_end[i] : 0;

  const int C = c_dm.C, R = c_dm.R;
  const double rc = c_dm.rc, sc_val = c_dm.scaling;
  const double* __restrict__ gf_c = cptr_or(c_dm.coff_gate_fused, c_dm.gate_fused_rad_c);
  const double* __restrict__ scal = (c_dm.gate_scal_size > 0) ? c_dm.gate_scal : c_dm.scal;
  const int scal_sz = (c_dm.gate_scal_size > 0) ? c_dm.gate_scal_size : c_dm.scal_size;
  const double* __restrict__ adj_i = smem_adj[atom_in_blk];

  double fix = 0.0, fiy = 0.0, fiz = 0.0;
  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;

  for (int e = e_beg + lane; e < e_end; e += G) {
    const int j = d_act_j[e];
    const double dx = d_act_dx[e];
    const double dy = d_act_dy[e];
    const double dz = d_act_dz[e];
    const double r = d_act_r[e];
    const double ir = 1.0 / r;
    const double ux = dx * ir, uy = dy * ir, uz = dz * ir;

    double ksi, slope, der;
    if (USE_KSI) {
      ksi = d_act_ksi[e];
      slope = d_act_slope[e];
      der = 1.0 - ksi * ksi;
    } else {
      double shift;
      load_scale_dev(scal, scal_sz, C, 0, ti, d_act_tj[e], slope, shift);
      const double x = slope * (r - shift) * 0.5;
      if (c_dm.rb_type == 0) {
        ksi = tanh(x);
        der = 1.0 - ksi * ksi;
      } else {
        const double inv = 1.0 / sqrt(1.0 + x * x);
        ksi = x * inv;
        der = inv * inv * inv;
      }
    }

    const double mult = der * slope * 0.5;
    double cf = 0.0, cd = 0.0;
    eval_cutoff_dev(r, rc, c_dm.cutoff_type, c_dm.cutoff_p, cf, cd);

    // On-the-fly Chebyshev accumulation of rv[4][RANK_C] and rd[4][RANK_C] — ZERO rb/dr arrays!
    double vp2 = sc_val * cf, dp2 = sc_val * cd;
    double vp1 = sc_val * (ksi * cf), dp1 = sc_val * (mult * cf + ksi * cd);

    double rv0[RANK_C], rv1[RANK_C], rv2[RANK_C], rv3[RANK_C];
    double rd0[RANK_C], rd1[RANK_C], rd2[RANK_C], rd3[RANK_C];
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const double c0_0 = gf_c[(0 * RANK_C + a) * R + 0];
      const double c1_0 = gf_c[(1 * RANK_C + a) * R + 0];
      const double c2_0 = gf_c[(2 * RANK_C + a) * R + 0];
      const double c3_0 = gf_c[(3 * RANK_C + a) * R + 0];
      rv0[a] = c0_0 * vp2; rd0[a] = c0_0 * dp2;
      rv1[a] = c1_0 * vp2; rd1[a] = c1_0 * dp2;
      rv2[a] = c2_0 * vp2; rd2[a] = c2_0 * dp2;
      rv3[a] = c3_0 * vp2; rd3[a] = c3_0 * dp2;
      if (R > 1) {
        const double c0_1 = gf_c[(0 * RANK_C + a) * R + 1];
        const double c1_1 = gf_c[(1 * RANK_C + a) * R + 1];
        const double c2_1 = gf_c[(2 * RANK_C + a) * R + 1];
        const double c3_1 = gf_c[(3 * RANK_C + a) * R + 1];
        rv0[a] += c0_1 * vp1; rd0[a] += c0_1 * dp1;
        rv1[a] += c1_1 * vp1; rd1[a] += c1_1 * dp1;
        rv2[a] += c2_1 * vp1; rd2[a] += c2_1 * dp1;
        rv3[a] += c3_1 * vp1; rd3[a] += c3_1 * dp1;
      }
    }
    for (int b = 2; b < R; ++b) {
      const double vcur = 2.0 * ksi * vp1 - vp2;
      const double dcur = 2.0 * (mult * vp1 + ksi * dp1) - dp2;
      #pragma unroll
      for (int a = 0; a < RANK_C; ++a) {
        const double c0 = gf_c[(0 * RANK_C + a) * R + b];
        const double c1 = gf_c[(1 * RANK_C + a) * R + b];
        const double c2 = gf_c[(2 * RANK_C + a) * R + b];
        const double c3 = gf_c[(3 * RANK_C + a) * R + b];
        rv0[a] += c0 * vcur; rd0[a] += c0 * dcur;
        rv1[a] += c1 * vcur; rd1[a] += c1 * dcur;
        rv2[a] += c2 * vcur; rd2[a] += c2 * dcur;
        rv3[a] += c3 * vcur; rd3[a] += c3 * dcur;
      }
      vp2 = vp1; vp1 = vcur;
      dp2 = dp1; dp1 = dcur;
    }

    double y[16];
    eval_real_sh_L3_dev(ux, uy, uz, y);
    double ya[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) ya[h] = 0.0;
    double dE_dr = 0.0;

    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const int off0 = RANK_C * 15 + (RANK_C - 1 - a);
      const double a0 = adj_i[off0];
      dE_dr += rd0[a] * (a0 * y[0]);
      ya[0] += rv0[a] * a0;
    }
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const int off = RANK_C * 12 + (RANK_C - 1 - a) * 3;
      const double a0 = adj_i[off+0], a1 = adj_i[off+1], a2 = adj_i[off+2];
      dE_dr += rd1[a] * (a0*y[1] + a1*y[2] + a2*y[3]);
      ya[1] += rv1[a]*a0; ya[2] += rv1[a]*a1; ya[3] += rv1[a]*a2;
    }
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const int off = RANK_C * 7 + (RANK_C - 1 - a) * 5;
      const double a0 = adj_i[off+0], a1 = adj_i[off+1], a2 = adj_i[off+2], a3 = adj_i[off+3], a4 = adj_i[off+4];
      dE_dr += rd2[a] * (a0*y[4] + a1*y[5] + a2*y[6] + a3*y[7] + a4*y[8]);
      ya[4] += rv2[a]*a0; ya[5] += rv2[a]*a1; ya[6] += rv2[a]*a2; ya[7] += rv2[a]*a3; ya[8] += rv2[a]*a4;
    }
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      const int off = (RANK_C - 1 - a) * 7;
      const double a0 = adj_i[off+0], a1 = adj_i[off+1], a2 = adj_i[off+2], a3 = adj_i[off+3];
      const double a4 = adj_i[off+4], a5 = adj_i[off+5], a6 = adj_i[off+6];
      dE_dr += rd3[a] * (a0*y[9] + a1*y[10] + a2*y[11] + a3*y[12] + a4*y[13] + a5*y[14] + a6*y[15]);
      ya[9]  += rv3[a]*a0; ya[10] += rv3[a]*a1; ya[11] += rv3[a]*a2; ya[12] += rv3[a]*a3;
      ya[13] += rv3[a]*a4; ya[14] += rv3[a]*a5; ya[15] += rv3[a]*a6;
    }

    double gx, gy, gz;
    backprop_real_sh_L3_no_y_dev(ux, uy, uz, ir, dE_dr, ya, gx, gy, gz);
    fix += gx; fiy += gy; fiz += gz;
    atomicAdd(&d_f[3 * j + 0], -gx);
    atomicAdd(&d_f[3 * j + 1], -gy);
    atomicAdd(&d_f[3 * j + 2], -gz);
    v0 -= dx * gx; v1 -= dy * gy; v2 -= dz * gz;
    v3 -= dx * gy; v4 -= dx * gz; v5 -= dy * gz;
  }

  fix = subwarp_sum<G>(fix);
  fiy = subwarp_sum<G>(fiy);
  fiz = subwarp_sum<G>(fiz);
  if (lane == 0 && valid) {
    atomicAdd(&d_f[3 * i + 0], fix);
    atomicAdd(&d_f[3 * i + 1], fiy);
    atomicAdd(&d_f[3 * i + 2], fiz);
  }

  v0 = warp_sum(v0); v1 = warp_sum(v1); v2 = warp_sum(v2);
  v3 = warp_sum(v3); v4 = warp_sum(v4); v5 = warp_sum(v5);
  const int wid = threadIdx.x >> 5, wlane = threadIdx.x & 31;
  if (wlane == 0) {
    smem_vir[wid][0] = v0; smem_vir[wid][1] = v1; smem_vir[wid][2] = v2;
    smem_vir[wid][3] = v3; smem_vir[wid][4] = v4; smem_vir[wid][5] = v5;
  }
  __syncthreads();
  if (threadIdx.x < 6) {
    const double vs = smem_vir[0][threadIdx.x] + smem_vir[1][threadIdx.x]
                    + smem_vir[2][threadIdx.x] + smem_vir[3][threadIdx.x];
    atomicAdd(&d_ev_scalar[1 + threadIdx.x], vs);
  }
}

// 5. Legacy Rank-Fused L=3 Forward (eff84 outer forward: ZERO tanh, __constant__ rad_c & rank_w!)
template <int G, int RANK_C, int R_STATIC, bool GATE, int KSI_MODE>
__global__ void __launch_bounds__(128, 2) k_legacy_rankfused_l3_forward_v2(
    int nlocal, std::size_t N_stride, std::size_t edge_stride,
    const int* __restrict__ d_type,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_act_end,
    const int* __restrict__ d_act_j,
    const int* __restrict__ d_act_tj,
    const double* __restrict__ d_act_dx,
    const double* __restrict__ d_act_dy,
    const double* __restrict__ d_act_dz,
    const double* __restrict__ d_act_r,
    const double* __restrict__ d_act_ksi,
    const double* __restrict__ d_source_signal,
    double* __restrict__ d_moments) {
  constexpr int ATOMS_PER_BLK = 128 / G;
  const int atom_in_blk = threadIdx.x / G;
  const int lane = threadIdx.x & (G - 1);
  const int i = blockIdx.x * ATOMS_PER_BLK + atom_in_blk;
  const bool valid = (i < nlocal);

  const int ti = valid ? d_type[i] : 0;
  const int e_beg = valid ? d_row_ptr[i] : 0;
  const int e_end = valid ? d_act_end[i] : 0;

  double m_loc[RANK_C * 16];
  #pragma unroll
  for (int b = 0; b < RANK_C * 16; ++b) m_loc[b] = 0.0;

  const int C = c_dm.C, K = c_dm.K, F = c_dm.F;
  const int R = (R_STATIC > 0) ? R_STATIC : c_dm.R;
  const double rc = c_dm.rc, sc_val = c_dm.scaling;
  const double* __restrict__ scal = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal : c_dm.scal;
  const int scal_sz = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal_size : c_dm.scal_size;
  const double* __restrict__ rad_c = (GATE && c_dm.gate_rad_c)
      ? cptr_or(c_dm.coff_gate_rad, c_dm.gate_rad_c)
      : cptr_or(c_dm.coff_outer_rad, c_dm.outer_rad_c);
  const double* __restrict__ rank_w = GATE
      ? cptr_or(c_dm.coff_gate_rw, c_dm.gate_rank_w)
      : cptr_or(c_dm.coff_outer_rw, c_dm.outer_rank_w);
  const double* __restrict__ c_type = GATE ? c_dm.effect_gate_type : c_dm.effect_outer_type;
  const double* __restrict__ ci_row = c_type + static_cast<std::size_t>(ti) * F;
  const int smode = c_dm.scaling_mode;
  const bool use_sig = (!GATE && c_dm.gated);

  for (int e = e_beg + lane; e < e_end; e += G) {
    const int j = d_act_j[e];
    const int tj = d_act_tj[e];
    const double dx = d_act_dx[e];
    const double dy = d_act_dy[e];
    const double dz = d_act_dz[e];
    const double r = d_act_r[e];
    const double ir = 1.0 / r;

    const double* __restrict__ sj_row = use_sig ? (d_source_signal + static_cast<std::size_t>(j) * F)
                                                : (c_type + static_cast<std::size_t>(tj) * F);

    double wa0[RANK_C], wa1[RANK_C], wa2[RANK_C], wa3[RANK_C];
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      wa0[a] = 0.0; wa1[a] = 0.0; wa2[a] = 0.0; wa3[a] = 0.0;
    }

    double rb[R_STATIC > 0 ? R_STATIC : kMaxR];
    if constexpr (KSI_MODE == 1) {
      eval_cheb_from_ksi_dev<false>(r, d_act_ksi[e], 0.0, rc, sc_val, R, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
      for (int k = 0; k < K; ++k) {
        const int mu0 = k * 4;
        const double w0 = (ci_row[mu0 + 0] * sj_row[mu0 + 0]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 0) * R, rb);
        const double w1 = (ci_row[mu0 + 1] * sj_row[mu0 + 1]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 1) * R, rb);
        const double w2 = (ci_row[mu0 + 2] * sj_row[mu0 + 2]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 2) * R, rb);
        const double w3 = (ci_row[mu0 + 3] * sj_row[mu0 + 3]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 3) * R, rb);
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          wa0[a] += rank_w[(0 * RANK_C + a) * K + k] * w0;
          wa1[a] += rank_w[(1 * RANK_C + a) * K + k] * w1;
          wa2[a] += rank_w[(2 * RANK_C + a) * K + k] * w2;
          wa3[a] += rank_w[(3 * RANK_C + a) * K + k] * w3;
        }
      }
    } else if (smode == 0) {
      if (KSI_MODE == 1) {
        eval_cheb_from_ksi_dev<false>(r, d_act_ksi[e], 0.0, rc, sc_val, R, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
      } else {
        double slope, shift;
        load_scale_dev(scal, scal_sz, C, 0, ti, tj, slope, shift);
        eval_cheb_dev<false>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
      }
      for (int k = 0; k < K; ++k) {
        const int mu0 = k * 4;
        const double w0 = (ci_row[mu0 + 0] * sj_row[mu0 + 0]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 0) * R, rb);
        const double w1 = (ci_row[mu0 + 1] * sj_row[mu0 + 1]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 1) * R, rb);
        const double w2 = (ci_row[mu0 + 2] * sj_row[mu0 + 2]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 2) * R, rb);
        const double w3 = (ci_row[mu0 + 3] * sj_row[mu0 + 3]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 3) * R, rb);
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          wa0[a] += rank_w[(0 * RANK_C + a) * K + k] * w0;
          wa1[a] += rank_w[(1 * RANK_C + a) * K + k] * w1;
          wa2[a] += rank_w[(2 * RANK_C + a) * K + k] * w2;
          wa3[a] += rank_w[(3 * RANK_C + a) * K + k] * w3;
        }
      }
    } else if (smode == 2) {
      for (int k = 0; k < K; ++k) {
        if (KSI_MODE == 2) {
          eval_cheb_from_ksi_dev<false>(r, d_act_ksi[static_cast<std::size_t>(k) * edge_stride + e], 0.0, rc, sc_val, R, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
        } else {
          double slope, shift;
          load_scale_dev(scal, scal_sz, C, k, ti, tj, slope, shift);
          eval_cheb_dev<false>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
        }
        const int mu0 = k * 4;
        const double w0 = (ci_row[mu0 + 0] * sj_row[mu0 + 0]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 0) * R, rb);
        const double w1 = (ci_row[mu0 + 1] * sj_row[mu0 + 1]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 1) * R, rb);
        const double w2 = (ci_row[mu0 + 2] * sj_row[mu0 + 2]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 2) * R, rb);
        const double w3 = (ci_row[mu0 + 3] * sj_row[mu0 + 3]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu0 + 3) * R, rb);
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          wa0[a] += rank_w[(0 * RANK_C + a) * K + k] * w0;
          wa1[a] += rank_w[(1 * RANK_C + a) * K + k] * w1;
          wa2[a] += rank_w[(2 * RANK_C + a) * K + k] * w2;
          wa3[a] += rank_w[(3 * RANK_C + a) * K + k] * w3;
        }
      }
    } else {
      for (int l = 0; l < 4; ++l) {
        if (smode == 1) {
          double slope, shift;
          load_scale_dev(scal, scal_sz, C, l, ti, tj, slope, shift);
          eval_cheb_dev<false>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
        }
        for (int k = 0; k < K; ++k) {
          const int mu = k * 4 + l;
          if (smode == 3) {
            double slope, shift;
            load_scale_dev(scal, scal_sz, C, mu, ti, tj, slope, shift);
            eval_cheb_dev<false>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
          }
          const double wk = (ci_row[mu] * sj_row[mu]) * rad_dot_dev(R, rad_c + static_cast<std::size_t>(mu) * R, rb);
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) {
            const double contrib = rank_w[(l * RANK_C + a) * K + k] * wk;
            if (l == 0) wa0[a] += contrib; else if (l == 1) wa1[a] += contrib; else if (l == 2) wa2[a] += contrib; else wa3[a] += contrib;
          }
        }
      }
    }

    accum_l3_rank_on_the_fly<RANK_C>(dx * ir, dy * ir, dz * ir, wa0, wa1, wa2, wa3, m_loc);
  }

  const int begin = GATE ? c_dm.gate_begin : c_dm.outer_begin;
  #pragma unroll
  for (int b = 0; b < RANK_C * 16; ++b) {
    const double sum = subwarp_sum<G>(m_loc[b]);
    if (lane == 0 && valid) {
      d_moments[static_cast<std::size_t>(begin + b) * N_stride + i] = sum;
    }
  }
}

// 6. Legacy Rank-Fused L=3 Reverse — l-outer loop for smode==0 (eff84!):
// ZERO tanh, ZERO sd[12], ZERO wa[12], ZERO spills, ~128-144 regs, 2x occupancy!!
template <int G, int RANK_C, int R_STATIC, bool GATE, int KSI_MODE>
__global__ void __launch_bounds__(128, 2) k_legacy_rankfused_l3_reverse_v2(
    int nlocal, std::size_t N_stride, std::size_t edge_stride,
    const int* __restrict__ d_type,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_act_end,
    const int* __restrict__ d_act_j,
    const int* __restrict__ d_act_tj,
    const double* __restrict__ d_act_dx,
    const double* __restrict__ d_act_dy,
    const double* __restrict__ d_act_dz,
    const double* __restrict__ d_act_r,
    const double* __restrict__ d_act_ksi,
    const double* __restrict__ d_act_slope,
    const double* __restrict__ d_source_signal,
    const double* __restrict__ d_adj,
    double* __restrict__ d_f,
    double* __restrict__ d_gate_adj,
    double* __restrict__ d_ev_scalar) {
  constexpr int ATOMS_PER_BLK = 128 / G;
  constexpr int OUT_C = RANK_C * 16;
  __shared__ double smem_adj[ATOMS_PER_BLK][OUT_C];
  __shared__ double smem_vir[4][6];

  const int atom_in_blk = threadIdx.x / G;
  const int lane = threadIdx.x & (G - 1);
  const int i = blockIdx.x * ATOMS_PER_BLK + atom_in_blk;
  const bool valid = (i < nlocal);

  const int begin = GATE ? c_dm.gate_begin : c_dm.outer_begin;
  constexpr int total_adj = ATOMS_PER_BLK * OUT_C;
  for (int idx = threadIdx.x; idx < total_adj; idx += 128) {
    const int a = idx & (ATOMS_PER_BLK - 1);
    const int b = idx / ATOMS_PER_BLK;
    const int gi = blockIdx.x * ATOMS_PER_BLK + a;
    smem_adj[a][b] = (gi < nlocal) ? d_adj[static_cast<std::size_t>(begin + b) * N_stride + gi] : 0.0;
  }
  __syncthreads();

  const int ti = valid ? d_type[i] : 0;
  const int e_beg = valid ? d_row_ptr[i] : 0;
  const int e_end = valid ? d_act_end[i] : 0;

  const int C = c_dm.C, K = c_dm.K, F = c_dm.F;
  const int R = (R_STATIC > 0) ? R_STATIC : c_dm.R;
  const double rc = c_dm.rc, sc_val = c_dm.scaling;
  const double* __restrict__ scal = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal : c_dm.scal;
  const int scal_sz = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal_size : c_dm.scal_size;
  const double* __restrict__ rad_c = (GATE && c_dm.gate_rad_c)
      ? cptr_or(c_dm.coff_gate_rad, c_dm.gate_rad_c)
      : cptr_or(c_dm.coff_outer_rad, c_dm.outer_rad_c);
  const double* __restrict__ rank_w = GATE
      ? cptr_or(c_dm.coff_gate_rw, c_dm.gate_rank_w)
      : cptr_or(c_dm.coff_outer_rw, c_dm.outer_rank_w);
  const double* __restrict__ c_type = GATE ? c_dm.effect_gate_type : c_dm.effect_outer_type;
  const double* __restrict__ ci_row = c_type + static_cast<std::size_t>(ti) * F;
  const double* __restrict__ adj_i = smem_adj[atom_in_blk];
  const int smode = c_dm.scaling_mode;
  const bool emit_ga = (!GATE && c_dm.gated);

  double fix = 0.0, fiy = 0.0, fiz = 0.0;
  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;

  for (int e = e_beg + lane; e < e_end; e += G) {
    const int j = d_act_j[e];
    const int tj = d_act_tj[e];
    const double dx = d_act_dx[e];
    const double dy = d_act_dy[e];
    const double dz = d_act_dz[e];
    const double r = d_act_r[e];
    const double ir = 1.0 / r;
    const double ux = dx * ir, uy = dy * ir, uz = dz * ir;

    const double* __restrict__ sj_row = emit_ga ? (d_source_signal + static_cast<std::size_t>(j) * F)
                                                : (c_type + static_cast<std::size_t>(tj) * F);
    const double* __restrict__ gadd_row = emit_ga ? (c_dm.effect_gate_add + static_cast<std::size_t>(tj) * F) : nullptr;
    double* __restrict__ ga_j = emit_ga ? (d_gate_adj + static_cast<std::size_t>(j) * F) : nullptr;

    double ya[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) ya[h] = 0.0;
    double dE_dr = 0.0;

    double rb[R_STATIC > 0 ? R_STATIC : kMaxR];
    double dr[R_STATIC > 0 ? R_STATIC : kMaxR];

    if constexpr (KSI_MODE == 1) {
      eval_cheb_from_ksi_dev<true>(r, d_act_ksi[e], d_act_slope[e], rc, sc_val, R, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
      double y[16];
      eval_real_sh_L3_dev(ux, uy, uz, y);

      #pragma unroll
      for (int l = 0; l < 4; ++l) {
        const int h0 = l * l;
        const int nm = 2 * l + 1;
        double sdl[RANK_C], wal[RANK_C];
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          const int off = RANK_C * (16 - (l + 1) * (l + 1)) + (RANK_C - 1 - a) * nm;
          double s = 0.0;
          #pragma unroll
          for (int jm = 0; jm < 2 * l + 1; ++jm) s += adj_i[off + jm] * y[h0 + jm];
          sdl[a] = s;
          wal[a] = 0.0;
        }
        for (int k = 0; k < K; ++k) {
          const int mu = k * 4 + l;
          double sdk = 0.0;
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) sdk += rank_w[(l * RANK_C + a) * K + k] * sdl[a];
          const double* crow = rad_c + static_cast<std::size_t>(mu) * R;
          const double rv = rad_dot_dev(R, crow, rb);
          const double rd = rad_dot_dev(R, crow, dr);
          const double c0 = ci_row[mu];
          if (emit_ga) atomicAdd(&ga_j[mu], (c0 * gadd_row[mu]) * (rv * sdk));
          const double cs = c0 * sj_row[mu];
          dE_dr += cs * rd * sdk;
          const double wrk = cs * rv;
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) wal[a] += rank_w[(l * RANK_C + a) * K + k] * wrk;
        }
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          const int off = RANK_C * (16 - (l + 1) * (l + 1)) + (RANK_C - 1 - a) * nm;
          #pragma unroll
          for (int jm = 0; jm < 2 * l + 1; ++jm) ya[h0 + jm] += wal[a] * adj_i[off + jm];
        }
      }
    } else if (smode == 0 || smode == 1 || smode == 3) {
      // l-OUTER LOOP: ONLY sd[RANK_C] and wa[RANK_C] live at any time -> ZERO SPILLS!
      if (smode == 0) {
        if (KSI_MODE == 1) {
          eval_cheb_from_ksi_dev<true>(r, d_act_ksi[e], d_act_slope[e], rc, sc_val, R, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
        } else {
          double slope, shift;
          load_scale_dev(scal, scal_sz, C, 0, ti, tj, slope, shift);
          eval_cheb_dev<true>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
        }
      }
      double y[16];
      eval_real_sh_L3_dev(ux, uy, uz, y);

      #pragma unroll
      for (int l = 0; l < 4; ++l) {
        if (smode == 1) {
          double slope, shift;
          load_scale_dev(scal, scal_sz, C, l, ti, tj, slope, shift);
          eval_cheb_dev<true>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
        }
        const int h0 = l * l;
        const int nm = 2 * l + 1;
        double sdl[RANK_C], wal[RANK_C];
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          const int off = RANK_C * (16 - (l + 1) * (l + 1)) + (RANK_C - 1 - a) * nm;
          double s = 0.0;
          #pragma unroll
          for (int jm = 0; jm < 2 * l + 1; ++jm) s += adj_i[off + jm] * y[h0 + jm];
          sdl[a] = s;
          wal[a] = 0.0;
        }
        for (int k = 0; k < K; ++k) {
          const int mu = k * 4 + l;
          if (smode == 3) {
            double slope, shift;
            load_scale_dev(scal, scal_sz, C, mu, ti, tj, slope, shift);
            eval_cheb_dev<true>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
          }
          double sdk = 0.0;
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) sdk += rank_w[(l * RANK_C + a) * K + k] * sdl[a];
          const double* crow = rad_c + static_cast<std::size_t>(mu) * R;
          const double rv = rad_dot_dev(R, crow, rb);
          const double rd = rad_dot_dev(R, crow, dr);
          const double c0 = ci_row[mu];
          if (emit_ga) atomicAdd(&ga_j[mu], (c0 * gadd_row[mu]) * (rv * sdk));
          const double cs = c0 * sj_row[mu];
          dE_dr += cs * rd * sdk;
          const double wrk = cs * rv;
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) wal[a] += rank_w[(l * RANK_C + a) * K + k] * wrk;
        }
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          const int off = RANK_C * (16 - (l + 1) * (l + 1)) + (RANK_C - 1 - a) * nm;
          #pragma unroll
          for (int jm = 0; jm < 2 * l + 1; ++jm) ya[h0 + jm] += wal[a] * adj_i[off + jm];
        }
      }
    } else {
      // smode == 2 (K-scaling): compute sd[4][RANK_C], free y[16], loop k, then recompute y in backprop!
      double sd0[RANK_C], sd1[RANK_C], sd2[RANK_C], sd3[RANK_C];
      {
        double y[16];
        eval_real_sh_L3_dev(ux, uy, uz, y);
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          sd0[a] = adj_i[RANK_C * 15 + (RANK_C - 1 - a)] * y[0];
          const int o1 = RANK_C * 12 + (RANK_C - 1 - a) * 3;
          sd1[a] = adj_i[o1]*y[1] + adj_i[o1+1]*y[2] + adj_i[o1+2]*y[3];
          const int o2 = RANK_C * 7 + (RANK_C - 1 - a) * 5;
          sd2[a] = adj_i[o2]*y[4] + adj_i[o2+1]*y[5] + adj_i[o2+2]*y[6] + adj_i[o2+3]*y[7] + adj_i[o2+4]*y[8];
          const int o3 = (RANK_C - 1 - a) * 7;
          sd3[a] = adj_i[o3]*y[9] + adj_i[o3+1]*y[10] + adj_i[o3+2]*y[11] + adj_i[o3+3]*y[12]
                 + adj_i[o3+4]*y[13] + adj_i[o3+5]*y[14] + adj_i[o3+6]*y[15];
        }
      }
      double wa0[RANK_C], wa1[RANK_C], wa2[RANK_C], wa3[RANK_C];
      #pragma unroll
      for (int a = 0; a < RANK_C; ++a) { wa0[a] = 0.0; wa1[a] = 0.0; wa2[a] = 0.0; wa3[a] = 0.0; }
      for (int k = 0; k < K; ++k) {
        double slope, shift;
        load_scale_dev(scal, scal_sz, C, k, ti, tj, slope, shift);
        if (KSI_MODE == 2) {
          eval_cheb_from_ksi_dev<true>(r, d_act_ksi[static_cast<std::size_t>(k) * edge_stride + e], slope, rc, sc_val, R, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
        } else {
          eval_cheb_dev<true>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
        }
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
          const int mu = k * 4 + l;
          double sdk = 0.0;
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) {
            const double sda = (l == 0) ? sd0[a] : (l == 1 ? sd1[a] : (l == 2 ? sd2[a] : sd3[a]));
            sdk += rank_w[(l * RANK_C + a) * K + k] * sda;
          }
          const double* crow = rad_c + static_cast<std::size_t>(mu) * R;
          const double rv = rad_dot_dev(R, crow, rb);
          const double rd = rad_dot_dev(R, crow, dr);
          const double c0 = ci_row[mu];
          if (emit_ga) atomicAdd(&ga_j[mu], (c0 * gadd_row[mu]) * (rv * sdk));
          const double cs = c0 * sj_row[mu];
          dE_dr += cs * rd * sdk;
          const double wrk = cs * rv;
          #pragma unroll
          for (int a = 0; a < RANK_C; ++a) {
            const double ct = rank_w[(l * RANK_C + a) * K + k] * wrk;
            if (l == 0) wa0[a] += ct; else if (l == 1) wa1[a] += ct; else if (l == 2) wa2[a] += ct; else wa3[a] += ct;
          }
        }
      }
      #pragma unroll
      for (int a = 0; a < RANK_C; ++a) {
        ya[0] += wa0[a] * adj_i[RANK_C * 15 + (RANK_C - 1 - a)];
        const int o1 = RANK_C * 12 + (RANK_C - 1 - a) * 3;
        ya[1] += wa1[a]*adj_i[o1]; ya[2] += wa1[a]*adj_i[o1+1]; ya[3] += wa1[a]*adj_i[o1+2];
        const int o2 = RANK_C * 7 + (RANK_C - 1 - a) * 5;
        ya[4] += wa2[a]*adj_i[o2]; ya[5] += wa2[a]*adj_i[o2+1]; ya[6] += wa2[a]*adj_i[o2+2];
        ya[7] += wa2[a]*adj_i[o2+3]; ya[8] += wa2[a]*adj_i[o2+4];
        const int o3 = (RANK_C - 1 - a) * 7;
        ya[9]  += wa3[a]*adj_i[o3];   ya[10] += wa3[a]*adj_i[o3+1]; ya[11] += wa3[a]*adj_i[o3+2];
        ya[12] += wa3[a]*adj_i[o3+3]; ya[13] += wa3[a]*adj_i[o3+4]; ya[14] += wa3[a]*adj_i[o3+5];
        ya[15] += wa3[a]*adj_i[o3+6];
      }
    }

    double gx, gy, gz;
    backprop_real_sh_L3_no_y_dev(ux, uy, uz, ir, dE_dr, ya, gx, gy, gz);
    fix += gx; fiy += gy; fiz += gz;
    atomicAdd(&d_f[3 * j + 0], -gx);
    atomicAdd(&d_f[3 * j + 1], -gy);
    atomicAdd(&d_f[3 * j + 2], -gz);
    v0 -= dx * gx; v1 -= dy * gy; v2 -= dz * gz;
    v3 -= dx * gy; v4 -= dx * gz; v5 -= dy * gz;
  }

  fix = subwarp_sum<G>(fix);
  fiy = subwarp_sum<G>(fiy);
  fiz = subwarp_sum<G>(fiz);
  if (lane == 0 && valid) {
    atomicAdd(&d_f[3 * i + 0], fix);
    atomicAdd(&d_f[3 * i + 1], fiy);
    atomicAdd(&d_f[3 * i + 2], fiz);
  }

  v0 = warp_sum(v0); v1 = warp_sum(v1); v2 = warp_sum(v2);
  v3 = warp_sum(v3); v4 = warp_sum(v4); v5 = warp_sum(v5);
  const int wid = threadIdx.x >> 5, wlane = threadIdx.x & 31;
  if (wlane == 0) {
    smem_vir[wid][0] = v0; smem_vir[wid][1] = v1; smem_vir[wid][2] = v2;
    smem_vir[wid][3] = v3; smem_vir[wid][4] = v4; smem_vir[wid][5] = v5;
  }
  __syncthreads();
  if (threadIdx.x < 6) {
    const double vs = smem_vir[0][threadIdx.x] + smem_vir[1][threadIdx.x]
                    + smem_vir[2][threadIdx.x] + smem_vir[3][threadIdx.x];
    atomicAdd(&d_ev_scalar[1 + threadIdx.x], vs);
  }
}

// 7. Effect-Mix-Basis L=3 Forward & Reverse (perov_mix: ZERO tanh across 4 passes + __constant__ weights!)
template <int G, int RANK_C, int R_STATIC, bool GATE, bool USE_KSI>
__global__ void __launch_bounds__(128, 2) k_mix_l3_forward_v2(
    int nlocal, std::size_t N_stride, std::size_t edge_stride,
    const int* __restrict__ d_type,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_act_end,
    const int* __restrict__ d_act_j,
    const int* __restrict__ d_act_tj,
    const double* __restrict__ d_act_dx,
    const double* __restrict__ d_act_dy,
    const double* __restrict__ d_act_dz,
    const double* __restrict__ d_act_r,
    const double* __restrict__ d_act_ksi,
    const double* __restrict__ d_source_signal,
    double* __restrict__ d_moments) {
  constexpr int ATOMS_PER_BLK = 128 / G;
  const int atom_in_blk = threadIdx.x / G;
  const int lane = threadIdx.x & (G - 1);
  const int i = blockIdx.x * ATOMS_PER_BLK + atom_in_blk;
  const bool valid = (i < nlocal);

  const int ti = valid ? d_type[i] : 0;
  const int e_beg = valid ? d_row_ptr[i] : 0;
  const int e_end = valid ? d_act_end[i] : 0;

  double m_loc[RANK_C * 16];
  #pragma unroll
  for (int b = 0; b < RANK_C * 16; ++b) m_loc[b] = 0.0;

  const int C = c_dm.C, K = c_dm.K, F = c_dm.F;
  const int R = (R_STATIC > 0) ? R_STATIC : c_dm.R;
  const double rc = c_dm.rc, sc_val = c_dm.scaling;
  const double* __restrict__ scal = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal : c_dm.scal;
  const int scal_sz = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal_size : c_dm.scal_size;
  const double* __restrict__ mix_c = GATE
      ? cptr_or(c_dm.coff_mix_in, c_dm.mix_inner_c)
      : cptr_or(c_dm.coff_mix_out, c_dm.mix_outer_c);
  const double* __restrict__ ci_row = (GATE ? c_dm.effect_gate_type : c_dm.effect_outer_type) + static_cast<std::size_t>(ti) * F;
  const int smode = c_dm.scaling_mode;

  for (int e = e_beg + lane; e < e_end; e += G) {
    const int j = d_act_j[e];
    const int tj = d_act_tj[e];
    const double dx = d_act_dx[e];
    const double dy = d_act_dy[e];
    const double dz = d_act_dz[e];
    const double r = d_act_r[e];
    const double ir = 1.0 / r;

    const double* __restrict__ sj_row = GATE
        ? (c_dm.effect_gate_type + static_cast<std::size_t>(tj) * F)
        : (d_source_signal + static_cast<std::size_t>(j) * F);

    double wa0[RANK_C], wa1[RANK_C], wa2[RANK_C], wa3[RANK_C];
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) { wa0[a] = 0.0; wa1[a] = 0.0; wa2[a] = 0.0; wa3[a] = 0.0; }

    double rb[R_STATIC > 0 ? R_STATIC : kMaxR];
    for (int k = 0; k < K; ++k) {
      if (smode == 2) {
        if (USE_KSI) {
          eval_cheb_from_ksi_dev<false>(r, d_act_ksi[static_cast<std::size_t>(k) * edge_stride + e], 0.0, rc, sc_val, R, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
        } else {
          double slope, shift;
          load_scale_dev(scal, scal_sz, C, k, ti, tj, slope, shift);
          eval_cheb_dev<false>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
        }
      }
      #pragma unroll
      for (int l = 0; l < 4; ++l) {
        const int mu = k * 4 + l;
        if (smode != 2) {
          const int sb = (smode == 0) ? 0 : (smode == 1 ? l : mu);
          double slope, shift;
          load_scale_dev(scal, scal_sz, C, sb, ti, tj, slope, shift);
          eval_cheb_dev<false>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
        }
        const double fac = ci_row[mu] * sj_row[mu];
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          const double* w = mix_c + (static_cast<std::size_t>(l * RANK_C + a) * K + k) * R;
          const double v = fac * rad_dot_dev(R, w, rb);
          if (l == 0) wa0[a] += v; else if (l == 1) wa1[a] += v; else if (l == 2) wa2[a] += v; else wa3[a] += v;
        }
      }
    }

    accum_l3_rank_on_the_fly<RANK_C>(dx * ir, dy * ir, dz * ir, wa0, wa1, wa2, wa3, m_loc);
  }

  const int begin = GATE ? c_dm.gate_begin : c_dm.outer_begin;
  #pragma unroll
  for (int b = 0; b < RANK_C * 16; ++b) {
    const double sum = subwarp_sum<G>(m_loc[b]);
    if (lane == 0 && valid) {
      d_moments[static_cast<std::size_t>(begin + b) * N_stride + i] = sum;
    }
  }
}

template <int G, int RANK_C, int R_STATIC, bool GATE, bool USE_KSI>
__global__ void __launch_bounds__(128, 2) k_mix_l3_reverse_v2(
    int nlocal, std::size_t N_stride, std::size_t edge_stride,
    const int* __restrict__ d_type,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_act_end,
    const int* __restrict__ d_act_j,
    const int* __restrict__ d_act_tj,
    const double* __restrict__ d_act_dx,
    const double* __restrict__ d_act_dy,
    const double* __restrict__ d_act_dz,
    const double* __restrict__ d_act_r,
    const double* __restrict__ d_act_ksi,
    const double* __restrict__ d_source_signal,
    const double* __restrict__ d_adj,
    double* __restrict__ d_f,
    double* __restrict__ d_gate_adj,
    double* __restrict__ d_ev_scalar) {
  constexpr int ATOMS_PER_BLK = 128 / G;
  constexpr int OUT_C = RANK_C * 16;
  __shared__ double smem_adj[ATOMS_PER_BLK][OUT_C];
  __shared__ double smem_vir[4][6];

  const int atom_in_blk = threadIdx.x / G;
  const int lane = threadIdx.x & (G - 1);
  const int i = blockIdx.x * ATOMS_PER_BLK + atom_in_blk;
  const bool valid = (i < nlocal);

  const int begin = GATE ? c_dm.gate_begin : c_dm.outer_begin;
  constexpr int total_adj = ATOMS_PER_BLK * OUT_C;
  for (int idx = threadIdx.x; idx < total_adj; idx += 128) {
    const int a = idx & (ATOMS_PER_BLK - 1);
    const int b = idx / ATOMS_PER_BLK;
    const int gi = blockIdx.x * ATOMS_PER_BLK + a;
    smem_adj[a][b] = (gi < nlocal) ? d_adj[static_cast<std::size_t>(begin + b) * N_stride + gi] : 0.0;
  }
  __syncthreads();

  const int ti = valid ? d_type[i] : 0;
  const int e_beg = valid ? d_row_ptr[i] : 0;
  const int e_end = valid ? d_act_end[i] : 0;

  const int C = c_dm.C, K = c_dm.K, F = c_dm.F;
  const int R = (R_STATIC > 0) ? R_STATIC : c_dm.R;
  const double rc = c_dm.rc, sc_val = c_dm.scaling;
  const double* __restrict__ scal = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal : c_dm.scal;
  const int scal_sz = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal_size : c_dm.scal_size;
  const double* __restrict__ mix_c = GATE
      ? cptr_or(c_dm.coff_mix_in, c_dm.mix_inner_c)
      : cptr_or(c_dm.coff_mix_out, c_dm.mix_outer_c);
  const double* __restrict__ ci_row = (GATE ? c_dm.effect_gate_type : c_dm.effect_outer_type) + static_cast<std::size_t>(ti) * F;
  const double* __restrict__ adj_i = smem_adj[atom_in_blk];
  const int smode = c_dm.scaling_mode;

  double fix = 0.0, fiy = 0.0, fiz = 0.0;
  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;

  for (int e = e_beg + lane; e < e_end; e += G) {
    const int j = d_act_j[e];
    const int tj = d_act_tj[e];
    const double dx = d_act_dx[e];
    const double dy = d_act_dy[e];
    const double dz = d_act_dz[e];
    const double r = d_act_r[e];
    const double ir = 1.0 / r;
    const double ux = dx * ir, uy = dy * ir, uz = dz * ir;

    double sd0[RANK_C], sd1[RANK_C], sd2[RANK_C], sd3[RANK_C];
    {
      double y[16];
      eval_real_sh_L3_dev(ux, uy, uz, y);
      #pragma unroll
      for (int a = 0; a < RANK_C; ++a) {
        sd0[a] = adj_i[RANK_C * 15 + (RANK_C - 1 - a)] * y[0];
        const int o1 = RANK_C * 12 + (RANK_C - 1 - a) * 3;
        sd1[a] = adj_i[o1]*y[1] + adj_i[o1+1]*y[2] + adj_i[o1+2]*y[3];
        const int o2 = RANK_C * 7 + (RANK_C - 1 - a) * 5;
        sd2[a] = adj_i[o2]*y[4] + adj_i[o2+1]*y[5] + adj_i[o2+2]*y[6] + adj_i[o2+3]*y[7] + adj_i[o2+4]*y[8];
        const int o3 = (RANK_C - 1 - a) * 7;
        sd3[a] = adj_i[o3]*y[9] + adj_i[o3+1]*y[10] + adj_i[o3+2]*y[11] + adj_i[o3+3]*y[12]
               + adj_i[o3+4]*y[13] + adj_i[o3+5]*y[14] + adj_i[o3+6]*y[15];
      }
    }

    double wa0[RANK_C], wa1[RANK_C], wa2[RANK_C], wa3[RANK_C];
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) { wa0[a] = 0.0; wa1[a] = 0.0; wa2[a] = 0.0; wa3[a] = 0.0; }

    const double* __restrict__ sj_row = GATE
        ? (c_dm.effect_gate_type + static_cast<std::size_t>(tj) * F)
        : (d_source_signal + static_cast<std::size_t>(j) * F);
    const double* __restrict__ gadd_row = GATE ? nullptr : (c_dm.effect_gate_add + static_cast<std::size_t>(tj) * F);
    double* __restrict__ ga_j = GATE ? nullptr : (d_gate_adj + static_cast<std::size_t>(j) * F);

    double dE_dr = 0.0;
    double rb[R_STATIC > 0 ? R_STATIC : kMaxR];
    double dr[R_STATIC > 0 ? R_STATIC : kMaxR];

    for (int k = 0; k < K; ++k) {
      if (smode == 2) {
        double slope, shift;
        load_scale_dev(scal, scal_sz, C, k, ti, tj, slope, shift);
        if (USE_KSI) {
          eval_cheb_from_ksi_dev<true>(r, d_act_ksi[static_cast<std::size_t>(k) * edge_stride + e], slope, rc, sc_val, R, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
        } else {
          eval_cheb_dev<true>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
        }
      }
      #pragma unroll
      for (int l = 0; l < 4; ++l) {
        const int mu = k * 4 + l;
        if (smode != 2) {
          const int sb = (smode == 0) ? 0 : (smode == 1 ? l : mu);
          double slope, shift;
          load_scale_dev(scal, scal_sz, C, sb, ti, tj, slope, shift);
          eval_cheb_dev<true>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
        }
        const double c0 = ci_row[mu];
        const double fac = c0 * sj_row[mu];
        double ga_acc = 0.0;
        #pragma unroll
        for (int a = 0; a < RANK_C; ++a) {
          const double* w = mix_c + (static_cast<std::size_t>(l * RANK_C + a) * K + k) * R;
          const double cv = rad_dot_dev(R, w, rb);
          const double cd = rad_dot_dev(R, w, dr);
          const double sda = (l == 0) ? sd0[a] : (l == 1 ? sd1[a] : (l == 2 ? sd2[a] : sd3[a]));
          dE_dr += sda * (fac * cd);
          if (!GATE) ga_acc += sda * cv;
          const double fv = fac * cv;
          if (l == 0) wa0[a] += fv; else if (l == 1) wa1[a] += fv; else if (l == 2) wa2[a] += fv; else wa3[a] += fv;
        }
        if (!GATE) atomicAdd(&ga_j[mu], (c0 * gadd_row[mu]) * ga_acc);
      }
    }

    double ya[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) ya[h] = 0.0;
    #pragma unroll
    for (int a = 0; a < RANK_C; ++a) {
      ya[0] += wa0[a] * adj_i[RANK_C * 15 + (RANK_C - 1 - a)];
      const int o1 = RANK_C * 12 + (RANK_C - 1 - a) * 3;
      ya[1] += wa1[a]*adj_i[o1]; ya[2] += wa1[a]*adj_i[o1+1]; ya[3] += wa1[a]*adj_i[o1+2];
      const int o2 = RANK_C * 7 + (RANK_C - 1 - a) * 5;
      ya[4] += wa2[a]*adj_i[o2]; ya[5] += wa2[a]*adj_i[o2+1]; ya[6] += wa2[a]*adj_i[o2+2];
      ya[7] += wa2[a]*adj_i[o2+3]; ya[8] += wa2[a]*adj_i[o2+4];
      const int o3 = (RANK_C - 1 - a) * 7;
      ya[9]  += wa3[a]*adj_i[o3];   ya[10] += wa3[a]*adj_i[o3+1]; ya[11] += wa3[a]*adj_i[o3+2];
      ya[12] += wa3[a]*adj_i[o3+3]; ya[13] += wa3[a]*adj_i[o3+4]; ya[14] += wa3[a]*adj_i[o3+5];
      ya[15] += wa3[a]*adj_i[o3+6];
    }

    double gx, gy, gz;
    backprop_real_sh_L3_no_y_dev(ux, uy, uz, ir, dE_dr, ya, gx, gy, gz);
    fix += gx; fiy += gy; fiz += gz;
    atomicAdd(&d_f[3 * j + 0], -gx);
    atomicAdd(&d_f[3 * j + 1], -gy);
    atomicAdd(&d_f[3 * j + 2], -gz);
    v0 -= dx * gx; v1 -= dy * gy; v2 -= dz * gz;
    v3 -= dx * gy; v4 -= dx * gz; v5 -= dy * gz;
  }

  fix = subwarp_sum<G>(fix);
  fiy = subwarp_sum<G>(fiy);
  fiz = subwarp_sum<G>(fiz);
  if (lane == 0 && valid) {
    atomicAdd(&d_f[3 * i + 0], fix);
    atomicAdd(&d_f[3 * i + 1], fiy);
    atomicAdd(&d_f[3 * i + 2], fiz);
  }

  v0 = warp_sum(v0); v1 = warp_sum(v1); v2 = warp_sum(v2);
  v3 = warp_sum(v3); v4 = warp_sum(v4); v5 = warp_sum(v5);
  const int wid = threadIdx.x >> 5, wlane = threadIdx.x & 31;
  if (wlane == 0) {
    smem_vir[wid][0] = v0; smem_vir[wid][1] = v1; smem_vir[wid][2] = v2;
    smem_vir[wid][3] = v3; smem_vir[wid][4] = v4; smem_vir[wid][5] = v5;
  }
  __syncthreads();
  if (threadIdx.x < 6) {
    const double vs = smem_vir[0][threadIdx.x] + smem_vir[1][threadIdx.x]
                    + smem_vir[2][threadIdx.x] + smem_vir[3][threadIdx.x];
    atomicAdd(&d_ev_scalar[1 + threadIdx.x], vs);
  }
}

// =========================================================================
// GENERAL L <= 4 KERNELS (handles arbitrary lmax 0..4, rank 0..8, non-fused)
// =========================================================================

// A scale can be shared across many primitive rows, but a radial envelope
// is shared only within a cutoff shell. Enumerate the rows in a group by
// stride instead of scanning all F rows for every scale. An asymmetric
// warp also distinguishes k when the input scale is shared across k.
template<bool Back>
__device__ __forceinline__ void generic_radial_rows(double r,int ti,int tj,
    const double* scal,int size,const double* coeff,double* rb,double* dr,
    double* rv,double* rd) {
  const auto& m=c_dm;
  const int L=m.L, mode=m.scaling_mode;
  const bool by_l=mode==1 || mode==3;
  const bool by_k=mode>=2 || m.rb_type==2;
  const bool split=!by_l && L>1 && m.mix.rc_angular!=m.rc;
  const int groups_l=by_l ? L : (split ? 2 : 1);
  const int groups_k=by_k ? m.K : 1;
  for (int k=0;k<groups_k;++k) for (int l=0;l<groups_l;++l) {
    const int first=k*L+l;
    const int block=mode==0 ? 0 : mode==1 ? l : mode==2 ? k : first;
    const double rc=l ? m.mix.rc_angular : m.rc;
    const bool inside=r<rc;
    if (inside) {
      double slope,shift;
      load_scale_dev(scal,size,m.C,block,ti,tj,slope,shift);
      eval_cheb_dev<Back,true>(r,slope,shift,rc,m.scaling,m.R,m.rb_type,
                              m.cutoff_type,m.cutoff_p,rb,dr,k);
    }
    const int last=by_k ? (k+1)*L : m.F;
    const int step=(by_l || (split && !l)) ? L : 1;
    for (int mu=first;mu<last;mu+=step) {
      if (split && l && mu%L==0) continue;
      const double* row=coeff+static_cast<std::size_t>(mu)*m.R;
      rv[mu]=inside ? rad_dot_dev(m.R,row,rb) : 0.;
      if (Back) rd[mu]=inside ? rad_dot_dev(m.R,row,dr) : 0.;
    }
  }
}

template <int G, bool GATE>
__global__ void k_generic_forward(
    int nlocal, std::size_t N_stride,
    const int* __restrict__ d_type,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_act_end,
    const int* __restrict__ d_act_j,
    const int* __restrict__ d_act_tj,
    const double* __restrict__ d_act_dx,
    const double* __restrict__ d_act_dy,
    const double* __restrict__ d_act_dz,
    const double* __restrict__ d_act_r,
    const double* __restrict__ d_source_signal,
    double* __restrict__ d_moments) {
  constexpr int ATOMS_PER_BLK = 128 / G;
  const int atom_in_blk = threadIdx.x / G;
  const int lane = threadIdx.x & (G - 1);
  const int i = blockIdx.x * ATOMS_PER_BLK + atom_in_blk;
  const bool valid = (i < nlocal);

  const int C = c_dm.C, L = c_dm.L, H = c_dm.H, K = c_dm.K, F = c_dm.F, R = c_dm.R;
  const bool is_mix = c_dm.mix_basis;
  const bool use_fused = is_mix || (GATE ? c_dm.rank_fused_gate : c_dm.rank_fused_outer);
  const int rank = GATE ? c_dm.gate_rank : c_dm.outer_rank;
  const int begin = use_fused ? (GATE ? c_dm.gate_begin : c_dm.outer_begin) : 0;
  const int out_count = use_fused ? (rank * H) : c_dm.nb;

  double m_loc[400];
  for (int b = 0; b < out_count; ++b) m_loc[b] = 0.0;

  const int ti = valid ? d_type[i] : 0;
  const int e_beg = valid ? d_row_ptr[i] : 0;
  const int e_end = valid ? d_act_end[i] : 0;

  const double rc = c_dm.rc, sc_val = c_dm.scaling;
  const double* __restrict__ scal = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal : c_dm.scal;
  const int scal_sz = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal_size : c_dm.scal_size;
  const double* __restrict__ rad_c = (GATE && c_dm.gate_rad_c) ? c_dm.gate_rad_c : c_dm.outer_rad_c;
  const double* __restrict__ c_type = GATE ? c_dm.effect_gate_type : c_dm.effect_outer_type;
  const double* __restrict__ rank_w = GATE ? c_dm.gate_rank_w : c_dm.outer_rank_w;
  const double* __restrict__ mix_c = GATE ? c_dm.mix_inner_c : c_dm.mix_outer_c;
  const double* __restrict__ ci_row = c_type + static_cast<std::size_t>(ti) * F;
  const int smode = c_dm.scaling_mode;
  const bool use_sig = (!GATE && c_dm.gated);

  for (int e = e_beg + lane; e < e_end; e += G) {
    const int j = d_act_j[e];
    const int tj = d_act_tj[e];
    const double dx = d_act_dx[e], dy = d_act_dy[e], dz = d_act_dz[e];
    const double r = d_act_r[e], ir = 1.0 / r;

    double y[kMaxH];
    eval_real_sh_Lmax_dev(dx * ir, dy * ir, dz * ir, c_dm.lmax, y);

    const double* __restrict__ sj_row = use_sig ? (d_source_signal + static_cast<std::size_t>(j) * F)
                                                : (c_type + static_cast<std::size_t>(tj) * F);

    double rb[kMaxR];
    if (is_mix) {
      double wa[kMaxL1][kMaxRank];
      for (int l = 0; l < L; ++l) for (int a = 0; a < rank; ++a) wa[l][a] = 0.0;
      for (int k = 0; k < K; ++k) {
        if (smode == 2) {
          double slope, shift;
          load_scale_dev(scal, scal_sz, C, k, ti, tj, slope, shift);
          eval_cheb_dev<false>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
        }
        for (int l = 0; l < L; ++l) {
          const int mu = k * L + l;
          if (smode != 2) {
            const int sb = (smode == 0) ? 0 : (smode == 1 ? l : mu);
            double slope, shift;
            load_scale_dev(scal, scal_sz, C, sb, ti, tj, slope, shift);
            eval_cheb_dev<false>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, nullptr);
          }
          const double fac = ci_row[mu] * sj_row[mu];
          for (int a = 0; a < rank; ++a) {
            wa[l][a] += fac * rad_dot_dev(R, mix_c + (static_cast<std::size_t>(l * rank + a) * K + k) * R, rb);
          }
        }
      }
      for (int l = 0; l < L; ++l) {
        const int h0 = l * l, nm = 2 * l + 1;
        for (int a = 0; a < rank; ++a) {
          const int off = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * nm;
          for (int jm = 0; jm < nm; ++jm) m_loc[off + jm] += wa[l][a] * y[h0 + jm];
        }
      }
    } else {
      double rv[kMaxF];
      generic_radial_rows<false>(r,ti,tj,scal,scal_sz,rad_c,rb,nullptr,rv,nullptr);
      if (use_fused) {
        for (int l = 0; l < L; ++l) {
          const int h0 = l * l, nm = 2 * l + 1;
          for (int a = 0; a < rank; ++a) {
            double wa = 0.0;
            for (int k = 0; k < K; ++k) {
              const int mu = k * L + l;
              wa += rank_w[(l * rank + a) * K + k] * (ci_row[mu] * sj_row[mu] * rv[mu]);
            }
            const int off = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * nm;
            for (int jm = 0; jm < nm; ++jm) m_loc[off + jm] += wa * y[h0 + jm];
          }
        }
      } else {
        for (int k = 0; k < K; ++k) {
          for (int l = 0; l < L; ++l) {
            const int mu = k * L + l;
            const double w = (ci_row[mu] * sj_row[mu]) * rv[mu];
            const int h0 = l * l, nm = 2 * l + 1;
            const std::int16_t* bmap = c_dm.mu_m_to_basic + static_cast<std::size_t>(mu) * 9;
            for (int jm = 0; jm < nm; ++jm) m_loc[bmap[jm]] += w * y[h0 + jm];
          }
        }
      }
    }
  }

  for (int b = 0; b < out_count; ++b) {
    const double sum = subwarp_sum<G>(m_loc[b]);
    if (lane == 0 && valid) d_moments[static_cast<std::size_t>(begin + b) * N_stride + i] = sum;
  }
}

template <int G, bool GATE>
__global__ void k_generic_reverse(
    int nlocal, std::size_t N_stride,
    const int* __restrict__ d_type,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_act_end,
    const int* __restrict__ d_act_j,
    const int* __restrict__ d_act_tj,
    const double* __restrict__ d_act_dx,
    const double* __restrict__ d_act_dy,
    const double* __restrict__ d_act_dz,
    const double* __restrict__ d_act_r,
    const double* __restrict__ d_source_signal,
    const double* __restrict__ d_adj,
    double* __restrict__ d_f,
    double* __restrict__ d_gate_adj,
    double* __restrict__ d_ev_scalar) {
  constexpr int ATOMS_PER_BLK = 128 / G;
  __shared__ double smem_vir[4][6];

  const int atom_in_blk = threadIdx.x / G;
  const int lane = threadIdx.x & (G - 1);
  const int i = blockIdx.x * ATOMS_PER_BLK + atom_in_blk;
  const bool valid = (i < nlocal);

  const int C = c_dm.C, L = c_dm.L, H = c_dm.H, K = c_dm.K, F = c_dm.F, R = c_dm.R;
  const bool is_mix = c_dm.mix_basis;
  const bool use_fused = is_mix || (GATE ? c_dm.rank_fused_gate : c_dm.rank_fused_outer);
  const int rank = GATE ? c_dm.gate_rank : c_dm.outer_rank;
  const int begin = use_fused ? (GATE ? c_dm.gate_begin : c_dm.outer_begin) : 0;
  const int out_count = use_fused ? (rank * H) : c_dm.nb;

  extern __shared__ double smem_adj[];
  const int total_adj = ATOMS_PER_BLK * out_count;
  for (int idx = threadIdx.x; idx < total_adj; idx += 128) {
    const int a = idx & (ATOMS_PER_BLK - 1);
    const int b = idx / ATOMS_PER_BLK;
    const int gi = blockIdx.x * ATOMS_PER_BLK + a;
    smem_adj[a * out_count + b] = (gi < nlocal) ? d_adj[static_cast<std::size_t>(begin + b) * N_stride + gi] : 0.0;
  }
  __syncthreads();

  const int ti = valid ? d_type[i] : 0;
  const int e_beg = valid ? d_row_ptr[i] : 0;
  const int e_end = valid ? d_act_end[i] : 0;

  const double rc = c_dm.rc, sc_val = c_dm.scaling;
  const double* __restrict__ scal = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal : c_dm.scal;
  const int scal_sz = (GATE && c_dm.gate_scal_size > 0) ? c_dm.gate_scal_size : c_dm.scal_size;
  const double* __restrict__ rad_c = (GATE && c_dm.gate_rad_c) ? c_dm.gate_rad_c : c_dm.outer_rad_c;
  const double* __restrict__ c_type = GATE ? c_dm.effect_gate_type : c_dm.effect_outer_type;
  const double* __restrict__ rank_w = GATE ? c_dm.gate_rank_w : c_dm.outer_rank_w;
  const double* __restrict__ mix_c = GATE ? c_dm.mix_inner_c : c_dm.mix_outer_c;
  const double* __restrict__ ci_row = c_type + static_cast<std::size_t>(ti) * F;
  const double* __restrict__ adj_i = smem_adj + atom_in_blk * out_count;
  const int smode = c_dm.scaling_mode;
  const bool emit_ga = (!GATE && c_dm.gated);

  double fix = 0.0, fiy = 0.0, fiz = 0.0;
  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;

  for (int e = e_beg + lane; e < e_end; e += G) {
    const int j = d_act_j[e];
    const int tj = d_act_tj[e];
    const double dx = d_act_dx[e], dy = d_act_dy[e], dz = d_act_dz[e];
    const double r = d_act_r[e], ir = 1.0 / r;
    const double ux = dx * ir, uy = dy * ir, uz = dz * ir;

    double y[kMaxH], ya[kMaxH];
    eval_real_sh_Lmax_dev(ux, uy, uz, c_dm.lmax, y);
    for (int h = 0; h < H; ++h) ya[h] = 0.0;
    double dE_dr = 0.0;

    const double* __restrict__ sj_row = emit_ga ? (d_source_signal + static_cast<std::size_t>(j) * F)
                                                : (c_type + static_cast<std::size_t>(tj) * F);
    const double* __restrict__ gadd_row = emit_ga ? (c_dm.effect_gate_add + static_cast<std::size_t>(tj) * F) : nullptr;
    double* __restrict__ ga_j = emit_ga ? (d_gate_adj + static_cast<std::size_t>(j) * F) : nullptr;

    double rb[kMaxR], dr[kMaxR];
    if (is_mix) {
      double sd[kMaxL1][kMaxRank], wa[kMaxL1][kMaxRank];
      for (int l = 0; l < L; ++l) {
        const int h0 = l * l, nm = 2 * l + 1;
        for (int a = 0; a < rank; ++a) {
          const int off = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * nm;
          double s = 0.0;
          for (int jm = 0; jm < nm; ++jm) s += adj_i[off + jm] * y[h0 + jm];
          sd[l][a] = s; wa[l][a] = 0.0;
        }
      }
      for (int k = 0; k < K; ++k) {
        if (smode == 2) {
          double slope, shift;
          load_scale_dev(scal, scal_sz, C, k, ti, tj, slope, shift);
          eval_cheb_dev<true>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
        }
        for (int l = 0; l < L; ++l) {
          const int mu = k * L + l;
          if (smode != 2) {
            const int sb = (smode == 0) ? 0 : (smode == 1 ? l : mu);
            double slope, shift;
            load_scale_dev(scal, scal_sz, C, sb, ti, tj, slope, shift);
            eval_cheb_dev<true>(r, slope, shift, rc, sc_val, R, c_dm.rb_type, c_dm.cutoff_type, c_dm.cutoff_p, rb, dr);
          }
          const double c0 = ci_row[mu];
          const double fac = c0 * sj_row[mu];
          double ga_acc = 0.0;
          for (int a = 0; a < rank; ++a) {
            const double* w = mix_c + (static_cast<std::size_t>(l * rank + a) * K + k) * R;
            const double cv = rad_dot_dev(R, w, rb), cd = rad_dot_dev(R, w, dr);
            dE_dr += sd[l][a] * (fac * cd);
            if (!GATE) ga_acc += sd[l][a] * cv;
            wa[l][a] += fac * cv;
          }
          if (!GATE) atomicAdd(&ga_j[mu], (c0 * gadd_row[mu]) * ga_acc);
        }
      }
      for (int l = 0; l < L; ++l) {
        const int h0 = l * l, nm = 2 * l + 1;
        for (int a = 0; a < rank; ++a) {
          const int off = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * nm;
          for (int jm = 0; jm < nm; ++jm) ya[h0 + jm] += wa[l][a] * adj_i[off + jm];
        }
      }
    } else {
      double rv[kMaxF], rd[kMaxF];
      generic_radial_rows<true>(r,ti,tj,scal,scal_sz,rad_c,rb,dr,rv,rd);
      if (use_fused) {
        for (int l = 0; l < L; ++l) {
          const int h0 = l * l, nm = 2 * l + 1;
          double sda[kMaxRank], wa[kMaxRank];
          for (int a = 0; a < rank; ++a) {
            const int off = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * nm;
            double s = 0.0;
            for (int jm = 0; jm < nm; ++jm) s += adj_i[off + jm] * y[h0 + jm];
            sda[a] = s; wa[a] = 0.0;
          }
          for (int k = 0; k < K; ++k) {
            const int mu = k * L + l;
            double sdk = 0.0;
            for (int a = 0; a < rank; ++a) sdk += rank_w[(l * rank + a) * K + k] * sda[a];
            const double c0 = ci_row[mu];
            if (emit_ga) atomicAdd(&ga_j[mu], (c0 * gadd_row[mu]) * (rv[mu] * sdk));
            const double cs = c0 * sj_row[mu];
            dE_dr += cs * rd[mu] * sdk;
            const double wrk = cs * rv[mu];
            for (int a = 0; a < rank; ++a) wa[a] += rank_w[(l * rank + a) * K + k] * wrk;
          }
          for (int a = 0; a < rank; ++a) {
            const int off = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * nm;
            for (int jm = 0; jm < nm; ++jm) ya[h0 + jm] += wa[a] * adj_i[off + jm];
          }
        }
      } else {
        for (int k = 0; k < K; ++k) {
          for (int l = 0; l < L; ++l) {
            const int mu = k * L + l;
            const int h0 = l * l, nm = 2 * l + 1;
            const std::int16_t* bmap = c_dm.mu_m_to_basic + static_cast<std::size_t>(mu) * 9;
            double sdot = 0.0;
            for (int jm = 0; jm < nm; ++jm) sdot += adj_i[bmap[jm]] * y[h0 + jm];
            const double c0 = ci_row[mu];
            if (emit_ga) atomicAdd(&ga_j[mu], (c0 * gadd_row[mu]) * (rv[mu] * sdot));
            const double cs = c0 * sj_row[mu];
            dE_dr += cs * rd[mu] * sdot;
            const double wr = cs * rv[mu];
            for (int jm = 0; jm < nm; ++jm) ya[h0 + jm] += wr * adj_i[bmap[jm]];
          }
        }
      }
    }

    double gx, gy, gz;
    backprop_real_sh_Lmax_dev(ux, uy, uz, ir, c_dm.lmax, dE_dr, y, ya, gx, gy, gz);
    fix += gx; fiy += gy; fiz += gz;
    atomicAdd(&d_f[3 * j + 0], -gx);
    atomicAdd(&d_f[3 * j + 1], -gy);
    atomicAdd(&d_f[3 * j + 2], -gz);
    v0 -= dx * gx; v1 -= dy * gy; v2 -= dz * gz;
    v3 -= dx * gy; v4 -= dx * gz; v5 -= dy * gz;
  }

  fix = subwarp_sum<G>(fix);
  fiy = subwarp_sum<G>(fiy);
  fiz = subwarp_sum<G>(fiz);
  if (lane == 0 && valid) {
    atomicAdd(&d_f[3 * i + 0], fix);
    atomicAdd(&d_f[3 * i + 1], fiy);
    atomicAdd(&d_f[3 * i + 2], fiz);
  }

  v0 = warp_sum(v0); v1 = warp_sum(v1); v2 = warp_sum(v2);
  v3 = warp_sum(v3); v4 = warp_sum(v4); v5 = warp_sum(v5);
  const int wid = threadIdx.x >> 5, wlane = threadIdx.x & 31;
  if (wlane == 0) {
    smem_vir[wid][0] = v0; smem_vir[wid][1] = v1; smem_vir[wid][2] = v2;
    smem_vir[wid][3] = v3; smem_vir[wid][4] = v4; smem_vir[wid][5] = v5;
  }
  __syncthreads();
  if (threadIdx.x < 6) {
    const double vs = smem_vir[0][threadIdx.x] + smem_vir[1][threadIdx.x]
                    + smem_vir[2][threadIdx.x] + smem_vir[3][threadIdx.x];
    atomicAdd(&d_ev_scalar[1 + threadIdx.x], vs);
  }
}

// =========================================================================
// Contraction, Product DAG Graph, Readout, Gate Projection, and ZBL Kernels
// =========================================================================

template <bool REVERSE>
__global__ void k_contract(
    int nlocal, std::size_t N_stride,
    const CudaContraction* __restrict__ contr, int contr_count,
    double* __restrict__ d_moments) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  for (int q = 0; q < contr_count; ++q) {
    const CudaContraction r = contr[q];
    if (REVERSE) {
      d_moments[static_cast<std::size_t>(r.src) * N_stride + i] +=
          r.c * d_moments[static_cast<std::size_t>(r.dst) * N_stride + i];
    } else {
      d_moments[static_cast<std::size_t>(r.dst) * N_stride + i] +=
          r.c * d_moments[static_cast<std::size_t>(r.src) * N_stride + i];
    }
  }
}

__global__ void k_graph_fwd(
    int i_beg, int i_end, std::size_t N_stride,
    const CudaProd* __restrict__ prods, int lo, int hi,
    int zero_beg, int zero_end,
    double* __restrict__ d_moments) {
  const int i = i_beg + blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= i_end) return;
  for (int m = zero_beg; m <= zero_end; ++m) {
    d_moments[static_cast<std::size_t>(m) * N_stride + i] = 0.0;
  }
  int cur_out = -1;
  double acc = 0.0;
  for (int q = lo; q < hi; ++q) {
    const CudaProd p = prods[q];
    if (p.out != cur_out || p.a == cur_out || p.b == cur_out) {
      if (cur_out >= 0) {
        d_moments[static_cast<std::size_t>(cur_out) * N_stride + i] = acc;
      }
      cur_out = p.out;
      acc = d_moments[static_cast<std::size_t>(cur_out) * N_stride + i];
    }
    const double va = d_moments[static_cast<std::size_t>(p.a) * N_stride + i];
    const double vb = d_moments[static_cast<std::size_t>(p.b) * N_stride + i];
    acc += p.c * va * vb;
  }
  if (cur_out >= 0) {
    d_moments[static_cast<std::size_t>(cur_out) * N_stride + i] = acc;
  }
}

__global__ void k_graph_rev(
    int i_beg, int i_end, std::size_t N_stride,
    const CudaProd* __restrict__ prods, int lo, int hi,
    const double* __restrict__ d_vals,
    double* __restrict__ d_adj) {
  const int i = i_beg + blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= i_end) return;
  int cur_out = -1;
  double vo = 0.0;
  for (int q = hi - 1; q >= lo; --q) {
    const CudaProd p = prods[q];
    if (p.out != cur_out) {
      cur_out = p.out;
      vo = d_adj[static_cast<std::size_t>(cur_out) * N_stride + i];
    }
    if (p.a == p.b) {
      const double va = d_vals[static_cast<std::size_t>(p.a) * N_stride + i];
      d_adj[static_cast<std::size_t>(p.a) * N_stride + i] += (2.0 * p.c) * vo * va;
      if (p.a == cur_out) cur_out = -1;
    } else {
      const double z = p.c * vo;
      const double va = d_vals[static_cast<std::size_t>(p.a) * N_stride + i];
      const double vb = d_vals[static_cast<std::size_t>(p.b) * N_stride + i];
      d_adj[static_cast<std::size_t>(p.a) * N_stride + i] += z * vb;
      d_adj[static_cast<std::size_t>(p.b) * N_stride + i] += z * va;
      if (p.a == cur_out || p.b == cur_out) cur_out = -1;
    }
  }
}

__global__ void k_outer_readout_and_seed(
    int i_beg, int i_end, std::size_t N_stride,
    int adj_zero_min, int adj_zero_max,
    const int* __restrict__ d_type,
    const double* __restrict__ d_outer_moments,
    const double* __restrict__ d_gate_moments,
    double* __restrict__ d_outer_adj,
    double* __restrict__ d_site_energy,
    double* __restrict__ d_ev_scalar) {
  const int i = i_beg + blockIdx.x * blockDim.x + threadIdx.x;
  double E = 0.0;
  if (i < i_end) {
    for (int m = adj_zero_min; m <= adj_zero_max; ++m) {
      d_outer_adj[static_cast<std::size_t>(m) * N_stride + i] = 0.0;
    }
    const int ti = d_type[i];
    const double sv = c_dm.species_coeffs[ti];
    const double bv = c_dm.shift_coeffs[ti];
    const double sp_fac = c_dm.species_readout ? 1.0 : sv;
    const int S = c_dm.S;
    const double* __restrict__ lrow = c_dm.linear_coeffs + (c_dm.species_readout ? static_cast<std::size_t>(ti) * S : 0);
    E = sv + bv;
    for (int q = 0; q < S; ++q) {
      const int m = c_dm.scalar_mapping[q];
      const double w = sp_fac * lrow[q];
      E += w * d_outer_moments[static_cast<std::size_t>(m) * N_stride + i];
      d_outer_adj[static_cast<std::size_t>(m) * N_stride + i] += w;
    }
    if (c_dm.gate_readout_enabled) {
      const int Q = c_dm.Q;
      for (int q = 0; q < Q; ++q) {
        E += sp_fac * c_dm.gate_readout[q] * d_gate_moments[static_cast<std::size_t>(c_dm.gate_nodes[q]) * N_stride + i];
      }
    }
    d_site_energy[i] = E;
  }
  E = warp_sum(E);
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&d_ev_scalar[0], E);
  }
}

__global__ void k_gate_project_fwd(
    int i_beg, int i_end, std::size_t N_stride,
    const double* __restrict__ d_gate_moments,
    double* __restrict__ d_gate,
    double* __restrict__ d_mix_hidden) {
  const int i = i_beg + blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= i_end) return;
  const int F = c_dm.F, Q = c_dm.Q;
  double* __restrict__ go = d_gate + static_cast<std::size_t>(i) * c_dm.mix.comm;

  if (c_dm.mix_tanh) {
    const int K = c_dm.K;
    const double* __restrict__ W = c_dm.gate_weights_T;
    const double* __restrict__ up = W + static_cast<std::size_t>(K) * Q;
    double* __restrict__ hid = d_mix_hidden + static_cast<std::size_t>(i) * K;
    for (int mu = 0; mu < F; ++mu) go[mu] = 0.0;
    for (int k = 0; k < K; ++k) {
      const double* __restrict__ down = W + static_cast<std::size_t>(k) * Q;
      double a = 0.0;
      for (int q = 0; q < Q; ++q) a += down[q] * d_gate_moments[static_cast<std::size_t>(c_dm.gate_nodes[q]) * N_stride + i];
      const double hk = tanh(a);
      hid[k] = hk;
      for (int mu = 0; mu < F; ++mu) go[mu] += up[static_cast<std::size_t>(mu) * K + k] * hk;
    }
  } else {
    const double* __restrict__ WT = c_dm.gate_weights_T;
    if (F == 24) {
      double acc[24];
      #pragma unroll
      for (int mu = 0; mu < 24; ++mu) acc[mu] = 0.0;
      for (int q = 0; q < Q; ++q) {
        const double mv = d_gate_moments[static_cast<std::size_t>(c_dm.gate_nodes[q]) * N_stride + i];
        const double* __restrict__ wrow = WT + static_cast<std::size_t>(q) * 24;
        #pragma unroll
        for (int mu = 0; mu < 24; ++mu) acc[mu] += wrow[mu] * mv;
      }
      #pragma unroll
      for (int mu = 0; mu < 24; ++mu) go[mu] = acc[mu];
    } else {
      for (int mu = 0; mu < F; ++mu) go[mu] = 0.0;
      for (int q = 0; q < Q; ++q) {
        const double mv = d_gate_moments[static_cast<std::size_t>(c_dm.gate_nodes[q]) * N_stride + i];
        const double* __restrict__ wrow = WT + static_cast<std::size_t>(q) * F;
        for (int mu = 0; mu < F; ++mu) go[mu] += wrow[mu] * mv;
      }
    }
  }
}

__global__ void k_gate_project_rev(
    int i_beg, int i_end, std::size_t N_stride,
    int adj_zero_min, int adj_zero_max,
    const int* __restrict__ d_type,
    const double* __restrict__ d_gate_adj,
    const double* __restrict__ d_mix_hidden,
    double* __restrict__ d_gate_moment_adj) {
  const int i = i_beg + blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= i_end) return;
  for (int m = adj_zero_min; m <= adj_zero_max; ++m) {
    d_gate_moment_adj[static_cast<std::size_t>(m) * N_stride + i] = 0.0;
  }
  const int F = c_dm.F, Q = c_dm.Q;
  const double* __restrict__ ga = d_gate_adj + static_cast<std::size_t>(i) * c_dm.mix.comm;

  if (c_dm.mix_tanh) {
    const int K = c_dm.K;
    const double* __restrict__ W = c_dm.gate_weights_T;
    const double* __restrict__ up = W + static_cast<std::size_t>(K) * Q;
    const double* __restrict__ hid = d_mix_hidden + static_cast<std::size_t>(i) * K;
    for (int k = 0; k < K; ++k) {
      double a = 0.0;
      for (int mu = 0; mu < F; ++mu) a += up[static_cast<std::size_t>(mu) * K + k] * ga[mu];
      a *= (1.0 - hid[k] * hid[k]);
      const double* __restrict__ down = W + static_cast<std::size_t>(k) * Q;
      for (int q = 0; q < Q; ++q) {
        d_gate_moment_adj[static_cast<std::size_t>(c_dm.gate_nodes[q]) * N_stride + i] += a * down[q];
      }
    }
  } else {
    const double* __restrict__ WT = c_dm.gate_weights_T;
    if (F == 24) {
      double galoc[24];
      #pragma unroll
      for (int mu = 0; mu < 24; ++mu) galoc[mu] = ga[mu];
      for (int q = 0; q < Q; ++q) {
        const double* __restrict__ wrow = WT + static_cast<std::size_t>(q) * 24;
        double acc = 0.0;
        #pragma unroll
        for (int mu = 0; mu < 24; ++mu) acc += galoc[mu] * wrow[mu];
        d_gate_moment_adj[static_cast<std::size_t>(c_dm.gate_nodes[q]) * N_stride + i] += acc;
      }
    } else {
      for (int q = 0; q < Q; ++q) {
        const double* __restrict__ wrow = WT + static_cast<std::size_t>(q) * F;
        double acc = 0.0;
        for (int mu = 0; mu < F; ++mu) acc += ga[mu] * wrow[mu];
        d_gate_moment_adj[static_cast<std::size_t>(c_dm.gate_nodes[q]) * N_stride + i] += acc;
      }
    }
  }

  if (c_dm.gate_readout_enabled) {
    const int ti = d_type[i];
    const double sp_fac = c_dm.species_readout ? 1.0 : c_dm.species_coeffs[ti];
    for (int q = 0; q < Q; ++q) {
      d_gate_moment_adj[static_cast<std::size_t>(c_dm.gate_nodes[q]) * N_stride + i] += sp_fac * c_dm.gate_readout[q];
    }
  }
}

template <int G>
__global__ void k_zbl(
    int nlocal,
    const double* __restrict__ d_x,
    const int* __restrict__ d_type,
    const int* __restrict__ d_row_ptr,
    const int* __restrict__ d_col_idx,
    double* __restrict__ d_f,
    double* __restrict__ d_site_energy,
    double* __restrict__ d_ev_scalar) {
  constexpr int ATOMS_PER_BLK = 128 / G;
  __shared__ double smem_ev[4][7];

  const int atom_in_blk = threadIdx.x / G;
  const int lane = threadIdx.x & (G - 1);
  const int i = blockIdx.x * ATOMS_PER_BLK + atom_in_blk;
  const bool valid = (i < nlocal);

  double xi = 0.0, yi = 0.0, zi = 0.0;
  int ti = 0, e_beg = 0, e_end = 0;
  if (valid) {
    xi = d_x[3 * i + 0]; yi = d_x[3 * i + 1]; zi = d_x[3 * i + 2];
    ti = d_type[i];
    e_beg = d_row_ptr[i]; e_end = d_row_ptr[i + 1];
  }

  const int C = c_dm.C;
  double ei = 0.0, fix = 0.0, fiy = 0.0, fiz = 0.0;
  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;

  for (int e = e_beg + lane; e < e_end; e += G) {
    const int j = d_col_idx[e];
    const double dx = d_x[3 * j + 0] - xi;
    const double dy = d_x[3 * j + 1] - yi;
    const double dz = d_x[3 * j + 2] - zi;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (!(r2 > 0.0)) continue;
    const int tj = d_type[j];
    const int pair = ti * C + tj;
    const double outer_cut = c_dm.zbl_outer[pair];
    if (r2 >= outer_cut * outer_cut) continue;
    const double r = sqrt(r2);
    if (r >= outer_cut) continue;

    const CudaZBLConst c = c_dm.zbl_consts[pair];
    const double inner_cut = c_dm.zbl_inner[pair];
    const double coeffs[4] = {0.18175, 0.50986, 0.28022, 0.02817};
    const double exps[4]   = {3.1998, 0.94229, 0.4029, 0.20162};
    const double x = c.screening_inv * r;
    double phi = 0.0, dphi = 0.0;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const double ev = exp(-exps[q] * x);
      phi += coeffs[q] * ev;
      dphi -= coeffs[q] * exps[q] * c.screening_inv * ev;
    }
    const double ir = 1.0 / r;
    const double base_e = c.prefactor * phi * ir;
    const double base_d = c.prefactor * (dphi * ir - phi * ir * ir);
    double sw = 1.0, dsw = 0.0;
    if (r > inner_cut) {
      const double pf = kPi / (outer_cut - inner_cut);
      sw = 0.5 * cos(pf * (r - inner_cut)) + 0.5;
      dsw = -0.5 * pf * sin(pf * (r - inner_cut));
    }
    const double pe = 0.5 * (sw * base_e);
    const double pd = 0.5 * (sw * base_d + dsw * base_e) * ir;
    const double gx = pd * dx, gy = pd * dy, gz = pd * dz;
    ei += pe;
    fix += gx; fiy += gy; fiz += gz;
    atomicAdd(&d_f[3 * j + 0], -gx);
    atomicAdd(&d_f[3 * j + 1], -gy);
    atomicAdd(&d_f[3 * j + 2], -gz);
    v0 -= dx * gx; v1 -= dy * gy; v2 -= dz * gz;
    v3 -= dx * gy; v4 -= dx * gz; v5 -= dy * gz;
  }

  ei  = subwarp_sum<G>(ei);
  fix = subwarp_sum<G>(fix);
  fiy = subwarp_sum<G>(fiy);
  fiz = subwarp_sum<G>(fiz);
  if (lane == 0 && valid) {
    d_site_energy[i] += ei;
    atomicAdd(&d_f[3 * i + 0], fix);
    atomicAdd(&d_f[3 * i + 1], fiy);
    atomicAdd(&d_f[3 * i + 2], fiz);
  }

  const double e_warp = warp_sum((lane == 0 && valid) ? ei : 0.0);
  v0 = warp_sum(v0); v1 = warp_sum(v1); v2 = warp_sum(v2);
  v3 = warp_sum(v3); v4 = warp_sum(v4); v5 = warp_sum(v5);
  const int wid = threadIdx.x >> 5, wlane = threadIdx.x & 31;
  if (wlane == 0) {
    smem_ev[wid][0] = e_warp;
    smem_ev[wid][1] = v0; smem_ev[wid][2] = v1; smem_ev[wid][3] = v2;
    smem_ev[wid][4] = v3; smem_ev[wid][5] = v4; smem_ev[wid][6] = v5;
  }
  __syncthreads();
  if (threadIdx.x < 7) {
    const double s = smem_ev[0][threadIdx.x] + smem_ev[1][threadIdx.x]
                   + smem_ev[2][threadIdx.x] + smem_ev[3][threadIdx.x];
    atomicAdd(&d_ev_scalar[threadIdx.x], s);
  }
}

} // anonymous namespace

// =========================================================================
// Context State & Host Orchestration
// =========================================================================

#include "sus2_sl_cuda_graph.cuh"
#include "sus2_sl_cuda_wbn.cuh"

struct CudaContext {
#ifdef SUS2_SL_KOKKOS_CUDA
  bool device_io = false;
#else
  static constexpr bool device_io = false;
#endif
  ProductPlan gate_plan,outer_plan;
  CudaWBN wbn;
  double *d_wbn_work=nullptr;
  std::size_t wbn_stride=0,wbn_shared=0;
  CudaPairColumn* d_columns=nullptr;
  CudaEndpointRow* d_endpoint_rows=nullptr;
  CudaEndpointTerm* d_endpoint_terms=nullptr;
  CudaGenerator* d_rot=nullptr;
  double *d_dir_w=nullptr,*d_amplitudes=nullptr;
  int device_id = 0;
  cudaStream_t stream = nullptr;
  DevModel dm{};
  std::vector<double> h_const_buf;
  std::size_t model_bytes = 0;
  std::size_t work_bytes = 0;

  // Precomputed ksi caching mode: 0=none, 1=pair (scaling_mode==0), 2=K (scaling_mode==2)
  int ksi_mode = 0;
  int dag_chunk = 4096;
  bool tile_projection=false,force_tile=false;

  // Immutable device model arrays
  double* d_scal = nullptr;
  double* d_gate_scal = nullptr;
  double* d_outer_rad_c = nullptr;
  double* d_gate_rad_c = nullptr;
  double* d_gate_fused_rad_c = nullptr;
  double* d_static_fused_rad_c = nullptr;
  double* d_effect_outer_type = nullptr;
  double* d_effect_gate_type = nullptr;
  double* d_effect_gate_add = nullptr;
  double* d_gate_rank_w = nullptr;
  double* d_outer_rank_w = nullptr;
  double* d_mix_inner_c = nullptr;
  double* d_mix_outer_c = nullptr;
  double* d_gate_weights_T = nullptr;
  int* d_gate_nodes = nullptr;
  double* d_gate_readout = nullptr;
  double* d_species_coeffs = nullptr;
  double* d_shift_coeffs = nullptr;
  double* d_linear_coeffs = nullptr;
  int* d_scalar_mapping = nullptr;
  std::int16_t* d_mu_m_to_basic = nullptr;
  CudaProd* d_products = nullptr;
  CudaContraction* d_gate_contr = nullptr;
  CudaContraction* d_outer_contr = nullptr;
  CudaZBLConst* d_zbl_consts = nullptr;
  double* d_zbl_inner = nullptr;
  double* d_zbl_outer = nullptr;

  int gate_zero_min = 0, gate_zero_max = -1;
  int gate_adj_zero_min = 0, gate_adj_zero_max = -1;
  int outer_zero_min = 0, outer_zero_max = -1;
  int outer_adj_zero_min = 0, outer_adj_zero_max = -1;
  bool gate_prod_above_prim = false;
  bool outer_prod_above_prim = false;

  int nlocal = 0, nall = 0, nghost = 0;
  std::size_t N_stride = 0;
  std::size_t raw_edges = 0;
  std::size_t edge_stride = 0;

  std::size_t cap_nlocal = 0;
  std::size_t cap_nall = 0;
  std::size_t cap_nghost = 0;
  std::size_t cap_edges = 0;
  // A single step, addressed by active CSR slot. No geometry, force
  // accumulator or environment survives into the next forward pass.
  double* d_mix_step = nullptr;
  std::size_t mix_cached = 0;
  std::size_t mix_stride = 0;
  std::size_t mix_budget = 0;

  // Pinned host buffers
  double* h_x = nullptr;
  int* h_type = nullptr;
  int* h_row_ptr = nullptr;
  int* h_col_idx = nullptr;
  double* h_f = nullptr;
  double* h_site_energy = nullptr;
  double* h_gate = nullptr;
  double* h_gate_adj = nullptr;
  double* h_ev_scalar = nullptr;

  // Dynamic device buffers
  double* d_x = nullptr;
  int* d_type = nullptr;
  int* d_row_ptr = nullptr;
  int* d_col_idx = nullptr;
  int* d_act_end = nullptr;
  int* d_act_j = nullptr;
  int* d_act_tj = nullptr;
  double* d_act_dx = nullptr;
  double* d_act_dy = nullptr;
  double* d_act_dz = nullptr;
  double* d_act_r = nullptr;
  double* d_act_ksi = nullptr;
  double* d_act_slope = nullptr;
  int* d_ghost_src = nullptr;
  double* d_f = nullptr;
  double* d_site_energy = nullptr;
  double* d_ev_scalar = nullptr;
  double* d_gate = nullptr;
  double* d_gate_adj = nullptr;
  double* d_gate_adj_comm = nullptr;
  double* d_source_signal = nullptr;
  double* d_gate_moments = nullptr;
  double* d_gate_moment_adj = nullptr;
  double* d_outer_moments = nullptr;
  double* d_outer_adj = nullptr;
  double* d_mix_hidden = nullptr;

  // Optional per-kernel CUDA event profiler (SUS2_SL_CUDA_PROFILE=1)
  bool prof_enabled = false;
  int prof_steps = 0;
  double prof_ms[12] = {};
  cudaEvent_t ev[13] = {};
};

#include "sus2_sl_cuda_mix.cuh"

static const CudaContext* g_loaded_const_ctx = nullptr;

static bool sync_const_symbols(const CudaContext* ctx, char* err_buf, std::size_t err_cap) {
  if (g_loaded_const_ctx == ctx) return true;
  if (!check_cuda(cudaMemcpyToSymbol(c_dm, &ctx->dm, sizeof(DevModel)), "copy c_dm", err_buf, err_cap))
    return false;
  if (!ctx->h_const_buf.empty()) {
    if (!check_cuda(cudaMemcpyToSymbol(c_wbuf, ctx->h_const_buf.data(),
                                       ctx->h_const_buf.size() * sizeof(double)),
                    "copy c_wbuf", err_buf, err_cap))
      return false;
  }
  g_loaded_const_ctx = ctx;
  return true;
}

int cuda_device_count() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
  return count;
}

void cuda_destroy(CudaContext* ctx) {
  if (!ctx) return;
  cudaSetDevice(ctx->device_id);
  if (ctx->prof_enabled && ctx->prof_steps > 0) {
    const double inv = 1.0 / static_cast<double>(ctx->prof_steps);
    std::fprintf(stderr,
      "[SUS2_CUDA_PROF steps=%d] h2d=%.3f act_build=%.3f gate_fwd=%.3f gate_dag=%.3f "
      "outer_fwd=%.3f outer_dag=%.3f outer_rev=%.3f gate_rev_dag=%.3f gate_rev=%.3f "
      "zbl_fold=%.3f d2h=%.3f ms/step (sum=%.3f ms)\n",
      ctx->prof_steps,
      ctx->prof_ms[0]*inv, ctx->prof_ms[1]*inv, ctx->prof_ms[2]*inv, ctx->prof_ms[3]*inv,
      ctx->prof_ms[4]*inv, ctx->prof_ms[5]*inv, ctx->prof_ms[6]*inv, ctx->prof_ms[7]*inv,
      ctx->prof_ms[8]*inv, ctx->prof_ms[9]*inv, ctx->prof_ms[10]*inv,
      (ctx->prof_ms[0]+ctx->prof_ms[1]+ctx->prof_ms[2]+ctx->prof_ms[3]+ctx->prof_ms[4]+
       ctx->prof_ms[5]+ctx->prof_ms[6]+ctx->prof_ms[7]+ctx->prof_ms[8]+ctx->prof_ms[9]+ctx->prof_ms[10])*inv);
  }
  for (int i = 0; i < 13; ++i) if (ctx->ev[i]) cudaEventDestroy(ctx->ev[i]);
  if (g_loaded_const_ctx == ctx) g_loaded_const_ctx = nullptr;
  if (ctx->stream) cudaStreamDestroy(ctx->stream);

  auto dfree = [](void* p) { if (p) cudaFree(p); };
  auto hfree = [](void* p) { if (p) cudaFreeHost(p); };

  dfree(ctx->gate_plan.terms); dfree(ctx->gate_plan.rows);
  dfree(ctx->outer_plan.terms); dfree(ctx->outer_plan.rows);
  dfree(ctx->d_endpoint_rows); dfree(ctx->d_endpoint_terms);
  dfree(ctx->d_columns); dfree(ctx->d_rot); dfree(ctx->d_dir_w); dfree(ctx->d_amplitudes);
  dfree(ctx->d_scal); dfree(ctx->d_gate_scal);
  dfree(ctx->d_outer_rad_c); dfree(ctx->d_gate_rad_c);
  dfree(ctx->d_gate_fused_rad_c); dfree(ctx->d_static_fused_rad_c);
  dfree(ctx->d_effect_outer_type); dfree(ctx->d_effect_gate_type); dfree(ctx->d_effect_gate_add);
  dfree(ctx->d_gate_rank_w); dfree(ctx->d_outer_rank_w);
  dfree(ctx->d_mix_inner_c); dfree(ctx->d_mix_outer_c);
  dfree(ctx->d_gate_weights_T); dfree(ctx->d_gate_nodes); dfree(ctx->d_gate_readout);
  dfree(ctx->d_species_coeffs); dfree(ctx->d_shift_coeffs); dfree(ctx->d_linear_coeffs);
  dfree(ctx->d_scalar_mapping); dfree(ctx->d_mu_m_to_basic);
  dfree(ctx->d_products); dfree(ctx->d_gate_contr); dfree(ctx->d_outer_contr);
  dfree(ctx->d_zbl_consts); dfree(ctx->d_zbl_inner); dfree(ctx->d_zbl_outer);

  dfree(ctx->d_x); dfree(ctx->d_type); dfree(ctx->d_row_ptr); dfree(ctx->d_col_idx);
  dfree(ctx->d_act_end); dfree(ctx->d_act_j); dfree(ctx->d_act_tj);
  dfree(ctx->d_mix_step);
  dfree(ctx->d_act_dx); dfree(ctx->d_act_dy); dfree(ctx->d_act_dz); dfree(ctx->d_act_r);
  dfree(ctx->d_act_ksi); dfree(ctx->d_act_slope);
  dfree(ctx->d_ghost_src); dfree(ctx->d_f); dfree(ctx->d_site_energy); dfree(ctx->d_ev_scalar);
  dfree(ctx->d_gate); dfree(ctx->d_gate_adj); dfree(ctx->d_gate_adj_comm);
  dfree(ctx->d_source_signal); dfree(ctx->d_gate_moments); dfree(ctx->d_gate_moment_adj);
  dfree(ctx->wbn.rows); dfree(ctx->wbn.terms); dfree(ctx->wbn.offset);
  dfree(ctx->wbn.weights); dfree(ctx->d_wbn_work);
  dfree(ctx->d_outer_moments); dfree(ctx->d_outer_adj); dfree(ctx->d_mix_hidden);

  hfree(ctx->h_x); hfree(ctx->h_type); hfree(ctx->h_row_ptr); hfree(ctx->h_col_idx);
  hfree(ctx->h_f); hfree(ctx->h_site_energy); hfree(ctx->h_gate); hfree(ctx->h_gate_adj);
  hfree(ctx->h_ev_scalar);

  delete ctx;
}

CudaContext* cuda_create(const CudaModelDesc& desc, int device_id,
                         char* err_buf, std::size_t err_cap,
                         char* info_buf, std::size_t info_cap) {
  int dev_count = 0;
  if (!check_cuda(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount", err_buf, err_cap) || dev_count <= 0) {
    set_err(err_buf, err_cap, "No CUDA devices available");
    return nullptr;
  }
  const int dev = ((device_id % dev_count) + dev_count) % dev_count;
  if (!check_cuda(cudaSetDevice(dev), "cudaSetDevice", err_buf, err_cap)) return nullptr;

  cudaDeviceProp prop{};
  if (!check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties", err_buf, err_cap)) return nullptr;
  if (info_buf && info_cap > 0) {
    std::snprintf(info_buf, info_cap, "%s (dev=%d/%d, SM=%d.%d, SMs=%d, mem=%.1fGB)",
                  prop.name, dev, dev_count, prop.major, prop.minor,
                  prop.multiProcessorCount, static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
  }

  CudaContext* ctx = new CudaContext();
  ctx->device_id = dev;
  if (!check_cuda(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking), "cudaStreamCreate", err_buf, err_cap)) {
    cuda_destroy(ctx);
    return nullptr;
  }

  if (const char* pe = std::getenv("SUS2_SL_CUDA_PROFILE")) {
    if (std::strcmp(pe, "1") == 0) {
      ctx->prof_enabled = true;
      for (int i = 0; i < 13; ++i) cudaEventCreate(&ctx->ev[i]);
    }
  }

  DevModel& dm = ctx->dm;
  dm.mix=desc.mix;
  dm.C = desc.species_count;
  dm.lmax = desc.lmax;
  dm.L = desc.lmax + 1;
  dm.H = dm.L * dm.L;
  dm.K = desc.kmax;
  dm.F = desc.radial_funcs;
  dm.R = desc.radial_size;
  dm.M = desc.moments;
  dm.nb = desc.basic_count;
  dm.S = desc.scalar_count;
  dm.rb_type = desc.rb_type;
  dm.cutoff_type = desc.cutoff_type;
  dm.cutoff_p = desc.cutoff_p;
  dm.scaling_mode = desc.scaling_mode;
  dm.rc = desc.max_dist;
  dm.rc2 = desc.max_dist * desc.max_dist;
  // Sharing over l is exact only for k-dependent (or global) scaling
  // and a common envelope. The asymmetric warp still depends on k.
  dm.bank_width = (dm.scaling_mode==2 || dm.scaling_mode==0)
                  && dm.mix.rc_angular==dm.rc ? dm.K : dm.F;
  dm.scaling = desc.scaling;
  dm.gated = desc.gated;
  dm.mix_basis = desc.mix_basis;
  dm.mix_tanh = desc.mix_tanh;
  dm.species_readout = desc.species_readout;
  dm.gate_readout_enabled = desc.gate_readout_enabled;
  dm.zbl_enabled = desc.zbl_enabled;
  dm.rank_fused_gate = desc.rank_fused_gate;
  dm.rank_fused_outer = desc.rank_fused_outer;
  dm.gate_type_all_ones = desc.gate_type_all_ones;
  dm.single_species_static = desc.single_species_static;
  dm.gate_rank = desc.gate_rank;
  dm.outer_rank = desc.outer_rank;
  dm.gate_begin = desc.gate_begin;
  dm.outer_begin = desc.outer_begin;
  dm.gate_prod_begin = desc.gate_prod_begin;
  dm.gate_prod_end = desc.gate_prod_end;
  dm.outer_prod_begin = desc.outer_prod_begin;
  dm.prod_count = desc.prod_count;
  dm.Q = desc.gate_node_count;
  dm.scal_size = desc.scal_size;
  dm.gate_scal_size = desc.gate_scal_size;
  dm.gate_contr_count = desc.gate_contr_count;
  dm.outer_contr_count = desc.outer_contr_count;

  const int max_out_ch = std::max(dm.nb, std::max(dm.gate_rank, dm.outer_rank) * dm.H);
  if (dm.lmax > kMaxL || (!dm.mix.extended && (dm.R > kMaxR || dm.F > kMaxF || dm.K > kMaxK || max_out_ch > 400))) {
    set_err(err_buf, err_cap, "Model dimensions exceed CUDA kernel static limits; falling back to CPU");
    cuda_destroy(ctx);
    return nullptr;
  }

  if(dm.mix.extended) {
    const char* env=std::getenv("SUS2_SL_CUDA_GATHER");
    const std::size_t budget=std::min<std::size_t>(49152,prop.sharedMemPerBlock)/sizeof(double);
    dm.mix.gather=(!env || std::strcmp(env,"0")) &&
        std::size_t(dm.outer_rank)*dm.F<=budget && std::size_t(dm.gate_rank)*dm.L<=budget;
    if(dm.mix.gather && std::size_t(std::max(mix_workspace(dm,true,true),
                                             mix_workspace(dm,false,true)))>budget)
      dm.mix.gather=false;
    // A radial column can be shared over output ranks. Use this only when
    // the complete active panel and adjoints fit the kernel's shared memory.
    const char* tile=std::getenv("SUS2_SL_CUDA_PANEL");
    dm.mix.panel=dm.mix.adaptive && !dm.mix.diagonal && !dm.mix.shared_n &&
        (!tile || std::strcmp(tile,"0")) &&
        (std::size_t(dm.F)+std::size_t(dm.L)*dm.outer_rank)*dm.R<=budget/2;
    if(dm.mix.panel && std::size_t(mix_workspace(dm,false,true))>budget)
      dm.mix.panel=false;
  }
  if (dm.mix.extended && dm.mix.j > 0) {
    ctx->mix_stride = 2ull * (dm.L+dm.mix.j) * dm.gate_rank + dm.mix.outputs;
    std::size_t mb = 128;
    if (const char* opt = std::getenv("SUS2_SL_CUDA_STEP_MB")) {
      char* end = nullptr;
      const auto v = std::strtoull(opt,&end,10);
      if (*opt && !*end && v <= 128) mb = std::size_t(v);
    }
    ctx->mix_budget = (mb*1024u*1024u)/(ctx->mix_stride*sizeof(double));
  }
  if (dm.mix.extended && sizeof(double)*std::max(mix_workspace(dm,true,true),
       mix_workspace(dm,false,true))>std::min<std::size_t>(49152,prop.sharedMemPerBlock)) {
    set_err(err_buf,err_cap,"mix-basis warp workspace exceeds available shared memory");
    cuda_destroy(ctx);
    return nullptr;
  }

  if(dm.gated && !dm.mix_tanh && dm.mix.outputs>0 && dm.Q>0) {
    const char* env=std::getenv("SUS2_SL_CUDA_GATE_TILE");
    ctx->force_tile=env && !std::strcmp(env,"1");
    ctx->tile_projection=ctx->force_tile ||
        (!env && dm.mix.outputs>=8 && dm.Q>=8 && std::size_t(dm.mix.outputs)*dm.Q>=512);
  }
  // Compute L2-resident chunk size for moment DAG passes (scales automatically to A100 40MB & V100 6MB L2!)
  {
    const std::size_t l2_bytes = (prop.l2CacheSize > 0) ? static_cast<std::size_t>(prop.l2CacheSize) : (6ULL << 20);
    const std::size_t target = (l2_bytes * 3) / 4;
    const std::size_t per_atom = 2ULL * static_cast<std::size_t>(std::max(dm.M, 1)) * sizeof(double);
    int ch = static_cast<int>(target / per_atom);
    ch = std::max(ch, 1280);
    ch = std::min(ch, 8192);
    ctx->dag_chunk = (ch / 32) * 32;
  }

  // Enable bit-exact precomputed tanh(x) cache across passes when RBChebyshev_sss & shared scaling!
  if (!dm.mix.extended && dm.rb_type == 0 && dm.gate_scal_size == 0) {
    if (dm.scaling_mode == 0) ctx->ksi_mode = 1;
    else if (dm.scaling_mode == 2 && dm.K <= 8) ctx->ksi_mode = 2;
  }

  // Pack small immutable weight tables into 48KB __constant__ cache
  auto pack_const = [&](const double* src, std::size_t cnt) -> int {
    if (!src || cnt == 0) return -1;
    if (ctx->h_const_buf.size() + cnt > static_cast<std::size_t>(kConstBufDoubles)) return -1;
    const int off = static_cast<int>(ctx->h_const_buf.size());
    ctx->h_const_buf.insert(ctx->h_const_buf.end(), src, src + cnt);
    return off;
  };
  dm.coff_outer_rad    = pack_const(desc.outer_rad_c, static_cast<std::size_t>(dm.F) * dm.R);
  dm.coff_gate_rad     = pack_const(desc.gate_rad_c, desc.gate_rad_c ? static_cast<std::size_t>(dm.F) * dm.R : 0);
  dm.coff_gate_fused   = pack_const(desc.gate_fused_rad_c, desc.gate_fused_rad_c ? static_cast<std::size_t>(dm.L) * dm.gate_rank * dm.R : 0);
  dm.coff_static_fused = pack_const(desc.static_fused_rad_c, desc.static_fused_rad_c ? static_cast<std::size_t>(dm.K) * dm.L * dm.outer_rank * dm.R : 0);
  dm.coff_outer_rw     = pack_const(desc.outer_rank_w, desc.outer_rank_w ? static_cast<std::size_t>(dm.L) * dm.outer_rank * dm.K : 0);
  dm.coff_gate_rw      = pack_const(desc.gate_rank_w, desc.gate_rank_w ? static_cast<std::size_t>(dm.L) * dm.gate_rank * dm.K : 0);
  dm.coff_mix_in       = pack_const(desc.mix_inner_c, desc.mix_inner_c ? static_cast<std::size_t>(dm.L) * dm.gate_rank * dm.K * dm.R : 0);
  dm.coff_mix_out      = pack_const(desc.mix_outer_c, desc.mix_outer_c ? static_cast<std::size_t>(dm.L) * dm.outer_rank * (dm.mix.diagonal ? 1 : dm.K) * dm.R : 0);

  // Compute safe zeroing ranges for moments & adjoints
  {
    const bool guf = dm.mix_basis || dm.rank_fused_gate;
    if (dm.gated) {
      int gprim_end = guf ? (dm.gate_begin + dm.gate_rank * dm.H) : dm.nb;
      bool above = guf;
      int gmin = guf ? dm.gate_begin : 0;
      int gmax = gprim_end - 1;
      for (int q = dm.gate_prod_begin; q < dm.gate_prod_end; ++q) {
        const auto& p = desc.products[q];
        if (p.out < gprim_end) above = false;
        gmin = std::min(gmin, std::min(p.a, std::min(p.b, p.out)));
        gmax = std::max(gmax, std::max(p.a, std::max(p.b, p.out)));
      }
      for (int q = 0; q < dm.Q; ++q) {
        gmin = std::min(gmin, desc.gate_nodes[q]);
        gmax = std::max(gmax, desc.gate_nodes[q]);
      }
      ctx->gate_prod_above_prim = above;
      ctx->gate_zero_min = above ? gprim_end : 0;
      ctx->gate_zero_max = above ? gmax : (dm.M - 1);
      ctx->gate_adj_zero_min = guf ? gmin : 0;
      ctx->gate_adj_zero_max = guf ? gmax : (dm.M - 1);
    }

    const bool ouf = dm.mix_basis || dm.rank_fused_outer;
    int oprim_end = ouf ? (dm.outer_begin + dm.outer_rank * dm.H * (desc.wbn.cross?2:1)) : dm.nb;
    bool above = ouf;
    int omin = ouf ? dm.outer_begin : 0;
    int omax = oprim_end - 1;
    for (int q = dm.outer_prod_begin; q < dm.prod_count; ++q) {
      const auto& p = desc.products[q];
      if (p.out < oprim_end) above = false;
      omin = std::min(omin, std::min(p.a, std::min(p.b, p.out)));
      omax = std::max(omax, std::max(p.a, std::max(p.b, p.out)));
    }
    for (int q = 0; q < dm.S; ++q) {
      omin = std::min(omin, desc.scalar_mapping[q]);
      omax = std::max(omax, desc.scalar_mapping[q]);
    }
    ctx->outer_prod_above_prim = above;
    ctx->outer_zero_min = above ? oprim_end : 0;
    ctx->outer_zero_max = above ? omax : (dm.M - 1);
    ctx->outer_adj_zero_min = ouf ? omin : 0;
    ctx->outer_adj_zero_max = ouf ? omax : (dm.M - 1);
  }

  std::vector<double> gw_buf;
  const double* gw_src = nullptr;
  std::size_t gw_count = 0;
  if (dm.gated && desc.gate_weights_flat && dm.Q > 0) {
    if (dm.mix_tanh) {
      gw_count = static_cast<std::size_t>(dm.K) * dm.Q + static_cast<std::size_t>(dm.F) * dm.K;
      gw_src = desc.gate_weights_flat;
    } else {
      gw_count = static_cast<std::size_t>(dm.Q) * dm.mix.outputs;
      gw_buf.resize(gw_count);
      for (int mu = 0; mu < dm.mix.outputs; ++mu)
        for (int q = 0; q < dm.Q; ++q)
          gw_buf[static_cast<std::size_t>(q) * dm.mix.outputs + mu] = desc.gate_weights_flat[static_cast<std::size_t>(mu) * dm.Q + q];
      gw_src = gw_buf.data();
    }
  }

  bool ok = true;
  if(desc.wbn.n){
    CudaWBN& w=ctx->wbn;
    w.n=desc.wbn.n;
    w.cross=desc.wbn.cross;
    ctx->wbn_stride=4ULL*w.n+dm.L;
    const auto bytes=ctx->wbn_stride*sizeof(double);
    ctx->wbn_shared=bytes<=32768 ? bytes : 0;
    ok=ok && cuda_alloc_copy(&w.rows,desc.wbn.rows,w.n,ctx->model_bytes,"wbn rows",err_buf,err_cap);
    ok=ok && cuda_alloc_copy(&w.terms,desc.wbn.terms,desc.wbn_terms,ctx->model_bytes,"wbn terms",err_buf,err_cap);
    ok=ok && cuda_alloc_copy(&w.offset,desc.wbn.offset,dm.H+w.n+1,ctx->model_bytes,"wbn offsets",err_buf,err_cap);
    ok=ok && cuda_alloc_copy(&w.weights,desc.wbn.weights,desc.wbn_weights,ctx->model_bytes,"wbn weights",err_buf,err_cap);
  }
  ok = ok && cuda_alloc_copy(&ctx->d_columns,desc.mix.keys,desc.mix.columns,ctx->model_bytes,"columns",err_buf,err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_rot,desc.mix.rot,(desc.mix.j+1)*(desc.mix.j+1),ctx->model_bytes,"rotations",err_buf,err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_dir_w,desc.mix.w,std::size_t(2)*desc.mix.columns*desc.mix.outputs,ctx->model_bytes,"directional weights",err_buf,err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_amplitudes,desc.mix.amp,desc.mix.amp_count,ctx->model_bytes,"amplitudes",err_buf,err_cap);
  const auto* cross_env=std::getenv("SUS2_SL_CUDA_CROSS_ROWS");
  if(dm.mix.j && (!cross_env || std::strcmp(cross_env,"0"))) {
    const auto count=dm.gate_rank*((dm.mix.j+1)*(dm.mix.j+1)-1);
    ok = ok && cuda_alloc_copy(&ctx->d_endpoint_rows,desc.mix.endpoints,count,
                              ctx->model_bytes,"direction rows",err_buf,err_cap);
    ok = ok && cuda_alloc_copy(&ctx->d_endpoint_terms,desc.mix.pull,desc.mix.pull_count,
                              ctx->model_bytes,"direction terms",err_buf,err_cap);
  }
  dm.mix.endpoints=ctx->d_endpoint_rows;
  dm.mix.pull=ctx->d_endpoint_terms;
  dm.mix.keys=ctx->d_columns;
  dm.mix.rot=ctx->d_rot;
  dm.mix.w=ctx->d_dir_w;
  dm.mix.amp=ctx->d_amplitudes;
  ok = ok && cuda_alloc_copy(&ctx->d_scal, desc.scal_coeffs, desc.scal_size, ctx->model_bytes, "d_scal", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_gate_scal, desc.gate_scal_coeffs, desc.gate_scal_size, ctx->model_bytes, "d_gate_scal", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_outer_rad_c, desc.outer_rad_c, static_cast<std::size_t>(dm.F) * dm.R, ctx->model_bytes, "d_outer_rad_c", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_gate_rad_c, desc.gate_rad_c, desc.gate_rad_c ? static_cast<std::size_t>(dm.F) * dm.R : 0, ctx->model_bytes, "d_gate_rad_c", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_gate_fused_rad_c, desc.gate_fused_rad_c, desc.gate_fused_rad_c ? static_cast<std::size_t>(dm.L) * dm.gate_rank * dm.R : 0, ctx->model_bytes, "d_gate_fused_rad_c", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_static_fused_rad_c, desc.static_fused_rad_c, desc.static_fused_rad_c ? static_cast<std::size_t>(dm.K) * dm.L * dm.outer_rank * dm.R : 0, ctx->model_bytes, "d_static_fused_rad_c", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_effect_outer_type, desc.effect_outer_type, static_cast<std::size_t>(dm.C) * dm.F, ctx->model_bytes, "d_effect_outer_type", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_effect_gate_type, desc.effect_gate_type, static_cast<std::size_t>(dm.C) * dm.F, ctx->model_bytes, "d_effect_gate_type", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_effect_gate_add, desc.effect_gate_add, static_cast<std::size_t>(dm.C) * dm.F, ctx->model_bytes, "d_effect_gate_add", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_gate_rank_w, desc.gate_rank_w, desc.gate_rank_w ? static_cast<std::size_t>(dm.L) * dm.gate_rank * dm.K : 0, ctx->model_bytes, "d_gate_rank_w", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_outer_rank_w, desc.outer_rank_w, desc.outer_rank_w ? static_cast<std::size_t>(dm.L) * dm.outer_rank * dm.K : 0, ctx->model_bytes, "d_outer_rank_w", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_mix_inner_c, desc.mix_inner_c, desc.mix_inner_c ? static_cast<std::size_t>(dm.L) * dm.gate_rank * dm.K * dm.R : 0, ctx->model_bytes, "d_mix_inner_c", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_mix_outer_c, desc.mix_outer_c, desc.mix_outer_c ? static_cast<std::size_t>(dm.L) * dm.outer_rank * (dm.mix.diagonal ? 1 : dm.K) * dm.R : 0, ctx->model_bytes, "d_mix_outer_c", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_gate_weights_T, gw_src, gw_count, ctx->model_bytes, "d_gate_weights_T", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_gate_nodes, desc.gate_nodes, dm.gated ? dm.Q : 0, ctx->model_bytes, "d_gate_nodes", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_gate_readout, desc.gate_readout, dm.gate_readout_enabled ? dm.Q : 0, ctx->model_bytes, "d_gate_readout", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_species_coeffs, desc.species_coeffs, dm.C, ctx->model_bytes, "d_species_coeffs", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_shift_coeffs, desc.shift_coeffs, dm.C, ctx->model_bytes, "d_shift_coeffs", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_linear_coeffs, desc.linear_coeffs, static_cast<std::size_t>(dm.species_readout ? dm.C : 1) * dm.S, ctx->model_bytes, "d_linear_coeffs", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_scalar_mapping, desc.scalar_mapping, dm.S, ctx->model_bytes, "d_scalar_mapping", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_mu_m_to_basic, desc.mu_m_to_basic, desc.mu_m_to_basic ? static_cast<std::size_t>(dm.F) * 9 : 0, ctx->model_bytes, "d_mu_m_to_basic", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_products, desc.products, dm.prod_count, ctx->model_bytes, "d_products", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_gate_contr, desc.gate_contr, desc.gate_contr_count, ctx->model_bytes, "d_gate_contr", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_outer_contr, desc.outer_contr, desc.outer_contr_count, ctx->model_bytes, "d_outer_contr", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_zbl_consts, desc.zbl_consts, dm.zbl_enabled ? static_cast<std::size_t>(dm.C) * dm.C : 0, ctx->model_bytes, "d_zbl_consts", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_zbl_inner, desc.zbl_inner, dm.zbl_enabled ? static_cast<std::size_t>(dm.C) * dm.C : 0, ctx->model_bytes, "d_zbl_inner", err_buf, err_cap);
  ok = ok && cuda_alloc_copy(&ctx->d_zbl_outer, desc.zbl_outer, dm.zbl_enabled ? static_cast<std::size_t>(dm.C) * dm.C : 0, ctx->model_bytes, "d_zbl_outer", err_buf, err_cap);

  if (dm.gated) ok=ok && ctx->gate_plan.build(desc.products,dm.gate_prod_begin,
      dm.gate_prod_end,dm.M,ctx->model_bytes,err_buf,err_cap);
  ok=ok && ctx->outer_plan.build(desc.products,dm.outer_prod_begin,
      dm.prod_count,dm.M,ctx->model_bytes,err_buf,err_cap);

  ok = ok && check_cuda(cudaMalloc(reinterpret_cast<void**>(&ctx->d_ev_scalar), 8 * sizeof(double)), "d_ev_scalar", err_buf, err_cap);
  ok = ok && check_cuda(cudaMallocHost(reinterpret_cast<void**>(&ctx->h_ev_scalar), 8 * sizeof(double)), "h_ev_scalar", err_buf, err_cap);

  if (!ok) {
    cuda_destroy(ctx);
    return nullptr;
  }

  dm.scal = ctx->d_scal; dm.gate_scal = ctx->d_gate_scal;
  dm.outer_rad_c = ctx->d_outer_rad_c; dm.gate_rad_c = ctx->d_gate_rad_c;
  dm.gate_fused_rad_c = ctx->d_gate_fused_rad_c; dm.static_fused_rad_c = ctx->d_static_fused_rad_c;
  dm.effect_outer_type = ctx->d_effect_outer_type; dm.effect_gate_type = ctx->d_effect_gate_type;
  dm.effect_gate_add = ctx->d_effect_gate_add;
  dm.gate_rank_w = ctx->d_gate_rank_w; dm.outer_rank_w = ctx->d_outer_rank_w;
  dm.mix_inner_c = ctx->d_mix_inner_c; dm.mix_outer_c = ctx->d_mix_outer_c;
  dm.gate_weights_T = ctx->d_gate_weights_T; dm.gate_nodes = ctx->d_gate_nodes;
  dm.gate_readout = ctx->d_gate_readout;
  dm.species_coeffs = ctx->d_species_coeffs; dm.shift_coeffs = ctx->d_shift_coeffs;
  dm.linear_coeffs = ctx->d_linear_coeffs; dm.scalar_mapping = ctx->d_scalar_mapping;
  dm.mu_m_to_basic = ctx->d_mu_m_to_basic; dm.products = ctx->d_products;
  dm.gate_contr = ctx->d_gate_contr; dm.outer_contr = ctx->d_outer_contr;
  dm.zbl_consts = ctx->d_zbl_consts; dm.zbl_inner = ctx->d_zbl_inner; dm.zbl_outer = ctx->d_zbl_outer;

  if (!sync_const_symbols(ctx, err_buf, err_cap)) {
    cuda_destroy(ctx);
    return nullptr;
  }
  return ctx;
}

static bool ensure_nlocal_cap(CudaContext* ctx, std::size_t nlocal, char* err_buf, std::size_t err_cap) {
  const std::size_t need = std::max<std::size_t>(nlocal, 1);
  const std::size_t stride_need = (need + 31) & ~std::size_t(31);
  if (stride_need <= ctx->cap_nlocal) return true;
  const std::size_t cap = ((stride_need + (stride_need >> 2) + 256) + 31) & ~std::size_t(31);

  auto realloc_dev = [&](auto** ptr, std::size_t count, const char* tag) -> bool {
    if (*ptr) { cudaFree(*ptr); *ptr = nullptr; }
    if (count == 0) return true;
    return check_cuda(cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(**ptr)), tag, err_buf, err_cap);
  };
  auto realloc_host = [&](auto** ptr, std::size_t count, const char* tag) -> bool {
    if (*ptr) { cudaFreeHost(*ptr); *ptr = nullptr; }
    if (count == 0) return true;
    return check_cuda(cudaMallocHost(reinterpret_cast<void**>(ptr), count * sizeof(**ptr)), tag, err_buf, err_cap);
  };

  const std::size_t M = static_cast<std::size_t>(ctx->dm.M);
  const std::size_t F = static_cast<std::size_t>(ctx->dm.mix.comm);
  bool ok = true;
  ok = ok && realloc_host(&ctx->h_row_ptr, cap + 1, "h_row_ptr");
  ok = ok && realloc_host(&ctx->h_site_energy, cap, "h_site_energy");
  ok = ok && realloc_dev(&ctx->d_row_ptr, cap + 1, "d_row_ptr");
  ok = ok && realloc_dev(&ctx->d_act_end, cap, "d_act_end");
  ok = ok && realloc_dev(&ctx->d_site_energy, cap, "d_site_energy");
  if(ctx->wbn.n)ok = ok && realloc_dev(&ctx->d_wbn_work,cap*ctx->wbn_stride,"d_wbn_work");
  ok = ok && realloc_dev(&ctx->d_outer_moments, cap * M, "d_outer_moments");
  ok = ok && realloc_dev(&ctx->d_outer_adj, cap * M, "d_outer_adj");
  if (ctx->dm.gated) {
    ok = ok && realloc_dev(&ctx->d_gate_moments, cap * M, "d_gate_moments");
    ok = ok && realloc_dev(&ctx->d_gate_moment_adj, cap * M, "d_gate_moment_adj");
    ok = ok && realloc_dev(&ctx->d_gate_adj_comm, cap * F, "d_gate_adj_comm");
    if (ctx->dm.mix_tanh) {
      ok = ok && realloc_dev(&ctx->d_mix_hidden, cap * static_cast<std::size_t>(ctx->dm.K), "d_mix_hidden");
    }
  }
  if (!ok) return false;
  ctx->cap_nlocal = cap;
  return true;
}

static bool ensure_nall_cap(CudaContext* ctx, std::size_t nall, char* err_buf, std::size_t err_cap) {
  const std::size_t need = std::max<std::size_t>(nall, 1);
  if (need <= ctx->cap_nall) return true;
  const std::size_t cap = need + (need >> 2) + 256;

  auto realloc_dev = [&](auto** ptr, std::size_t count, const char* tag) -> bool {
    if (*ptr) { cudaFree(*ptr); *ptr = nullptr; }
    if (count == 0) return true;
    return check_cuda(cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(**ptr)), tag, err_buf, err_cap);
  };
  auto realloc_host = [&](auto** ptr, std::size_t count, const char* tag) -> bool {
    if (*ptr) { cudaFreeHost(*ptr); *ptr = nullptr; }
    if (count == 0) return true;
    return check_cuda(cudaMallocHost(reinterpret_cast<void**>(ptr), count * sizeof(**ptr)), tag, err_buf, err_cap);
  };

  const std::size_t F = static_cast<std::size_t>(ctx->dm.mix.comm);
  bool ok = true;
  ok = ok && realloc_host(&ctx->h_x, cap * 3, "h_x");
  ok = ok && realloc_host(&ctx->h_type, cap, "h_type");
  ok = ok && realloc_host(&ctx->h_f, cap * 3, "h_f");
  ok = ok && realloc_dev(&ctx->d_x, cap * 3, "d_x");
  ok = ok && realloc_dev(&ctx->d_type, cap, "d_type");
  ok = ok && realloc_dev(&ctx->d_f, cap * 3, "d_f");
  if (ctx->dm.gated) {
    ok = ok && realloc_host(&ctx->h_gate, cap * F, "h_gate");
    ok = ok && realloc_host(&ctx->h_gate_adj, cap * F, "h_gate_adj");
    ok = ok && realloc_dev(&ctx->d_gate, cap * F, "d_gate");
    ok = ok && realloc_dev(&ctx->d_gate_adj, cap * F, "d_gate_adj");
    ok = ok && realloc_dev(&ctx->d_source_signal, cap * F, "d_source_signal");
  }
  if (!ok) return false;
  ctx->cap_nall = cap;
  return true;
}

static bool ensure_edges_cap(CudaContext* ctx, std::size_t raw_edges, char* err_buf, std::size_t err_cap) {
  const std::size_t need = std::max<std::size_t>(raw_edges, 1);
  if (need <= ctx->cap_edges) return true;
  const std::size_t cap = ((need + (need >> 2) + 4096) + 31) & ~std::size_t(31);

  auto realloc_dev = [&](auto** ptr, std::size_t count, const char* tag) -> bool {
    if (*ptr) { cudaFree(*ptr); *ptr = nullptr; }
    if (count == 0) return true;
    return check_cuda(cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(**ptr)), tag, err_buf, err_cap);
  };
  if (ctx->h_col_idx) { cudaFreeHost(ctx->h_col_idx); ctx->h_col_idx = nullptr; }

  bool ok = true;
  ok = ok && check_cuda(cudaMallocHost(reinterpret_cast<void**>(&ctx->h_col_idx), cap * sizeof(int)), "h_col_idx", err_buf, err_cap);
  ok = ok && realloc_dev(&ctx->d_col_idx, cap, "d_col_idx");
  ok = ok && realloc_dev(&ctx->d_act_j, cap, "d_act_j");
  ok = ok && realloc_dev(&ctx->d_act_tj, cap, "d_act_tj");
  ok = ok && realloc_dev(&ctx->d_act_dx, cap, "d_act_dx");
  ok = ok && realloc_dev(&ctx->d_act_dy, cap, "d_act_dy");
  ok = ok && realloc_dev(&ctx->d_act_dz, cap, "d_act_dz");
  ok = ok && realloc_dev(&ctx->d_act_r, cap, "d_act_r");
  if (ctx->ksi_mode == 1) {
    ok = ok && realloc_dev(&ctx->d_act_ksi, cap, "d_act_ksi");
    ok = ok && realloc_dev(&ctx->d_act_slope, cap, "d_act_slope");
  } else if (ctx->ksi_mode == 2) {
    ok = ok && realloc_dev(&ctx->d_act_ksi, cap * static_cast<std::size_t>(ctx->dm.K), "d_act_ksi_K");
  }
  if (!ok) return false;
  // Optional acceleration only. Limit by actual allocated CSR capacity,
  // use a prefix on dense steps and recompute the rest. A device unable
  // to fit the optional buffer can still run the original kernel.
  const std::size_t saved = std::min(cap, ctx->mix_budget);
  if (saved > ctx->mix_cached) {
    if (ctx->d_mix_step) {
      if (!check_cuda(cudaFree(ctx->d_mix_step), "free mix step", err_buf, err_cap)) return false;
      ctx->d_mix_step = nullptr;
      ctx->mix_cached = 0;
    }
    const auto rc = cudaMalloc(reinterpret_cast<void**>(&ctx->d_mix_step),
                               saved * ctx->mix_stride * sizeof(double));
    if (rc == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      ctx->d_mix_step = nullptr;
    } else if (!check_cuda(rc,"allocate mix step",err_buf,err_cap)) return false;
    else ctx->mix_cached = saved;
  }
  ctx->cap_edges = cap;
  return true;
}

bool cuda_prepare_step(CudaContext* ctx, int nlocal, int nall,
                       bool rebuild_csr, std::size_t raw_edges,
                       double** h_x_out, int** h_type_out,
                       int** h_row_ptr_out, int** h_col_idx_out,
                       char* err_buf, std::size_t err_cap) {
  if (!check_cuda(cudaSetDevice(ctx->device_id), "cudaSetDevice", err_buf, err_cap)) return false;
  if (!sync_const_symbols(ctx, err_buf, err_cap)) return false;
  if (!ensure_nlocal_cap(ctx, static_cast<std::size_t>(nlocal), err_buf, err_cap)) return false;
  if (!ensure_nall_cap(ctx, static_cast<std::size_t>(nall), err_buf, err_cap)) return false;
  if (rebuild_csr) {
    if (!ensure_edges_cap(ctx, raw_edges, err_buf, err_cap)) return false;
    ctx->raw_edges = raw_edges;
  }
  ctx->edge_stride = ctx->cap_edges;
  ctx->nlocal = nlocal;
  ctx->nall = nall;
  ctx->nghost = nall - nlocal;
  ctx->N_stride = (static_cast<std::size_t>(std::max(nlocal, 1)) + 31) & ~std::size_t(31);

  const std::size_t ksi_mult = (ctx->ksi_mode == 1) ? 2 : (ctx->ksi_mode == 2 ? static_cast<std::size_t>(ctx->dm.K) : 0);
  ctx->work_bytes =
      (ctx->cap_nlocal * ctx->wbn_stride + ctx->cap_nlocal * 2 * static_cast<std::size_t>(ctx->dm.M) * (ctx->dm.gated ? 2 : 1) +
       ctx->cap_nall * (6 + (ctx->dm.gated ? 3 * static_cast<std::size_t>(ctx->dm.mix.comm) : 0)) +
       ctx->mix_cached * ctx->mix_stride + ctx->cap_edges * (4 + ksi_mult)) * sizeof(double) +
      (ctx->cap_edges * 3 + ctx->cap_nlocal * 2 + ctx->cap_nall) * sizeof(int);

  *h_x_out = ctx->h_x;
  *h_type_out = ctx->h_type;
  if (h_row_ptr_out) *h_row_ptr_out = ctx->h_row_ptr;
  if (h_col_idx_out) *h_col_idx_out = ctx->h_col_idx;
  return true;
}

#ifdef SUS2_SL_KOKKOS_CUDA
bool cuda_prepare_device(CudaContext* ctx, int owned, int all, bool rebuild, std::size_t edges,
                         CudaDeviceStep& view, char* error, std::size_t capacity) {
  double* staging=nullptr;
  int* types=nullptr;
  ctx->device_io = true;
  if (!cuda_prepare_step(ctx, owned, all, rebuild, edges, &staging, &types,
                         nullptr, nullptr, error, capacity)) return false;
  view.offsets=ctx->d_row_ptr;
  view.neighbors=ctx->d_col_idx;
  view.types=ctx->d_type;
  view.positions=ctx->d_x;
  view.forces=ctx->d_f;
  view.signal=ctx->d_gate;
  view.adjoint=ctx->d_gate_adj;
  return true;
}
#endif

bool cuda_set_ghost_map(CudaContext* ctx, int nghost, const int* ghost_src,
                        char* err_buf, std::size_t err_cap) {
  if (nghost <= 0) return true;
  if (!check_cuda(cudaSetDevice(ctx->device_id), "cudaSetDevice", err_buf, err_cap)) return false;
  const std::size_t need = static_cast<std::size_t>(nghost);
  if (need > ctx->cap_nghost) {
    const std::size_t cap = need + (need >> 2) + 256;
    if (ctx->d_ghost_src) { cudaFree(ctx->d_ghost_src); ctx->d_ghost_src = nullptr; }
    if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&ctx->d_ghost_src), cap * sizeof(int)), "d_ghost_src", err_buf, err_cap))
      return false;
    ctx->cap_nghost = cap;
  }
  return check_cuda(cudaMemcpyAsync(ctx->d_ghost_src, ghost_src, need * sizeof(int),
                                    cudaMemcpyHostToDevice, ctx->stream),
                    "H2D ghost_src", err_buf, err_cap);
}

// Dispatch helpers for V2 edge kernels
template <bool GATE>
static void launch_edge_forward(CudaContext* ctx, double* d_moments) {
  const int nlocal = ctx->nlocal;
  if (nlocal <= 0) return;
  if(ctx->dm.mix.extended) {
    launch_cooperative_mix<GATE,false>(ctx,d_moments,nullptr);
    return;
  }
  const DevModel& dm = ctx->dm;
  const std::size_t Ns = ctx->N_stride;
  const std::size_t Es = ctx->edge_stride;
  const int G = (nlocal < 4096) ? 16 : 8;
  const int apb = 128 / G;
  const int grid = (nlocal + apb - 1) / apb;
  cudaStream_t st = ctx->stream;

  if (dm.lmax == 3 && dm.mix_basis) {
    const int rank = GATE ? dm.gate_rank : dm.outer_rank;
    const bool uk = (ctx->ksi_mode == 2);
    if (rank == 3 && dm.R == 10) {
      if (uk) {
        if (G == 16) k_mix_l3_forward_v2<16, 3, 10, GATE, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
        else         k_mix_l3_forward_v2<8,  3, 10, GATE, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
      } else {
        if (G == 16) k_mix_l3_forward_v2<16, 3, 10, GATE, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
        else         k_mix_l3_forward_v2<8,  3, 10, GATE, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
      }
      return;
    } else if (rank == 3 && dm.R == 8) {
      if (uk) {
        if (G == 16) k_mix_l3_forward_v2<16, 3, 8, GATE, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
        else         k_mix_l3_forward_v2<8,  3, 8, GATE, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
      } else {
        if (G == 16) k_mix_l3_forward_v2<16, 3, 8, GATE, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
        else         k_mix_l3_forward_v2<8,  3, 8, GATE, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
      }
      return;
    }
  } else if (dm.lmax == 3 && !dm.mix_basis) {
    if (!GATE && dm.single_species_static && dm.rank_fused_outer && dm.static_fused_rad_c) {
      if (dm.outer_rank == 2) {
        const bool uk = (ctx->ksi_mode == 2);
        if (dm.R == 10) {
          if (uk) {
            if (G == 16) k_static_l3_forward_v2<16, 2, 10, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
            else         k_static_l3_forward_v2<8,  2, 10, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
          } else {
            if (G == 16) k_static_l3_forward_v2<16, 2, 10, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
            else         k_static_l3_forward_v2<8,  2, 10, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
          }
          return;
        } else {
          if (G == 16) k_static_l3_forward_v2<16, 2, 0, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
          else         k_static_l3_forward_v2<8,  2, 0, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
          return;
        }
      }
    }
    if (GATE && dm.rank_fused_gate && dm.gate_type_all_ones && dm.scaling_mode == 0 && dm.gate_fused_rad_c) {
      if (dm.gate_rank == 3) {
        const bool uk = (ctx->ksi_mode == 1);
        if (uk) {
          if (G == 16) k_gate_prefused_l3_forward_v2<16, 3, true><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
          else         k_gate_prefused_l3_forward_v2<8,  3, true><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
        } else {
          if (G == 16) k_gate_prefused_l3_forward_v2<16, 3, false><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
          else         k_gate_prefused_l3_forward_v2<8,  3, false><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
        }
        return;
      } else if (dm.gate_rank == 2) {
        const bool uk = (ctx->ksi_mode == 1);
        if (uk) {
          if (G == 16) k_gate_prefused_l3_forward_v2<16, 2, true><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
          else         k_gate_prefused_l3_forward_v2<8,  2, true><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
        } else {
          if (G == 16) k_gate_prefused_l3_forward_v2<16, 2, false><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
          else         k_gate_prefused_l3_forward_v2<8,  2, false><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_moments);
        }
        return;
      }
    }
    const bool use_fused = GATE ? dm.rank_fused_gate : dm.rank_fused_outer;
    const int rank = GATE ? dm.gate_rank : dm.outer_rank;
    if (use_fused && rank == 3 && dm.R == 8) {
      if (ctx->ksi_mode == 1) {
        if (G == 16) k_legacy_rankfused_l3_forward_v2<16, 3, 8, GATE, 1><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
        else         k_legacy_rankfused_l3_forward_v2<8,  3, 8, GATE, 1><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
      } else {
        if (G == 16) k_legacy_rankfused_l3_forward_v2<16, 3, 8, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
        else         k_legacy_rankfused_l3_forward_v2<8,  3, 8, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
      }
      return;
    } else if (use_fused && rank == 3 && dm.R == 10) {
      if (G == 16) k_legacy_rankfused_l3_forward_v2<16, 3, 10, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
      else         k_legacy_rankfused_l3_forward_v2<8,  3, 10, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
      return;
    } else if (use_fused && rank == 2) {
      if (G == 16) k_legacy_rankfused_l3_forward_v2<16, 2, 0, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
      else         k_legacy_rankfused_l3_forward_v2<8,  2, 0, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_moments);
      return;
    }
  }

  if (G == 16) k_generic_forward<16, GATE><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_source_signal, d_moments);
  else         k_generic_forward<8,  GATE><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_source_signal, d_moments);
}

template <bool GATE>
static void launch_edge_reverse(CudaContext* ctx, const double* d_adj) {
  const int nlocal = ctx->nlocal;
  if (nlocal <= 0) return;
  if(ctx->dm.mix.extended) {
    launch_cooperative_mix<GATE,true>(ctx,nullptr,d_adj);
    return;
  }
  const DevModel& dm = ctx->dm;
  const std::size_t Ns = ctx->N_stride;
  const std::size_t Es = ctx->edge_stride;
  const int G = (nlocal < 4096) ? 16 : 8;
  const int apb = 128 / G;
  const int grid = (nlocal + apb - 1) / apb;
  cudaStream_t st = ctx->stream;

  if (dm.lmax == 3 && dm.mix_basis) {
    const int rank = GATE ? dm.gate_rank : dm.outer_rank;
    const bool uk = (ctx->ksi_mode == 2);
    if (rank == 3 && dm.R == 10) {
      if (uk) {
        if (G == 16) k_mix_l3_reverse_v2<16, 3, 10, GATE, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
        else         k_mix_l3_reverse_v2<8,  3, 10, GATE, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
      } else {
        if (G == 16) k_mix_l3_reverse_v2<16, 3, 10, GATE, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
        else         k_mix_l3_reverse_v2<8,  3, 10, GATE, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
      }
      return;
    } else if (rank == 3 && dm.R == 8) {
      if (uk) {
        if (G == 16) k_mix_l3_reverse_v2<16, 3, 8, GATE, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
        else         k_mix_l3_reverse_v2<8,  3, 8, GATE, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
      } else {
        if (G == 16) k_mix_l3_reverse_v2<16, 3, 8, GATE, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
        else         k_mix_l3_reverse_v2<8,  3, 8, GATE, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
      }
      return;
    }
  } else if (dm.lmax == 3 && !dm.mix_basis) {
    if (!GATE && dm.single_species_static && dm.rank_fused_outer && dm.static_fused_rad_c) {
      if (dm.outer_rank == 2) {
        const bool uk = (ctx->ksi_mode == 2);
        if (dm.R == 10) {
          if (uk) {
            if (G == 16) k_static_l3_reverse_v2<16, 2, 10, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_adj, ctx->d_f, ctx->d_ev_scalar);
            else         k_static_l3_reverse_v2<8,  2, 10, true><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_adj, ctx->d_f, ctx->d_ev_scalar);
          } else {
            if (G == 16) k_static_l3_reverse_v2<16, 2, 10, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_adj, ctx->d_f, ctx->d_ev_scalar);
            else         k_static_l3_reverse_v2<8,  2, 10, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_adj, ctx->d_f, ctx->d_ev_scalar);
          }
          return;
        } else {
          if (G == 16) k_static_l3_reverse_v2<16, 2, 0, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_adj, ctx->d_f, ctx->d_ev_scalar);
          else         k_static_l3_reverse_v2<8,  2, 0, false><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, d_adj, ctx->d_f, ctx->d_ev_scalar);
          return;
        }
      }
    }
    if (GATE && dm.rank_fused_gate && dm.gate_type_all_ones && dm.scaling_mode == 0 && dm.gate_fused_rad_c) {
      if (dm.gate_rank == 3) {
        const bool uk = (ctx->ksi_mode == 1);
        if (uk) {
          if (G == 16) k_gate_prefused_l3_reverse_v2<16, 3, true><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, d_adj, ctx->d_f, ctx->d_ev_scalar);
          else         k_gate_prefused_l3_reverse_v2<8,  3, true><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, d_adj, ctx->d_f, ctx->d_ev_scalar);
        } else {
          if (G == 16) k_gate_prefused_l3_reverse_v2<16, 3, false><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, d_adj, ctx->d_f, ctx->d_ev_scalar);
          else         k_gate_prefused_l3_reverse_v2<8,  3, false><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, d_adj, ctx->d_f, ctx->d_ev_scalar);
        }
        return;
      } else if (dm.gate_rank == 2) {
        const bool uk = (ctx->ksi_mode == 1);
        if (uk) {
          if (G == 16) k_gate_prefused_l3_reverse_v2<16, 2, true><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, d_adj, ctx->d_f, ctx->d_ev_scalar);
          else         k_gate_prefused_l3_reverse_v2<8,  2, true><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, d_adj, ctx->d_f, ctx->d_ev_scalar);
        } else {
          if (G == 16) k_gate_prefused_l3_reverse_v2<16, 2, false><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, d_adj, ctx->d_f, ctx->d_ev_scalar);
          else         k_gate_prefused_l3_reverse_v2<8,  2, false><<<grid, 128, 0, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, d_adj, ctx->d_f, ctx->d_ev_scalar);
        }
        return;
      }
    }
    const bool use_fused = GATE ? dm.rank_fused_gate : dm.rank_fused_outer;
    const int rank = GATE ? dm.gate_rank : dm.outer_rank;
    if (use_fused && rank == 3 && dm.R == 8) {
      if (ctx->ksi_mode == 1) {
        if (G == 16) k_legacy_rankfused_l3_reverse_v2<16, 3, 8, GATE, 1><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
        else         k_legacy_rankfused_l3_reverse_v2<8,  3, 8, GATE, 1><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
      } else {
        if (G == 16) k_legacy_rankfused_l3_reverse_v2<16, 3, 8, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
        else         k_legacy_rankfused_l3_reverse_v2<8,  3, 8, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
      }
      return;
    } else if (use_fused && rank == 3 && dm.R == 10) {
      if (G == 16) k_legacy_rankfused_l3_reverse_v2<16, 3, 10, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
      else         k_legacy_rankfused_l3_reverse_v2<8,  3, 10, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
      return;
    } else if (use_fused && rank == 2) {
      if (G == 16) k_legacy_rankfused_l3_reverse_v2<16, 2, 0, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
      else         k_legacy_rankfused_l3_reverse_v2<8,  2, 0, GATE, 0><<<grid, 128, 0, st>>>(nlocal, Ns, Es, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
      return;
    }
  }

  const bool use_fused = dm.mix_basis || (GATE ? dm.rank_fused_gate : dm.rank_fused_outer);
  const int rank = GATE ? dm.gate_rank : dm.outer_rank;
  const int out_count = use_fused ? (rank * dm.H) : dm.nb;
  const int G_gen = (out_count > 350) ? 16 : G;
  const int apb_gen = 128 / G_gen;
  const int grid_gen = (nlocal + apb_gen - 1) / apb_gen;
  const std::size_t smem_bytes = static_cast<std::size_t>(apb_gen) * static_cast<std::size_t>(out_count) * sizeof(double);
  if (G_gen == 16) k_generic_reverse<16, GATE><<<grid_gen, 128, smem_bytes, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
  else             k_generic_reverse<8,  GATE><<<grid_gen, 128, smem_bytes, st>>>(nlocal, Ns, ctx->d_type, ctx->d_row_ptr, ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz, ctx->d_act_r, ctx->d_source_signal, d_adj, ctx->d_f, ctx->d_gate_adj, ctx->d_ev_scalar);
}

#define REC_EV(idx) do { if (ctx->prof_enabled) cudaEventRecord(ctx->ev[(idx)], st); } while(0)

bool cuda_begin(CudaContext* ctx, bool rebuild_csr, bool use_gpu_ghost_sync,
                double** h_gate_out, char* err_buf, std::size_t err_cap) {
  if (!check_cuda(cudaSetDevice(ctx->device_id), "cudaSetDevice", err_buf, err_cap)) return false;
  const int nlocal = ctx->nlocal;
  const int nall = ctx->nall;
  const DevModel& dm = ctx->dm;
  cudaStream_t st = ctx->stream;

  REC_EV(0);
  if (rebuild_csr && !ctx->device_io) {
    if (!check_cuda(cudaMemcpyAsync(ctx->d_row_ptr, ctx->h_row_ptr, static_cast<std::size_t>(nlocal + 1) * sizeof(int),
                                    cudaMemcpyHostToDevice, st), "H2D row_ptr", err_buf, err_cap)) return false;
    if (ctx->raw_edges > 0) {
      if (!check_cuda(cudaMemcpyAsync(ctx->d_col_idx, ctx->h_col_idx, ctx->raw_edges * sizeof(int),
                                      cudaMemcpyHostToDevice, st), "H2D col_idx", err_buf, err_cap)) return false;
    }
  }
  if (nall > 0 && !ctx->device_io) {
    if (!check_cuda(cudaMemcpyAsync(ctx->d_x, ctx->h_x, static_cast<std::size_t>(nall) * 3 * sizeof(double),
                                    cudaMemcpyHostToDevice, st), "H2D x", err_buf, err_cap)) return false;
    if (!check_cuda(cudaMemcpyAsync(ctx->d_type, ctx->h_type, static_cast<std::size_t>(nall) * sizeof(int),
                                    cudaMemcpyHostToDevice, st), "H2D type", err_buf, err_cap)) return false;
  }
  if (nall > 0) {
    if (!check_cuda(cudaMemsetAsync(ctx->d_f, 0, static_cast<std::size_t>(nall) * 3 * sizeof(double), st),
                    "memset d_f", err_buf, err_cap)) return false;
  }
  if (!check_cuda(cudaMemsetAsync(ctx->d_ev_scalar, 0, 8 * sizeof(double), st),
                  "memset d_ev_scalar", err_buf, err_cap)) return false;
  REC_EV(1);

  // Build compacted active edge geometry + precomputed tanh(x) ONCE for all 2 or 4 passes!
  if (nlocal > 0) {
    const int grid_act = (nlocal + 3) / 4; // 4 warps/block = 128 threads/block
    if (ctx->ksi_mode == 1) {
      k_build_active_edges<1><<<grid_act, 128, 0, st>>>(
          nlocal, ctx->edge_stride, ctx->d_x, ctx->d_type, ctx->d_row_ptr, ctx->d_col_idx,
          ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz,
          ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, ctx->d_ev_scalar);
    } else if (ctx->ksi_mode == 2) {
      k_build_active_edges<2><<<grid_act, 128, 0, st>>>(
          nlocal, ctx->edge_stride, ctx->d_x, ctx->d_type, ctx->d_row_ptr, ctx->d_col_idx,
          ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz,
          ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, ctx->d_ev_scalar);
    } else {
      k_build_active_edges<0><<<grid_act, 128, 0, st>>>(
          nlocal, ctx->edge_stride, ctx->d_x, ctx->d_type, ctx->d_row_ptr, ctx->d_col_idx,
          ctx->d_act_end, ctx->d_act_j, ctx->d_act_tj, ctx->d_act_dx, ctx->d_act_dy, ctx->d_act_dz,
          ctx->d_act_r, ctx->d_act_ksi, ctx->d_act_slope, ctx->d_ev_scalar);
    }
  }
  REC_EV(2);

  if (!dm.gated) {
    REC_EV(3); REC_EV(4);
    if (h_gate_out) *h_gate_out = nullptr;
    return true;
  }

  if (nall > 0) {
    if (!check_cuda(cudaMemsetAsync(ctx->d_gate_adj, 0, static_cast<std::size_t>(nall) * dm.mix.comm * sizeof(double), st),
                    "memset d_gate_adj", err_buf, err_cap)) return false;
  }

  if (nlocal > 0) {
    const bool guf = dm.mix_basis || dm.rank_fused_gate;
    if (!ctx->gate_prod_above_prim) {
      if (!check_cuda(cudaMemsetAsync(ctx->d_gate_moments, 0, ctx->N_stride * dm.M * sizeof(double), st),
                      "memset d_gate_moments", err_buf, err_cap)) return false;
    }
    launch_edge_forward<true>(ctx, ctx->d_gate_moments);
    REC_EV(3);
    const int blk_atom = (nlocal + 127) / 128;
    if (!guf && dm.gate_contr_count > 0) {
      k_contract<false><<<blk_atom, 128, 0, st>>>(nlocal, ctx->N_stride, dm.gate_contr, dm.gate_contr_count, ctx->d_gate_moments);
    }
    const int zmin = ctx->gate_prod_above_prim ? ctx->gate_zero_min : 0;
    const int zmax = ctx->gate_prod_above_prim ? ctx->gate_zero_max : -1;
    const int chunk = ctx->dag_chunk;
    for (int i0 = 0; i0 < nlocal; i0 += chunk) {
      const int i1 = std::min(nlocal, i0 + chunk);
      const int nb = (i1 - i0 + 31) / 32;
      if (ctx->gate_plan.active()) {
        product_clear(i0,i1,ctx->N_stride,zmin,zmax,ctx->d_gate_moments,st);
        ctx->gate_plan.apply<false>(i0,i1,ctx->N_stride,ctx->d_gate_moments,ctx->d_gate_moments,st);
      } else k_graph_fwd<<<nb, 32, 0, st>>>(i0, i1, ctx->N_stride, dm.products, dm.gate_prod_begin, dm.gate_prod_end, zmin, zmax, ctx->d_gate_moments);
      if((dm.mix.extended || ctx->gate_plan.active()) && !dm.mix_tanh)
        project_gate<false>(ctx,i0,i1);
      else
        k_gate_project_fwd<<<nb, 32, 0, st>>>(i0, i1, ctx->N_stride, ctx->d_gate_moments, ctx->d_gate, ctx->d_mix_hidden);
      if(dm.mix.j)
        k_mix_communicate<false><<<i1-i0,64,0,st>>>(i0,i1,ctx->N_stride,ctx->d_gate_moments,ctx->d_gate);
    }
    REC_EV(4);
  } else {
    REC_EV(3); REC_EV(4);
  }

  if (!use_gpu_ghost_sync) {
    if (nlocal > 0 && !ctx->device_io) {
      if (!check_cuda(cudaMemcpyAsync(ctx->h_gate, ctx->d_gate, static_cast<std::size_t>(nlocal) * dm.mix.comm * sizeof(double),
                                      cudaMemcpyDeviceToHost, st), "D2H gate", err_buf, err_cap)) return false;
    }
    if (!check_cuda(cudaStreamSynchronize(st), "sync cuda_begin", err_buf, err_cap)) return false;
    if (h_gate_out) *h_gate_out = ctx->h_gate;
  } else {
    if (h_gate_out) *h_gate_out = nullptr;
  }
  return check_cuda(cudaGetLastError(), "cuda_begin kernel", err_buf, err_cap);
}

bool cuda_outer(CudaContext* ctx, bool use_gpu_ghost_sync, bool /*eflag_atom*/,
                double** h_gate_adj_out, char* err_buf, std::size_t err_cap) {
  if (!check_cuda(cudaSetDevice(ctx->device_id), "cudaSetDevice", err_buf, err_cap)) return false;
  const int nlocal = ctx->nlocal;
  const int nall = ctx->nall;
  const int nghost = ctx->nghost;
  const DevModel& dm = ctx->dm;
  cudaStream_t st = ctx->stream;

  if (dm.gated) {
    if (nghost > 0) {
      if (use_gpu_ghost_sync) {
        const std::size_t tot = static_cast<std::size_t>(nghost) * dm.mix.comm;
        k_ghost_forward_gate<<<static_cast<int>((tot + 255) / 256), 256, 0, st>>>(nlocal, nghost, dm.mix.comm, ctx->d_ghost_src, ctx->d_gate);
      } else if (!ctx->device_io) {
        const std::size_t off = static_cast<std::size_t>(nlocal) * dm.mix.comm;
        const std::size_t bytes = static_cast<std::size_t>(nghost) * dm.mix.comm * sizeof(double);
        if (!check_cuda(cudaMemcpyAsync(ctx->d_gate + off, ctx->h_gate + off, bytes,
                                        cudaMemcpyHostToDevice, st), "H2D ghost gate", err_buf, err_cap)) return false;
      }
    }
    if (!dm.mix.extended && nall > 0) {
      const std::size_t tot = static_cast<std::size_t>(nall) * dm.mix.comm;
      k_eval_source_signal<<<static_cast<int>((tot + 255) / 256), 256, 0, st>>>(
          nall, dm.mix.comm, ctx->d_type, ctx->d_gate, dm.effect_outer_type, dm.effect_gate_add, ctx->d_source_signal);
    }
  }

  if (nlocal > 0) {
    const bool ouf = dm.mix_basis || dm.rank_fused_outer;
    if (!ctx->outer_prod_above_prim) {
      if (!check_cuda(cudaMemsetAsync(ctx->d_outer_moments, 0, ctx->N_stride * dm.M * sizeof(double), st),
                      "memset d_outer_moments", err_buf, err_cap)) return false;
    }
    launch_edge_forward<false>(ctx, ctx->d_outer_moments);
    REC_EV(5);
    const int blk_atom = (nlocal + 127) / 128;
    if (!ouf && dm.outer_contr_count > 0) {
      k_contract<false><<<blk_atom, 128, 0, st>>>(nlocal, ctx->N_stride, dm.outer_contr, dm.outer_contr_count, ctx->d_outer_moments);
    }
    if(ctx->wbn.n)
      k_site_bilinear<false><<<nlocal,128,ctx->wbn_shared,st>>>(ctx->wbn,ctx->N_stride,
          ctx->d_outer_moments,ctx->d_wbn_work,ctx->wbn_shared!=0);
    const int zmin = ctx->outer_prod_above_prim ? ctx->outer_zero_min : 0;
    const int zmax = ctx->outer_prod_above_prim ? ctx->outer_zero_max : -1;
    const int chunk = ctx->dag_chunk;
    for (int i0 = 0; i0 < nlocal; i0 += chunk) {
      const int i1 = std::min(nlocal, i0 + chunk);
      const int nb = (i1 - i0 + 31) / 32;
      if (ctx->outer_plan.active()) {
        product_clear(i0,i1,ctx->N_stride,zmin,zmax,ctx->d_outer_moments,st);
        ctx->outer_plan.apply<false>(i0,i1,ctx->N_stride,ctx->d_outer_moments,ctx->d_outer_moments,st);
      } else k_graph_fwd<<<nb, 32, 0, st>>>(i0, i1, ctx->N_stride, dm.products, dm.outer_prod_begin, dm.prod_count, zmin, zmax, ctx->d_outer_moments);
      if (ctx->outer_plan.active()) {
        product_clear(i0,i1,ctx->N_stride,ctx->outer_adj_zero_min,ctx->outer_adj_zero_max,
                      ctx->d_outer_adj,st);
        k_product_readout<<<i1-i0,128,0,st>>>(i0,ctx->N_stride,ctx->d_type,ctx->d_outer_moments,
            ctx->d_gate_moments,ctx->d_outer_adj,ctx->d_site_energy,ctx->d_ev_scalar);
      } else k_outer_readout_and_seed<<<nb, 32, 0, st>>>(
          i0, i1, ctx->N_stride, ctx->outer_adj_zero_min, ctx->outer_adj_zero_max,
          ctx->d_type, ctx->d_outer_moments, ctx->d_gate_moments,
          ctx->d_outer_adj, ctx->d_site_energy, ctx->d_ev_scalar);
      if (ctx->outer_plan.active())
        ctx->outer_plan.apply<true>(i0,i1,ctx->N_stride,ctx->d_outer_moments,ctx->d_outer_adj,st);
      else k_graph_rev<<<nb, 32, 0, st>>>(i0, i1, ctx->N_stride, dm.products, dm.outer_prod_begin, dm.prod_count,
                                     ctx->d_outer_moments, ctx->d_outer_adj);
    }
    if (!ouf && dm.outer_contr_count > 0) {
      k_contract<true><<<blk_atom, 128, 0, st>>>(nlocal, ctx->N_stride, dm.outer_contr, dm.outer_contr_count, ctx->d_outer_adj);
    }
    if(ctx->wbn.n)
      k_site_bilinear<true><<<nlocal,128,ctx->wbn_shared,st>>>(ctx->wbn,ctx->N_stride,
          ctx->d_outer_adj,ctx->d_wbn_work,ctx->wbn_shared!=0);
    REC_EV(6);
    launch_edge_reverse<false>(ctx, ctx->d_outer_adj);
    REC_EV(7);
  } else {
    REC_EV(5); REC_EV(6); REC_EV(7);
  }

  if (dm.gated && !use_gpu_ghost_sync) {
    if (!ctx->device_io && nlocal > 0) std::memset(ctx->h_gate_adj, 0, static_cast<std::size_t>(nlocal) * dm.mix.comm * sizeof(double));
    if (!ctx->device_io && nghost > 0) {
      const std::size_t off = static_cast<std::size_t>(nlocal) * dm.mix.comm;
      const std::size_t bytes = static_cast<std::size_t>(nghost) * dm.mix.comm * sizeof(double);
      if (!check_cuda(cudaMemcpyAsync(ctx->h_gate_adj + off, ctx->d_gate_adj + off, bytes,
                                      cudaMemcpyDeviceToHost, st), "D2H ghost gate_adj", err_buf, err_cap)) return false;
    }
    if (!check_cuda(cudaStreamSynchronize(st), "sync cuda_outer", err_buf, err_cap)) return false;
    if (h_gate_adj_out) *h_gate_adj_out = ctx->h_gate_adj;
  } else {
    if (h_gate_adj_out) *h_gate_adj_out = nullptr;
  }
  return check_cuda(cudaGetLastError(), "cuda_outer kernel", err_buf, err_cap);
}

bool cuda_finish(CudaContext* ctx, bool use_gpu_ghost_sync,
                 bool fold_ghost_forces_on_gpu, bool eflag_atom,
                 const double** h_force_out, int* force_atoms_out,
                 const double** h_site_energy_out,
                 double* energy_out, double virial_out[6],
                 char* err_buf, std::size_t err_cap) {
  if (!check_cuda(cudaSetDevice(ctx->device_id), "cudaSetDevice", err_buf, err_cap)) return false;
  const int nlocal = ctx->nlocal;
  const int nall = ctx->nall;
  const int nghost = ctx->nghost;
  const DevModel& dm = ctx->dm;
  cudaStream_t st = ctx->stream;

  if (dm.gated) {
    if (use_gpu_ghost_sync) {
      if (nghost > 0) {
        const std::size_t tot = static_cast<std::size_t>(nghost) * dm.mix.comm;
        k_ghost_reverse_gate<<<static_cast<int>((tot + 255) / 256), 256, 0, st>>>(nlocal, nghost, dm.mix.comm, ctx->d_ghost_src, ctx->d_gate_adj);
      }
    } else if (!ctx->device_io && nlocal > 0) {
      // Kokkos reverse communication adds directly into d_gate_adj.
      const std::size_t tot = static_cast<std::size_t>(nlocal) * dm.mix.comm;
      if (!check_cuda(cudaMemcpyAsync(ctx->d_gate_adj_comm, ctx->h_gate_adj, tot * sizeof(double),
                                      cudaMemcpyHostToDevice, st), "H2D owned gate_adj delta", err_buf, err_cap)) return false;
      k_add_owned_gate_adj<<<static_cast<int>((tot + 255) / 256), 256, 0, st>>>(nlocal, dm.mix.comm, ctx->d_gate_adj_comm, ctx->d_gate_adj);
    }

    if (nlocal > 0) {
      const int blk_atom = (nlocal + 127) / 128;
      const bool guf = dm.mix_basis || dm.rank_fused_gate;
      const int chunk = ctx->dag_chunk;
      for (int i0 = 0; i0 < nlocal; i0 += chunk) {
        const int i1 = std::min(nlocal, i0 + chunk);
        const int nb = (i1 - i0 + 31) / 32;
        if((dm.mix.extended || ctx->gate_plan.active()) && !dm.mix_tanh)
          project_gate<true>(ctx,i0,i1);
        else
          k_gate_project_rev<<<nb, 32, 0, st>>>(
            i0, i1, ctx->N_stride, ctx->gate_adj_zero_min, ctx->gate_adj_zero_max,
            ctx->d_type, ctx->d_gate_adj, ctx->d_mix_hidden, ctx->d_gate_moment_adj);
        if(dm.mix.j)
          k_mix_communicate<true><<<i1-i0,64,0,st>>>(i0,i1,ctx->N_stride,ctx->d_gate_moment_adj,ctx->d_gate_adj);
        if (ctx->gate_plan.active())
          ctx->gate_plan.apply<true>(i0,i1,ctx->N_stride,ctx->d_gate_moments,ctx->d_gate_moment_adj,st);
        else k_graph_rev<<<nb, 32, 0, st>>>(i0, i1, ctx->N_stride, dm.products, dm.gate_prod_begin, dm.gate_prod_end,
                                       ctx->d_gate_moments, ctx->d_gate_moment_adj);
      }
      if (!guf && dm.gate_contr_count > 0) {
        k_contract<true><<<blk_atom, 128, 0, st>>>(nlocal, ctx->N_stride, dm.gate_contr, dm.gate_contr_count, ctx->d_gate_moment_adj);
      }
      REC_EV(8);
      launch_edge_reverse<true>(ctx, ctx->d_gate_moment_adj);
      REC_EV(9);
    } else {
      REC_EV(8); REC_EV(9);
    }
  } else {
    REC_EV(8); REC_EV(9);
  }

  if (dm.zbl_enabled && nlocal > 0) {
    const int G = (nlocal < 4096) ? 16 : 8;
    const int apb = 128 / G;
    const int grid = (nlocal + apb - 1) / apb;
    if (G == 16) k_zbl<16><<<grid, 128, 0, st>>>(nlocal, ctx->d_x, ctx->d_type, ctx->d_row_ptr, ctx->d_col_idx, ctx->d_f, ctx->d_site_energy, ctx->d_ev_scalar);
    else         k_zbl<8><<<grid, 128, 0, st>>>(nlocal, ctx->d_x, ctx->d_type, ctx->d_row_ptr, ctx->d_col_idx, ctx->d_f, ctx->d_site_energy, ctx->d_ev_scalar);
  }

  const bool do_fold = (fold_ghost_forces_on_gpu && nghost > 0);
  if (do_fold) {
    k_fold_ghost_forces<<<(nghost + 255) / 256, 256, 0, st>>>(nlocal, nghost, ctx->d_ghost_src, ctx->d_f);
  }
  REC_EV(10);

  const int f_atoms = do_fold ? nlocal : nall;
  if (f_atoms > 0 && !ctx->device_io) {
    if (!check_cuda(cudaMemcpyAsync(ctx->h_f, ctx->d_f, static_cast<std::size_t>(f_atoms) * 3 * sizeof(double),
                                    cudaMemcpyDeviceToHost, st), "D2H f", err_buf, err_cap)) return false;
  }
  if (eflag_atom && nlocal > 0) {
    if (!check_cuda(cudaMemcpyAsync(ctx->h_site_energy, ctx->d_site_energy, static_cast<std::size_t>(nlocal) * sizeof(double),
                                    cudaMemcpyDeviceToHost, st), "D2H site_energy", err_buf, err_cap)) return false;
  }
  if (!check_cuda(cudaMemcpyAsync(ctx->h_ev_scalar, ctx->d_ev_scalar, 8 * sizeof(double),
                                  cudaMemcpyDeviceToHost, st), "D2H ev_scalar", err_buf, err_cap)) return false;
  REC_EV(11);

  if (!check_cuda(cudaStreamSynchronize(st), "sync cuda_finish", err_buf, err_cap)) return false;
  if (!check_cuda(cudaGetLastError(), "cuda_finish kernel", err_buf, err_cap)) return false;

  if (ctx->prof_enabled) {
    for (int k = 0; k < 11; ++k) {
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, ctx->ev[k], ctx->ev[k + 1]);
      ctx->prof_ms[k] += static_cast<double>(ms);
    }
    ctx->prof_steps += 1;
  }

  if (ctx->h_ev_scalar[7] != 0.0) {
    set_err(err_buf, err_cap, "distributed EFS neighborhood contains an invalid source or distance");
    return false;
  }

  *energy_out = ctx->h_ev_scalar[0];
  for (int q = 0; q < 6; ++q) virial_out[q] = ctx->h_ev_scalar[1 + q];
  *h_force_out = ctx->h_f;
  *force_atoms_out = f_atoms;
  if (h_site_energy_out) *h_site_energy_out = eflag_atom ? ctx->h_site_energy : nullptr;
  return true;
}

double cuda_memory_usage(const CudaContext* ctx) {
  if (!ctx) return 0.0;
  return static_cast<double>(ctx->model_bytes + ctx->work_bytes);
}

} // namespace SUS2SL
} // namespace LAMMPS_NS
