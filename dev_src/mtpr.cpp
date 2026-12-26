/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
 */

#include "sus2_sl_azimuth.h"
#include "directional_subspace.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cctype>
#include <iostream>
#include <limits>
#include <sstream>
#include "mtpr.h"
#include "../src/model_path.h"
#include "../src/scaling_initialization.h"

#ifdef MLIP_INTEL_MKL
#	include <mkl_cblas.h>
#else
#	include <cblas.h>
#endif

#ifdef MLIP_MPI
#	include "mpi.h"
#endif

using namespace std;

namespace {

constexpr double kRandomScalMin = 2.0;
constexpr double kRandomScalMax = 4.0;
constexpr double kLaguerreRandomScalMax = 3.0;
constexpr double kRandomShiftMin = 1.5;
constexpr double kRandomShiftMax = 2.5;
constexpr double kRadialFirstCoeffPositiveFloor = 1.0e-12;

double PositiveRadialFirstCoeff(double value, double positive_floor)
{
	if (value < 0.0)
		value = -value;
	if (value <= positive_floor)
		value = positive_floor;
	return value;
}

double Clamp01(double value)
{
	return std::max(0.0, std::min(1.0, value));
}

int CheckedIntProduct(size_t a, size_t b, const char* name)
{
	if (a != 0 && b > static_cast<size_t>(std::numeric_limits<int>::max()) / a)
		ERROR(std::string(name) + " exceeds supported index range");
	return static_cast<int>(a * b);
}

struct GateUpgradeQIndex {
	int l;
	int k;
	int mu;
	std::string key;
};

struct GateUpgradeTensor {
	std::string key;
	int l = 0;
	std::vector<int> node;
	bool zero = false;
};

double GateUpgradeFact(int n)
{
	if (n < 0)
		return 0.0;
	double value = 1.0;
	for (int i = 2; i <= n; ++i)
		value *= static_cast<double>(i);
	return value;
}

bool GateUpgradeTriangle(int l1, int l2, int l3)
{
	return std::abs(l1 - l2) <= l3 && l3 <= l1 + l2;
}

double GateUpgradeClebschGordan(int j1, int m1, int j2, int m2, int j, int m)
{
	if (m != m1 + m2)
		return 0.0;
	if (!GateUpgradeTriangle(j1, j2, j))
		return 0.0;
	if (std::abs(m1) > j1 || std::abs(m2) > j2 || std::abs(m) > j)
		return 0.0;

	const double pref1 = std::sqrt((2.0 * j + 1.0)
		* GateUpgradeFact(j1 + j2 - j)
		* GateUpgradeFact(j1 - j2 + j)
		* GateUpgradeFact(-j1 + j2 + j)
		/ GateUpgradeFact(j1 + j2 + j + 1));
	const double pref2 = std::sqrt(GateUpgradeFact(j1 + m1)
		* GateUpgradeFact(j1 - m1)
		* GateUpgradeFact(j2 + m2)
		* GateUpgradeFact(j2 - m2)
		* GateUpgradeFact(j + m)
		* GateUpgradeFact(j - m));

	double sum = 0.0;
	for (int k = 0; k <= 64; ++k) {
		const int a = j1 + j2 - j - k;
		const int b = j1 - m1 - k;
		const int c = j2 + m2 - k;
		const int d = j - j2 + m1 + k;
		const int e = j - j1 - m2 + k;
		if (a < 0 || b < 0 || c < 0 || d < 0 || e < 0)
			continue;
		const double term = ((k % 2) ? -1.0 : 1.0)
			/ (GateUpgradeFact(k) * GateUpgradeFact(a)
			   * GateUpgradeFact(b) * GateUpgradeFact(c)
			   * GateUpgradeFact(d) * GateUpgradeFact(e));
		sum += term;
	}
	return pref1 * pref2 * sum;
}

double GateUpgradeParitySign(int m)
{
	return (std::abs(m) % 2) == 0 ? 1.0 : -1.0;
}

std::complex<double> GateUpgradeRealFromComplexCoeff(int real_m, int complex_m)
{
	const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
	if (real_m == 0)
		return complex_m == 0 ? std::complex<double>(1.0, 0.0)
		                      : std::complex<double>(0.0, 0.0);
	const int a = std::abs(real_m);
	if (std::abs(complex_m) != a)
		return std::complex<double>(0.0, 0.0);
	if (real_m > 0) {
		if (complex_m == a)
			return inv_sqrt2 * GateUpgradeParitySign(a);
		return inv_sqrt2;
	}
	if (complex_m == a)
		return std::complex<double>(0.0, -inv_sqrt2 * GateUpgradeParitySign(a));
	return std::complex<double>(0.0, inv_sqrt2);
}

std::complex<double> GateUpgradeRealCouplingPhase(int l1, int l2, int L)
{
	switch ((l1 + l2 - L) & 3) {
	case 0:
		return std::complex<double>(1.0, 0.0);
	case 1:
		return std::complex<double>(0.0, 1.0);
	case 2:
		return std::complex<double>(-1.0, 0.0);
	default:
		return std::complex<double>(0.0, -1.0);
	}
}

double GateUpgradeRealCGCoeff(int l1, int rm1, int l2, int rm2, int L, int rM)
{
	std::complex<double> sum(0.0, 0.0);
	for (int M = -L; M <= L; ++M) {
		const std::complex<double> out_u =
			std::conj(GateUpgradeRealFromComplexCoeff(rM, M));
		if (std::abs(out_u) == 0.0)
			continue;
		for (int m1 = -l1; m1 <= l1; ++m1) {
			const std::complex<double> in1 =
				GateUpgradeRealFromComplexCoeff(rm1, m1);
			if (std::abs(in1) == 0.0)
				continue;
			for (int m2 = -l2; m2 <= l2; ++m2) {
				const std::complex<double> in2 =
					GateUpgradeRealFromComplexCoeff(rm2, m2);
				if (std::abs(in2) == 0.0)
					continue;
				const double cg =
					GateUpgradeClebschGordan(l1, m1, l2, m2, L, M);
				if (std::abs(cg) < 1.0e-14)
					continue;
				sum += out_u * cg * in1 * in2;
			}
		}
	}
	sum *= GateUpgradeRealCouplingPhase(l1, l2, L);
	if (std::abs(sum.imag()) > 1.0e-10)
		ERROR("SUS2-SH edge-L1 upgrade CG transform produced a non-real coefficient.");
	return sum.real();
}

std::string GateUpgradeTensorKey(const std::string& left,
                                 const std::string& right,
                                 int L)
{
	std::ostringstream oss;
	oss << "(" << left << "x" << right << ")->" << L;
	return oss.str();
}

class GateUpgradeGraphBuilder {
public:
	GateUpgradeGraphBuilder(int lmax, int kmax)
		: lmax_(lmax), kmax_(kmax)
	{
		for (int l = lmax_; l >= 0; --l) {
			for (int k = kmax_ - 1; k >= 0; --k) {
				GateUpgradeQIndex q;
				q.l = l;
				q.k = k;
				q.mu = k * (lmax_ + 1) + l;
				std::ostringstream key;
				key << "q" << q.mu << "_l" << l << "_k" << k;
				q.key = key.str();
				q_.push_back(q);
			}
		}
	}

	void AddScalarsFromMetadata(const std::vector<SHScalarInfo>& scalar_infos)
	{
		std::vector<char> required_q(q_.size(), 0);
		for (const SHScalarInfo& spec : scalar_infos) {
			const int factor_count = spec.body_order - 1;
			if (factor_count < 1 || factor_count > 5)
				ERROR("SUS2-SH edge-L1 upgrade found invalid sh_scalar_info body order");
			for (int factor = 0; factor < factor_count; ++factor) {
				const int q = spec.q[factor];
				if (q < 0 || q >= static_cast<int>(q_.size()))
					ERROR("SUS2-SH edge-L1 upgrade found invalid q index");
				required_q[q] = 1;
			}
		}
		for (int q = 0; q < static_cast<int>(required_q.size()); ++q)
			if (required_q[q])
				BasicTensor(q);
		for (const SHScalarInfo& spec : scalar_infos)
			BuildScalar(spec);
	}

	std::vector<int> L1SourceMomentBases() const
	{
		std::vector<int> bases;
		for (const GateUpgradeTensor& tensor : tensors_) {
			if (!tensor.zero && tensor.l == 1
			    && static_cast<int>(tensor.node.size()) == 3)
				bases.push_back(tensor.node[0]);
		}
		std::sort(bases.begin(), bases.end());
		bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
		return bases;
	}

	int NodeCount() const { return node_count_; }

private:
	GateUpgradeTensor BasicTensor(int q_index)
	{
		if (q_index < 0 || q_index >= static_cast<int>(q_.size()))
			ERROR("SUS2-SH edge-L1 upgrade q index is out of range");
		const GateUpgradeQIndex& q = q_[q_index];
		std::map<std::string, int>::const_iterator found =
			tensor_lookup_.find(q.key);
		if (found != tensor_lookup_.end())
			return tensors_[found->second];

		GateUpgradeTensor tensor;
		tensor.key = q.key;
		tensor.l = q.l;
		tensor.zero = false;
		tensor.node.resize(2 * q.l + 1);
		for (int m = -q.l; m <= q.l; ++m)
			tensor.node[m + q.l] = AddNode();
		const int index = static_cast<int>(tensors_.size());
		tensors_.push_back(tensor);
		tensor_lookup_[q.key] = index;
		return tensors_.back();
	}

	GateUpgradeTensor Couple(const GateUpgradeTensor& left,
	                         const GateUpgradeTensor& right,
	                         int L)
	{
		const GateUpgradeTensor left_copy = left;
		const GateUpgradeTensor right_copy = right;
		const std::string key = GateUpgradeTensorKey(left_copy.key,
		                                             right_copy.key,
		                                             L);
		std::map<std::string, int>::const_iterator found =
			tensor_lookup_.find(key);
		if (found != tensor_lookup_.end())
			return tensors_[found->second];

		GateUpgradeTensor out;
		out.key = key;
		out.l = L;
		if (left_copy.zero || right_copy.zero) {
			out.zero = true;
			const int index = static_cast<int>(tensors_.size());
			tensors_.push_back(out);
			tensor_lookup_[key] = index;
			return tensors_.back();
		}

		std::map<std::string, double> local_coeffs;
		for (int rm1 = -left_copy.l; rm1 <= left_copy.l; ++rm1) {
			for (int rm2 = -right_copy.l; rm2 <= right_copy.l; ++rm2) {
				for (int rM = -L; rM <= L; ++rM) {
					const double coeff = GateUpgradeRealCGCoeff(
						left_copy.l, rm1, right_copy.l, rm2, L, rM);
					if (std::abs(coeff) < 1.0e-12)
						continue;
					int left_node = left_copy.node[rm1 + left_copy.l];
					int right_node = right_copy.node[rm2 + right_copy.l];
					if (right_node < left_node)
						std::swap(left_node, right_node);
					std::ostringstream local_key;
					local_key << left_node << ',' << right_node << ',' << (rM + L);
					local_coeffs[local_key.str()] += coeff;
				}
			}
		}
		bool nonzero = false;
		for (std::map<std::string, double>::const_iterator it = local_coeffs.begin();
		     it != local_coeffs.end(); ++it) {
			if (std::abs(it->second) >= 1.0e-12) {
				nonzero = true;
				break;
			}
		}
		if (!nonzero) {
			out.zero = true;
			const int index = static_cast<int>(tensors_.size());
			tensors_.push_back(out);
			tensor_lookup_[key] = index;
			return tensors_.back();
		}

		out.zero = false;
		out.node.resize(2 * L + 1);
		for (int M = -L; M <= L; ++M)
			out.node[M + L] = AddNode();
		const int index = static_cast<int>(tensors_.size());
		tensors_.push_back(out);
		tensor_lookup_[key] = index;
		return tensors_.back();
	}

	int BuildScalar(const SHScalarInfo& spec)
	{
		const GateUpgradeTensor t0 = BasicTensor(spec.q[0]);
		if (spec.body_order == 2)
			return t0.node[0];
		const GateUpgradeTensor t1 = BasicTensor(spec.q[1]);
		if (spec.body_order == 3) {
			const GateUpgradeTensor scalar = Couple(t0, t1, 0);
			return scalar.zero ? -1 : scalar.node[0];
		}
		const GateUpgradeTensor t2 = BasicTensor(spec.q[2]);
		if (spec.body_order == 4) {
			const GateUpgradeTensor pair = Couple(t0, t1, spec.intermediate_l);
			if (pair.zero)
				return -1;
			const GateUpgradeTensor scalar = Couple(pair, t2, 0);
			return scalar.zero ? -1 : scalar.node[0];
		}
		const GateUpgradeTensor t3 = BasicTensor(spec.q[3]);
		const GateUpgradeTensor left = Couple(t0, t1, spec.intermediate_l);
		const GateUpgradeTensor right_pair = Couple(t2, t3, spec.intermediate_l);
		if (spec.body_order == 6) {
			const GateUpgradeTensor t4 = BasicTensor(spec.q[4]);
			if (left.zero || right_pair.zero)
				return -1;
			const GateUpgradeTensor right =
				Couple(right_pair, t4, spec.intermediate_l);
			if (right.zero)
				return -1;
			const GateUpgradeTensor scalar = Couple(left, right, 0);
			return scalar.zero ? -1 : scalar.node[0];
		}
		if (left.zero || right_pair.zero)
			return -1;
		const GateUpgradeTensor scalar = Couple(left, right_pair, 0);
		return scalar.zero ? -1 : scalar.node[0];
	}

	int AddNode()
	{
		return node_count_++;
	}

	int lmax_;
	int kmax_;
	int node_count_ = 0;
	std::vector<GateUpgradeQIndex> q_;
	std::vector<GateUpgradeTensor> tensors_;
	std::map<std::string, int> tensor_lookup_;
};

std::vector<int> BuildFullEdgeL1SourceMomentBasesFromScalarInfo(
	int lmax,
	int kmax,
	const std::vector<SHScalarInfo>& scalar_infos)
{
	GateUpgradeGraphBuilder builder(lmax, kmax);
	builder.AddScalarsFromMetadata(scalar_infos);
	return builder.L1SourceMomentBases();
}

enum class GateScalarFactorPruning {
	SameK,
	Legacy,
	QTotal
};

GateScalarFactorPruning ParseGateScalarFactorPruning(
	const std::string& value,
	const std::string& option_name)
{
	if (value == "same-k")
		return GateScalarFactorPruning::SameK;
	if (value == "legacy")
		return GateScalarFactorPruning::Legacy;
	if (value == "q-total" || value == "total")
		return GateScalarFactorPruning::QTotal;
	ERROR(option_name + " should be same-k, legacy, or q-total");
	return GateScalarFactorPruning::QTotal;
}

std::string NormalizeGateScalarFactorPruning(
	const std::string& value,
	const std::string& option_name)
{
	const GateScalarFactorPruning pruning =
		ParseGateScalarFactorPruning(value, option_name);
	if (pruning == GateScalarFactorPruning::SameK)
		return "same-k";
	if (pruning == GateScalarFactorPruning::Legacy)
		return "legacy";
	return "q-total";
}

std::pair<int, int> GateScalarQChannel(int q_index, int lmax, int kmax)
{
	if (q_index < 0 || q_index >= (lmax + 1) * kmax)
		ERROR("SUS2-SH gate factor pruning requires complete sh_scalar_info q metadata");
	return std::make_pair(
		lmax - q_index / kmax,
		kmax - 1 - q_index % kmax);
}

bool GateScalarMatchesFactorPruning(
	const SHScalarInfo& spec,
	int lmax,
	int kmax,
	GateScalarFactorPruning pruning)
{
	if (pruning == GateScalarFactorPruning::QTotal)
		return true;
	const int factor_count = spec.body_order - 1;
	if (factor_count < 1 || factor_count > 5)
		ERROR("SUS2-SH gate factor pruning found invalid scalar body order");
	std::pair<int, int> previous =
		GateScalarQChannel(spec.q[0], lmax, kmax);
	const int selected_k = previous.second;
	for (int factor = 1; factor < factor_count; ++factor) {
		const std::pair<int, int> current =
			GateScalarQChannel(spec.q[factor], lmax, kmax);
		if (current.first > previous.first || current.second > previous.second)
			return false;
		if (pruning == GateScalarFactorPruning::SameK
		    && current.second != selected_k)
			return false;
		previous = current;
	}
	return true;
}

std::vector<int> SelectGateScalarIndices(
	const std::vector<SHScalarInfo>& scalar_infos,
	int body_order_max,
	int lmax,
	int kmax,
	const std::string& factor_pruning,
	const std::string& option_name,
	std::vector<int>* body_counts = nullptr)
{
	const GateScalarFactorPruning pruning =
		ParseGateScalarFactorPruning(factor_pruning, option_name);
	std::vector<int> indices;
	if (body_counts != nullptr)
		body_counts->assign(body_order_max + 1, 0);
	for (int scalar = 0; scalar < static_cast<int>(scalar_infos.size()); ++scalar) {
		const SHScalarInfo& info = scalar_infos[scalar];
		if (info.body_order < 2 || info.body_order > body_order_max
		    || !GateScalarMatchesFactorPruning(info, lmax, kmax, pruning))
			continue;
		indices.push_back(scalar);
		if (body_counts != nullptr)
			++(*body_counts)[info.body_order];
	}
	return indices;
}

std::string InferGateScalarFactorPruning(
	const std::vector<SHScalarInfo>& scalar_infos,
	const std::vector<int>& selected_indices,
	int body_order_max,
	int lmax,
	int kmax)
{
	const char* modes[] = {"q-total", "legacy", "same-k"};
	for (const char* mode : modes) {
		const std::vector<int> expected = SelectGateScalarIndices(
			scalar_infos,
			body_order_max,
			lmax,
			kmax,
			mode,
			"SUS2-SH gate factor pruning");
		if (expected == selected_indices)
			return mode;
	}
	ERROR("SUS2-SH cannot infer the loaded gate factor-pruning mode");
	return "q-total";
}

bool TwoLayerProfileEnabledOnRank0()
{
	const char* env = std::getenv("SUS2_SH_TWO_LAYER_PROFILE");
	if (env == nullptr)
		return false;
	const std::string value(env);
	if (value == "0" || value == "false" || value == "False")
		return false;
	const char* rank_envs[] = {
		"PMI_RANK",
		"OMPI_COMM_WORLD_RANK",
		"MV2_COMM_WORLD_RANK",
		"MPI_RANKID"
	};
	for (const char* rank_env : rank_envs) {
		const char* rank_value = std::getenv(rank_env);
		if (rank_value != nullptr)
			return std::atoi(rank_value) == 0;
	}
	return true;
}

bool EdgeL1CacheProfileEnabledOnRank0()
{
	const char* env = std::getenv("SUS2_SH_EDGE_L1_CACHE_PROFILE");
	if (env == nullptr)
		return false;
	const std::string value(env);
	if (value == "0" || value == "false" || value == "False")
		return false;
	const char* rank_envs[] = {
		"PMI_RANK",
		"OMPI_COMM_WORLD_RANK",
		"MV2_COMM_WORLD_RANK",
		"MPI_RANKID"
	};
	for (const char* rank_env : rank_envs) {
		const char* rank_value = std::getenv(rank_env);
		if (rank_value != nullptr)
			return std::atoi(rank_value) == 0;
	}
	return true;
}

int TwoLayerProfileInterval()
{
	const char* env = std::getenv("SUS2_SH_TWO_LAYER_PROFILE_INTERVAL");
	if (env == nullptr)
		return 20;
	const int value = std::atoi(env);
	return value > 0 ? value : 20;
}

double TwoLayerProfileNow()
{
	using clock = std::chrono::steady_clock;
	return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct TwoLayerGradProfileState {
	long long calls = 0;
	long long atoms = 0;
	double total_s = 0.0;
	double prepare_s = 0.0;
	double main_grad_s = 0.0;
	double energy_adjoint_s = 0.0;
	double directional_s = 0.0;
	double tangent_grad_s = 0.0;
	double gate_weight_s = 0.0;
	double scalar_param_s = 0.0;
};

struct TwoLayerForwardProfileState {
	long long calls = 0;
	long long atoms = 0;
	double total_s = 0.0;
	double prepare_s = 0.0;
	double main_forward_s = 0.0;
	double force_chain_s = 0.0;
};

struct TwoLayerLinearProfileState {
	long long calls = 0;
	long long atoms = 0;
	double total_s = 0.0;
	double prepare_s = 0.0;
	double main_components_s = 0.0;
	double gate_adjoints_s = 0.0;
	double chain_apply_s = 0.0;
	double basis_calc_s = 0.0;
	double component_fill_s = 0.0;
};

TwoLayerGradProfileState& TwoLayerGradProfile()
{
	static TwoLayerGradProfileState state;
	return state;
}

TwoLayerForwardProfileState& TwoLayerForwardProfile()
{
	static TwoLayerForwardProfileState state;
	return state;
}

TwoLayerLinearProfileState& TwoLayerLinearProfile()
{
	static TwoLayerLinearProfileState state;
	return state;
}

void RecordTwoLayerGradProfile(int atom_count,
                               double total_s,
                               double prepare_s,
                               double main_grad_s,
                               double energy_adjoint_s,
                               double directional_s,
                               double tangent_grad_s,
                               double gate_weight_s,
                               double scalar_param_s)
{
	TwoLayerGradProfileState& state = TwoLayerGradProfile();
	state.calls += 1;
	state.atoms += atom_count;
	state.total_s += total_s;
	state.prepare_s += prepare_s;
	state.main_grad_s += main_grad_s;
	state.energy_adjoint_s += energy_adjoint_s;
	state.directional_s += directional_s;
	state.tangent_grad_s += tangent_grad_s;
	state.gate_weight_s += gate_weight_s;
	state.scalar_param_s += scalar_param_s;
	const int interval = TwoLayerProfileInterval();
	if (state.calls % interval != 0)
		return;
	const double inv_calls = 1.0 / static_cast<double>(state.calls);
	std::cout << "[SUS2_SH_TWO_LAYER_GRAD_PROFILE] calls=" << state.calls
	          << " atoms=" << state.atoms
	          << " avg_us_total=" << 1.0e6 * state.total_s * inv_calls
	          << " avg_us_prepare_gate=" << 1.0e6 * state.prepare_s * inv_calls
	          << " avg_us_main_gated_grad=" << 1.0e6 * state.main_grad_s * inv_calls
	          << " avg_us_energy_adjoint=" << 1.0e6 * state.energy_adjoint_s * inv_calls
	          << " avg_us_directional=" << 1.0e6 * state.directional_s * inv_calls
	          << " avg_us_tangent_grad=" << 1.0e6 * state.tangent_grad_s * inv_calls
	          << " avg_us_gate_weight=" << 1.0e6 * state.gate_weight_s * inv_calls
	          << " avg_us_scalar_param=" << 1.0e6 * state.scalar_param_s * inv_calls
	          << std::endl;
}

void RecordTwoLayerForwardProfile(int atom_count,
                                  double total_s,
                                  double prepare_s,
                                  double main_forward_s,
                                  double force_chain_s)
{
	TwoLayerForwardProfileState& state = TwoLayerForwardProfile();
	state.calls += 1;
	state.atoms += atom_count;
	state.total_s += total_s;
	state.prepare_s += prepare_s;
	state.main_forward_s += main_forward_s;
	state.force_chain_s += force_chain_s;
	const int interval = TwoLayerProfileInterval();
	if (state.calls % interval != 0)
		return;
	const double inv_calls = 1.0 / static_cast<double>(state.calls);
	std::cout << "[SUS2_SH_TWO_LAYER_FORWARD_PROFILE] calls=" << state.calls
	          << " atoms=" << state.atoms
	          << " avg_us_total=" << 1.0e6 * state.total_s * inv_calls
	          << " avg_us_prepare_gate=" << 1.0e6 * state.prepare_s * inv_calls
	          << " avg_us_main_forward=" << 1.0e6 * state.main_forward_s * inv_calls
	          << " avg_us_force_chain=" << 1.0e6 * state.force_chain_s * inv_calls
	          << std::endl;
}

void RecordTwoLayerLinearProfile(int atom_count,
                                 double total_s,
                                 double prepare_s,
                                 double main_components_s,
                                 double gate_adjoints_s,
                                 double chain_apply_s,
                                 double basis_calc_s,
                                 double component_fill_s)
{
	TwoLayerLinearProfileState& state = TwoLayerLinearProfile();
	state.calls += 1;
	state.atoms += atom_count;
	state.total_s += total_s;
	state.prepare_s += prepare_s;
	state.main_components_s += main_components_s;
	state.gate_adjoints_s += gate_adjoints_s;
	state.chain_apply_s += chain_apply_s;
	state.basis_calc_s += basis_calc_s;
	state.component_fill_s += component_fill_s;
	const int interval = TwoLayerProfileInterval();
	if (state.calls % interval != 0)
		return;
	const double inv_calls = 1.0 / static_cast<double>(state.calls);
	std::cout << "[SUS2_SH_TWO_LAYER_LINEAR_PROFILE] calls=" << state.calls
	          << " atoms=" << state.atoms
	          << " avg_us_total=" << 1.0e6 * state.total_s * inv_calls
	          << " avg_us_prepare_gate=" << 1.0e6 * state.prepare_s * inv_calls
	          << " avg_us_main_components=" << 1.0e6 * state.main_components_s * inv_calls
	          << " avg_us_gate_adjoints=" << 1.0e6 * state.gate_adjoints_s * inv_calls
	          << " avg_us_chain_apply=" << 1.0e6 * state.chain_apply_s * inv_calls
	          << " avg_us_basis_calc=" << 1.0e6 * state.basis_calc_s * inv_calls
	          << " avg_us_component_fill=" << 1.0e6 * state.component_fill_s * inv_calls
	          << std::endl;
}

double StableSoftplus(double x)
{
	if (x > 40.0)
		return x;
	if (x < -40.0)
		return std::exp(x);
	return std::log1p(std::exp(x));
}

double StableInvSoftplus(double y)
{
	if (y > 40.0)
		return y;
	return std::log(std::expm1(y));
}

double Lerp(double start, double end, double t)
{
	return start + (end - start) * t;
}

std::string TrimCopy(const std::string& value)
{
	std::size_t begin = 0;
	std::size_t end = value.size();
	while (begin < end && std::isspace(static_cast<unsigned char>(value[begin])))
		++begin;
	while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1])))
		--end;
	return value.substr(begin, end - begin);
}

std::string ReadAssignmentTail(const std::string& line)
{
	const std::size_t pos = line.find('=');
	if (pos == std::string::npos)
		return TrimCopy(line);
	return TrimCopy(line.substr(pos + 1));
}

template<typename T>
void ReadZBLList(std::istream& input, std::vector<T>& values, int count, const std::string& key)
{
	if (count < 1) ERROR("Missing ZBL species");
	char eq, open;
	if (!(input >> eq >> open) || eq != '=' || open != '{')
		ERROR("Malformed ZBL list: " + key);
	values.resize(count);
	for (int i = 0; i < count; ++i) {
		char delim;
		if (!(input >> values[i] >> delim) || delim != (i + 1 == count ? '}' : ','))
			ERROR("Malformed or wrong-length ZBL list: " + key);
	}
}

void ReadIntList(std::ifstream& ifs, std::vector<int>& values, int count)
{
	values.assign(count, 0);
	char comma = ' ';
	ifs.ignore(1000, '{');
	for (int i = 0; i < count; ++i)
		ifs >> values[i] >> comma;
	if (ifs.fail())
		ERROR("Error reading integer list from .sus2 file");
}

void ReadDoubleList(std::ifstream& ifs, std::vector<double>& values, int count)
{
	values.assign(count, 0.0);
	char comma = ' ';
	ifs.ignore(1000, '{');
	for (int i = 0; i < count; ++i)
		ifs >> values[i] >> comma;
	if (ifs.fail())
		ERROR("Error reading floating-point list from .sus2 file");
}

void ReadDoubleListExact(std::ifstream& ifs,
                         std::vector<double>& values,
                         int count,
                         const char* field_name)
{
	values.assign(count, 0.0);
	ifs.ignore(1000, '{');
	for (int i = 0; i < count; ++i) {
		ifs >> values[i];
		if (ifs.fail() || !std::isfinite(values[i]))
			ERROR(std::string("Error reading floating-point list field: ") + field_name);
		char delimiter = '\0';
		ifs >> delimiter;
		if (ifs.fail())
			ERROR(std::string("Error reading floating-point list field: ") + field_name);
		const bool last = (i + 1 == count);
		if (!last && delimiter != ',')
			ERROR(std::string("Malformed floating-point list field: ") + field_name);
		if (last && delimiter != '}')
			ERROR(std::string("Floating-point list has an unexpected length: ") + field_name);
	}
}

bool ReadBoolToken(const std::string& value)
{
	return value == "true" || value == "1" || value == "yes";
}

bool IsLaguerreLog1pBasisType(const std::string& basis_type)
{
	return basis_type == "RBLaguerre_log1p"
	    || basis_type == "RBLaguerre_log1p_lmp"
	    || basis_type == "RBLaguerre_log1p_pos"
	    || basis_type == "RBLaguerre_log1p_pos_lmp"
	    || basis_type == "RBLaguerre_log1p_noenv"
	    || basis_type == "RBLaguerre_log1p_noenv_lmp";
}

bool IsLaguerreLog1pBasisType(AnyRadialBasis* radial_basis)
{
	return radial_basis != nullptr && IsLaguerreLog1pBasisType(radial_basis->GetRBTypeString());
}

bool IsJacobiIndexedBasisType(const std::string& basis_type)
{
	return basis_type == "RBJacobi_sss"
	    || basis_type == "RBJacobi_sss_lmp"
	    || basis_type == "RBJacobi_sss_noweight"
	    || basis_type == "RBJacobi_sss_noweight_lmp";
}

bool IsJacobiIndexedBasisType(AnyRadialBasis* radial_basis)
{
	return radial_basis != nullptr && IsJacobiIndexedBasisType(radial_basis->GetRBTypeString());
}

bool SupportsSelectableRadialCutoff(const std::string& basis_type)
{
	return basis_type == "RBChebyshev_sss"
	    || basis_type == "RBChebyshev_sss_lmp"
	    || basis_type == "RBChebyshev_sss_asym"
	    || basis_type == "RBChebyshev_sss_rational"
	    || basis_type == "RBChebyshev_sss_rational_lmp"
	    || IsLaguerreLog1pBasisType(basis_type)
	    || IsJacobiIndexedBasisType(basis_type);
}

bool UsesPrecomputedLmpTable(const std::string& basis_type)
{
	return basis_type == "RBChebyshev_sss_lmp"
	    || basis_type == "RBChebyshev_sss_rational_lmp"
	    || basis_type == "RBLaguerre_log1p_lmp"
	    || basis_type == "RBLaguerre_log1p_pos_lmp"
	    || basis_type == "RBLaguerre_log1p_noenv_lmp"
	    || basis_type == "RBJacobi_sss_lmp"
	    || basis_type == "RBJacobi_sss_noweight_lmp";
}

bool UsesPrecomputedLmpTable(AnyRadialBasis* radial_basis)
{
	return radial_basis != nullptr && UsesPrecomputedLmpTable(radial_basis->GetRBTypeString());
}

double ScalingSlopeUpperBound(AnyRadialBasis* radial_basis)
{
	if (IsLaguerreLog1pBasisType(radial_basis))
		return kLaguerreRandomScalMax;
	return kRandomScalMax;
}

double ScalingSlopeRangeStart(const MLMTPR& mtpr)
{
	if (mtpr.custom_scaling_slope_range)
		return mtpr.scaling_slope_range_start;
	return ScalingSlopeUpperBound(mtpr.p_RadialBasis);
}

double ScalingSlopeRangeEnd(const MLMTPR& mtpr)
{
	if (mtpr.custom_scaling_slope_range)
		return mtpr.scaling_slope_range_end;
	return kRandomScalMin;
}

double ScalingShiftRangeStart(const MLMTPR& mtpr)
{
	if (mtpr.custom_scaling_shift_range)
		return mtpr.scaling_shift_range_start;
	return kRandomShiftMin;
}

double ScalingShiftRangeEnd(const MLMTPR& mtpr)
{
	if (mtpr.custom_scaling_shift_range)
		return mtpr.scaling_shift_range_end;
	return kRandomShiftMax;
}

}  // namespace

int MLMTPR::ScalingCoeffCount() const
{
	return 2 * species_count * species_count * K_;
}

bool MLMTPR::HasCompleteParameters() const
{
	return inited
	    && has_shift_coeffs
	    && has_scal_coeffs
	    && has_radial_coeffs
	    && has_linear_coeffs;
}

int MLMTPR::RadialCoeffOffset() const
{
	return species_count + ScalingCoeffCount();
}

int MLMTPR::RadialCoeffBlockSize() const
{
	return p_RadialBasis->rb_size + species_count;
}

int MLMTPR::OuterTypeCoeffIndex(int type_outer, int mu) const
{
	if (type_outer < 0 || type_outer >= species_count)
		ERROR("SUS2-SH outer type coefficient type index is out of range");
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH outer type coefficient mu index is out of range");
	if (p_RadialBasis == nullptr)
		ERROR("SUS2-SH outer type coefficient requires initialized radial basis");
	return RadialCoeffOffset() + mu * RadialCoeffBlockSize()
		+ p_RadialBasis->rb_size + type_outer;
}

double MLMTPR::OuterTypeCoeff(int type_outer, int mu) const
{
	const int coeff_index = OuterTypeCoeffIndex(type_outer, mu);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	ERROR("SUS2-SH outer type coefficient storage is inconsistent");
	return 0.0;
}

int MLMTPR::BaseNonlinearCoeffCount() const
{
	return RadialCoeffOffset() + radial_func_count * RadialCoeffBlockSize();
}

bool MLMTPR::TwoLayerGateUsesSharedRadial() const
{
	return two_layer_gate_enabled_ && two_layer_gate_shared_radial_;
}

bool MLMTPR::TwoLayerGateUsesDecoupledScaling() const
{
	return two_layer_gate_enabled_ && two_layer_gate_decoupled_scaling_;
}

bool MLMTPR::TwoLayerGateUsesBodyLinearCombo() const
{
	return two_layer_gate_enabled_
	    && two_layer_gate_mode_ == "mu-body-linear-combo";
}

bool MLMTPR::TwoLayerGateUsesFullScalarWeights() const
{
	return two_layer_gate_enabled_ && two_layer_gate_mode_ == "mu-scalar-full";
}

bool MLMTPR::TwoLayerResidualEnabled() const
{
	return is_sh_potential_ && two_layer_gate_enabled_ && two_layer_residual_enabled_;
}

bool MLMTPR::TwoLayerGateUsesDirectScale() const
{
	return two_layer_gate_scale_mode_ == "direct";
}

bool MLMTPR::TwoLayerGateRadialMixingEnabled() const
{
	return two_layer_gate_enabled_
	    && (!OuterUsesAdaptiveRadialCoefficients() || AdaptiveUsesMixBasis())
	    && two_layer_gate_radial_mixing_ == "full";
}

bool MLMTPR::HasNonzeroTwoLayerGateRadialMixingCoeffs() const
{
	if (!TwoLayerGateRadialMixingEnabled())
		return false;
	const int count = TwoLayerGateRadialMixingCoeffCount();
	const int offset = TwoLayerGateRadialMixingCoeffOffset();
	if (offset >= 0 && offset + count <= static_cast<int>(regression_coeffs.size())) {
		for (int i = 0; i < count; ++i)
			if (regression_coeffs[offset + i] != 0.0)
				return true;
		return false;
	}
	for (double coeff : two_layer_gate_radial_mixing_coeffs_)
		if (coeff != 0.0)
			return true;
	return false;
}

bool MLMTPR::TwoLayerGateUsesCenterGate() const
{
	return false;
}

void MLMTPR::SetTwoLayerGateMode(const std::string& mode)
{
	if (mode == "mu-body-linear-combo" || mode == "mu-scalar-full") {
		two_layer_gate_mode_ = mode;
		return;
	}
	if (mode == "mu-body-order") {
		two_layer_gate_mode_ = "mu-scalar-full";
		return;
	}
	ERROR("SUS2-SH two-layer gate mode should be 'mu-body-linear-combo' or 'mu-scalar-full'");
}

double MLMTPR::TwoLayerGateTanhAmplitude() const
{
	return two_layer_gate_tanh_amplitude_;
}

void MLMTPR::SetTwoLayerGateTanhAmplitude(double amplitude)
{
	if (!std::isfinite(amplitude) || amplitude < 0.0 || amplitude > 1.0)
		ERROR("--two-layer-gate-tanh-amplitude should be finite and in [0, 1]");
	two_layer_gate_tanh_amplitude_ = amplitude;
}

void MLMTPR::SetTwoLayerGateSiteMode(const std::string& mode)
{
	if (mode != "neighbor")
		ERROR("--two-layer-gate-site-mode=double is obsolete; release gate supports 'neighbor' only");
	two_layer_gate_site_mode_ = mode;
}

void MLMTPR::SetTwoLayerGateFactorPruning(const std::string& mode)
{
	two_layer_gate_factor_pruning_ =
		NormalizeGateScalarFactorPruning(
			mode, "--two-layer-gate-factor-pruning");
}

void MLMTPR::EnsureSHScalarInfoForGateUpgrade()
{
	if (has_sh_scalar_info_)
		return;
	if (!is_sh_potential_)
		ERROR("SUS2-SH gate upgrade requires a SUS2-SH model");
	if (alpha_scalar_moments <= 0)
		ERROR("SUS2-SH gate upgrade found no scalar basis functions");
	if (alpha_moments_count <= 0)
		ERROR("SUS2-SH gate upgrade found no moment graph");

	std::vector<int> body_order(alpha_moments_count, -1);
	for (int i = 0; i < alpha_index_basic_count && i < alpha_moments_count; ++i)
		body_order[i] = 2;

	for (const SHProduct& product : sh_products_) {
		if (product.left < 0 || product.left >= alpha_moments_count
		    || product.right < 0 || product.right >= alpha_moments_count
		    || product.target < 0 || product.target >= alpha_moments_count)
			ERROR("SUS2-SH gate upgrade found an invalid product graph index");
		if (body_order[product.left] < 0 || body_order[product.right] < 0)
			ERROR("SUS2-SH gate upgrade cannot infer scalar body orders from this product graph");
		const int inferred = body_order[product.left] + body_order[product.right] - 1;
		if (inferred < 2 || inferred > sh_body_order_)
			ERROR("SUS2-SH gate upgrade inferred an out-of-range scalar body order");
		if (body_order[product.target] >= 0 && body_order[product.target] != inferred)
			ERROR("SUS2-SH gate upgrade found inconsistent body orders for one product target");
		body_order[product.target] = inferred;
	}

	sh_scalar_info_.assign(alpha_scalar_moments, SHScalarInfo());
	for (int scalar = 0; scalar < alpha_scalar_moments; ++scalar) {
		const int moment = alpha_moment_mapping[scalar];
		if (moment < 0 || moment >= alpha_moments_count)
			ERROR("SUS2-SH gate upgrade found an invalid scalar moment mapping");
		if (body_order[moment] < 0)
			ERROR("SUS2-SH gate upgrade cannot infer one scalar body order");
		sh_scalar_info_[scalar].body_order = body_order[moment];
	}
	has_sh_scalar_info_ = true;
}

void MLMTPR::UpgradePlainSHToTwoLayerGate(int gate_body_order,
                                          bool independent_gate_radial_coeffs,
                                          const std::string& gate_site_mode,
                                          const std::string& gate_mode,
                                          bool decoupled_gate_scaling,
                                          const std::string& gate_factor_pruning)
{
	if (!is_sh_potential_)
		ERROR("--two-layer-gate can only upgrade a SUS2-SH model");
	if (two_layer_gate_enabled_)
		ERROR("SUS2-SH model is already initialized with two-layer gate metadata");
	if (OuterKRankEnabled())
		ERROR("Adding a gate to an existing outer-ranked model is not supported; initialize a new model with --two-layer-gate and --outer-k-rank together");
	if (p_RadialBasis == nullptr)
		ERROR("SUS2-SH gate upgrade requires an initialized radial basis");
	int selected_gate_body_order = gate_body_order;
	if (selected_gate_body_order <= 0)
		selected_gate_body_order = sh_body_order_;
	if (selected_gate_body_order < 2 || selected_gate_body_order > sh_body_order_)
		ERROR("--two-layer-gate-body-order must be in [2, sh_body_order]");

	EnsureSHScalarInfoForGateUpgrade();

	std::vector<int> gate_body_counts;
	two_layer_gate_scalar_indices_ = SelectGateScalarIndices(
		sh_scalar_info_,
		selected_gate_body_order,
		sh_l_max_,
		sh_k_max_,
		gate_factor_pruning,
		"--two-layer-gate-factor-pruning",
		&gate_body_counts);
	if (two_layer_gate_scalar_indices_.empty())
		ERROR("--two-layer-gate selected no SH scalar basis functions");
	for (int bo = 2; bo <= selected_gate_body_order; ++bo)
		if (gate_body_counts[bo] == 0)
			ERROR("--two-layer-gate selected no SH scalar basis functions for one required mu body-order bucket");

	two_layer_gate_enabled_ = true;
	SetTwoLayerGateMode(gate_mode);
	SetTwoLayerGateSiteMode(gate_site_mode);
	SetTwoLayerGateFactorPruning(gate_factor_pruning);
	two_layer_gate_body_order_max_ = selected_gate_body_order;
	two_layer_gate_include_one_body_ = false;
	two_layer_gate_shared_radial_ = independent_gate_radial_coeffs;
	two_layer_gate_decoupled_scaling_ = decoupled_gate_scaling;
	two_layer_residual_enabled_ = false;
	two_layer_gate_scale_mode_ = "additive-node";
	two_layer_gate_bias_ = 1.0;
	InitializeTwoLayerGateAdditiveCoeffs();
	two_layer_gate_weights_.assign(TwoLayerGateWeightCount(), 1.0e-1);
	InitializeTwoLayerGateTypeCoeffsFromBase();
	two_layer_gate_body_mix_weights_.assign(TwoLayerGateBodyMixWeightCount(), 1.0);
	two_layer_residual_e0_coeffs_.clear();

	if (two_layer_gate_shared_radial_)
		InitializeTwoLayerGateRadialCoeffsFromBase();
	else
		two_layer_gate_radial_coeffs_.clear();
	if (two_layer_gate_decoupled_scaling_)
		InitializeTwoLayerGateScalingCoeffsFromBase();
	else
		two_layer_gate_scaling_coeffs_.clear();

	DistributeCoeffs();
	BuildTwoLayerGateProductProgram();
	BuildTwoLayerGateBodyOrderBuckets();
	ClearTwoLayerEdgePrimitiveCache();
}

void MLMTPR::EnableTwoLayerGateDecoupledScalingFromBase()
{
	if (!is_sh_potential_)
		ERROR("--two-layer-gate-decoupled-scaling can only be used with a SUS2-SH model");
	if (!two_layer_gate_enabled_)
		ERROR("--two-layer-gate-decoupled-scaling requires a two-layer gate model or --two-layer-gate");
	if (multi_layer_gate_enabled_)
		ERROR("--two-layer-gate-decoupled-scaling is only supported for one-layer gate models");
	if (TwoLayerGateUsesDecoupledScaling())
		return;
	const int gate_scaling_offset =
		BaseNonlinearCoeffCount() + TwoLayerGateRadialCoeffCount();
	if (gate_scaling_offset < 0
	    || gate_scaling_offset > static_cast<int>(regression_coeffs.size()))
		ERROR("SUS2-SH cannot insert decoupled gate scaling into an inconsistent coefficient layout");
	two_layer_gate_decoupled_scaling_ = true;
	InitializeTwoLayerGateScalingCoeffsFromBase();
	regression_coeffs.insert(regression_coeffs.begin() + gate_scaling_offset,
	                         two_layer_gate_scaling_coeffs_.begin(),
	                         two_layer_gate_scaling_coeffs_.end());
	ClearTwoLayerEdgePrimitiveCache();
}

void MLMTPR::EnableTwoLayerGateRadialMixingFull()
{
	if (!is_sh_potential_)
		ERROR("--two-layer-gate-radial-mixing=full can only be used with a SUS2-SH model");
	if (!two_layer_gate_enabled_)
		ERROR("--two-layer-gate-radial-mixing=full requires --two-layer-gate");
	if (two_layer_gate_radial_mixing_ == "full")
		return;
	if (two_layer_gate_radial_mixing_ != "none")
		ERROR("SUS2-SH two-layer gate radial mixing mode should be 'none' or 'full'");
	if (two_layer_gate_edge_l1_enabled_)
		ERROR("--two-layer-gate-radial-mixing=full is not compatible with --two-layer-gate-edge-l1");
	if (multi_layer_gate_enabled_)
		ERROR("--two-layer-gate-radial-mixing=full is not compatible with --multi-layer-gate");
	if (!OuterKRankEnabled() || !TwoLayerGateKRankEnabled())
		ERROR("--two-layer-gate-radial-mixing=full requires --outer-k-rank=<Ro> and --two-layer-gate-k-rank=<Rg>");
	if (OuterKRankUsesDirectRadial())
		ERROR("--two-layer-gate-radial-mixing=full is not compatible with direct radial outer K-rank shortcuts");
	if (TwoLayerGateUsesDirectScale())
		ERROR("--two-layer-gate-radial-mixing=full is not compatible with direct gate scaling shortcuts");
	if (p_RadialBasis == nullptr)
		ERROR("--two-layer-gate-radial-mixing=full requires an initialized radial basis");
	two_layer_gate_radial_mixing_ = "full";
	two_layer_gate_radial_mixing_coeffs_.assign(
		TwoLayerGateRadialMixingCoeffCount(), 0.0);
	DistributeCoeffs();
	ClearTwoLayerEdgePrimitiveCache();
}

void MLMTPR::UpgradeTwoLayerGateToEdgeL1()
{
	if (!is_sh_potential_)
		ERROR("--two-layer-gate-edge-l1 can only upgrade a SUS2-SH model");
	if (!two_layer_gate_enabled_)
		ERROR("--two-layer-gate-edge-l1 requires a two-layer gate model or --two-layer-gate");
	if (two_layer_gate_readout_enabled_)
		ERROR("--two-layer-gate-edge-l1 is not compatible with --two-layer-gate-readout");
	if (two_layer_gate_edge_l1_enabled_)
		return;
	if (TwoLayerGateRadialMixingEnabled())
		ERROR("--two-layer-gate-edge-l1 is not compatible with --two-layer-gate-radial-mixing=full");
	if (OuterKRankEnabled() || TwoLayerGateKRankEnabled())
		ERROR("Adding edge-L1 to an existing ranked model is not supported; initialize a new model with --two-layer-gate-edge-l1 and the requested rank options");
	if (sh_l_max_ < 1)
		ERROR("--two-layer-gate-edge-l1 requires --l-max >= 1");
	if (two_layer_gate_site_mode_ != "neighbor")
		ERROR("SUS2-SH edge L1 gate first version supports neighbor site mode only");
	if (!has_sh_scalar_info_)
		ERROR("SUS2-SH edge-L1 gate upgrade requires sh_scalar_info metadata");
	if (static_cast<int>(sh_scalar_info_.size()) != alpha_scalar_moments)
		ERROR("SUS2-SH edge-L1 gate upgrade found inconsistent sh_scalar_info metadata");

	std::vector<int> source_moment_indices =
		BuildFullEdgeL1SourceMomentBasesFromScalarInfo(
			sh_l_max_, sh_k_max_, sh_scalar_info_);
	if (source_moment_indices.empty())
		ERROR("--two-layer-gate-edge-l1 selected no L=1 source moments");
	for (int base : source_moment_indices) {
		if (base < 0 || base + 2 >= alpha_moments_count)
			ERROR("SUS2-SH edge-L1 gate upgrade produced an invalid source moment index");
	}

	two_layer_gate_edge_l1_enabled_ = true;
	two_layer_gate_edge_l1_source_mu_indices_.clear();
	two_layer_gate_edge_l1_source_moment_indices_.swap(source_moment_indices);
	two_layer_gate_edge_l1_weights_.assign(TwoLayerGateEdgeL1WeightCount(), 0.0);
	two_layer_gate_edge_l1_values_.clear();
	two_layer_gate_edge_l1_weighted_values_.clear();
	two_layer_gate_edge_l1_adjoints_.clear();
	two_layer_gate_edge_l1_value_buffer_.clear();
	two_layer_gate_edge_l1_signal_buffer_.clear();
	two_layer_gate_edge_l1_chi_buffer_.clear();
	two_layer_gate_edge_l1_chi_adj_buffer_.clear();
	two_layer_gate_edge_l1_weights_by_source_.clear();
	two_layer_gate_edge_l1_coord_loss_.clear();
	two_layer_gate_edge_l1_energy_adjoint_buffer_.clear();
	active_two_layer_gate_edge_l1_coord_loss_ = nullptr;

	DistributeCoeffs();
	BuildTwoLayerGateProductProgram();
	ClearTwoLayerEdgePrimitiveCache();
}

void MLMTPR::EnableTwoLayerGateReadout()
{
	if (!is_sh_potential_)
		ERROR("--two-layer-gate-readout can only be used with a SUS2-SH model");
	if (outer_k_rank1_enabled_ && !two_layer_gate_readout_include_constant_)
		ERROR("--two-layer-gate-readout is not compatible with --outer-k-rank1");
	if (!two_layer_gate_enabled_)
		ERROR("--two-layer-gate-readout requires a two-layer gate model or --two-layer-gate");
	if (multi_layer_gate_enabled_)
		ERROR("--two-layer-gate-readout first version supports one gate only");
	if (two_layer_residual_enabled_)
		ERROR("--two-layer-gate-readout is not compatible with --two-layer-residual");
	if (two_layer_gate_edge_l1_enabled_)
		ERROR("--two-layer-gate-readout first version does not include edge-L1");
	if (two_layer_gate_readout_enabled_)
		return;
	if (TwoLayerGateScalarCount() <= 0)
		ERROR("--two-layer-gate-readout found no gate scalar basis functions");

	two_layer_gate_readout_enabled_ = true;
	two_layer_gate_readout_coeffs_.assign(TwoLayerGateReadoutCoeffCount(), 0.0);
	DistributeCoeffs();
	ResizeLinearComponentStorage();
}

void MLMTPR::EnableInnerReadout()
{
    if (UsesSpeciesReadout()) ERROR("inner readout currently requires shared outer readout");
    if (OuterUsesPureRadialMatrix()) ERROR("inner readout does not support pure-matrix models");
    if (two_layer_gate_readout_include_constant_) return;
    // Insert in the physical packed vector before changing the layout. This
    // preserves trained gate-rank, outer, tensor and joint blocks exactly.
    DistributeCoeffs();
    const bool was_enabled=two_layer_gate_readout_enabled_;
    const int offset=TwoLayerGateReadoutCoeffOffset();
    const int inserted=was_enabled ? 1 : TwoLayerGateScalarCount()+1;
    regression_coeffs.insert(regression_coeffs.begin()+offset,inserted,0.0);
    two_layer_gate_readout_include_constant_=true;
    if (was_enabled)
        two_layer_gate_readout_coeffs_.insert(two_layer_gate_readout_coeffs_.begin(),0.0);
    else
        EnableTwoLayerGateReadout();
    DistributeCoeffs();
    ResizeLinearComponentStorage();
}

void MLMTPR::UpgradeTwoLayerGateToMultiLayerGate(
	int second_gate_body_order,
	const std::string& second_gate_mode,
	const std::string& second_gate_factor_pruning)
{
	if (!is_sh_potential_)
		ERROR("--multi-layer-gate can only upgrade a SUS2-SH model");
	if (outer_k_rank1_enabled_)
		ERROR("--multi-layer-gate is not compatible with --outer-k-rank1");
	if (!two_layer_gate_enabled_)
		ERROR("--multi-layer-gate requires a two-layer gate model or --two-layer-gate");
	if (TwoLayerGateRadialMixingEnabled())
		ERROR("--multi-layer-gate is not compatible with --two-layer-gate-radial-mixing=full");
	if (two_layer_gate_readout_enabled_)
		ERROR("--multi-layer-gate is not compatible with --two-layer-gate-readout");
	if (two_layer_gate_edge_l1_enabled_)
		ERROR("--multi-layer-gate is not supported together with --two-layer-gate-edge-l1 in release3");
	if (TwoLayerGateUsesDecoupledScaling())
		ERROR("--multi-layer-gate is not compatible with decoupled first-layer gate scaling");
	if (multi_layer_gate_enabled_)
		return;
	if (second_gate_mode != "mu-body-linear-combo"
	    && second_gate_mode != "mu-scalar-full")
		ERROR("--second-layer-gate-mode should be 'mu-body-linear-combo' or 'mu-scalar-full'");
	int selected_gate_body_order = second_gate_body_order;
	if (selected_gate_body_order <= 0)
		selected_gate_body_order = sh_body_order_;
	if (selected_gate_body_order < 2 || selected_gate_body_order > sh_body_order_)
		ERROR("--second-layer-gate-body-order must be in [2, sh_body_order]");

	EnsureSHScalarInfoForGateUpgrade();
	const std::string selected_factor_pruning =
		second_gate_factor_pruning == "gate1"
			? InferGateScalarFactorPruning(
				sh_scalar_info_,
				two_layer_gate_scalar_indices_,
				two_layer_gate_body_order_max_,
				sh_l_max_,
				sh_k_max_)
			: second_gate_factor_pruning;
	std::vector<int> gate_body_counts;
	second_layer_gate_scalar_indices_ = SelectGateScalarIndices(
		sh_scalar_info_,
		selected_gate_body_order,
		sh_l_max_,
		sh_k_max_,
		selected_factor_pruning,
		"--second-layer-gate-factor-pruning",
		&gate_body_counts);
	if (second_layer_gate_scalar_indices_.empty())
		ERROR("--multi-layer-gate selected no SH scalar basis functions");
	for (int bo = 2; bo <= selected_gate_body_order; ++bo)
		if (gate_body_counts[bo] == 0)
			ERROR("--multi-layer-gate selected no SH scalar basis functions for one required mu body-order bucket");

	multi_layer_gate_enabled_ = true;
	second_layer_gate_shared_radial_ = true;
	second_layer_gate_body_order_max_ = selected_gate_body_order;
	second_layer_gate_mode_ = second_gate_mode;
	InitializeSecondLayerGateAdditiveCoeffs();
	InitializeSecondLayerGateTypeCoeffsFromFirstGate();
	second_layer_gate_weights_.assign(SecondLayerGateWeightCount(), 1.0e-1);
	second_layer_gate_body_mix_weights_.assign(
		SecondLayerGateBodyMixWeightCount(), 1.0);
	InitializeSecondLayerGateRadialCoeffsFromFirstGate();

	DistributeCoeffs();
	BuildSecondLayerGateProductProgram();
	BuildSecondLayerGateBodyOrderBuckets();
	ClearTwoLayerEdgePrimitiveCache();
}

bool MLMTPR::TwoLayerGateMatchesFactorPruning(
	const std::string& factor_pruning) const
{
	if (!two_layer_gate_enabled_)
		return false;
	const std::string requested =
		NormalizeGateScalarFactorPruning(
			factor_pruning, "--two-layer-gate-factor-pruning");
	if (!two_layer_gate_factor_pruning_.empty())
		return requested == two_layer_gate_factor_pruning_;
	if (!has_sh_scalar_info_)
		return requested == "q-total";
	// The first outer-K-rank1 format deliberately fixes the preserved K=4 gate
	// graph to q-total.  Its sh_scalar_info_ describes the separate K=1 outer
	// graph, so reconstructing K=4 gate indices from that metadata is invalid.
	if (outer_k_rank1_enabled_)
		return requested == "q-total";
	return two_layer_gate_scalar_indices_ == SelectGateScalarIndices(
		sh_scalar_info_,
		two_layer_gate_body_order_max_,
		sh_l_max_,
		sh_k_max_,
		requested,
		"--two-layer-gate-factor-pruning");
}

bool MLMTPR::SecondLayerGateMatchesFactorPruning(
	const std::string& factor_pruning) const
{
	if (!multi_layer_gate_enabled_ || !has_sh_scalar_info_)
		return false;
	return second_layer_gate_scalar_indices_ == SelectGateScalarIndices(
		sh_scalar_info_,
		second_layer_gate_body_order_max_,
		sh_l_max_,
		sh_k_max_,
		factor_pruning,
		"--second-layer-gate-factor-pruning");
}

int MLMTPR::TwoLayerGateMuBodyOrder(int mu) const
{
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH two-layer gate mu index is out of range");
	if (sh_l_max_ < 0)
		ERROR("SUS2-SH two-layer gate has invalid sh_l_max");
	const int k_internal = mu / (sh_l_max_ + 1);
	const int raw_body_order = k_internal + 2;
	if (two_layer_gate_body_order_max_ >= 2)
		return std::min(raw_body_order, two_layer_gate_body_order_max_);
	return raw_body_order;
}

int MLMTPR::TwoLayerGateWeightBodyOrder(int weight_index) const
{
	if (weight_index < 0 || weight_index >= TwoLayerGateScalarCount())
		ERROR("SUS2-SH two-layer gate scalar weight index is out of range");
	if (static_cast<int>(two_layer_gate_scalar_body_orders_.size())
	    != TwoLayerGateScalarCount())
		const_cast<MLMTPR*>(this)->BuildTwoLayerGateBodyOrderBuckets();
	return two_layer_gate_scalar_body_orders_[weight_index];
}

void MLMTPR::BuildTwoLayerGateBodyOrderBuckets()
{
	const std::vector<int> explicit_body_orders =
		(OuterKRankEnabled() || TwoLayerGateKRankEnabled())
			? two_layer_gate_scalar_body_orders_
			: std::vector<int>();
	two_layer_gate_scalar_body_orders_.clear();
	two_layer_gate_body_order_weight_offsets_.clear();
	two_layer_gate_body_order_weight_indices_.clear();
	two_layer_gate_mu_body_orders_.clear();
	if (!is_sh_potential_ || !two_layer_gate_enabled_)
		return;
	if (!TwoLayerGateUsesBodyLinearCombo() && !TwoLayerGateUsesFullScalarWeights())
		ERROR("SUS2-SH two-layer gate model has an unknown mode: " + two_layer_gate_mode_);
	if (!has_sh_scalar_info_)
		ERROR("SUS2-SH two-layer gate requires sh_scalar_info metadata");
	if (static_cast<int>(two_layer_gate_weights_.size()) != TwoLayerGateWeightCount())
		ERROR("SUS2-SH two-layer gate metadata has inconsistent sizes");
	if (TwoLayerGateUsesBodyLinearCombo()
	    && static_cast<int>(two_layer_gate_body_mix_weights_.size())
	    != TwoLayerGateBodyMixWeightCount())
		ERROR("SUS2-SH two-layer gate body mix metadata has inconsistent sizes");
	if (two_layer_gate_body_order_max_ < 2
	    || two_layer_gate_body_order_max_ >
	       ((OuterUsesPureRadialMatrix() || OuterUsesAdaptiveRadialCoefficients()) ? 6 : sh_body_order_))
		ERROR("SUS2-SH mu-body-order gate body order is out of range");

	const int gate_count = static_cast<int>(two_layer_gate_scalar_indices_.size());
	two_layer_gate_scalar_body_orders_.assign(gate_count, 0);
	std::vector<int> counts(two_layer_gate_body_order_max_ + 2, 0);
	for (int q = 0; q < gate_count; ++q) {
		const int body_order =
			(OuterKRankEnabled() || TwoLayerGateKRankEnabled())
			? (static_cast<int>(explicit_body_orders.size()) == gate_count
				? explicit_body_orders[q]
				: 0)
			: TwoLayerGateScalarBodyOrder(q);
		if (body_order < 2 || body_order > two_layer_gate_body_order_max_)
			ERROR("SUS2-SH mu-body-order gate scalar index has wrong body order");
		two_layer_gate_scalar_body_orders_[q] = body_order;
		++counts[body_order];
	}
	for (int bo = 2; bo <= two_layer_gate_body_order_max_; ++bo)
		if (counts[bo] == 0)
			ERROR("SUS2-SH mu-body-order gate is missing one scalar body-order bucket");

	two_layer_gate_body_order_weight_offsets_.assign(two_layer_gate_body_order_max_ + 2, 0);
	for (int bo = 0; bo <= two_layer_gate_body_order_max_; ++bo)
		two_layer_gate_body_order_weight_offsets_[bo + 1] =
			two_layer_gate_body_order_weight_offsets_[bo] + counts[bo];
	two_layer_gate_body_order_weight_indices_.assign(gate_count, 0);
	std::vector<int> cursor = two_layer_gate_body_order_weight_offsets_;
	for (int q = 0; q < gate_count; ++q) {
		const int body_order = two_layer_gate_scalar_body_orders_[q];
		two_layer_gate_body_order_weight_indices_[cursor[body_order]++] = q;
	}

	two_layer_gate_mu_body_orders_.assign(radial_func_count, 0);
	for (int mu = 0; mu < radial_func_count; ++mu) {
		const int body_order = TwoLayerGateMuBodyOrder(mu);
		if (body_order < 2 || body_order > two_layer_gate_body_order_max_)
			ERROR("SUS2-SH mu-body-order gate has invalid mu body-order bucket");
		two_layer_gate_mu_body_orders_[mu] = body_order;
	}
}

void MLMTPR::BuildSecondLayerGateBodyOrderBuckets()
{
	second_layer_gate_scalar_body_orders_.clear();
	second_layer_gate_body_order_weight_offsets_.clear();
	second_layer_gate_body_order_weight_indices_.clear();
	second_layer_gate_mu_body_orders_.clear();
	if (!is_sh_potential_ || !multi_layer_gate_enabled_)
		return;
	if (!SecondLayerGateUsesBodyLinearCombo()
	    && !SecondLayerGateUsesFullScalarWeights())
		ERROR("SUS2-SH second-layer gate model has an unknown mode: " + second_layer_gate_mode_);
	if (!has_sh_scalar_info_)
		ERROR("SUS2-SH second-layer gate requires sh_scalar_info metadata");
	if (static_cast<int>(second_layer_gate_weights_.size()) != SecondLayerGateWeightCount())
		ERROR("SUS2-SH second-layer gate metadata has inconsistent sizes");
	if (SecondLayerGateUsesBodyLinearCombo()
	    && static_cast<int>(second_layer_gate_body_mix_weights_.size())
	    != SecondLayerGateBodyMixWeightCount())
		ERROR("SUS2-SH second-layer gate body mix metadata has inconsistent sizes");
	if (second_layer_gate_body_order_max_ < 2
	    || second_layer_gate_body_order_max_ > sh_body_order_)
		ERROR("SUS2-SH second-layer gate body order is out of range");

	const int gate_count = static_cast<int>(second_layer_gate_scalar_indices_.size());
	second_layer_gate_scalar_body_orders_.assign(gate_count, 0);
	std::vector<int> counts(second_layer_gate_body_order_max_ + 2, 0);
	for (int q = 0; q < gate_count; ++q) {
		const int scalar_index = second_layer_gate_scalar_indices_[q];
		if (scalar_index < 0 || scalar_index >= alpha_scalar_moments)
			ERROR("SUS2-SH second-layer gate scalar index is out of range");
		const int body_order = sh_scalar_info_[scalar_index].body_order;
		if (body_order < 2 || body_order > second_layer_gate_body_order_max_)
			ERROR("SUS2-SH second-layer gate scalar index has wrong body order");
		second_layer_gate_scalar_body_orders_[q] = body_order;
		++counts[body_order];
	}
	for (int bo = 2; bo <= second_layer_gate_body_order_max_; ++bo)
		if (counts[bo] == 0)
			ERROR("SUS2-SH second-layer gate is missing one scalar body-order bucket");

	second_layer_gate_body_order_weight_offsets_.assign(
		second_layer_gate_body_order_max_ + 2, 0);
	for (int bo = 0; bo <= second_layer_gate_body_order_max_; ++bo)
		second_layer_gate_body_order_weight_offsets_[bo + 1] =
			second_layer_gate_body_order_weight_offsets_[bo] + counts[bo];
	second_layer_gate_body_order_weight_indices_.assign(gate_count, 0);
	std::vector<int> cursor = second_layer_gate_body_order_weight_offsets_;
	for (int q = 0; q < gate_count; ++q) {
		const int body_order = second_layer_gate_scalar_body_orders_[q];
		second_layer_gate_body_order_weight_indices_[cursor[body_order]++] = q;
	}

	second_layer_gate_mu_body_orders_.assign(radial_func_count, 0);
	for (int mu = 0; mu < radial_func_count; ++mu) {
		const int body_order = SecondLayerGateMuBodyOrder(mu);
		if (body_order < 2 || body_order > second_layer_gate_body_order_max_)
			ERROR("SUS2-SH second-layer gate has invalid mu body-order bucket");
		second_layer_gate_mu_body_orders_[mu] = body_order;
	}
}

void MLMTPR::RequestTwoLayerFullEdgeCacheForNextCalcEFS()
{
	two_layer_full_edge_cache_for_next_calc_ = true;
	two_layer_reuse_full_edge_cache_once_ = false;
}

int MLMTPR::EffectInnerMixCoeffCount() const
{
	if (!EffectUsesMixBasis() || p_RadialBasis == nullptr)
		return 0;
	const int rows = CheckedIntProduct(sh_l_max_ + 1, two_layer_gate_k_rank_,
		"SUS2-SH Effect inner mix-basis row count");
	const int row_size = CheckedIntProduct(sh_k_max_, p_RadialBasis->rb_size,
		"SUS2-SH Effect mix-basis channel size");
	return CheckedIntProduct(rows, row_size, "SUS2-SH Effect inner mix-basis coefficient count");
}

int MLMTPR::EffectInnerMixCoeffIndex(int l, int channel, int k, int n) const
{
	if (!EffectUsesMixBasis() || p_RadialBasis == nullptr
	    || l < 0 || l > sh_l_max_ || channel < 0 || channel >= two_layer_gate_k_rank_
	    || k < 0 || k >= sh_k_max_ || n < 0 || n >= p_RadialBasis->rb_size)
		ERROR("SUS2-SH Effect inner mix-basis coefficient index is out of range");
	const int local = ((l * two_layer_gate_k_rank_ + channel) * sh_k_max_ + k)
		* p_RadialBasis->rb_size + n;
	return EffectInnerMixCoeffOffset() + local;
}

int MLMTPR::TwoLayerGateRadialCoeffCount() const
{
	if (EffectUsesMixBasis())
		return EffectInnerMixCoeffCount();
	if (!TwoLayerGateUsesSharedRadial() || p_RadialBasis == nullptr)
		return 0;
	return radial_func_count * p_RadialBasis->rb_size;
}

int MLMTPR::TwoLayerGateRadialCoeffOffset() const
{
	return BaseNonlinearCoeffCount();
}

int MLMTPR::TwoLayerGateScalingCoeffCount() const
{
	return TwoLayerGateUsesDecoupledScaling() ? ScalingCoeffCount() : 0;
}

int MLMTPR::TwoLayerGateScalingCoeffOffset() const
{
	return TwoLayerGateRadialCoeffOffset() + TwoLayerGateRadialCoeffCount();
}

void MLMTPR::ValidateEffectTanhGate() const
{
	if (!two_layer_gate_enabled_ || !TwoLayerGateUsesFullScalarWeights()
	    || two_layer_gate_scale_mode_ != "additive-node" || !TwoLayerGateKRankEnabled()
	    || !OuterKRankEnabled() || (OuterUsesPureRadialMatrix() && !EffectUsesMixBasis())
	    || OuterUsesAdaptiveRadialCoefficients() || two_layer_gate_site_mode_ != "neighbor" || multi_layer_gate_enabled_
	    || two_layer_residual_enabled_ || TwoLayerGateReadoutEnabled() || TwoLayerGateEdgeL1Enabled())
		ERROR("tanh-gate requires ranked neighbor additive-node Effect");
}

// If tangents are supplied, differentiate the directional derivative J(S)*Sdot.
// curvature_seeds receives (dJ/dS*Sdot)^T*adjoints, required by force training.
void MLMTPR::AccumulateEffectGateProjectionGrad(const double* scalars,
	const double* adjoints, double* gradient, const double* tangents,
	double* values, double* curvature_seeds, const double* hidden) const
{
	const int Q = TwoLayerGateScalarCount(), K = EffectGateHiddenCount();
	const double* w = TwoLayerGateFullWeightMatrixData();
	if (values) std::fill(values, values + radial_func_count, 0.0);
	if (curvature_seeds) std::fill(curvature_seeds, curvature_seeds + Q, 0.0);
	for (int k = 0; k < K; ++k) {
		double zdot = 0.0, a = 0.0;
		if (tangents)
			for (int q = 0; q < Q; ++q)
				zdot += w[k * Q + q] * tangents[q];
		const double h = hidden[k];
		const double d = 1.0 - h * h, dd = -2.0 * h * d;
		for (int mu = 0; mu < radial_func_count; ++mu) {
			const double u = w[K * Q + mu * K + k];
			a += adjoints[mu] * u;
			if (gradient)
				gradient[K * Q + mu * K + k] += adjoints[mu] * (tangents ? d * zdot : h);
			if (values)
				values[mu] += u * (tangents ? d * zdot : h);
		}
		for (int q = 0; q < Q; ++q) {
			if (gradient)
				gradient[k * Q + q] += a * (tangents
					? dd * zdot * scalars[q] + d * tangents[q] : d * scalars[q]);
			if (curvature_seeds)
				curvature_seeds[q] += a * dd * zdot * w[k * Q + q];
		}
	}
}

int MLMTPR::TwoLayerGateWeightCount() const
{
	if (!two_layer_gate_enabled_)
		return 0;
	if (OuterUsesAdaptiveRadialCoefficients())
		return 0;
	if (EffectGateTanhProjection())
		return CheckedIntProduct(static_cast<size_t>(EffectGateHiddenCount()),
			static_cast<size_t>(TwoLayerGateScalarCount()) + radial_func_count, "Effect tanh-gate weights");
	if (two_layer_gate_mode_ == "mu-scalar-full")
		return radial_func_count * TwoLayerGateScalarCount();
	if (two_layer_gate_mode_ == "mu-body-linear-combo")
		return TwoLayerGateScalarCount();
	ERROR("SUS2-SH two-layer gate model has an unknown mode: " + two_layer_gate_mode_);
	return 0;
}

int MLMTPR::TwoLayerGateAdditiveCoeffCount() const
{
	if (OuterUsesAdaptiveRadialCoefficients())
		return 0;
	return two_layer_gate_enabled_ ? species_count * radial_func_count : 0;
}

int MLMTPR::TwoLayerGateTypeCoeffCount() const
{
	return two_layer_gate_enabled_ ? species_count * radial_func_count : 0;
}

int MLMTPR::TwoLayerGateScalarCount() const
{
	return two_layer_gate_enabled_
		? static_cast<int>(two_layer_gate_scalar_indices_.size())
		: 0;
}

int MLMTPR::TwoLayerGateScalarMomentIndex(int scalar_weight_index) const
{
	if (scalar_weight_index < 0 || scalar_weight_index >= TwoLayerGateScalarCount())
		ERROR("SUS2-SH two-layer gate scalar weight index is out of range");
	if (OuterKRankEnabled() || TwoLayerGateKRankEnabled()) {
		if (static_cast<int>(two_layer_gate_scalar_moment_indices_.size())
		    != TwoLayerGateScalarCount())
			ERROR("SUS2-SH separate gate graph moment metadata has inconsistent sizes");
		const int moment = two_layer_gate_scalar_moment_indices_[scalar_weight_index];
		if (TwoLayerGateKRankEnabled()) {
			if (moment < two_layer_gate_k_rank_basic_begin_
			    || moment >= outer_k_rank1_basic_begin_)
				ERROR("SUS2-SH gate K-rank scalar moment escaped the gate graph");
		} else if (moment < 0 || moment >= outer_k_rank1_basic_begin_) {
			ERROR("SUS2-SH outer K-rank gate scalar moment escaped the preserved raw graph");
		}
		return moment;
	}
	const int scalar_index = two_layer_gate_scalar_indices_[scalar_weight_index];
	if (scalar_index < 0 || scalar_index >= alpha_scalar_moments)
		ERROR("SUS2-SH two-layer gate scalar index is out of range");
	const int moment = alpha_moment_mapping[scalar_index];
	if (moment < 0 || moment >= alpha_moments_count)
		ERROR("SUS2-SH two-layer gate scalar moment is out of range");
	return moment;
}

int MLMTPR::TwoLayerGateScalarBodyOrder(int scalar_weight_index) const
{
	if (scalar_weight_index < 0 || scalar_weight_index >= TwoLayerGateScalarCount())
		ERROR("SUS2-SH two-layer gate scalar weight index is out of range");
	if (OuterKRankEnabled() || TwoLayerGateKRankEnabled()) {
		if (static_cast<int>(two_layer_gate_scalar_body_orders_.size())
		    != TwoLayerGateScalarCount())
			ERROR("SUS2-SH outer K-rank1 gate body-order metadata has inconsistent sizes");
		return two_layer_gate_scalar_body_orders_[scalar_weight_index];
	}
	const int scalar_index = two_layer_gate_scalar_indices_[scalar_weight_index];
	if (scalar_index < 0 || scalar_index >= static_cast<int>(sh_scalar_info_.size()))
		ERROR("SUS2-SH two-layer gate scalar index is out of range");
	return sh_scalar_info_[scalar_index].body_order;
}

int MLMTPR::TwoLayerGateBodyOrderCount() const
{
	return two_layer_gate_enabled_ ? two_layer_gate_body_order_max_ - 1 : 0;
}

int MLMTPR::TwoLayerGateAdditiveCoeffOffset() const
{
	return TwoLayerGateScalingCoeffOffset() + TwoLayerGateScalingCoeffCount();
}

int MLMTPR::TwoLayerGateWeightOffset() const
{
	return TwoLayerGateTypeCoeffOffset() + TwoLayerGateTypeCoeffCount();
}

int MLMTPR::TwoLayerGateTypeCoeffOffset() const
{
	return TwoLayerGateAdditiveCoeffOffset() + TwoLayerGateAdditiveCoeffCount();
}

int MLMTPR::TwoLayerGateBodyMixWeightCount() const
{
	if (OuterUsesAdaptiveRadialCoefficients())
		return 0;
	return TwoLayerGateUsesBodyLinearCombo()
		? radial_func_count * TwoLayerGateBodyOrderCount()
		: 0;
}

int MLMTPR::TwoLayerGateBodyMixWeightOffset() const
{
	return TwoLayerGateWeightOffset() + TwoLayerGateWeightCount();
}

int MLMTPR::TwoLayerGateRadialMixingCoeffCount() const
{
	if (!TwoLayerGateRadialMixingEnabled() || p_RadialBasis == nullptr)
		return 0;
	size_t count = static_cast<size_t>(sh_l_max_ + 1);
	for (int dimension : {outer_k_rank_, sh_k_max_, p_RadialBasis->rb_size}) {
		if (dimension <= 0 || count > static_cast<size_t>(std::numeric_limits<int>::max())
		                               / static_cast<size_t>(dimension))
			ERROR("SUS2-SH radial matrix coefficient count exceeds supported index range");
		count *= static_cast<size_t>(dimension);
	}
	return static_cast<int>(count);
}

int MLMTPR::TwoLayerGateRadialMixingCoeffOffset() const
{
	return TwoLayerGateBodyMixWeightOffset() + TwoLayerGateBodyMixWeightCount();
}

int MLMTPR::TwoLayerGateRadialMixingCoeffIndex(int l, int outer_channel,
                                               int k_channel, int xi) const
{
	if (!TwoLayerGateRadialMixingEnabled())
		return -1;
	if (l < 0 || l > sh_l_max_)
		ERROR("SUS2-SH two-layer gate radial mixing l index is out of range");
	if (outer_channel < 0 || outer_channel >= outer_k_rank_
	    || k_channel < 0 || k_channel >= sh_k_max_)
		ERROR("SUS2-SH two-layer gate radial mixing channel index is out of range");
	if (p_RadialBasis == nullptr || xi < 0 || xi >= p_RadialBasis->rb_size)
		ERROR("SUS2-SH two-layer gate radial mixing basis index is out of range");
	const int R = p_RadialBasis->rb_size;
	const size_t local = (((static_cast<size_t>(l) * outer_k_rank_
		+ outer_channel) * sh_k_max_ + k_channel) * R + xi);
	if (local >= static_cast<size_t>(TwoLayerGateRadialMixingCoeffCount()))
		ERROR("SUS2-SH two-layer gate radial mixing coefficient index is out of range");
	return TwoLayerGateRadialMixingCoeffOffset() + static_cast<int>(local);
}

double MLMTPR::TwoLayerGateRadialMixingCoeff(int l, int outer_channel,
                                             int k_channel, int xi) const
{
	const int coeff_index =
		TwoLayerGateRadialMixingCoeffIndex(l, outer_channel, k_channel, xi);
	if (coeff_index >= 0
	    && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int R = p_RadialBasis->rb_size;
	const size_t local = (((static_cast<size_t>(l) * outer_k_rank_
		+ outer_channel) * sh_k_max_ + k_channel) * R + xi);
	if (local < two_layer_gate_radial_mixing_coeffs_.size())
		return two_layer_gate_radial_mixing_coeffs_[local];
	ERROR("SUS2-SH two-layer gate radial mixing coefficient storage is inconsistent");
	return 0.0;
}

bool MLMTPR::TwoLayerGateEdgeL1Enabled() const
{
	return two_layer_gate_enabled_ && two_layer_gate_edge_l1_enabled_;
}

int MLMTPR::TwoLayerGateEdgeL1SourceCount() const
{
	return TwoLayerGateEdgeL1Enabled()
		? static_cast<int>(two_layer_gate_edge_l1_source_moment_indices_.size())
		: 0;
}

int MLMTPR::TwoLayerGateEdgeL1WeightCount() const
{
	return TwoLayerGateEdgeL1Enabled()
		? radial_func_count * TwoLayerGateEdgeL1SourceCount()
		: 0;
}

int MLMTPR::DirectionalGateWeightCount() const
{
	if (!directional_gate_l_max_) return 0;
	const int rows = AdaptiveUsesMixBasis() ? AdaptiveRadialProjectionRowCount() : radial_func_count;
	if (DirectionalChannelsCross())
		return CheckedIntProduct(rows, DirectionalChannelWidth(), "Cross-channel directional gate weights");
	const int blocks = DirectionalGateAzimuth() ? sus2_azimuth::blocks(directional_gate_l_max_, DirectionalGateCross(), DirectionalGateJoint())
		: directional_gate_l_max_*(DirectionalGateTransverse() ? 2 : 1);
	return CheckedIntProduct(rows, size_t(blocks)*two_layer_gate_k_rank_,
	                         "Directional gate weights");
}

int MLMTPR::TwoLayerGateEdgeL1WeightOffset() const
{
	return DirectionalGateWeightOffset() + DirectionalStorageCount()
		+ AdaptiveRadialAmplitudeCount()
		+ AdaptiveRadialWeightCount()
		+ TensorMessageCoeffCount();
}

int MLMTPR::AdaptiveRadialRowCount() const
{
	if (!OuterUsesAdaptiveRadialCoefficients() || p_RadialBasis == nullptr)
		return 0;
	size_t count = static_cast<size_t>(sh_l_max_ + 1)
		* static_cast<size_t>(outer_k_rank_)
		* static_cast<size_t>(p_RadialBasis->rb_size);
	if (count > static_cast<size_t>(std::numeric_limits<int>::max()))
		ERROR("SUS2-SH adaptive radial coefficient row count exceeds supported index range");
	return CheckedIntProduct(count, AdaptiveInputWidth(), "Adaptive radial coefficient rows");
}

int MLMTPR::TensorMessageCoeffCount() const
{
	if (!TensorMessageEnabled())
		return 0;
	if (!OuterUsesAdaptiveRadialCoefficients())
		ERROR("SUS2-SH tensor message requires adaptive radial coefficients");
	if (tensor_message_lmax_ < 0 || tensor_message_lmax_ > 2
	    || tensor_message_lmax_ > sh_l_max_)
		ERROR("SUS2-SH tensor_message_lmax is out of range");
	if (outer_k_rank_ <= 0 || two_layer_gate_k_rank_ <= 0)
		ERROR("SUS2-SH tensor message requires ranked outer and gate channels");
	return CheckedIntProduct(
		static_cast<size_t>(tensor_message_lmax_),
		static_cast<size_t>(outer_k_rank_) * static_cast<size_t>(two_layer_gate_k_rank_),
		"SUS2-SH tensor message coefficient count");
}

int MLMTPR::AdaptiveRadialProjectionRowCount() const
{
	const int rows = AdaptiveRadialRowCount() / AdaptiveInputWidth();
	if (AdaptiveRadialSharedO()) return rows / outer_k_rank_;
	return AdaptiveRadialSharedN() && rows > 0
		? CheckedIntProduct(static_cast<size_t>(rows / p_RadialBasis->rb_size),
			static_cast<size_t>(adaptive_radial_shared_n_rank_), "Adaptive radial projection rows") : rows;
}

int MLMTPR::AdaptiveRadialAmplitudeCount() const
{
	return CheckedIntProduct(static_cast<size_t>(AdaptiveRadialRowCount()) * AdaptiveRadialLatentCount(),
		static_cast<size_t>(AdaptiveRadialSpeciesAmplitude() ? species_count : 1),
		"SUS2-SH adaptive radial amplitude count");
}

int MLMTPR::AdaptiveRadialWeightCount() const
{
	return CheckedIntProduct(static_cast<size_t>(AdaptiveRadialProjectionRowCount()),
		static_cast<size_t>(TwoLayerGateScalarCount()),
		"SUS2-SH adaptive radial weight count");
}

int MLMTPR::AdaptiveRadialProjectionRow(int row, int t) const
{
	if (row < 0 || row >= AdaptiveRadialRowCount())
		ERROR("SUS2-SH adaptive radial row index is out of range");
	if (t < 0 || t >= AdaptiveRadialLatentCount()) ERROR("Adaptive radial latent index out of range");
	if (AdaptiveUsesMixBasis()) {
		const int n = p_RadialBasis->rb_size;
		row = (row / n / AdaptiveInputWidth()) * n + row % n;
	}
	if (AdaptiveRadialSharedO()) return (row / (outer_k_rank_*p_RadialBasis->rb_size))*p_RadialBasis->rb_size + row%p_RadialBasis->rb_size;
	return AdaptiveRadialSharedN() ? (row / p_RadialBasis->rb_size) * adaptive_radial_shared_n_rank_ + t : row;
}

int MLMTPR::AdaptiveRadialAmplitudeLocal(int type, int row, int t) const
{
	if (type < 0 || type >= species_count || row < 0 || row >= AdaptiveRadialRowCount())
		ERROR("SUS2-SH adaptive radial amplitude index is out of range");
	if (t < 0 || t >= AdaptiveRadialLatentCount()) ERROR("Adaptive radial latent index out of range");
	return ((AdaptiveRadialSpeciesAmplitude() ? type * AdaptiveRadialRowCount() : 0) + row)
		* AdaptiveRadialLatentCount() + t;
}

int MLMTPR::TensorMessageCoeffOffset() const
{
	return AdaptiveRadialWeightOffset()
		+ AdaptiveRadialWeightCount();
}

int MLMTPR::TensorMessageCoeffIndex(int Lmsg, int outer_channel, int gate_channel) const
{
	if (!TensorMessageEnabled())
		ERROR("SUS2-SH tensor message is not enabled");
	if (Lmsg < 1 || Lmsg > tensor_message_lmax_)
		ERROR("SUS2-SH tensor message L index is out of range");
	if (outer_channel < 0 || outer_channel >= outer_k_rank_)
		ERROR("SUS2-SH tensor message outer channel index is out of range");
	if (gate_channel < 0 || gate_channel >= two_layer_gate_k_rank_)
		ERROR("SUS2-SH tensor message gate channel index is out of range");
	const size_t local =
		((static_cast<size_t>(Lmsg - 1) * outer_k_rank_ + outer_channel)
		 * two_layer_gate_k_rank_ + gate_channel);
	if (local >= static_cast<size_t>(TensorMessageCoeffCount()))
		ERROR("SUS2-SH tensor message coefficient index is out of range");
	return TensorMessageCoeffOffset() + static_cast<int>(local);
}

int MLMTPR::TensorMessageComponentCount() const
{
	if (!TensorMessageEnabled())
		return 0;
	return CheckedIntProduct(
		static_cast<size_t>(outer_k_rank_),
		static_cast<size_t>(tensor_message_lmax_)
			* static_cast<size_t>(tensor_message_lmax_ + 2),
		"SUS2-SH tensor message component count");
}

int MLMTPR::TensorMessageComponentIndex(int Lmsg, int outer_channel, int m) const
{
	if (!TensorMessageEnabled())
		ERROR("SUS2-SH tensor message is not enabled");
	if (Lmsg < 1 || Lmsg > tensor_message_lmax_)
		ERROR("SUS2-SH tensor message component L index is out of range");
	if (outer_channel < 0 || outer_channel >= outer_k_rank_)
		ERROR("SUS2-SH tensor message component outer channel index is out of range");
	if (m < -Lmsg || m > Lmsg)
		ERROR("SUS2-SH tensor message component m index is out of range");
	const int prefix = Lmsg * Lmsg - 1;
	const size_t local =
		(static_cast<size_t>(prefix) * outer_k_rank_ + outer_channel * (2 * Lmsg + 1)
		 + (m + Lmsg));
	if (local >= static_cast<size_t>(TensorMessageComponentCount()))
		ERROR("SUS2-SH tensor message component index is out of range");
	return static_cast<int>(local);
}

double MLMTPR::TensorMessageCoeff(int Lmsg, int outer_channel, int gate_channel) const
{
	const int coeff_index = TensorMessageCoeffIndex(Lmsg, outer_channel, gate_channel);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local = coeff_index - TensorMessageCoeffOffset();
	if (local >= 0 && local < static_cast<int>(tensor_message_coeffs_.size()))
		return tensor_message_coeffs_[local];
	ERROR("SUS2-SH tensor message coefficient storage is inconsistent");
	return 0.0;
}

double MLMTPR::TensorMessageOptimizerScale(int local) const
{
	if (local < 0 || local >= TensorMessageCoeffCount())
		ERROR("SUS2-SH tensor message optimizer scale index is out of range");
	if (tensor_message_optimizer_scales_.size()
	    == static_cast<size_t>(TensorMessageCoeffCount()))
		return tensor_message_optimizer_scales_[local];
	return 1.0;
}

void MLMTPR::SetTensorMessageOptimizerScales(const std::vector<double>& per_coeff)
{
	if (per_coeff.size() != static_cast<size_t>(TensorMessageCoeffCount()))
		ERROR("SUS2-SH tensor message optimizer scale count is inconsistent");
	for (double scale : per_coeff)
		if (!std::isfinite(scale) || scale <= 0.0)
			ERROR("SUS2-SH tensor message optimizer scales must be positive and finite");
	tensor_message_optimizer_scales_ = per_coeff;
}

void MLMTPR::AccumulateTensorMessageIrrepSquares(std::vector<double>& sums) const
{
	if (!TensorMessageEnabled()) return;
	const int G = two_layer_gate_k_rank_, Lmsg = tensor_message_lmax_;
	const int width = (Lmsg + 1) * 2 + 1;
	const size_t cached = two_layer_gate_required_moment_indices_.size();
	if (cached == 0 || two_layer_gate_moment_values_cache_.size() % cached != 0
	    || tensor_message_gate_moment_dense_indices_.size()
	       != static_cast<size_t>(G * Lmsg * width))
		ERROR("SUS2-SH tensor message RMS requires a complete prepared gate cache");
	if (sums.size() != static_cast<size_t>(Lmsg * G))
		sums.assign(Lmsg * G, 0.0);
	const size_t atoms = two_layer_gate_moment_values_cache_.size() / cached;
	for (size_t atom = 0; atom < atoms; ++atom) {
		const double* z = two_layer_gate_moment_values_cache_.data() + atom * cached;
		for (int L = 1; L <= Lmsg; ++L)
			for (int g = 0; g < G; ++g)
				for (int m = -L; m <= L; ++m) {
					const int dense = tensor_message_gate_moment_dense_indices_[
						(g * Lmsg + L - 1) * width + m + Lmsg];
					if (dense < 0 || static_cast<size_t>(dense) >= cached)
						ERROR("SUS2-SH tensor message RMS cache index is invalid");
					const double square = z[dense] * z[dense];
					if (!std::isfinite(square))
						ERROR("SUS2-SH tensor message RMS found non-finite moment square");
					sums[(L - 1) * G + g] += square;
				}
	}
}

int MLMTPR::AdaptiveRadialAmplitudeOffset() const
{
	return DirectionalGateWeightOffset() + DirectionalStorageCount();
}

int MLMTPR::AdaptiveRadialWeightOffset() const
{
	return AdaptiveRadialAmplitudeOffset() + AdaptiveRadialAmplitudeCount();
}

int MLMTPR::AdaptiveRadialRowIndex(int l, int o, int n) const
{
	if (!OuterUsesAdaptiveRadialCoefficients())
		ERROR("SUS2-SH adaptive radial coefficients are not enabled");
	if (l < 0 || l > sh_l_max_)
		ERROR("SUS2-SH adaptive radial l index is out of range");
	if (o < 0 || o >= outer_k_rank_)
		ERROR("SUS2-SH adaptive radial outer channel index is out of range");
	if (p_RadialBasis == nullptr || n < 0 || n >= p_RadialBasis->rb_size)
		ERROR("SUS2-SH adaptive radial basis index is out of range");
	const int R = p_RadialBasis->rb_size;
	const size_t local =
		(static_cast<size_t>(l) * outer_k_rank_ + o) * AdaptiveInputWidth() * R + n;
	if (local >= static_cast<size_t>(AdaptiveRadialRowCount()))
		ERROR("SUS2-SH adaptive radial row index is out of range");
	return static_cast<int>(local);
}

int MLMTPR::AdaptiveRadialAmplitudeIndex(int l, int o, int n, int type, int t) const
{
	return AdaptiveRadialAmplitudeOffset() + AdaptiveRadialAmplitudeLocal(type, AdaptiveRadialRowIndex(l, o, n), t);
}

int MLMTPR::AdaptiveRadialWeightIndex(int l, int o, int n, int q, int t) const
{
	if (q < 0 || q >= TwoLayerGateScalarCount())
		ERROR("SUS2-SH adaptive radial gate scalar index is out of range");
	const size_t local = static_cast<size_t>(AdaptiveRadialProjectionRow(AdaptiveRadialRowIndex(l, o, n), t))
		* TwoLayerGateScalarCount() + q;
	const int checked_count = CheckedIntProduct(
		static_cast<size_t>(AdaptiveRadialProjectionRowCount()),
		static_cast<size_t>(TwoLayerGateScalarCount()),
		"SUS2-SH adaptive radial weight count");
	const size_t count = static_cast<size_t>(checked_count);
	if (local >= count)
		ERROR("SUS2-SH adaptive radial weight index is out of range");
	return AdaptiveRadialWeightOffset() + static_cast<int>(local);
}

double MLMTPR::AdaptiveRadialAmplitude(int l, int o, int n, int type, int t) const
{
	const int coeff_index = AdaptiveRadialAmplitudeIndex(l, o, n, type, t);
	if (coeff_index >= 0
	    && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local = AdaptiveRadialAmplitudeLocal(type, AdaptiveRadialRowIndex(l, o, n), t);
	if (local >= 0 && local < static_cast<int>(adaptive_radial_amplitudes_.size()))
		return adaptive_radial_amplitudes_[local];
	ERROR("SUS2-SH adaptive radial amplitude storage is inconsistent");
	return 0.0;
}

double MLMTPR::AdaptiveRadialWeight(int l, int o, int n, int q, int t) const
{
	const int coeff_index = AdaptiveRadialWeightIndex(l, o, n, q, t);
	if (coeff_index >= 0
	    && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local = coeff_index - AdaptiveRadialWeightOffset();
	if (local >= 0 && local < static_cast<int>(adaptive_radial_weights_.size()))
		return adaptive_radial_weights_[local];
	ERROR("SUS2-SH adaptive radial weight storage is inconsistent");
	return 0.0;
}

double MLMTPR::AdaptiveRadialAmplitudeOptimizerScale(int row) const
{
	if (!OuterUsesAdaptiveRadialCoefficients())
		return 1.0;
	if (row < 0 || row >= AdaptiveRadialAmplitudeCount())
		ERROR("SUS2-SH adaptive radial amplitude optimizer-scale row is out of range");
	if (row < static_cast<int>(adaptive_radial_amplitude_optimizer_scales_.size())) {
		const double scale = adaptive_radial_amplitude_optimizer_scales_[row];
		if (std::isfinite(scale) && scale > 0.0)
			return scale;
	}
	return 1.0;
}

double MLMTPR::AdaptiveRadialWeightOptimizerScale(int q) const
{
	if (!OuterUsesAdaptiveRadialCoefficients())
		return 1.0;
	if (q < 0 || q >= TwoLayerGateScalarCount())
		ERROR("SUS2-SH adaptive radial weight optimizer-scale scalar is out of range");
	if (q < static_cast<int>(adaptive_radial_weight_optimizer_scales_.size())) {
		const double scale = adaptive_radial_weight_optimizer_scales_[q];
		if (std::isfinite(scale) && scale > 0.0)
			return scale;
	}
	return 1.0;
}

int MLMTPR::TwoLayerGateEdgeL1SourceMomentIndex(int source_index) const
{
	if (!TwoLayerGateEdgeL1Enabled())
		return -1;
	if (source_index < 0 || source_index >= TwoLayerGateEdgeL1SourceCount())
		ERROR("SUS2-SH edge L1 gate source index is out of range");
	const int base = two_layer_gate_edge_l1_source_moment_indices_[source_index];
	if (base < 0 || base + 2 >= alpha_moments_count)
		ERROR("SUS2-SH edge L1 gate source moment index is out of range");
	return base;
}

int MLMTPR::TwoLayerResidualE0CoeffCount() const
{
	return TwoLayerResidualEnabled() ? alpha_scalar_moments : 0;
}

int MLMTPR::TwoLayerResidualE0CoeffOffset() const
{
	return TwoLayerGateReadoutCoeffOffset() + TwoLayerGateReadoutCoeffCount();
}

int MLMTPR::TwoLayerGateReadoutCoeffCount() const
{
	return TwoLayerGateReadoutEnabled() ? TwoLayerGateScalarCount() + InnerReadoutScalarOffset() : 0;
}

int MLMTPR::TwoLayerGateReadoutCoeffOffset() const
{
	return SecondLayerGateBodyMixWeightOffset() + SecondLayerGateBodyMixWeightCount();
}

int MLMTPR::TwoLayerGateReadoutLinearColumnOffset() const
{
	return LinearCoeffCount() + TwoLayerResidualE0CoeffCount();
}

double MLMTPR::TwoLayerGateReadoutCoeff(int scalar_index) const
{
	if (scalar_index < 0 || scalar_index >= TwoLayerGateReadoutCoeffCount())
		ERROR("SUS2-SH gate readout scalar index is out of range");
	const int coeff_index = TwoLayerGateReadoutCoeffOffset() + scalar_index;
	if (coeff_index < 0 || coeff_index >= static_cast<int>(regression_coeffs.size()))
		ERROR("SUS2-SH gate readout coefficient storage is inconsistent");
	return regression_coeffs[coeff_index];
}

int MLMTPR::LinearCoeffOffset() const
{
	return OuterKRank1WeightOffset() + OuterKRank1WeightCount();
}

int MLMTPR::TwoLayerGateKRankWeightCount() const
{
	return TwoLayerGateKRankEnabled() && !EffectUsesMixBasis()
		? two_layer_gate_k_rank_ * (sh_l_max_ + 1) * sh_k_max_
		: 0;
}

int MLMTPR::TwoLayerGateKRankWeightOffset() const
{
	return TwoLayerResidualE0CoeffOffset() + TwoLayerResidualE0CoeffCount();
}

int MLMTPR::TwoLayerGateKRankWeightIndex(int channel, int l, int k) const
{
	if (!TwoLayerGateKRankEnabled() || EffectUsesMixBasis())
		ERROR("SUS2-SH gate K-rank weights are not enabled");
	if (channel < 0 || channel >= two_layer_gate_k_rank_
	    || l < 0 || l > sh_l_max_ || k < 0 || k >= sh_k_max_)
		ERROR("SUS2-SH gate K-rank weight index is out of range");
	return TwoLayerGateKRankWeightOffset()
		+ (l * two_layer_gate_k_rank_ + channel) * sh_k_max_ + k;
}

double MLMTPR::TwoLayerGateKRankWeight(int channel, int l, int k) const
{
	const int coeff_index = TwoLayerGateKRankWeightIndex(channel, l, k);
	if (coeff_index >= 0
	    && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local_index =
		(l * two_layer_gate_k_rank_ + channel) * sh_k_max_ + k;
	if (local_index >= 0
	    && local_index < static_cast<int>(two_layer_gate_k_rank_weights_.size()))
		return two_layer_gate_k_rank_weights_[local_index];
	ERROR("SUS2-SH gate K-rank coefficient storage is inconsistent");
	return 0.0;
}

const double* MLMTPR::TwoLayerGateKRankWeightData() const
{
	if (!TwoLayerGateKRankEnabled() || EffectUsesMixBasis())
		return nullptr;
	const int offset = TwoLayerGateKRankWeightOffset();
	if (offset >= 0
	    && offset + TwoLayerGateKRankWeightCount()
	       <= static_cast<int>(regression_coeffs.size()))
		return regression_coeffs.data() + offset;
	if (static_cast<int>(two_layer_gate_k_rank_weights_.size())
	    == TwoLayerGateKRankWeightCount())
		return two_layer_gate_k_rank_weights_.data();
	ERROR("SUS2-SH gate K-rank coefficient storage is inconsistent");
	return nullptr;
}

int MLMTPR::OuterKRank1WeightCount() const
{
	return OuterKRankHasTrainableWeights()
		? outer_k_rank_ * (sh_l_max_ + 1) * sh_k_max_
		: 0;
}

int MLMTPR::OuterKRank1WeightOffset() const
{
	return TwoLayerGateKRankWeightOffset() + TwoLayerGateKRankWeightCount();
}

int MLMTPR::OuterKRank1WeightIndex(int channel, int l, int k) const
{
	if (!OuterKRankHasTrainableWeights())
		ERROR("SUS2-SH outer K-rank weights are not enabled");
	if (channel < 0 || channel >= outer_k_rank_
	    || l < 0 || l > sh_l_max_ || k < 0 || k >= sh_k_max_)
		ERROR("SUS2-SH outer K-rank weight index is out of range");
	return OuterKRank1WeightOffset()
		+ (l * outer_k_rank_ + channel) * sh_k_max_ + k;
}

double MLMTPR::OuterKRank1Weight(int channel, int l, int k) const
{
	if (!OuterKRankEnabled())
		ERROR("SUS2-SH outer K-rank contraction is not enabled");
	if (channel < 0 || channel >= outer_k_rank_
	    || l < 0 || l > sh_l_max_ || k < 0 || k >= sh_k_max_)
		ERROR("SUS2-SH outer K-rank weight index is out of range");
	if (OuterKRankUsesDirectRadial())
		return 1.0;
	const int coeff_index = OuterKRank1WeightIndex(channel, l, k);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local_index =
		(l * outer_k_rank_ + channel) * sh_k_max_ + k;
	if (local_index >= 0
	    && local_index < static_cast<int>(outer_k_rank1_weights_.size()))
		return outer_k_rank1_weights_[local_index];
	ERROR("SUS2-SH outer K-rank1 coefficient storage is inconsistent");
	return 0.0;
}

const double* MLMTPR::OuterKRank1WeightData() const
{
	if (!OuterKRankHasTrainableWeights())
		return nullptr;
	const int offset = OuterKRank1WeightOffset();
	if (offset >= 0
	    && offset + OuterKRank1WeightCount()
	       <= static_cast<int>(regression_coeffs.size()))
		return regression_coeffs.data() + offset;
	if (static_cast<int>(outer_k_rank1_weights_.size()) == OuterKRank1WeightCount())
		return outer_k_rank1_weights_.data();
	ERROR("SUS2-SH outer K-rank1 coefficient storage is inconsistent");
	return nullptr;
}

void MLMTPR::AbsorbOuterKRank1WeightsIntoRadialCoeffs()
{
	if (!OuterKRankEnabled() || outer_k_rank_ != 1
	    || outer_k_rank1_direct_radial_ || OuterUsesPureRadialMatrix()
	    || OuterUsesAdaptiveRadialCoefficients())
		return;
	const int expected_weight_count =
		(sh_l_max_ + 1) * sh_k_max_;
	if (static_cast<int>(outer_k_rank1_weights_.size())
	    != expected_weight_count)
		ERROR("SUS2-SH rank-1 outer K weights cannot be absorbed because their size is inconsistent");
	if (p_RadialBasis == nullptr)
		ERROR("SUS2-SH rank-1 outer K weights require an initialized radial basis");
	const int rb_size = p_RadialBasis->rb_size;
	const int radial_block_size = rb_size + species_count;
	const int radial_begin = species_count
		+ 2 * species_count * species_count * K_;
	const int radial_end = radial_begin
		+ radial_func_count * radial_block_size;
	if (radial_begin < 0
	    || radial_end > static_cast<int>(regression_coeffs.size()))
		ERROR("SUS2-SH rank-1 outer K radial coefficient storage is inconsistent");
	for (int l = 0; l <= sh_l_max_; ++l) {
		for (int k = 0; k < sh_k_max_; ++k) {
			const int mu = k * (sh_l_max_ + 1) + l;
			const double weight =
				outer_k_rank1_weights_[l * sh_k_max_ + k];
			const int row_begin = radial_begin + mu * radial_block_size;
			for (int xi = 0; xi < rb_size; ++xi)
				regression_coeffs[row_begin + xi] *= weight;
		}
	}
	outer_k_rank1_weights_.clear();
	outer_k_rank1_direct_radial_ = true;
}

void MLMTPR::ValidateOuterModeConfiguration() const
{
	const bool mix_basis = EffectUsesMixBasis();
	if (mix_basis) {
		if (!is_sh_potential_ || !OuterKRankEnabled() || !TwoLayerGateKRankEnabled()
		    || !TwoLayerGateUsesSharedRadial() || !TwoLayerGateUsesFullScalarWeights()
		    || two_layer_gate_scale_mode_ != "additive-node" || two_layer_gate_site_mode_ != "neighbor")
			ERROR("Effect mix-basis requires ranked neighbor additive-node Effect");
		if (scaling_map != "K" && scaling_map != "LK")
			ERROR("Effect mix-basis requires scaling_map = K or LK");
		if (two_layer_gate_radial_coeffs_.size() != static_cast<size_t>(EffectInnerMixCoeffCount())
		    || EffectInnerMixCoeffCount() <= 0 || !two_layer_gate_k_rank_weights_.empty())
			ERROR("Effect mix-basis has inconsistent inner radial coefficient metadata");
	}
	if (outer_channel_mode_ != "cross-channel" && outer_channel_mode_ != "same-channel" && outer_channel_mode_ != "grouped-cross")
		ERROR("SUS2-SH outer_channel_mode should be cross-channel or same-channel");
	if (outer_radial_mode_ != "legacy-plus-mixer"
	    && outer_radial_mode_ != "pure-matrix"
	    && outer_radial_mode_ != "adaptive-coefficients"
		    && !EffectUsesMixBasis())
		ERROR("SUS2-SH outer_radial_mode should be legacy-plus-mixer, pure-matrix, adaptive-coefficients, or effect-mix-basis");
	if (readout_mode_ != "shared" && readout_mode_ != "species")
		ERROR("SUS2-SH readout_mode should be shared or species");
    if (WBNCross() && (!OuterUsesSameChannelGraph() || outer_channel_block_size_!=0))
        ERROR("WBN-Cross requires same-channel outer mode without explicit block metadata");
    if (WBNCross() || outer_channel_mode_=="grouped-cross") {
        const int block=WBNCross() ? 1 : outer_channel_block_size_;
        if (!OuterKRankEnabled() || block<=0 || OuterKRank()%block)
            ERROR("Grouped outer block must be positive and divide O");
        std::vector<int> groups(alpha_moments_count,-1);
        for(int o=0;o<OuterKRank();++o) for(int l=0;l<=sh_l_max_;++l) for(int m=-l;m<=l;++m) {
            const int z=OuterKRank1OuterBasicIndex(o,l,m);
            groups[z]=o/block;
            if (WBNCross()) groups[z-(2*l+1)]=o;
        }
        for(size_t j=outer_k_rank1_product_begin_;j<sh_products_.size();++j) {
            const auto& v=sh_products_[j];
            if(groups[v.left]<0 || groups[v.left]!=groups[v.right] || (groups[v.target]>=0 && groups[v.target]!=groups[v.left]))
                ERROR("Grouped outer product crosses groups or references foreign nodes");
            groups[v.target]=groups[v.left];
        }
        for(int i=0;i<alpha_scalar_moments;++i) if(groups[alpha_moment_mapping[i]]<0)
            ERROR("Grouped readout references foreign scalar");
        const int ng=OuterKRank()/block;
        const int np=static_cast<int>(sh_products_.size())-outer_k_rank1_product_begin_;
        const int nn=alpha_moments_count-outer_k_rank1_basic_begin_-outer_k_rank1_basic_count_;
        if(np%ng || nn%ng || alpha_scalar_moments%ng) ERROR("Grouped topology sizes must match uniform groups");
        for(int g=1;g<ng;++g) {
            for(int j=0;j<np/ng;++j) {
                const auto& a=sh_products_[outer_k_rank1_product_begin_+j];
                const auto& b=sh_products_[outer_k_rank1_product_begin_+g*(np/ng)+j];
                if(b.left!=GroupedOuterNode(a.left,g) || b.right!=GroupedOuterNode(a.right,g)
                    || b.target!=GroupedOuterNode(a.target,g) || b.coeff!=a.coeff)
                    ERROR("Grouped topology is not a shared group-major template");
            }
            for(int j=0;j<alpha_scalar_moments/ng;++j)
                if(alpha_moment_mapping[g*(alpha_scalar_moments/ng)+j]!=GroupedOuterNode(alpha_moment_mapping[j],g))
                    ERROR("Grouped readout mapping must be group-major shared template");
        }
    } else if (outer_channel_block_size_!=0) ERROR("Block metadata requires grouped-cross mode");

	const bool pure = OuterUsesPureRadialMatrix();
	const bool adaptive = OuterUsesAdaptiveRadialCoefficients();
	if (adaptive_radial_projection_ != "full" && adaptive_radial_projection_ != "shared-n" && adaptive_radial_projection_ != "shared-o")
		ERROR("SUS2-SH adaptive_radial_projection must be full, shared-n, or shared-o");
	if (adaptive_radial_amplitude_mode_ != "shared" && adaptive_radial_amplitude_mode_ != "species")
		ERROR("SUS2-SH adaptive_radial_amplitude_mode must be shared or species");
	if (adaptive_radial_shared_n_rank_ < 1 || (p_RadialBasis && adaptive_radial_shared_n_rank_ > p_RadialBasis->rb_size)
	    || (!AdaptiveRadialSharedN() && adaptive_radial_shared_n_rank_ != 1))
		ERROR("SUS2-SH adaptive_radial_shared_n_rank must be in [1,N]; full and shared-o projections require rank 1");
	if (adaptive_radial_activation_ != "none" && adaptive_radial_activation_ != "tanh")
		ERROR("SUS2-SH adaptive_radial_activation must be none or tanh");
	if (AdaptiveRadialExtendedLayout() && !adaptive)
		ERROR("SUS2-SH adaptive radial layout options require adaptive-coefficients");
	if (readout_mode_ == "species" && !adaptive && (!is_sh_potential_ || (pure && !mix_basis) || TwoLayerResidualEnabled() || MultiLayerGateEnabled() || TwoLayerGateReadoutEnabled() || two_layer_gate_edge_l1_enabled_))
		ERROR("SUS2-SH Legacy species readout requires a qualified scalar SH model");
	if (tensor_message_lmax_ < 0)
		ERROR("SUS2-SH tensor_message_lmax should be non-negative");
	if (tensor_message_lmax_ > 0) {
		if (!adaptive)
			ERROR("SUS2-SH tensor message requires adaptive radial coefficients");
		if (tensor_message_lmax_ > 2)
			ERROR("SUS2-SH tensor_message_lmax currently supports only 0, 1, or 2");
		if (tensor_message_lmax_ > sh_l_max_)
			ERROR("SUS2-SH tensor_message_lmax cannot exceed sh_l_max");
		if (!TwoLayerGateKRankEnabled())
			ERROR("SUS2-SH tensor message requires gate K-rank moments");
		const int count = TensorMessageCoeffCount();
		if (count <= 0)
			ERROR("SUS2-SH tensor message coefficient metadata has inconsistent size");
		if (!tensor_message_coeffs_.empty()
		    && tensor_message_coeffs_.size() != static_cast<size_t>(count))
			ERROR("SUS2-SH tensor message coefficient metadata has inconsistent size");
		if (!tensor_message_optimizer_scales_.empty()
		    && tensor_message_optimizer_scales_.size() != static_cast<size_t>(count))
			ERROR("SUS2-SH tensor message optimizer-scale metadata has inconsistent size");
		for (double scale : tensor_message_optimizer_scales_)
			if (!std::isfinite(scale) || scale <= 0.0)
				ERROR("SUS2-SH tensor message optimizer-scale metadata must be positive");
	}
	if (pure && !mix_basis && outer_channel_mode_ != "same-channel")
		ERROR("SUS2-SH pure-matrix outer requires same-channel outer mode");
	if (!pure && !adaptive && outer_channel_mode_ == "same-channel" && !OuterKRankEnabled())
		ERROR("SUS2-SH same-channel outer mode requires pure-matrix or adaptive-coefficients radial mode");
	if ((!pure && !adaptive) || mix_basis) {
		if (TwoLayerGateKRankEnabled() && two_layer_gate_factor_pruning_ == "same-k") {
			std::vector<int> channels(alpha_moments_count, -1);
			for (int g = 0; g < two_layer_gate_k_rank_; ++g)
				for (int l = 0; l <= sh_l_max_; ++l)
					for (int m = -l; m <= l; ++m) {
						const int node = TwoLayerGateKRankBasicIndex(g,l,m);
						if (node < 0 || node >= alpha_moments_count) ERROR("Legacy diagonal gate primitive is out of range");
						channels[node] = g;
					}
			if (two_layer_gate_k_rank_product_begin_ < 0 || two_layer_gate_k_rank_product_end_ > static_cast<int>(sh_products_.size()))
				ERROR("Legacy diagonal gate product range is invalid");
			for (int p = two_layer_gate_k_rank_product_begin_; p < two_layer_gate_k_rank_product_end_; ++p) {
				const SHProduct& t=sh_products_[p];
				if (t.left < 0 || t.left >= alpha_moments_count || t.right < 0 || t.right >= alpha_moments_count || t.target < 0 || t.target >= alpha_moments_count)
					ERROR("Legacy diagonal gate product is out of range");
				if (channels[t.left] < 0 || channels[t.left] != channels[t.right] || (channels[t.target] >= 0 && channels[t.target] != channels[t.left]))
					ERROR("Legacy diagonal gate product crosses channels");
				channels[t.target]=channels[t.left];
			}
			for (int q = 0; q < TwoLayerGateScalarCount(); ++q) {
				const int scalar = TwoLayerGateScalarMomentIndex(q);
				if (scalar < 0 || scalar >= alpha_moments_count || channels[scalar] < 0)
					ERROR("Legacy diagonal gate scalar has invalid provenance");
			}
		}
		if (!mix_basis)
			return;
	}
	if (!is_sh_potential_ || !OuterKRankEnabled() || !TwoLayerGateKRankEnabled()
	    || !two_layer_gate_enabled_)
		ERROR("SUS2-SH direct-radial outer requires a ranked two-layer gate");
	if (pure && !TwoLayerGateRadialMixingEnabled())
		ERROR("SUS2-SH pure-matrix outer requires a ranked two-layer gate and full radial mixing");
	if (!TwoLayerGateUsesSharedRadial())
		ERROR("SUS2-SH direct-radial outer requires an independent shared-radial gate block");
	if (outer_k_rank1_direct_radial_ || TwoLayerGateUsesDirectScale()
	    || multi_layer_gate_enabled_ || two_layer_gate_edge_l1_enabled_
	    || two_layer_residual_enabled_
	    || (two_layer_gate_readout_enabled_ && !(adaptive && TwoLayerGateReadoutIncludesConstant())))
		ERROR("SUS2-SH direct-radial outer is incompatible with direct shortcuts, multi-layer, edge-L1, residual, or readout modes");
	if (!outer_k_rank1_weights_.empty() || OuterKRank1WeightCount() != 0)
		ERROR("SUS2-SH direct-radial outer must not contain a factorized outer weight block");
	if (pure) {
		const int mixing_count = TwoLayerGateRadialMixingCoeffCount();
		if (mixing_count <= 0
		    || two_layer_gate_radial_mixing_coeffs_.size() != static_cast<size_t>(mixing_count))
		ERROR("SUS2-SH pure-matrix outer has inconsistent physical matrix coefficient metadata");
	}
	if (adaptive) {
		if (!AdaptiveUsesMixBasis() && outer_k_rank_ > sh_k_max_)
			ERROR("SUS2-SH adaptive radial coefficients require O <= raw K");
		if (two_layer_gate_factor_pruning_ != "q-total"
		    && two_layer_gate_factor_pruning_ != "same-k")
			ERROR("SUS2-SH adaptive radial gate factor pruning should be q-total or same-k");
		if (two_layer_gate_factor_pruning_ == "same-k") {
			std::vector<int> gate_channel(alpha_moments_count, -1);
			const int basics_per_channel = (sh_l_max_ + 1) * (sh_l_max_ + 1);
			if (basics_per_channel <= 0
			    || two_layer_gate_k_rank_basic_count_
			       != two_layer_gate_k_rank_ * basics_per_channel)
				ERROR("SUS2-SH same-k gate has inconsistent primitive layout");
			for (int channel = 0; channel < two_layer_gate_k_rank_; ++channel)
				for (int l = sh_l_max_; l >= 0; --l)
					for (int m = -l; m <= l; ++m) {
						const int moment =
							TwoLayerGateKRankBasicIndex(channel, l, m);
						if (moment < 0 || moment >= alpha_moments_count)
							ERROR("SUS2-SH same-k gate primitive moment is out of range");
						if (gate_channel[moment] >= 0
						    && gate_channel[moment] != channel)
							ERROR("SUS2-SH same-k gate primitive has duplicate channel provenance");
						gate_channel[moment] = channel;
					}
			if (two_layer_gate_k_rank_product_begin_ < 0
			    || two_layer_gate_k_rank_product_end_
			       > static_cast<int>(sh_products_.size())
			    || two_layer_gate_k_rank_product_begin_
			       > two_layer_gate_k_rank_product_end_)
				ERROR("SUS2-SH same-k gate product range is invalid");
			for (int product_index = two_layer_gate_k_rank_product_begin_;
			     product_index < two_layer_gate_k_rank_product_end_;
			     ++product_index) {
				const SHProduct& product = sh_products_[product_index];
				if (product.left < 0 || product.left >= alpha_moments_count
				    || product.right < 0 || product.right >= alpha_moments_count
				    || product.target < 0 || product.target >= alpha_moments_count)
					ERROR("SUS2-SH same-k gate product index is out of range");
				const int left_channel = gate_channel[product.left];
				const int right_channel = gate_channel[product.right];
				if (left_channel < 0 || right_channel < 0
				    || left_channel != right_channel)
					ERROR("SUS2-SH same-k gate product crosses gate channels");
				if (gate_channel[product.target] >= 0
				    && gate_channel[product.target] != left_channel)
					ERROR("SUS2-SH same-k gate product has inconsistent target provenance");
				gate_channel[product.target] = left_channel;
			}
			for (int q = 0; q < TwoLayerGateScalarCount(); ++q) {
				const int moment = TwoLayerGateScalarMomentIndex(q);
				if (moment < 0 || moment >= alpha_moments_count
				    || gate_channel[moment] < 0)
					ERROR("SUS2-SH same-k gate scalar does not belong to one gate channel");
			}
		}
		if (!TwoLayerGateUsesFullScalarWeights())
			ERROR("SUS2-SH adaptive radial coefficients require mu-scalar-full gate metadata");
		if (!AdaptiveUsesMixBasis() && (two_layer_gate_radial_mixing_ != "none"
		    || TwoLayerGateRadialMixingCoeffCount() != 0))
			ERROR("SUS2-SH adaptive radial coefficients do not use legacy radial mixing");
		const int row_count = AdaptiveRadialAmplitudeCount();
		const int weight_count = AdaptiveRadialWeightCount();
		if (row_count <= 0 || weight_count <= 0
		    || adaptive_radial_amplitudes_.size() != static_cast<size_t>(row_count)
		    || adaptive_radial_weights_.size() != static_cast<size_t>(weight_count))
			ERROR("SUS2-SH adaptive radial coefficient metadata has inconsistent sizes");
		if (!adaptive_radial_amplitude_optimizer_scales_.empty()
		    && adaptive_radial_amplitude_optimizer_scales_.size() != static_cast<size_t>(row_count))
			ERROR("SUS2-SH adaptive radial amplitude optimizer-scale metadata has inconsistent size");
		if (!adaptive_radial_weight_optimizer_scales_.empty()
		    && adaptive_radial_weight_optimizer_scales_.size() != static_cast<size_t>(TwoLayerGateScalarCount()))
			ERROR("SUS2-SH adaptive radial weight optimizer-scale metadata has inconsistent size");
		for (double scale : adaptive_radial_amplitude_optimizer_scales_)
			if (!std::isfinite(scale) || scale <= 0.0)
				ERROR("SUS2-SH adaptive radial amplitude optimizer-scale metadata must be positive");
		for (double scale : adaptive_radial_weight_optimizer_scales_)
			if (!std::isfinite(scale) || scale <= 0.0)
				ERROR("SUS2-SH adaptive radial weight optimizer-scale metadata must be positive");
	}

}

int MLMTPR::LinearCoeffCount() const
{
	return species_count + ScalarReadoutCoeffCount();
}

int MLMTPR::JointReadoutCoeffCount() const
{
	return CheckedIntProduct(static_cast<size_t>(JointReadoutScalarCount()),
		static_cast<size_t>(UsesSpeciesReadout() ? species_count : 1), "Joint readout coefficient count");
}
int MLMTPR::JointReadoutCoeffOffset() const { return LinearCoeffOffset() + LinearCoeffCount(); }
int MLMTPR::JointReadoutLinearColumnOffset() const
{ return LinearCoeffCount() + TwoLayerResidualE0CoeffCount() + TwoLayerGateReadoutCoeffCount(); }
int MLMTPR::JointReadoutCoeffIndex(int type, int scalar) const
{
	if (type < 0 || type >= species_count || scalar < 0 || scalar >= JointReadoutScalarCount())
		ERROR("SUS2-SH joint readout index out of range");
	return JointReadoutCoeffOffset() + (UsesSpeciesReadout() ? type * JointReadoutScalarCount() : 0) + scalar;
}
void MLMTPR::SetJointReadoutOptimizerScales(const std::vector<double>& scales)
{
	if (static_cast<int>(scales.size()) != JointReadoutScalarCount())
		ERROR("SUS2-SH joint readout optimizer scale count mismatch");
	for (double x : scales) if (!std::isfinite(x) || x <= 0.0)
		ERROR("SUS2-SH joint readout optimizer scales must be positive and finite");
	joint_readout_optimizer_scales_ = scales;
	joint_readout_needs_calibration_ = false;
}
double MLMTPR::JointReadoutOptimizerScale(int scalar) const
{
	if (scalar < 0 || scalar >= JointReadoutScalarCount()
	    || static_cast<int>(joint_readout_optimizer_scales_.size()) != JointReadoutScalarCount())
		ERROR("SUS2-SH joint readout optimizer-scale index or metadata size is inconsistent");
	const double scale = joint_readout_optimizer_scales_[scalar];
	if (!std::isfinite(scale) || scale <= 0.0)
		ERROR("SUS2-SH joint readout optimizer scale must be positive and finite");
	return scale;
}
void MLMTPR::EnableJointReadout()
{
	if (JointReadoutEnabled()) return;
	if (!OuterUsesAdaptiveRadialCoefficients() || !TwoLayerGateKRankEnabled() || sh_l_max_ < 1)
		ERROR("SUS2-SH joint readout requires adaptive radial coefficients and l_max >= 1");
	if (static_cast<int>(regression_coeffs.size()) != JointReadoutCoeffOffset())
		ERROR("SUS2-SH joint readout enable found inconsistent old coefficient storage");
	joint_readout_graph_ = BuildJointReadoutTopology(sh_l_max_, sh_body_order_, sh_body_l_max_);
	joint_readout_enabled_ = true;
	joint_readout_needs_calibration_ = true;
	joint_readout_coeffs_.assign(JointReadoutCoeffCount(), 0.0);
	joint_readout_optimizer_scales_.assign(JointReadoutScalarCount(), 1.0);
	regression_coeffs.insert(regression_coeffs.end(), joint_readout_coeffs_.begin(), joint_readout_coeffs_.end());
	// No reinitialization or redistribution of the pre-existing physical model.
	BuildTwoLayerGateProductProgram();
	ResizeLinearComponentStorage();
	ClearTwoLayerEdgePrimitiveCache();
	adaptive_radial_execution_.reusable_full_cache = false;
}

int MLMTPR::ScalarReadoutCoeffCount() const
{
	if (alpha_scalar_moments <= 0)
		return 0;
	if (readout_mode_ == "shared")
		return alpha_scalar_moments;
	if (readout_mode_ == "species")
		return CheckedIntProduct(
			static_cast<size_t>(species_count),
			static_cast<size_t>(alpha_scalar_moments),
			"SUS2-SH species readout coefficient count");
	ERROR("SUS2-SH readout_mode should be shared or species");
	return 0;
}

int MLMTPR::ScalarReadoutCoeffIndex(int type, int scalar_index) const
{
	if (type < 0 || type >= species_count)
		ERROR("SUS2-SH readout species index is out of range");
	if (scalar_index < 0 || scalar_index >= alpha_scalar_moments)
		ERROR("SUS2-SH readout scalar index is out of range");
	if (readout_mode_ == "shared")
		return LinearCoeffOffset() + species_count + scalar_index;
	if (readout_mode_ == "species")
		return LinearCoeffOffset() + species_count
			+ type * alpha_scalar_moments + scalar_index;
	ERROR("SUS2-SH readout_mode should be shared or species");
	return -1;
}

double MLMTPR::ScalarReadoutCoeff(int type, int scalar_index) const
{
	const int coeff_index = ScalarReadoutCoeffIndex(type, scalar_index);
	if (coeff_index < 0 || coeff_index >= static_cast<int>(regression_coeffs.size()))
		ERROR("SUS2-SH scalar readout coefficient storage is inconsistent");
	return regression_coeffs[coeff_index];
}

void MLMTPR::ConvertSharedReadoutToSpeciesReadout()
{
	if (OuterUsesPureRadialMatrix() && !EffectUsesMixBasis())
		ERROR("Species readout conversion does not support pure radial-matrix models");
	if (!OuterUsesAdaptiveRadialCoefficients() && two_layer_gate_edge_l1_enabled_)
		ERROR("Species readout conversion does not support Legacy edge-L1 models");
	if (!is_sh_potential_ || TwoLayerResidualEnabled() || MultiLayerGateEnabled() || TwoLayerGateReadoutEnabled())
		ERROR("Species readout conversion requires a qualified SH model");
	if (readout_mode_ == "species")
		ERROR("Model already uses species readout");
	if (readout_mode_ != "shared")
		ERROR("SUS2-SH readout_mode should be shared or species");
	const int old_linear_count = species_count + alpha_scalar_moments + JointReadoutCoeffCount();
	const int old_linear_offset = LinearCoeffOffset();
	if (static_cast<int>(regression_coeffs.size()) != CoeffCount())
		ERROR("Shared readout conversion found incomplete regression coefficients");
	if (old_linear_offset < 0
	    || old_linear_offset + old_linear_count > static_cast<int>(regression_coeffs.size()))
		ERROR("Shared readout conversion found inconsistent coefficient layout");
	std::vector<double> converted(
		static_cast<size_t>(species_count)
		+ static_cast<size_t>(species_count) * (alpha_scalar_moments + JointReadoutScalarCount()),
		0.0);
	for (int type = 0; type < species_count; ++type)
		converted[type] = regression_coeffs[old_linear_offset + type];
	for (int type = 0; type < species_count; ++type) {
		const double center = regression_coeffs[old_linear_offset + type];
		for (int q = 0; q < alpha_scalar_moments; ++q)
			converted[species_count + type * alpha_scalar_moments + q] =
				center * regression_coeffs[old_linear_offset + species_count + q];
		for (int q = 0; q < JointReadoutScalarCount(); ++q)
			converted[species_count + species_count * alpha_scalar_moments + type * JointReadoutScalarCount() + q] =
				center * regression_coeffs[old_linear_offset + species_count + alpha_scalar_moments + q];
	}
	const std::vector<double> prefix(regression_coeffs.begin(),
	                                regression_coeffs.begin() + old_linear_offset);
	readout_mode_ = "species";
	regression_coeffs = prefix;
	regression_coeffs.insert(regression_coeffs.end(), converted.begin(), converted.end());
	linear_coeffs.swap(converted);
	if (JointReadoutEnabled()) {
		joint_readout_coeffs_.assign(regression_coeffs.begin() + JointReadoutCoeffOffset(), regression_coeffs.end());
		linear_coeffs.resize(LinearCoeffCount());
	}
}

int MLMTPR::LinearEquationCount() const
{
	return LinearCoeffCount() + TwoLayerResidualE0CoeffCount()
	     + TwoLayerGateReadoutCoeffCount() + JointReadoutCoeffCount();
}

int MLMTPR::TwoLayerGateRadialCoeffIndex(int mu, int xi) const
{
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH two-layer gate radial mu index is out of range");
	if (p_RadialBasis == nullptr || xi < 0 || xi >= p_RadialBasis->rb_size)
		ERROR("SUS2-SH two-layer gate radial basis index is out of range");
	if (TwoLayerGateUsesSharedRadial())
		return TwoLayerGateRadialCoeffOffset() + mu * p_RadialBasis->rb_size + xi;
	return RadialCoeffOffset() + mu * RadialCoeffBlockSize() + xi;
}

double MLMTPR::TwoLayerGateRadialCoeff(int mu, int xi) const
{
	const int coeff_index = TwoLayerGateRadialCoeffIndex(mu, xi);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	if (TwoLayerGateUsesSharedRadial()) {
		const int local_index = mu * p_RadialBasis->rb_size + xi;
		if (local_index >= 0 && local_index < static_cast<int>(two_layer_gate_radial_coeffs_.size()))
			return two_layer_gate_radial_coeffs_[local_index];
	}
	const int base_index = RadialCoeffOffset() + mu * RadialCoeffBlockSize() + xi;
	if (base_index >= 0 && base_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[base_index];
	ERROR("SUS2-SH two-layer gate radial coefficient storage is inconsistent");
	return 0.0;
}

int MLMTPR::TwoLayerGateScalingSlopeOffset(
	int scaling_block,
	int type_central,
	int type_outer) const
{
	if (!TwoLayerGateUsesDecoupledScaling())
		return ScalingSlopeOffset(scaling_block, type_central, type_outer);
	if (scaling_block < 0 || scaling_block >= K_)
		ERROR("SUS2-SH two-layer gate scaling block is out of range");
	if (type_central < 0 || type_central >= species_count
	    || type_outer < 0 || type_outer >= species_count)
		ERROR("SUS2-SH two-layer gate scaling type index is out of range");
	const int pair_count = species_count * species_count;
	return TwoLayerGateScalingCoeffOffset()
		+ 2 * scaling_block * pair_count
		+ type_central * species_count + type_outer;
}

int MLMTPR::TwoLayerGateScalingShiftOffset(
	int scaling_block,
	int type_central,
	int type_outer) const
{
	if (!TwoLayerGateUsesDecoupledScaling())
		return ScalingShiftOffset(scaling_block, type_central, type_outer);
	return TwoLayerGateScalingSlopeOffset(scaling_block, type_central, type_outer)
		+ species_count * species_count;
}

double MLMTPR::TwoLayerGateScalingSlope(
	int scaling_block,
	int type_central,
	int type_outer) const
{
	const int coeff_index =
		TwoLayerGateScalingSlopeOffset(scaling_block, type_central, type_outer);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	if (TwoLayerGateUsesDecoupledScaling()) {
		const int local_index =
			coeff_index - TwoLayerGateScalingCoeffOffset();
		if (local_index >= 0
		    && local_index < static_cast<int>(two_layer_gate_scaling_coeffs_.size()))
			return two_layer_gate_scaling_coeffs_[local_index];
	}
	ERROR("SUS2-SH two-layer gate scaling slope coefficient storage is inconsistent");
	return 0.0;
}

double MLMTPR::TwoLayerGateScalingShift(
	int scaling_block,
	int type_central,
	int type_outer) const
{
	const int coeff_index =
		TwoLayerGateScalingShiftOffset(scaling_block, type_central, type_outer);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	if (TwoLayerGateUsesDecoupledScaling()) {
		const int local_index =
			coeff_index - TwoLayerGateScalingCoeffOffset();
		if (local_index >= 0
		    && local_index < static_cast<int>(two_layer_gate_scaling_coeffs_.size()))
			return two_layer_gate_scaling_coeffs_[local_index];
	}
	ERROR("SUS2-SH two-layer gate scaling shift coefficient storage is inconsistent");
	return 0.0;
}

int MLMTPR::TwoLayerGateAdditiveCoeffIndex(int type_outer, int mu) const
{
	if (!two_layer_gate_enabled_)
		return -1;
	if (type_outer < 0 || type_outer >= species_count)
		ERROR("SUS2-SH two-layer gate additive type index is out of range");
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH two-layer gate additive mu index is out of range");
	return TwoLayerGateAdditiveCoeffOffset() + type_outer * radial_func_count + mu;
}

const double* MLMTPR::TwoLayerGateAdditiveCoeffRowData(int type_outer) const
{
	if (!two_layer_gate_enabled_)
		return nullptr;
	if (type_outer < 0 || type_outer >= species_count)
		ERROR("SUS2-SH two-layer gate additive type index is out of range");
	const int coeff_index = TwoLayerGateAdditiveCoeffOffset()
		+ type_outer * radial_func_count;
	if (coeff_index >= 0
	    && coeff_index + radial_func_count
		    <= static_cast<int>(regression_coeffs.size()))
		return regression_coeffs.data() + coeff_index;
	const int local_index = type_outer * radial_func_count;
	if (local_index >= 0
	    && local_index + radial_func_count
		    <= static_cast<int>(two_layer_gate_additive_coeffs_.size()))
		return two_layer_gate_additive_coeffs_.data() + local_index;
	return nullptr;
}

double MLMTPR::TwoLayerGateAdditiveCoeff(int type_outer, int mu) const
{
	if (!two_layer_gate_enabled_)
		return 0.0;
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH two-layer gate additive mu index is out of range");
	const double* coeff_row = TwoLayerGateAdditiveCoeffRowData(type_outer);
	if (coeff_row != nullptr)
		return coeff_row[mu];
	const int coeff_index = TwoLayerGateAdditiveCoeffOffset()
		+ type_outer * radial_func_count + mu;
	if (coeff_index >= 0
	    && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local_index = type_outer * radial_func_count + mu;
	if (local_index >= 0
	    && local_index < static_cast<int>(two_layer_gate_additive_coeffs_.size()))
		return two_layer_gate_additive_coeffs_[local_index];
	if (type_outer >= 0
	    && type_outer < static_cast<int>(two_layer_gate_additive_coeffs_.size()))
		return two_layer_gate_additive_coeffs_[type_outer];
	return 1.0;
}

int MLMTPR::TwoLayerGateTypeCoeffIndex(int type_outer, int mu) const
{
	if (!two_layer_gate_enabled_)
		return -1;
	if (type_outer < 0 || type_outer >= species_count)
		ERROR("SUS2-SH two-layer gate type index is out of range");
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH two-layer gate type mu index is out of range");
	return TwoLayerGateTypeCoeffOffset() + type_outer * radial_func_count + mu;
}

double MLMTPR::TwoLayerGateTypeCoeff(int type_outer, int mu) const
{
	if (!two_layer_gate_enabled_)
		return 0.0;
	const int coeff_index = TwoLayerGateTypeCoeffIndex(type_outer, mu);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local_index = type_outer * radial_func_count + mu;
	if (local_index >= 0
	    && local_index < static_cast<int>(two_layer_gate_type_coeffs_.size()))
		return two_layer_gate_type_coeffs_[local_index];
	if (type_outer >= 0
	    && type_outer < static_cast<int>(two_layer_gate_type_coeffs_.size()))
		return two_layer_gate_type_coeffs_[type_outer];
	if (p_RadialBasis != nullptr) {
		const int base_index = OuterTypeCoeffIndex(type_outer, mu);
		if (base_index >= 0 && base_index < static_cast<int>(regression_coeffs.size()))
			return regression_coeffs[base_index];
	}
	return 1.0;
}

const double* MLMTPR::TwoLayerGateTypeCoeffMatrixData() const
{
	// Resolve the mode-dependent parameter layout once, outside edge/basic
	// loops. Never retain this pointer across parameter updates or vector resize.
	const char* reference = std::getenv("SUS2_SH_GATE_TYPE_REFERENCE");
	if (!two_layer_gate_enabled_ || species_count <= 0 || radial_func_count <= 0
	    || (reference != nullptr && reference[0] != '\0'
	        && std::string(reference) != "0"))
		return nullptr;
	const int offset = TwoLayerGateTypeCoeffOffset();
	const size_t count = static_cast<size_t>(species_count) * radial_func_count;
	if (offset >= 0 && static_cast<size_t>(offset) <= regression_coeffs.size()
	    && count <= regression_coeffs.size() - static_cast<size_t>(offset))
		return regression_coeffs.data() + offset;
	// A partial block can mix regression and legacy values. Let the existing
	// getter resolve every entry instead of selecting one backing store here.
	return nullptr;
}

int MLMTPR::TwoLayerGateWeightIndex(int scalar_weight_index) const
{
	if (!two_layer_gate_enabled_)
		return -1;
	if (scalar_weight_index < 0 || scalar_weight_index >= TwoLayerGateWeightCount())
		ERROR("SUS2-SH two-layer gate scalar weight index is out of range");
	return TwoLayerGateWeightOffset() + scalar_weight_index;
}

int MLMTPR::TwoLayerGateWeightIndex(int mu, int scalar_weight_index) const
{
	if (EffectGateTanhProjection())
		ERROR("tanh-gate has down/up matrices; use flat gate parameter indices");
	if (!two_layer_gate_enabled_)
		return -1;
	if (scalar_weight_index < 0 || scalar_weight_index >= TwoLayerGateScalarCount())
		ERROR("SUS2-SH two-layer gate scalar weight index is out of range");
	if (TwoLayerGateUsesBodyLinearCombo()) {
		(void)mu;
		return TwoLayerGateWeightIndex(scalar_weight_index);
	}
	if (TwoLayerGateUsesFullScalarWeights()) {
		if (mu < 0 || mu >= radial_func_count)
			ERROR("SUS2-SH two-layer gate weight mu index is out of range");
		return TwoLayerGateWeightOffset()
			+ mu * TwoLayerGateScalarCount()
			+ scalar_weight_index;
	}
	ERROR("SUS2-SH two-layer gate model has an unknown mode: " + two_layer_gate_mode_);
	return -1;
}

int MLMTPR::TwoLayerGateBodyMixWeightIndex(int mu, int body_order) const
{
	if (!two_layer_gate_enabled_)
		return -1;
	if (!TwoLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH two-layer gate body mix weights are only defined for mu-body-linear-combo mode");
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH two-layer gate body mix mu index is out of range");
	if (body_order < 2 || body_order > two_layer_gate_body_order_max_)
		ERROR("SUS2-SH two-layer gate body mix body order is out of range");
	return TwoLayerGateBodyMixWeightOffset()
		+ mu * TwoLayerGateBodyOrderCount()
			+ (body_order - 2);
}

int MLMTPR::TwoLayerGateEdgeL1WeightIndex(int mu, int source_index) const
{
	if (!TwoLayerGateEdgeL1Enabled())
		return -1;
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH edge L1 gate target mu index is out of range");
	if (source_index < 0 || source_index >= TwoLayerGateEdgeL1SourceCount())
		ERROR("SUS2-SH edge L1 gate source index is out of range");
	return TwoLayerGateEdgeL1WeightOffset()
		+ mu * TwoLayerGateEdgeL1SourceCount() + source_index;
}

double MLMTPR::TwoLayerGateScalarWeight(int scalar_weight_index) const
{
	if (!TwoLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH two-layer gate scalar weights are only defined for mu-body-linear-combo mode");
	const int coeff_index = TwoLayerGateWeightIndex(scalar_weight_index);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	if (scalar_weight_index >= 0
	    && scalar_weight_index < static_cast<int>(two_layer_gate_weights_.size()))
		return two_layer_gate_weights_[scalar_weight_index];
	ERROR("SUS2-SH two-layer gate scalar weight storage is inconsistent");
	return 0.0;
}

const double* MLMTPR::TwoLayerGateScalarWeightData() const
{
	if (!TwoLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH two-layer gate scalar weights are only defined for mu-body-linear-combo mode");
	const int weight_count = TwoLayerGateWeightCount();
	const int coeff_offset = TwoLayerGateWeightOffset();
	if (coeff_offset >= 0
	    && coeff_offset + weight_count <= static_cast<int>(regression_coeffs.size()))
		return regression_coeffs.data() + coeff_offset;
	if (weight_count <= static_cast<int>(two_layer_gate_weights_.size()))
		return two_layer_gate_weights_.data();
	ERROR("SUS2-SH two-layer gate scalar weight storage is inconsistent");
	return nullptr;
}

double MLMTPR::TwoLayerGateWeight(int mu, int scalar_weight_index) const
{
	if (TwoLayerGateUsesFullScalarWeights()) {
		const int coeff_index = TwoLayerGateWeightIndex(mu, scalar_weight_index);
		if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
			return regression_coeffs[coeff_index];
		const int local_index = mu * TwoLayerGateScalarCount() + scalar_weight_index;
		if (local_index >= 0
		    && local_index < static_cast<int>(two_layer_gate_weights_.size()))
			return two_layer_gate_weights_[local_index];
		ERROR("SUS2-SH two-layer gate weight storage is inconsistent");
		return 0.0;
	}
	if (TwoLayerGateUsesBodyLinearCombo()) {
		const int body_order = TwoLayerGateWeightBodyOrder(scalar_weight_index);
		return TwoLayerGateScalarWeight(scalar_weight_index)
			* TwoLayerGateBodyMixWeight(mu, body_order);
	}
	ERROR("SUS2-SH two-layer gate model has an unknown mode: " + two_layer_gate_mode_);
	return 0.0;
}

double MLMTPR::TwoLayerGateWeight(int weight_index) const
{
	if (!two_layer_gate_enabled_)
		return 0.0;
	if (weight_index < 0 || weight_index >= TwoLayerGateWeightCount())
		ERROR("SUS2-SH two-layer gate weight index is out of range");
	const int coeff_index = TwoLayerGateWeightIndex(weight_index);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	if (weight_index < static_cast<int>(two_layer_gate_weights_.size()))
		return two_layer_gate_weights_[weight_index];
	ERROR("SUS2-SH two-layer gate weight storage is inconsistent");
	return 0.0;
}

double MLMTPR::TwoLayerGateBodyMixWeight(int mu, int body_order) const
{
	if (!TwoLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH two-layer gate body mix weights are only defined for mu-body-linear-combo mode");
	const int coeff_index = TwoLayerGateBodyMixWeightIndex(mu, body_order);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local_index =
		mu * TwoLayerGateBodyOrderCount() + (body_order - 2);
	if (local_index >= 0
	    && local_index < static_cast<int>(two_layer_gate_body_mix_weights_.size()))
		return two_layer_gate_body_mix_weights_[local_index];
	ERROR("SUS2-SH two-layer gate body mix weight storage is inconsistent");
	return 0.0;
}

double MLMTPR::TwoLayerGateBodyMixWeight(int weight_index) const
{
	if (!two_layer_gate_enabled_)
		return 0.0;
	if (!TwoLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH two-layer gate body mix weights are only defined for mu-body-linear-combo mode");
	if (weight_index < 0 || weight_index >= TwoLayerGateBodyMixWeightCount())
		ERROR("SUS2-SH two-layer gate body mix weight index is out of range");
	const int coeff_index = TwoLayerGateBodyMixWeightOffset() + weight_index;
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	if (weight_index < static_cast<int>(two_layer_gate_body_mix_weights_.size()))
		return two_layer_gate_body_mix_weights_[weight_index];
	ERROR("SUS2-SH two-layer gate body mix weight storage is inconsistent");
	return 0.0;
}

double MLMTPR::TwoLayerGateEdgeL1Weight(int mu, int source_index) const
{
	if (!TwoLayerGateEdgeL1Enabled())
		return 0.0;
	const int coeff_index = TwoLayerGateEdgeL1WeightIndex(mu, source_index);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local_index = mu * TwoLayerGateEdgeL1SourceCount() + source_index;
	if (local_index >= 0
	    && local_index < static_cast<int>(two_layer_gate_edge_l1_weights_.size()))
		return two_layer_gate_edge_l1_weights_[local_index];
	ERROR("SUS2-SH edge L1 gate weight storage is inconsistent");
	return 0.0;
}

const double* MLMTPR::TwoLayerGateEdgeL1WeightData() const
{
	if (!TwoLayerGateEdgeL1Enabled())
		return nullptr;
	const int weight_count = TwoLayerGateEdgeL1WeightCount();
	const int coeff_offset = TwoLayerGateEdgeL1WeightOffset();
	if (coeff_offset >= 0
	    && coeff_offset + weight_count <= static_cast<int>(regression_coeffs.size()))
		return regression_coeffs.data() + coeff_offset;
	if (weight_count <= static_cast<int>(two_layer_gate_edge_l1_weights_.size()))
		return two_layer_gate_edge_l1_weights_.data();
	ERROR("SUS2-SH edge L1 gate weight storage is inconsistent");
	return nullptr;
}

int MLMTPR::FindTwoLayerGateEdgeL1RawSourceMomentIndex(int mu) const
{
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH edge L1 gate source mu index is out of range");
	for (int i = 0; i + 2 < alpha_index_basic_count; ++i) {
		if (alpha_index_basic_.comp0[i] == mu
		    && alpha_index_basic_.comp1[i] == 1
		    && alpha_index_basic_.comp2[i] == -1
		    && alpha_index_basic_.comp0[i + 1] == mu
		    && alpha_index_basic_.comp1[i + 1] == 1
		    && alpha_index_basic_.comp2[i + 1] == 0
		    && alpha_index_basic_.comp0[i + 2] == mu
		    && alpha_index_basic_.comp1[i + 2] == 1
		    && alpha_index_basic_.comp2[i + 2] == 1)
			return i;
	}
	ERROR("SUS2-SH edge L1 gate source mu does not map to a basic l=1 moment");
	return -1;
}

void MLMTPR::BuildTwoLayerGateEdgeL1Sources()
{
	two_layer_gate_edge_l1_source_mu_indices_.clear();
	two_layer_gate_edge_l1_source_moment_indices_.clear();
	if (!TwoLayerGateEdgeL1Enabled())
		return;
	if (sh_l_max_ < 1)
		ERROR("SUS2-SH edge L1 gate requires sh_l_max >= 1");
	if (two_layer_gate_site_mode_ != "neighbor")
		ERROR("SUS2-SH edge L1 gate first version supports neighbor site mode only");
	if (sh_k_max_ <= 0)
		ERROR("SUS2-SH edge L1 gate requires positive sh_k_max");
	if (TwoLayerGateKRankEnabled())
		ERROR("SUS2-SH gate-ranked edge L1 sources require explicit source-moment metadata");
	for (int k = 0; k < sh_k_max_; ++k) {
		const int mu = k * (sh_l_max_ + 1) + 1;
		if (mu < 0 || mu >= radial_func_count)
			ERROR("SUS2-SH edge L1 gate source mu index is out of range");
		two_layer_gate_edge_l1_source_mu_indices_.push_back(mu);
		two_layer_gate_edge_l1_source_moment_indices_.push_back(
			FindTwoLayerGateEdgeL1RawSourceMomentIndex(mu));
	}
}

const double* MLMTPR::TwoLayerGateBodyMixWeightMatrixData() const
{
	if (!TwoLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH two-layer gate body mix weights are only defined for mu-body-linear-combo mode");
	const int weight_count = TwoLayerGateBodyMixWeightCount();
	const int coeff_offset = TwoLayerGateBodyMixWeightOffset();
	if (coeff_offset >= 0
	    && coeff_offset + weight_count <= static_cast<int>(regression_coeffs.size()))
		return regression_coeffs.data() + coeff_offset;
	if (weight_count <= static_cast<int>(two_layer_gate_body_mix_weights_.size()))
		return two_layer_gate_body_mix_weights_.data();
	ERROR("SUS2-SH two-layer gate body mix weight storage is inconsistent");
	return nullptr;
}

void MLMTPR::ComputeTwoLayerGateBodySignals(const double* scalar_values,
                                            double* body_values) const
{
	if (!TwoLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH two-layer gate body signals are only defined for mu-body-linear-combo mode");
	const int body_count = TwoLayerGateBodyOrderCount();
	const double* scalar_weights = TwoLayerGateScalarWeightData();
	for (int b = 0; b < body_count; ++b)
		body_values[b] = 0.0;
	for (int body_order = 2; body_order <= two_layer_gate_body_order_max_;
	     ++body_order) {
		double value = 0.0;
		for (int cursor = two_layer_gate_body_order_weight_offsets_[body_order];
		     cursor < two_layer_gate_body_order_weight_offsets_[body_order + 1];
		     ++cursor) {
			const int q = two_layer_gate_body_order_weight_indices_[cursor];
			value += scalar_weights[q] * scalar_values[q];
		}
		body_values[body_order - 2] = value;
	}
}

void MLMTPR::ComputeTwoLayerGateMuSignals(const double* body_values,
                                          double* mu_values) const
{
	if (!TwoLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH two-layer gate body mix signals are only defined for mu-body-linear-combo mode");
	const int body_count = TwoLayerGateBodyOrderCount();
	const double* body_mix_weights = TwoLayerGateBodyMixWeightMatrixData();
	for (int mu = 0; mu < radial_func_count; ++mu) {
		double signal = 0.0;
		const double* body_mix = body_mix_weights
			+ static_cast<size_t>(mu) * body_count;
		for (int b = 0; b < body_count; ++b)
			signal += body_mix[b] * body_values[b];
		mu_values[mu] = signal;
	}
}

const double* MLMTPR::TwoLayerGateFullWeightMatrixData() const
{
	if (!TwoLayerGateUsesFullScalarWeights())
		ERROR("SUS2-SH full gate weight matrix is only defined for mu-scalar-full mode");
	const int weight_count = TwoLayerGateWeightCount();
	const int coeff_offset = TwoLayerGateWeightOffset();
	if (coeff_offset >= 0
	    && coeff_offset + weight_count <= static_cast<int>(regression_coeffs.size()))
		return regression_coeffs.data() + coeff_offset;
	if (weight_count <= static_cast<int>(two_layer_gate_weights_.size()))
		return two_layer_gate_weights_.data();
	ERROR("SUS2-SH full gate weight storage is inconsistent");
	return nullptr;
}

void MLMTPR::ComputeTwoLayerGateFullMuSignalsForAtoms(int atom_count)
{
	if (!TwoLayerGateUsesFullScalarWeights())
		ERROR("SUS2-SH full gate mu signals are only defined for mu-scalar-full mode");
	const int gate_count = TwoLayerGateScalarCount();
	if (atom_count <= 0 || gate_count <= 0 || radial_func_count <= 0)
		return;
	const size_t scalar_size = static_cast<size_t>(atom_count) * gate_count;
	const size_t gate_size = static_cast<size_t>(atom_count) * radial_func_count;
	if (two_layer_gate_scalar_values_cache_.size() != scalar_size
	    || two_layer_gate_values_.size() != gate_size)
		ERROR("SUS2-SH full gate projection cache has inconsistent sizes");
	const double* weights = TwoLayerGateFullWeightMatrixData();
	if (EffectGateTanhProjection()) {
		const int K = EffectGateHiddenCount();
		effect_gate_hidden_values_cache_.resize(static_cast<size_t>(atom_count) * K);
		double* hidden = effect_gate_hidden_values_cache_.data();
		cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, atom_count, K, gate_count,
		            1.0, two_layer_gate_scalar_values_cache_.data(), gate_count, weights, gate_count,
		            0.0, hidden, K);
		for (double& value : effect_gate_hidden_values_cache_)
			value = std::tanh(value);
		const double* up = weights + static_cast<size_t>(K) * gate_count;
		cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, atom_count, radial_func_count, K,
		            1.0, hidden, K, up, K, 0.0, two_layer_gate_values_.data(), radial_func_count);
		return;
	}
	cblas_dgemm(CblasRowMajor,
	            CblasNoTrans,
	            CblasTrans,
	            atom_count,
	            radial_func_count,
	            gate_count,
	            1.0,
	            two_layer_gate_scalar_values_cache_.data(),
	            gate_count,
	            weights,
	            gate_count,
	            0.0,
	            two_layer_gate_values_.data(),
	            radial_func_count);
}

void MLMTPR::AccumulateTwoLayerGateScalarSeedsFromMuAdjoints(
	const double* mu_adjoints,
	double* scalar_seeds,
	std::vector<double>& body_scratch, int atom_index) const
{
	const int gate_count = TwoLayerGateScalarCount();
	std::fill(scalar_seeds, scalar_seeds + gate_count, 0.0);
	if (EffectGateTanhProjection()) {
		if (atom_index < 0 || (static_cast<size_t>(atom_index) + 1) * gate_count > two_layer_gate_scalar_values_cache_.size())
			ERROR("tanh-gate projection requires the atom scalar cache");
		const int K = EffectGateHiddenCount();
		if ((static_cast<size_t>(atom_index) + 1) * K > effect_gate_hidden_values_cache_.size())
			ERROR("tanh-gate projection requires the atom hidden cache");
		const double* hidden = effect_gate_hidden_values_cache_.data() + static_cast<size_t>(atom_index) * K;
		const double* weights = TwoLayerGateFullWeightMatrixData();
		// VJP: Wdown^T * diag(tanh'(z)) * Wup^T * mu_adjoints.
		// The scratch is K-wide; no dense D by Q Jacobian is materialized.
		body_scratch.assign(K, 0.0);
		for (int k = 0; k < K; ++k) {
			for (int mu = 0; mu < radial_func_count; ++mu)
				body_scratch[k] += weights[K * gate_count + mu * K + k] * mu_adjoints[mu];
			body_scratch[k] *= 1.0 - hidden[k] * hidden[k];
			for (int q = 0; q < gate_count; ++q)
				scalar_seeds[q] += weights[k * gate_count + q] * body_scratch[k];
		}
		return;
	}
	if (TwoLayerGateUsesBodyLinearCombo()) {
		const int body_count = TwoLayerGateBodyOrderCount();
		const double* body_mix_weights = TwoLayerGateBodyMixWeightMatrixData();
		const double* scalar_weights = TwoLayerGateScalarWeightData();
		body_scratch.assign(body_count, 0.0);
		for (int mu = 0; mu < radial_func_count; ++mu) {
			const double adjoint = mu_adjoints[mu];
			if (adjoint == 0.0)
				continue;
			const double* body_mix = body_mix_weights
				+ static_cast<size_t>(mu) * body_count;
			for (int b = 0; b < body_count; ++b)
				body_scratch[b] += adjoint * body_mix[b];
		}
		for (int q = 0; q < gate_count; ++q) {
			const int body_index = two_layer_gate_scalar_body_orders_[q] - 2;
			scalar_seeds[q] = body_scratch[body_index] * scalar_weights[q];
		}
		return;
	}
	if (TwoLayerGateUsesFullScalarWeights()) {
		cblas_dgemv(CblasRowMajor,
		            CblasTrans,
		            radial_func_count,
		            gate_count,
		            1.0,
		            TwoLayerGateFullWeightMatrixData(),
		            gate_count,
		            mu_adjoints,
		            1,
		            0.0,
		            scalar_seeds,
		            1);
		return;
	}
	ERROR("SUS2-SH two-layer gate model has an unknown mode: " + two_layer_gate_mode_);
}

bool MLMTPR::SecondLayerGateUsesSharedRadial() const
{
	return multi_layer_gate_enabled_ && second_layer_gate_shared_radial_;
}

bool MLMTPR::SecondLayerGateUsesBodyLinearCombo() const
{
	return multi_layer_gate_enabled_
	    && second_layer_gate_mode_ == "mu-body-linear-combo";
}

bool MLMTPR::SecondLayerGateUsesFullScalarWeights() const
{
	return multi_layer_gate_enabled_
	    && second_layer_gate_mode_ == "mu-scalar-full";
}

int MLMTPR::SecondLayerGateRadialCoeffCount() const
{
	if (!SecondLayerGateUsesSharedRadial() || p_RadialBasis == nullptr)
		return 0;
	return radial_func_count * p_RadialBasis->rb_size;
}

int MLMTPR::SecondLayerGateRadialCoeffOffset() const
{
	return TwoLayerGateEdgeL1WeightOffset() + TwoLayerGateEdgeL1WeightCount();
}

int MLMTPR::SecondLayerGateAdditiveCoeffCount() const
{
	return multi_layer_gate_enabled_ ? species_count * radial_func_count : 0;
}

int MLMTPR::SecondLayerGateAdditiveCoeffOffset() const
{
	return SecondLayerGateRadialCoeffOffset() + SecondLayerGateRadialCoeffCount();
}

int MLMTPR::SecondLayerGateTypeCoeffCount() const
{
	return multi_layer_gate_enabled_ ? species_count * radial_func_count : 0;
}

int MLMTPR::SecondLayerGateTypeCoeffOffset() const
{
	return SecondLayerGateAdditiveCoeffOffset() + SecondLayerGateAdditiveCoeffCount();
}

int MLMTPR::SecondLayerGateWeightCount() const
{
	if (!multi_layer_gate_enabled_)
		return 0;
	if (SecondLayerGateUsesFullScalarWeights())
		return radial_func_count * SecondLayerGateScalarCount();
	if (SecondLayerGateUsesBodyLinearCombo())
		return SecondLayerGateScalarCount();
	ERROR("SUS2-SH second-layer gate model has an unknown mode: " + second_layer_gate_mode_);
	return 0;
}

int MLMTPR::SecondLayerGateWeightOffset() const
{
	return SecondLayerGateTypeCoeffOffset() + SecondLayerGateTypeCoeffCount();
}

int MLMTPR::SecondLayerGateBodyMixWeightCount() const
{
	return SecondLayerGateUsesBodyLinearCombo()
		? radial_func_count * SecondLayerGateBodyOrderCount()
		: 0;
}

int MLMTPR::SecondLayerGateBodyMixWeightOffset() const
{
	return SecondLayerGateWeightOffset() + SecondLayerGateWeightCount();
}

int MLMTPR::SecondLayerGateBodyOrderCount() const
{
	return multi_layer_gate_enabled_ ? second_layer_gate_body_order_max_ - 1 : 0;
}

int MLMTPR::SecondLayerGateScalarCount() const
{
	return multi_layer_gate_enabled_
		? static_cast<int>(second_layer_gate_scalar_indices_.size())
		: 0;
}

int MLMTPR::SecondLayerGateMuBodyOrder(int mu) const
{
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH second-layer gate mu index is out of range");
	if (sh_l_max_ < 0)
		ERROR("SUS2-SH second-layer gate has invalid sh_l_max");
	const int k_internal = mu / (sh_l_max_ + 1);
	const int raw_body_order = k_internal + 2;
	if (second_layer_gate_body_order_max_ >= 2)
		return std::min(raw_body_order, second_layer_gate_body_order_max_);
	return raw_body_order;
}

int MLMTPR::SecondLayerGateWeightBodyOrder(int weight_index) const
{
	if (weight_index < 0 || weight_index >= SecondLayerGateScalarCount())
		ERROR("SUS2-SH second-layer gate scalar weight index is out of range");
	if (static_cast<int>(second_layer_gate_scalar_body_orders_.size())
	    != SecondLayerGateScalarCount())
		const_cast<MLMTPR*>(this)->BuildSecondLayerGateBodyOrderBuckets();
	return second_layer_gate_scalar_body_orders_[weight_index];
}

int MLMTPR::SecondLayerGateRadialCoeffIndex(int mu, int xi) const
{
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH second-layer gate radial mu index is out of range");
	if (p_RadialBasis == nullptr || xi < 0 || xi >= p_RadialBasis->rb_size)
		ERROR("SUS2-SH second-layer gate radial basis index is out of range");
	if (SecondLayerGateUsesSharedRadial())
		return SecondLayerGateRadialCoeffOffset() + mu * p_RadialBasis->rb_size + xi;
	return RadialCoeffOffset() + mu * RadialCoeffBlockSize() + xi;
}

double MLMTPR::SecondLayerGateRadialCoeff(int mu, int xi) const
{
	const int coeff_index = SecondLayerGateRadialCoeffIndex(mu, xi);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	if (SecondLayerGateUsesSharedRadial()) {
		const int local_index = mu * p_RadialBasis->rb_size + xi;
		if (local_index >= 0
		    && local_index < static_cast<int>(second_layer_gate_radial_coeffs_.size()))
			return second_layer_gate_radial_coeffs_[local_index];
	}
	const int base_index = RadialCoeffOffset() + mu * RadialCoeffBlockSize() + xi;
	if (base_index >= 0 && base_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[base_index];
	ERROR("SUS2-SH second-layer gate radial coefficient storage is inconsistent");
	return 0.0;
}

int MLMTPR::SecondLayerGateAdditiveCoeffIndex(int type_outer, int mu) const
{
	if (!multi_layer_gate_enabled_)
		return -1;
	if (type_outer < 0 || type_outer >= species_count)
		ERROR("SUS2-SH second-layer gate additive type index is out of range");
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH second-layer gate additive mu index is out of range");
	return SecondLayerGateAdditiveCoeffOffset() + type_outer * radial_func_count + mu;
}

double MLMTPR::SecondLayerGateAdditiveCoeff(int type_outer, int mu) const
{
	if (!multi_layer_gate_enabled_)
		return 0.0;
	const int coeff_index = SecondLayerGateAdditiveCoeffIndex(type_outer, mu);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local_index = type_outer * radial_func_count + mu;
	if (local_index >= 0
	    && local_index < static_cast<int>(second_layer_gate_additive_coeffs_.size()))
		return second_layer_gate_additive_coeffs_[local_index];
	ERROR("SUS2-SH second-layer gate additive coefficient storage is inconsistent");
	return 0.0;
}

int MLMTPR::SecondLayerGateTypeCoeffIndex(int type_outer, int mu) const
{
	if (!multi_layer_gate_enabled_)
		return -1;
	if (type_outer < 0 || type_outer >= species_count)
		ERROR("SUS2-SH second-layer gate type index is out of range");
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH second-layer gate type mu index is out of range");
	return SecondLayerGateTypeCoeffOffset() + type_outer * radial_func_count + mu;
}

double MLMTPR::SecondLayerGateTypeCoeff(int type_outer, int mu) const
{
	if (!multi_layer_gate_enabled_)
		return 0.0;
	const int coeff_index = SecondLayerGateTypeCoeffIndex(type_outer, mu);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local_index = type_outer * radial_func_count + mu;
	if (local_index >= 0
	    && local_index < static_cast<int>(second_layer_gate_type_coeffs_.size()))
		return second_layer_gate_type_coeffs_[local_index];
	return TwoLayerGateTypeCoeff(type_outer, mu);
}

int MLMTPR::SecondLayerGateWeightIndex(int scalar_weight_index) const
{
	if (!multi_layer_gate_enabled_)
		return -1;
	if (scalar_weight_index < 0 || scalar_weight_index >= SecondLayerGateWeightCount())
		ERROR("SUS2-SH second-layer gate scalar weight index is out of range");
	return SecondLayerGateWeightOffset() + scalar_weight_index;
}

int MLMTPR::SecondLayerGateWeightIndex(int mu, int scalar_weight_index) const
{
	if (!multi_layer_gate_enabled_)
		return -1;
	if (scalar_weight_index < 0 || scalar_weight_index >= SecondLayerGateScalarCount())
		ERROR("SUS2-SH second-layer gate scalar weight index is out of range");
	if (SecondLayerGateUsesBodyLinearCombo()) {
		(void)mu;
		return SecondLayerGateWeightIndex(scalar_weight_index);
	}
	if (SecondLayerGateUsesFullScalarWeights()) {
		if (mu < 0 || mu >= radial_func_count)
			ERROR("SUS2-SH second-layer gate weight mu index is out of range");
		return SecondLayerGateWeightOffset()
			+ mu * SecondLayerGateScalarCount()
			+ scalar_weight_index;
	}
	ERROR("SUS2-SH second-layer gate model has an unknown mode: " + second_layer_gate_mode_);
	return -1;
}

int MLMTPR::SecondLayerGateBodyMixWeightIndex(int mu, int body_order) const
{
	if (!multi_layer_gate_enabled_)
		return -1;
	if (!SecondLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH second-layer gate body mix weights are only defined for mu-body-linear-combo mode");
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH second-layer gate body mix mu index is out of range");
	if (body_order < 2 || body_order > second_layer_gate_body_order_max_)
		ERROR("SUS2-SH second-layer gate body mix body order is out of range");
	return SecondLayerGateBodyMixWeightOffset()
		+ mu * SecondLayerGateBodyOrderCount() + (body_order - 2);
}

double MLMTPR::SecondLayerGateWeight(int mu, int scalar_weight_index) const
{
	if (SecondLayerGateUsesFullScalarWeights()) {
		const int coeff_index = SecondLayerGateWeightIndex(mu, scalar_weight_index);
		if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
			return regression_coeffs[coeff_index];
		const int local_index = mu * SecondLayerGateScalarCount() + scalar_weight_index;
		if (local_index >= 0
		    && local_index < static_cast<int>(second_layer_gate_weights_.size()))
			return second_layer_gate_weights_[local_index];
		ERROR("SUS2-SH second-layer gate weight storage is inconsistent");
		return 0.0;
	}
	if (SecondLayerGateUsesBodyLinearCombo()) {
		const int body_order = SecondLayerGateWeightBodyOrder(scalar_weight_index);
		return SecondLayerGateWeight(scalar_weight_index)
			* SecondLayerGateBodyMixWeight(mu, body_order);
	}
	ERROR("SUS2-SH second-layer gate model has an unknown mode: " + second_layer_gate_mode_);
	return 0.0;
}

double MLMTPR::SecondLayerGateWeight(int weight_index) const
{
	if (!multi_layer_gate_enabled_)
		return 0.0;
	if (weight_index < 0 || weight_index >= SecondLayerGateWeightCount())
		ERROR("SUS2-SH second-layer gate weight index is out of range");
	const int coeff_index = SecondLayerGateWeightIndex(weight_index);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	if (weight_index < static_cast<int>(second_layer_gate_weights_.size()))
		return second_layer_gate_weights_[weight_index];
	ERROR("SUS2-SH second-layer gate weight storage is inconsistent");
	return 0.0;
}

double MLMTPR::SecondLayerGateBodyMixWeight(int mu, int body_order) const
{
	if (!SecondLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH second-layer gate body mix weights are only defined for mu-body-linear-combo mode");
	const int coeff_index = SecondLayerGateBodyMixWeightIndex(mu, body_order);
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	const int local_index =
		mu * SecondLayerGateBodyOrderCount() + (body_order - 2);
	if (local_index >= 0
	    && local_index < static_cast<int>(second_layer_gate_body_mix_weights_.size()))
		return second_layer_gate_body_mix_weights_[local_index];
	ERROR("SUS2-SH second-layer gate body mix weight storage is inconsistent");
	return 0.0;
}

double MLMTPR::SecondLayerGateBodyMixWeight(int weight_index) const
{
	if (!multi_layer_gate_enabled_)
		return 0.0;
	if (!SecondLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH second-layer gate body mix weights are only defined for mu-body-linear-combo mode");
	if (weight_index < 0 || weight_index >= SecondLayerGateBodyMixWeightCount())
		ERROR("SUS2-SH second-layer gate body mix weight index is out of range");
	const int coeff_index = SecondLayerGateBodyMixWeightOffset() + weight_index;
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	if (weight_index < static_cast<int>(second_layer_gate_body_mix_weights_.size()))
		return second_layer_gate_body_mix_weights_[weight_index];
	ERROR("SUS2-SH second-layer gate body mix weight storage is inconsistent");
	return 0.0;
}

const double* MLMTPR::SecondLayerGateScalarWeightData() const
{
	if (!SecondLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH second-layer gate scalar weights are only defined for mu-body-linear-combo mode");
	const int weight_count = SecondLayerGateWeightCount();
	const int coeff_offset = SecondLayerGateWeightOffset();
	if (coeff_offset >= 0
	    && coeff_offset + weight_count <= static_cast<int>(regression_coeffs.size()))
		return regression_coeffs.data() + coeff_offset;
	if (weight_count <= static_cast<int>(second_layer_gate_weights_.size()))
		return second_layer_gate_weights_.data();
	ERROR("SUS2-SH second-layer gate scalar weight storage is inconsistent");
	return nullptr;
}

const double* MLMTPR::SecondLayerGateBodyMixWeightMatrixData() const
{
	if (!SecondLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH second-layer gate body mix weights are only defined for mu-body-linear-combo mode");
	const int weight_count = SecondLayerGateBodyMixWeightCount();
	const int coeff_offset = SecondLayerGateBodyMixWeightOffset();
	if (coeff_offset >= 0
	    && coeff_offset + weight_count <= static_cast<int>(regression_coeffs.size()))
		return regression_coeffs.data() + coeff_offset;
	if (weight_count <= static_cast<int>(second_layer_gate_body_mix_weights_.size()))
		return second_layer_gate_body_mix_weights_.data();
	ERROR("SUS2-SH second-layer gate body mix weight storage is inconsistent");
	return nullptr;
}

const double* MLMTPR::SecondLayerGateFullWeightMatrixData() const
{
	if (!SecondLayerGateUsesFullScalarWeights())
		ERROR("SUS2-SH second-layer full gate weight matrix is only defined for mu-scalar-full mode");
	const int weight_count = SecondLayerGateWeightCount();
	const int coeff_offset = SecondLayerGateWeightOffset();
	if (coeff_offset >= 0
	    && coeff_offset + weight_count <= static_cast<int>(regression_coeffs.size()))
		return regression_coeffs.data() + coeff_offset;
	if (weight_count <= static_cast<int>(second_layer_gate_weights_.size()))
		return second_layer_gate_weights_.data();
	ERROR("SUS2-SH second-layer full gate weight storage is inconsistent");
	return nullptr;
}

void MLMTPR::ComputeSecondLayerGateBodySignals(const double* scalar_values,
                                               double* body_values) const
{
	if (!SecondLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH second-layer gate body signals are only defined for mu-body-linear-combo mode");
	const int body_count = SecondLayerGateBodyOrderCount();
	const double* scalar_weights = SecondLayerGateScalarWeightData();
	for (int b = 0; b < body_count; ++b)
		body_values[b] = 0.0;
	for (int body_order = 2; body_order <= second_layer_gate_body_order_max_;
	     ++body_order) {
		double value = 0.0;
		for (int cursor = second_layer_gate_body_order_weight_offsets_[body_order];
		     cursor < second_layer_gate_body_order_weight_offsets_[body_order + 1];
		     ++cursor) {
			const int q = second_layer_gate_body_order_weight_indices_[cursor];
			value += scalar_weights[q] * scalar_values[q];
		}
		body_values[body_order - 2] = value;
	}
}

void MLMTPR::ComputeSecondLayerGateMuSignals(const double* body_values,
                                             double* mu_values) const
{
	if (!SecondLayerGateUsesBodyLinearCombo())
		ERROR("SUS2-SH second-layer gate body mix signals are only defined for mu-body-linear-combo mode");
	const int body_count = SecondLayerGateBodyOrderCount();
	const double* body_mix_weights = SecondLayerGateBodyMixWeightMatrixData();
	for (int mu = 0; mu < radial_func_count; ++mu) {
		double signal = 0.0;
		const double* body_mix = body_mix_weights
			+ static_cast<size_t>(mu) * body_count;
		for (int b = 0; b < body_count; ++b)
			signal += body_mix[b] * body_values[b];
		mu_values[mu] = signal;
	}
}

void MLMTPR::ComputeSecondLayerGateFullMuSignalsForAtoms(int atom_count)
{
	if (!SecondLayerGateUsesFullScalarWeights())
		ERROR("SUS2-SH second-layer full gate mu signals are only defined for mu-scalar-full mode");
	const int gate_count = SecondLayerGateScalarCount();
	if (atom_count <= 0 || gate_count <= 0 || radial_func_count <= 0)
		return;
	const size_t scalar_size = static_cast<size_t>(atom_count) * gate_count;
	const size_t gate_size = static_cast<size_t>(atom_count) * radial_func_count;
	if (second_layer_gate_scalar_values_cache_.size() != scalar_size
	    || second_layer_gate_values_.size() != gate_size)
		ERROR("SUS2-SH second-layer full gate projection cache has inconsistent sizes");
	const double* weights = SecondLayerGateFullWeightMatrixData();
	cblas_dgemm(CblasRowMajor,
	            CblasNoTrans,
	            CblasTrans,
	            atom_count,
	            radial_func_count,
	            gate_count,
	            1.0,
	            second_layer_gate_scalar_values_cache_.data(),
	            gate_count,
	            weights,
	            gate_count,
	            0.0,
	            second_layer_gate_values_.data(),
	            radial_func_count);
}

void MLMTPR::AccumulateSecondLayerGateScalarSeedsFromMuAdjoints(
	const double* mu_adjoints,
	double* scalar_seeds,
	std::vector<double>& body_scratch) const
{
	const int gate_count = SecondLayerGateScalarCount();
	std::fill(scalar_seeds, scalar_seeds + gate_count, 0.0);
	if (SecondLayerGateUsesBodyLinearCombo()) {
		const int body_count = SecondLayerGateBodyOrderCount();
		const double* body_mix_weights = SecondLayerGateBodyMixWeightMatrixData();
		const double* scalar_weights = SecondLayerGateScalarWeightData();
		body_scratch.assign(body_count, 0.0);
		for (int mu = 0; mu < radial_func_count; ++mu) {
			const double adjoint = mu_adjoints[mu];
			if (adjoint == 0.0)
				continue;
			const double* body_mix = body_mix_weights
				+ static_cast<size_t>(mu) * body_count;
			for (int b = 0; b < body_count; ++b)
				body_scratch[b] += adjoint * body_mix[b];
		}
		for (int q = 0; q < gate_count; ++q) {
			const int body_index = second_layer_gate_scalar_body_orders_[q] - 2;
			scalar_seeds[q] = body_scratch[body_index] * scalar_weights[q];
		}
		return;
	}
	if (SecondLayerGateUsesFullScalarWeights()) {
		cblas_dgemv(CblasRowMajor,
		            CblasTrans,
		            radial_func_count,
		            gate_count,
		            1.0,
		            SecondLayerGateFullWeightMatrixData(),
		            gate_count,
		            mu_adjoints,
		            1,
		            0.0,
		            scalar_seeds,
		            1);
		return;
	}
	ERROR("SUS2-SH second-layer gate model has an unknown mode: " + second_layer_gate_mode_);
}

double MLMTPR::TwoLayerResidualE0Coeff(int scalar_index) const
{
	if (!TwoLayerResidualEnabled())
		return 0.0;
	if (scalar_index < 0 || scalar_index >= alpha_scalar_moments)
		ERROR("SUS2-SH residual E0 scalar index is out of range");
	const int coeff_index = TwoLayerResidualE0CoeffOffset() + scalar_index;
	if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
		return regression_coeffs[coeff_index];
	if (scalar_index < static_cast<int>(two_layer_residual_e0_coeffs_.size()))
		return two_layer_residual_e0_coeffs_[scalar_index];
	ERROR("SUS2-SH residual E0 coefficient storage is inconsistent");
	return 0.0;
}

void MLMTPR::InitializeTwoLayerGateRadialCoeffsFromBase()
{
	const int gate_radial_count = TwoLayerGateRadialCoeffCount();
	if (gate_radial_count == 0)
		return;
	if (EffectUsesMixBasis())
		ERROR("Effect mix-basis inner coefficients require explicit matrix initialization");
	const int R = p_RadialBasis->rb_size;
	const int base_offset = RadialCoeffOffset();
	const int block_size = RadialCoeffBlockSize();
	two_layer_gate_radial_coeffs_.assign(gate_radial_count, 0.0);
	for (int mu = 0; mu < radial_func_count; ++mu) {
		const int source_offset = base_offset + mu * block_size;
		const int target_offset = mu * R;
		if (source_offset + R > static_cast<int>(regression_coeffs.size()))
			ERROR("SUS2-SH cannot initialize gate radial coefficients from base radial block");
		for (int xi = 0; xi < R; ++xi)
			two_layer_gate_radial_coeffs_[target_offset + xi] =
				regression_coeffs[source_offset + xi];
	}
}

void MLMTPR::InitializeTwoLayerGateScalingCoeffsFromBase()
{
	const int gate_scaling_count = TwoLayerGateScalingCoeffCount();
	if (gate_scaling_count == 0) {
		two_layer_gate_scaling_coeffs_.clear();
		return;
	}
	const int base_offset = species_count;
	if (base_offset + gate_scaling_count > static_cast<int>(regression_coeffs.size()))
		ERROR("SUS2-SH cannot initialize gate scaling coefficients from base scaling block");
	two_layer_gate_scaling_coeffs_.assign(gate_scaling_count, 0.0);
	for (int i = 0; i < gate_scaling_count; ++i)
		two_layer_gate_scaling_coeffs_[i] = regression_coeffs[base_offset + i];
}

void MLMTPR::InitializeTwoLayerGateAdditiveCoeffs(double value)
{
	const int gate_additive_count = TwoLayerGateAdditiveCoeffCount();
	if (gate_additive_count == 0) {
		two_layer_gate_additive_coeffs_.clear();
		return;
	}
	two_layer_gate_additive_coeffs_.assign(gate_additive_count, value);
}

void MLMTPR::InitializeTwoLayerGateTypeCoeffsFromBase()
{
	const int gate_type_count = TwoLayerGateTypeCoeffCount();
	if (gate_type_count == 0) {
		two_layer_gate_type_coeffs_.clear();
		return;
	}
	two_layer_gate_type_coeffs_.assign(gate_type_count, 1.0);
	if (p_RadialBasis == nullptr)
		return;
	for (int type = 0; type < species_count; ++type) {
		for (int mu = 0; mu < radial_func_count; ++mu) {
			const int local_index = type * radial_func_count + mu;
			const int coeff_index = OuterTypeCoeffIndex(type, mu);
			if (coeff_index >= 0 && coeff_index < static_cast<int>(regression_coeffs.size()))
				two_layer_gate_type_coeffs_[local_index] = regression_coeffs[coeff_index];
		}
	}
}

void MLMTPR::InitializeSecondLayerGateRadialCoeffsFromFirstGate()
{
	const int gate_radial_count = SecondLayerGateRadialCoeffCount();
	if (gate_radial_count == 0) {
		second_layer_gate_radial_coeffs_.clear();
		return;
	}
	const int R = p_RadialBasis->rb_size;
	second_layer_gate_radial_coeffs_.assign(gate_radial_count, 0.0);
	for (int mu = 0; mu < radial_func_count; ++mu) {
		for (int xi = 0; xi < R; ++xi) {
			const int target = mu * R + xi;
			second_layer_gate_radial_coeffs_[target] =
				TwoLayerGateUsesSharedRadial()
					? TwoLayerGateRadialCoeff(mu, xi)
					: regression_coeffs[
						RadialCoeffOffset() + mu * RadialCoeffBlockSize() + xi];
		}
	}
}

void MLMTPR::InitializeSecondLayerGateAdditiveCoeffs(double value)
{
	const int gate_additive_count = SecondLayerGateAdditiveCoeffCount();
	if (gate_additive_count == 0) {
		second_layer_gate_additive_coeffs_.clear();
		return;
	}
	second_layer_gate_additive_coeffs_.assign(gate_additive_count, value);
}

void MLMTPR::InitializeSecondLayerGateTypeCoeffsFromFirstGate()
{
	const int gate_type_count = SecondLayerGateTypeCoeffCount();
	if (gate_type_count == 0) {
		second_layer_gate_type_coeffs_.clear();
		return;
	}
	second_layer_gate_type_coeffs_.assign(gate_type_count, 1.0);
	for (int type = 0; type < species_count; ++type) {
		for (int mu = 0; mu < radial_func_count; ++mu) {
			const int local_index = type * radial_func_count + mu;
			second_layer_gate_type_coeffs_[local_index] =
				TwoLayerGateTypeCoeff(type, mu);
		}
	}
}

int MLMTPR::CountRadialFirstCoeffsNeedingPositiveRepair(double min_value) const
{
	// In the direct rank-1 K contraction, a legacy W(l,k) is absorbed into the
	// corresponding radial row.  Its sign is physical: forcing the first
	// coefficient positive would no longer be a gauge change and would alter a
	// loaded model before the first optimizer step.
	if (OuterKRankUsesDirectRadial() || OuterUsesPureRadialMatrix()
	    || OuterUsesAdaptiveRadialCoefficients())
		return 0;
	const double positive_floor = min_value > 0.0 ? min_value : kRadialFirstCoeffPositiveFloor;
	if (p_RadialBasis == nullptr)
		return 0;
	const int radial_begin = RadialCoeffOffset();
	const int block_size = RadialCoeffBlockSize();
	const int radial_end = radial_begin + radial_func_count * block_size;
	if (block_size <= 0 ||
	    radial_func_count <= 0 ||
	    radial_begin < 0 ||
	    radial_end > static_cast<int>(regression_coeffs.size()))
		return 0;

	int changed_count = 0;
	for (int mu = 0; mu < radial_func_count; ++mu) {
		const double first_coeff = regression_coeffs[radial_begin + mu * block_size];
		if (PositiveRadialFirstCoeff(first_coeff, positive_floor) != first_coeff)
			++changed_count;
	}
	return changed_count;
}

int MLMTPR::EnforcePositiveRadialFirstCoeffs(double min_value)
{
	const double positive_floor = min_value > 0.0
		? min_value
		: kRadialFirstCoeffPositiveFloor;
	const int changed_count =
		CountRadialFirstCoeffsNeedingPositiveRepair(positive_floor);
	if (changed_count == 0)
		return 0;

	const int radial_begin = RadialCoeffOffset();
	const int block_size = RadialCoeffBlockSize();
	for (int mu = 0; mu < radial_func_count; ++mu) {
		double& first_coeff = regression_coeffs[radial_begin + mu * block_size];
		first_coeff = PositiveRadialFirstCoeff(first_coeff, positive_floor);
	}
	return changed_count;
}

bool MLMTPR::IsRadialFirstCoeff(int coeff_index) const
{
	// Direct rank-1 rows are signed effective coefficients d=W*c.  They must use
	// ordinary physical coordinates when not covered by the weight-norm chart.
	if (OuterKRankUsesDirectRadial() || OuterUsesPureRadialMatrix()
	    || OuterUsesAdaptiveRadialCoefficients())
		return false;
	if (p_RadialBasis == nullptr)
		return false;
	const int radial_begin = RadialCoeffOffset();
	const int block_size = RadialCoeffBlockSize();
	const int radial_end = radial_begin + radial_func_count * block_size;
	if (block_size <= 0 || coeff_index < radial_begin || coeff_index >= radial_end)
		return false;
	return (coeff_index - radial_begin) % block_size == 0;
}

double MLMTPR::RadialFirstCoeffRawToValue(double raw_value) const
{
	return kRadialFirstCoeffPositiveFloor + StableSoftplus(raw_value);
}

double MLMTPR::RadialFirstCoeffValueToRaw(double coeff_value) const
{
	const double softplus_value =
		std::max(kRadialFirstCoeffPositiveFloor, coeff_value - kRadialFirstCoeffPositiveFloor);
	return StableInvSoftplus(softplus_value);
}

double MLMTPR::RadialFirstCoeffDerivativeFromValue(double coeff_value) const
{
	const double softplus_value =
		std::max(kRadialFirstCoeffPositiveFloor, coeff_value - kRadialFirstCoeffPositiveFloor);
	return 1.0 - std::exp(-softplus_value);
}

bool MLMTPR::IsRedundantRadialSpeciesCoeff(int coeff_index) const
{
	(void)coeff_index;
	return false;
}

bool MLMTPR::IsUnusedOuterRadialCoeff(int coeff_index) const
{
	// The gate retains its own radial rows. Only the obsolete outer radial
	// expansion coefficients are frozen: scaling and type factors remain active.
	if ((!OuterUsesPureRadialMatrix() && !OuterUsesAdaptiveRadialCoefficients())
	    || !TwoLayerGateUsesSharedRadial()
	    || p_RadialBasis == nullptr)
		return false;
	const int local = coeff_index - RadialCoeffOffset();
	const int block_size = RadialCoeffBlockSize();
	if (block_size <= 0 || local < 0 || local >= radial_func_count * block_size)
		return false;
	if (OuterUsesPureRadialMatrix() || AdaptiveUsesMixBasis())
		return local % block_size < p_RadialBasis->rb_size;
	const int mu = local / block_size;
	const int k = (sh_l_max_ >= 0 && L > 0) ? (mu / L) : 0;
	return k >= outer_k_rank_;
}

bool MLMTPR::IsRadialScalingShift(int coeff_index) const
{
	// Each warp stores all ordered-pair slopes followed by their shifts.
	int local = coeff_index - species_count;
	if (local < 0 || local >= ScalingCoeffCount()) {
		local = coeff_index - TwoLayerGateScalingCoeffOffset();
		if (local < 0 || local >= TwoLayerGateScalingCoeffCount())
			return false;
	}
	return (local / (species_count * species_count)) % 2 == 1;
}

void MLMTPR::BuildActiveCoeffIndices(std::vector<int>& active_coeff_indices,
                                   bool exclude_scal_coeffs,
                                   const std::string& trainable_groups, bool freeze_radial_shifts) const
{
	std::vector<std::pair<int, int>> selected_ranges;
	if (!trainable_groups.empty()) {
		if (!OuterUsesAdaptiveRadialCoefficients() || !HasCompleteParameters())
			ERROR("--trainable-groups requires a complete adaptive radial model");
		if (exclude_scal_coeffs)
			ERROR("--trainable-groups cannot be combined with legacy --fine-tune");
		std::vector<std::string> seen;
		std::size_t start = 0;
		do {
			const std::size_t end = trainable_groups.find(',', start);
			const std::string group = trainable_groups.substr(start, end - start);
			if (std::find(seen.begin(), seen.end(), group) != seen.end())
				ERROR("Duplicate --trainable-groups entry: " + group);
			seen.push_back(group);
			int begin = 0, count = 0;
			if (group == "shift") {
				count = species_count;
			} else if (group == "radial") {
				if (AdaptiveUsesMixBasis()) selected_ranges.emplace_back(TwoLayerGateRadialMixingCoeffOffset(), TwoLayerGateRadialMixingCoeffOffset()+TwoLayerGateRadialMixingCoeffCount());
				begin = RadialCoeffOffset();
				count = radial_func_count * RadialCoeffBlockSize();
			} else if (group == "readout") {
				begin = LinearCoeffOffset() + species_count;
				count = ScalarReadoutCoeffCount();
			} else if (group == "adaptive_amplitude") {
				begin = AdaptiveRadialAmplitudeOffset();
				count = AdaptiveRadialAmplitudeCount();
			} else if (group == "adaptive_weight") {
				if (NeedsOuterUpdate()) selected_ranges.emplace_back(DirectionalGateWeightOffset(),
				    DirectionalGateWeightOffset()+DirectionalStorageCount());
				begin = AdaptiveRadialWeightOffset();
				count = AdaptiveRadialWeightCount();
			} else {
				ERROR("Unknown --trainable-groups entry: '" + group
				      + "'; allowed: shift,readout,radial,adaptive_amplitude,adaptive_weight");
			}
			if (count <= 0)
				ERROR("--trainable-groups entry has no coefficients: " + group);
			selected_ranges.emplace_back(begin, begin + count);
			if (end == std::string::npos)
				break;
			start = end + 1;
		} while (true);
	}
	active_coeff_indices.clear();
	active_coeff_indices.reserve(regression_coeffs.size());
	const int scal_begin = species_count;
	const int scal_end = RadialCoeffOffset();
	const int gate_scal_begin = TwoLayerGateScalingCoeffOffset();
	const int gate_scal_end = gate_scal_begin + TwoLayerGateScalingCoeffCount();
	const int species_readout_bias_begin = UsesSpeciesReadout() ? LinearCoeffOffset() : -1;
	const int species_readout_bias_end = UsesSpeciesReadout()
		? species_readout_bias_begin + species_count : -1;
	for (int coeff_index = 0; coeff_index < static_cast<int>(regression_coeffs.size()); ++coeff_index) {
		if (!selected_ranges.empty()) {
			bool selected = false;
			for (const auto& range : selected_ranges)
				selected = selected || (coeff_index >= range.first && coeff_index < range.second);
			if (!selected)
				continue;
		}
		if (freeze_radial_shifts && IsRadialScalingShift(coeff_index))
			continue;
		if (exclude_scal_coeffs
		    && ((coeff_index >= scal_begin && coeff_index < scal_end)
		        || (coeff_index >= gate_scal_begin && coeff_index < gate_scal_end)))
			continue;
		if (coeff_index >= species_readout_bias_begin
		    && coeff_index < species_readout_bias_end)
			continue;
		if (IsRedundantRadialSpeciesCoeff(coeff_index)
		    || IsUnusedOuterRadialCoeff(coeff_index))
			continue;
		active_coeff_indices.push_back(coeff_index);
	}
}

int MLMTPR::ActiveCoeffCount(bool exclude_scal_coeffs, const std::string& trainable_groups, bool freeze_radial_shifts) const
{
	std::vector<int> active_coeff_indices;
	BuildActiveCoeffIndices(active_coeff_indices, exclude_scal_coeffs, trainable_groups, freeze_radial_shifts);
	return static_cast<int>(active_coeff_indices.size());
}

int MLMTPR::ScalingSlopeOffset(int scaling_block, int type_central, int type_outer) const
{
	const int pair_count = species_count * species_count;
	return species_count + 2 * scaling_block * pair_count + type_central * species_count + type_outer;
}

int MLMTPR::ScalingShiftOffset(int scaling_block, int type_central, int type_outer) const
{
	const int pair_count = species_count * species_count;
	return ScalingSlopeOffset(scaling_block, type_central, type_outer) + pair_count;
}

double MLMTPR::OrderedPairStrength(int type_central, int type_outer) const
{
	return std::sqrt(static_cast<double>(type_central + 1))
	     + std::sqrt(static_cast<double>(type_outer + 1));
}

double MLMTPR::NormalizedOrderedPairStrength(int type_central, int type_outer) const
{
	if (species_count <= 1)
		return 0.5;

	const double min_strength = OrderedPairStrength(0, 0);
	const double max_strength = OrderedPairStrength(species_count - 1, species_count - 1);
	if (max_strength <= min_strength)
		return 0.5;

	return Clamp01((OrderedPairStrength(type_central, type_outer) - min_strength) /
	               (max_strength - min_strength));
}

void MLMTPR::SetScalingSlopeRange(double start, double end)
{
	custom_scaling_slope_range = true;
	scaling_slope_range_start = start;
	scaling_slope_range_end = end;
}

void MLMTPR::SetScalingShiftRange(double start, double end)
{
	custom_scaling_shift_range = true;
	scaling_shift_range_start = start;
	scaling_shift_range_end = end;
}

void MLMTPR::ConfigureScalingInitialization(const std::vector<std::string>& elements, const std::string& mode)
{
	ScalingInitialization::Validate(elements, mode);
	if (!elements.empty() && static_cast<int>(elements.size()) != species_count)
		ERROR("scaling elements count must match species_count");
	if (HasZBL()) ScalingInitialization::CheckZBL(elements, ZBL().AtomicNumbers());
	scaling_elements_ = elements;
	scaling_init_mode_ = mode;
	scaling_pair_covalent_.clear();
	scaling_pair_vdw_.clear();
	if (mode == "element-radii") {
		const auto radii = ScalingInitialization::Radii(elements);
		for (const auto& first : radii) for (const auto& second : radii) {
			scaling_pair_covalent_.push_back(first.first + second.first);
			scaling_pair_vdw_.push_back(first.second + second.second);
		}
	}
}

void MLMTPR::InitializeDefaultScalingCoeffs()
{
	const double scal_start = ScalingSlopeRangeStart(*this);
	const double scal_end = ScalingSlopeRangeEnd(*this);
	const double shift_start = ScalingShiftRangeStart(*this);
	const double shift_end = ScalingShiftRangeEnd(*this);
	for (int type_central = 0; type_central < species_count; ++type_central) {
		for (int type_outer = 0; type_outer < species_count; ++type_outer) {
			for (int scaling_block = 0; scaling_block < K_; ++scaling_block) {
				if (scaling_init_mode_ == "element-radii" && !custom_scaling_slope_range && !custom_scaling_shift_range) {
					const double t = ScalingInitialization::Fraction(scaling_map, scaling_block, sh_k_max_, L);
					regression_coeffs[ScalingSlopeOffset(scaling_block, type_central, type_outer)] = 3.0 - 2.0*t;
					const int pair = type_central * species_count + type_outer;
					regression_coeffs[ScalingShiftOffset(scaling_block, type_central, type_outer)] =
						scaling_pair_covalent_[pair] + t * (scaling_pair_vdw_[pair] - scaling_pair_covalent_[pair]);
					continue;
				}
				const double strength = NormalizedOrderedPairStrength(type_central, type_outer);
				regression_coeffs[ScalingSlopeOffset(scaling_block, type_central, type_outer)] =
					Lerp(scal_start, scal_end, strength);
				regression_coeffs[ScalingShiftOffset(scaling_block, type_central, type_outer)] =
					Lerp(shift_start, shift_end, strength);
			}
		}
	}
	if (scaling_init_mode_ == "element-radii" && TwoLayerGateUsesDecoupledScaling()) {
		InitializeTwoLayerGateScalingCoeffsFromBase();
		const int offset = TwoLayerGateScalingCoeffOffset(), count = TwoLayerGateScalingCoeffCount();
		if (offset + count <= static_cast<int>(regression_coeffs.size()))
			std::copy(two_layer_gate_scaling_coeffs_.begin(), two_layer_gate_scaling_coeffs_.end(), regression_coeffs.begin() + offset);
	}
}

void MLMTPR::RandomizeScalingCoeffs(std::mt19937_64& generator, double strength_jitter)
{
	if (scaling_init_mode_ == "element-radii") {
		InitializeDefaultScalingCoeffs();
		return;
	}
	const double scal_start = ScalingSlopeRangeStart(*this);
	const double scal_end = ScalingSlopeRangeEnd(*this);
	const double shift_start = ScalingShiftRangeStart(*this);
	const double shift_end = ScalingShiftRangeEnd(*this);
	std::uniform_real_distribution<double> jitter(-strength_jitter, strength_jitter);
	for (int scaling_block = 0; scaling_block < K_; ++scaling_block) {
		for (int type_central = 0; type_central < species_count; ++type_central) {
			for (int type_outer = 0; type_outer < species_count; ++type_outer) {
				const double strength = NormalizedOrderedPairStrength(type_central, type_outer);
				const double sample = Clamp01(strength + jitter(generator));
				regression_coeffs[ScalingSlopeOffset(scaling_block, type_central, type_outer)] =
					Lerp(scal_start, scal_end, sample);
				regression_coeffs[ScalingShiftOffset(scaling_block, type_central, type_outer)] =
					Lerp(shift_start, shift_end, sample);
				}
			}
		}
	if (TwoLayerGateUsesDecoupledScaling()) {
		InitializeTwoLayerGateScalingCoeffsFromBase();
		const int gate_scaling_offset = TwoLayerGateScalingCoeffOffset();
		const int gate_scaling_count = TwoLayerGateScalingCoeffCount();
		if (gate_scaling_offset + gate_scaling_count <=
		    static_cast<int>(regression_coeffs.size())) {
			for (int i = 0; i < gate_scaling_count; ++i)
				regression_coeffs[gate_scaling_offset + i] =
					two_layer_gate_scaling_coeffs_[i];
		}
	}
}

void MLMTPR::RandomizeRadialCoeffs(std::mt19937_64& generator, double radial_scale)
{
	std::uniform_real_distribution<double> uniform(-1.0, 1.0);
	const int radial_coeff_offset = RadialCoeffOffset();
	const int block_size = RadialCoeffBlockSize();
	const int rb_size = p_RadialBasis->rb_size;
	if (OuterUsesPureRadialMatrix() || AdaptiveUsesMixBasis()) {
		// The compatibility R table has no outer physical meaning in pure mode.
		// Initialize the independent gate rows and the complete distance matrix,
		// without changing that unused table or copying it into the gate.
		const int gate_offset = TwoLayerGateRadialCoeffOffset();
		const int gate_count = TwoLayerGateRadialCoeffCount();
		if (!TwoLayerGateUsesSharedRadial() || gate_count <= 0
		    || (!EffectUsesMixBasis() && gate_count != radial_func_count * rb_size)
		    || gate_offset + gate_count > static_cast<int>(regression_coeffs.size()))
			ERROR("Pure-W random initialization requires an independent gate radial table");
		two_layer_gate_radial_coeffs_.resize(gate_count);
		const double mix_scale = radial_scale / std::sqrt(static_cast<double>(sh_k_max_) * rb_size);
		std::normal_distribution<double> normal;
		for (int i = 0; i < gate_count; ++i) {
			double value = EffectUsesMixBasis() ? mix_scale * normal(generator)
				: radial_scale * uniform(generator);
			if (!EffectUsesMixBasis() && i % rb_size == 0)
				value = PositiveRadialFirstCoeff(value, kRadialFirstCoeffPositiveFloor);
			two_layer_gate_radial_coeffs_[i] = value;
			regression_coeffs[gate_offset + i] = value;
		}
		RandomizeTwoLayerGateRadialMixingCoeffs(generator, radial_scale);
		return;
	}

	for (int mu = 0; mu < radial_func_count; ++mu) {
		const int block_offset = radial_coeff_offset + mu * block_size;
		for (int xi = 0; xi < rb_size; ++xi)
			regression_coeffs[block_offset + xi] = radial_scale * uniform(generator);
		for (int type = 0; type < species_count; ++type)
			regression_coeffs[block_offset + rb_size + type] = 2.0;
	}
	EnforcePositiveRadialFirstCoeffs();
	if (TwoLayerGateUsesSharedRadial()) {
		InitializeTwoLayerGateRadialCoeffsFromBase();
		const int gate_radial_offset = TwoLayerGateRadialCoeffOffset();
		const int gate_radial_count = TwoLayerGateRadialCoeffCount();
		if (gate_radial_offset + gate_radial_count <=
		    static_cast<int>(regression_coeffs.size())) {
			for (int i = 0; i < gate_radial_count; ++i)
				regression_coeffs[gate_radial_offset + i] =
					two_layer_gate_radial_coeffs_[i];
		}
	}
}

void MLMTPR::RandomizeNonlinearCoeffs(std::mt19937_64& generator, double radial_scale, bool include_scaling, double scaling_strength_jitter)
{
	if (include_scaling)
		RandomizeScalingCoeffs(generator, scaling_strength_jitter);
	RandomizeRadialCoeffs(generator, radial_scale);
}

void MLMTPR::RandomizeTwoLayerGateRadialMixingCoeffs(
	std::mt19937_64& generator, double scale)
{
	if (!std::isfinite(scale) || scale < 0.0)
		ERROR("SUS2-SH radial mixing initialization scale should be finite and non-negative");
	if (!TwoLayerGateRadialMixingEnabled())
		ERROR("SUS2-SH radial mixing initialization requires radial mixing=full");
	const int count = TwoLayerGateRadialMixingCoeffCount();
	const int offset = TwoLayerGateRadialMixingCoeffOffset();
	if (offset < 0 || offset + count > static_cast<int>(regression_coeffs.size()))
		ERROR("SUS2-SH radial mixing coefficient storage is inconsistent");
	two_layer_gate_radial_mixing_coeffs_.resize(count);
	std::uniform_real_distribution<double> uniform(-scale, scale);
	std::normal_distribution<double> normal;
	const double mix_scale = scale / std::sqrt(static_cast<double>(sh_k_max_) * p_RadialBasis->rb_size);
	for (int i = 0; i < count; ++i) {
		const double value = EffectUsesMixBasis() ? mix_scale * normal(generator) : uniform(generator);
		two_layer_gate_radial_mixing_coeffs_[i] = value;
		regression_coeffs[offset + i] = value;
	}
}

void MLMTPR::SyncTwoLayerGateRadialMixingCoeffsFromRegression()
{
	if (!TwoLayerGateRadialMixingEnabled())
		return;
	const int count = TwoLayerGateRadialMixingCoeffCount();
	const int offset = TwoLayerGateRadialMixingCoeffOffset();
	if (offset < 0 || offset + count > static_cast<int>(regression_coeffs.size()))
		ERROR("SUS2-SH radial mixing coefficient storage is inconsistent");
	two_layer_gate_radial_mixing_coeffs_.assign(
		regression_coeffs.begin() + offset,
		regression_coeffs.begin() + offset + count);
}

namespace {
// SplitMix64's fixed integer mixing, not a standard-library distribution:
// both the coordinate mapping and floating conversion are specified here.
// No dimension extent (especially O) enters the indexed random stream.
std::uint64_t PureWDirectionMix(std::uint64_t value)
{
	value += UINT64_C(0x9e3779b97f4a7c15);
	value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
	value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
	return value ^ (value >> 31);
}

double PureWIndexedDirection(std::uint64_t seed, int l, int o, int k, int b)
{
	std::uint64_t value = PureWDirectionMix(seed ^ UINT64_C(0x575f646972656374));
	value = PureWDirectionMix(value ^ static_cast<std::uint64_t>(l));
	value = PureWDirectionMix(value ^ static_cast<std::uint64_t>(o));
	value = PureWDirectionMix(value ^ static_cast<std::uint64_t>(k));
	value = PureWDirectionMix(value ^ static_cast<std::uint64_t>(b));
	// Midpoints of a symmetric 52-bit uniform grid in (-1,1): zero mean
	// over the random distribution, not an artificial per-row centering.
	const double uniform = (static_cast<double>(value >> 12) + 0.5)
		/ 4503599627370496.0;
	return 2.0 * uniform - 1.0;
}
} // namespace

void MLMTPR::InitializePureWDirections(std::uint64_t seed)
{
	if (!OuterUsesPureRadialMatrix())
		ERROR("Indexed W directions require a pure distance-matrix model");
	ValidateOuterModeConfiguration();
	const int R = p_RadialBasis->rb_size;
	const int count = TwoLayerGateRadialMixingCoeffCount();
	const int offset = TwoLayerGateRadialMixingCoeffOffset();
	if (R <= 0 || sh_k_max_ <= 0 || count <= 0 || offset < 0
	    || static_cast<size_t>(offset) + count > regression_coeffs.size())
		ERROR("Pure W direction initialization found inconsistent coefficient storage");
	const double amplitude = std::sqrt(3.0 / (static_cast<double>(sh_k_max_) * R));
	std::vector<double> initialized(count);
	for (int l = 0; l <= sh_l_max_; ++l)
		for (int o = 0; o < outer_k_rank_; ++o)
			for (int k = 0; k < sh_k_max_; ++k)
				for (int b = 0; b < R; ++b) {
					const int index = TwoLayerGateRadialMixingCoeffIndex(l, o, k, b);
					initialized[index - offset] = amplitude * PureWIndexedDirection(seed, l, o, k, b);
				}
	std::copy(initialized.begin(), initialized.end(), regression_coeffs.begin() + offset);
	two_layer_gate_radial_mixing_coeffs_.swap(initialized);
	ClearTwoLayerEdgePrimitiveCache();
}

void MLMTPR::ApplyPureWOutputScales(const std::vector<double>& factors)
{
	if (!OuterUsesPureRadialMatrix())
		ERROR("W output scaling requires a pure distance-matrix model");
	ValidateOuterModeConfiguration();
	const size_t blocks = static_cast<size_t>(sh_l_max_ + 1) * outer_k_rank_;
	if (factors.size() != blocks)
		ERROR("Pure W output scale count must equal (l_max+1)*outer_rank");
	for (double factor : factors)
		if (!std::isfinite(factor) || factor <= 0.0)
			ERROR("Pure W output scales must be positive and finite");
	const int count = TwoLayerGateRadialMixingCoeffCount();
	const int offset = TwoLayerGateRadialMixingCoeffOffset();
	if (offset < 0 || count <= 0
	    || static_cast<size_t>(offset) + count > regression_coeffs.size())
		ERROR("Pure W output scaling found inconsistent coefficient storage");
	std::vector<double> scaled(count);
	for (int l = 0; l <= sh_l_max_; ++l)
		for (int o = 0; o < outer_k_rank_; ++o)
			for (int k = 0; k < sh_k_max_; ++k)
				for (int b = 0; b < p_RadialBasis->rb_size; ++b) {
					const int index = TwoLayerGateRadialMixingCoeffIndex(l, o, k, b);
					const double value = regression_coeffs[index] * factors[static_cast<size_t>(l) * outer_k_rank_ + o];
					if (!std::isfinite(regression_coeffs[index]) || !std::isfinite(value))
						ERROR("Pure W output scaling would produce a non-finite coefficient");
					scaled[index - offset] = value;
				}
	std::copy(scaled.begin(), scaled.end(), regression_coeffs.begin() + offset);
	two_layer_gate_radial_mixing_coeffs_.swap(scaled);
	ClearTwoLayerEdgePrimitiveCache();
}

void MLMTPR::PruneSpecies(const std::vector<int>& old_species_indices)
{
	if (OuterKRank1Enabled())
		ERROR("PruneSpecies is not supported for outer K-rank models");
	if (TwoLayerGateReadoutEnabled())
		ERROR("PruneSpecies is not supported for two-layer gate readout models");
	if (UsesSpeciesReadout())
		ERROR("PruneSpecies is not supported for species readout models");
	if (!HasCompleteParameters())
		ERROR("PruneSpecies requires a complete trained model with shift/scal/radial/linear coefficients.");
	if (old_species_indices.empty())
		ERROR("PruneSpecies requires at least one species index.");

	const int old_species_count = species_count;
	const int new_species_count = static_cast<int>(old_species_indices.size());
	std::vector<int> sorted_indices = old_species_indices;
	std::sort(sorted_indices.begin(), sorted_indices.end());
	for (int old_type : old_species_indices) {
		if (old_type < 0 || old_type >= old_species_count)
			ERROR("PruneSpecies species index is out of range.");
	}
	for (int i = 1; i < new_species_count; ++i) {
		if (sorted_indices[i] == sorted_indices[i - 1])
			ERROR("PruneSpecies species indices should be unique.");
	}

	const int rb_size = p_RadialBasis->rb_size;
	const int old_pair_count = old_species_count * old_species_count;
	const int new_pair_count = new_species_count * new_species_count;
	const int old_scaling_offset = old_species_count;
	const int new_scaling_offset = new_species_count;
	const int old_radial_offset = old_species_count + 2 * old_pair_count * K_;
	const int new_radial_offset = new_species_count + 2 * new_pair_count * K_;
	const int old_radial_block_size = rb_size + old_species_count;
	const int new_radial_block_size = rb_size + new_species_count;
	const int gate_radial_count = TwoLayerGateRadialCoeffCount();
	const int old_gate_scaling_count = two_layer_gate_enabled_ && two_layer_gate_decoupled_scaling_
		? 2 * old_species_count * old_species_count * K_
		: 0;
	const int new_gate_scaling_count = two_layer_gate_enabled_ && two_layer_gate_decoupled_scaling_
		? 2 * new_species_count * new_species_count * K_
		: 0;
	const int old_gate_additive_count = two_layer_gate_enabled_
		? old_species_count * radial_func_count
		: 0;
	const int new_gate_additive_count = two_layer_gate_enabled_
		? new_species_count * radial_func_count
		: 0;
	const int old_gate_type_count = two_layer_gate_enabled_
		? old_species_count * radial_func_count
		: 0;
	const int new_gate_type_count = two_layer_gate_enabled_
		? new_species_count * radial_func_count
		: 0;
	const int gate_weight_count = two_layer_gate_enabled_
		? TwoLayerGateWeightCount()
		: 0;
	const int gate_body_mix_weight_count = two_layer_gate_enabled_
		? radial_func_count * (two_layer_gate_body_order_max_ - 1)
		: 0;
	const int old_gate_radial_offset =
		old_radial_offset + radial_func_count * old_radial_block_size;
	const int new_gate_radial_offset =
		new_radial_offset + radial_func_count * new_radial_block_size;
	const int old_gate_scaling_offset = old_gate_radial_offset + gate_radial_count;
	const int new_gate_scaling_offset = new_gate_radial_offset + gate_radial_count;
	const int old_gate_additive_offset = old_gate_scaling_offset + old_gate_scaling_count;
	const int new_gate_additive_offset = new_gate_scaling_offset + new_gate_scaling_count;
	const int old_gate_type_offset = old_gate_additive_offset + old_gate_additive_count;
	const int new_gate_type_offset = new_gate_additive_offset + new_gate_additive_count;
	const int old_gate_offset = old_gate_type_offset + old_gate_type_count;
	const int new_gate_offset = new_gate_type_offset + new_gate_type_count;
	const int old_gate_body_mix_offset = old_gate_offset + gate_weight_count;
	const int new_gate_body_mix_offset = new_gate_offset + gate_weight_count;
	const int old_linear_offset = old_gate_body_mix_offset + gate_body_mix_weight_count;
	const int new_linear_offset = new_gate_body_mix_offset + gate_body_mix_weight_count;
	const int old_linear_count = alpha_count + old_species_count - 1;
	const int new_linear_count = alpha_count + new_species_count - 1;

	if (static_cast<int>(regression_coeffs.size()) < old_linear_offset + old_linear_count)
		ERROR("PruneSpecies found an inconsistent regression coefficient layout.");

	const std::vector<double> old_coeffs = regression_coeffs;
	std::vector<double> new_coeffs(new_linear_offset + new_linear_count, 0.0);

	for (int new_type = 0; new_type < new_species_count; ++new_type) {
		const int old_type = old_species_indices[new_type];
		new_coeffs[new_type] = old_coeffs[old_type];
	}

	for (int scaling_block = 0; scaling_block < K_; ++scaling_block) {
		for (int new_center = 0; new_center < new_species_count; ++new_center) {
			const int old_center = old_species_indices[new_center];
			for (int new_outer = 0; new_outer < new_species_count; ++new_outer) {
				const int old_outer = old_species_indices[new_outer];
				const int old_slope_offset = old_scaling_offset
					+ 2 * scaling_block * old_pair_count
					+ old_center * old_species_count
					+ old_outer;
				const int old_shift_offset = old_slope_offset + old_pair_count;
				const int new_slope_offset = new_scaling_offset
					+ 2 * scaling_block * new_pair_count
					+ new_center * new_species_count
					+ new_outer;
				const int new_shift_offset = new_slope_offset + new_pair_count;
				new_coeffs[new_slope_offset] = old_coeffs[old_slope_offset];
				new_coeffs[new_shift_offset] = old_coeffs[old_shift_offset];
			}
		}
	}

	for (int mu = 0; mu < radial_func_count; ++mu) {
		const int old_block_offset = old_radial_offset + mu * old_radial_block_size;
		const int new_block_offset = new_radial_offset + mu * new_radial_block_size;
		for (int xi = 0; xi < rb_size; ++xi)
			new_coeffs[new_block_offset + xi] = old_coeffs[old_block_offset + xi];
		for (int new_type = 0; new_type < new_species_count; ++new_type) {
			const int old_type = old_species_indices[new_type];
			new_coeffs[new_block_offset + rb_size + new_type] =
				old_coeffs[old_block_offset + rb_size + old_type];
		}
	}

	for (int i = 0; i < gate_radial_count; ++i)
		new_coeffs[new_gate_radial_offset + i] =
			old_coeffs[old_gate_radial_offset + i];

	if (old_gate_scaling_count > 0 || new_gate_scaling_count > 0) {
		if (old_gate_scaling_count <= 0 || new_gate_scaling_count <= 0)
			ERROR("PruneSpecies found an inconsistent gate scaling coefficient layout.");
		const int old_pair_count_gate = old_species_count * old_species_count;
		const int new_pair_count_gate = new_species_count * new_species_count;
		for (int scaling_block = 0; scaling_block < K_; ++scaling_block) {
			for (int new_center = 0; new_center < new_species_count; ++new_center) {
				const int old_center = old_species_indices[new_center];
				for (int new_outer = 0; new_outer < new_species_count; ++new_outer) {
					const int old_outer = old_species_indices[new_outer];
					const int old_slope_offset = old_gate_scaling_offset
						+ 2 * scaling_block * old_pair_count_gate
						+ old_center * old_species_count
						+ old_outer;
					const int old_shift_offset = old_slope_offset + old_pair_count_gate;
					const int new_slope_offset = new_gate_scaling_offset
						+ 2 * scaling_block * new_pair_count_gate
						+ new_center * new_species_count
						+ new_outer;
					const int new_shift_offset = new_slope_offset + new_pair_count_gate;
					new_coeffs[new_slope_offset] = old_coeffs[old_slope_offset];
					new_coeffs[new_shift_offset] = old_coeffs[old_shift_offset];
				}
			}
		}
	}

	for (int new_type = 0; new_type < new_species_count; ++new_type) {
		const int old_type = old_species_indices[new_type];
		for (int mu = 0; mu < radial_func_count; ++mu)
			new_coeffs[new_gate_additive_offset + new_type * radial_func_count + mu] =
				old_coeffs[old_gate_additive_offset + old_type * radial_func_count + mu];
		for (int mu = 0; mu < radial_func_count; ++mu)
			new_coeffs[new_gate_type_offset + new_type * radial_func_count + mu] =
				old_coeffs[old_gate_type_offset + old_type * radial_func_count + mu];
	}

	for (int i = 0; i < gate_weight_count; ++i)
		new_coeffs[new_gate_offset + i] = old_coeffs[old_gate_offset + i];

	for (int i = 0; i < gate_body_mix_weight_count; ++i)
		new_coeffs[new_gate_body_mix_offset + i] =
			old_coeffs[old_gate_body_mix_offset + i];

	for (int new_type = 0; new_type < new_species_count; ++new_type) {
		const int old_type = old_species_indices[new_type];
		new_coeffs[new_linear_offset + new_type] = old_coeffs[old_linear_offset + old_type];
	}
	for (int moment = 0; moment < alpha_count - 1; ++moment) {
		new_coeffs[new_linear_offset + new_species_count + moment] =
			old_coeffs[old_linear_offset + old_species_count + moment];
	}

	if (!scaling_elements_.empty()) {
		if (HasZBL()) {
			std::vector<int> kept_atomic_numbers;
			for (int index : old_species_indices)
				kept_atomic_numbers.push_back(ZBL().AtomicNumbers()[index]);
			ConfigureZBL(kept_atomic_numbers, ZBL().InnerCutoff(), ZBL().OuterCutoff(),
				ZBL().TypewiseCutoffEnabled(), ZBL().TypewiseCutoffFactor(), ZBL().RadiusTable());
		}
		std::vector<std::string> kept;
		for (int index : old_species_indices) kept.push_back(scaling_elements_[index]);
		scaling_elements_.swap(kept);
	}
	species_count = new_species_count;
	ConfigureScalingInitialization(scaling_elements_, scaling_init_mode_);
	regression_coeffs.swap(new_coeffs);
	linear_coeffs.assign(new_linear_count, 0.0);
	for (int i = 0; i < new_linear_count; ++i)
		linear_coeffs[i] = regression_coeffs[new_linear_offset + i];
	if (gate_radial_count > 0) {
		two_layer_gate_radial_coeffs_.assign(gate_radial_count, 0.0);
		for (int i = 0; i < gate_radial_count; ++i)
			two_layer_gate_radial_coeffs_[i] =
				regression_coeffs[new_gate_radial_offset + i];
	}
	if (new_gate_scaling_count > 0) {
		two_layer_gate_scaling_coeffs_.assign(new_gate_scaling_count, 0.0);
		for (int i = 0; i < new_gate_scaling_count; ++i)
			two_layer_gate_scaling_coeffs_[i] =
				regression_coeffs[new_gate_scaling_offset + i];
	} else {
		two_layer_gate_scaling_coeffs_.clear();
	}
	if (gate_weight_count > 0) {
		two_layer_gate_weights_.assign(gate_weight_count, 0.0);
		for (int i = 0; i < gate_weight_count; ++i)
			two_layer_gate_weights_[i] = regression_coeffs[new_gate_offset + i];
	}
	if (gate_body_mix_weight_count > 0) {
		two_layer_gate_body_mix_weights_.assign(gate_body_mix_weight_count, 0.0);
		for (int i = 0; i < gate_body_mix_weight_count; ++i)
			two_layer_gate_body_mix_weights_[i] =
				regression_coeffs[new_gate_body_mix_offset + i];
	}
	if (new_gate_additive_count > 0) {
		two_layer_gate_additive_coeffs_.assign(new_gate_additive_count, 0.0);
		for (int i = 0; i < new_gate_additive_count; ++i)
			two_layer_gate_additive_coeffs_[i] =
				regression_coeffs[new_gate_additive_offset + i];
	}
	if (new_gate_type_count > 0) {
		two_layer_gate_type_coeffs_.assign(new_gate_type_count, 0.0);
		for (int i = 0; i < new_gate_type_count; ++i)
			two_layer_gate_type_coeffs_[i] =
				regression_coeffs[new_gate_type_offset + i];
	}

	radial_list.resize(0, 0, 0);
	radial_der_list.resize(0, 0, 0);
	two_layer_gate_radial_list.resize(0, 0, 0);
	two_layer_gate_radial_der_list.resize(0, 0, 0);
	max_radial.clear();
	inited = true;
	has_shift_coeffs = true;
	has_scal_coeffs = true;
	has_radial_coeffs = true;
	has_linear_coeffs = true;
}


void MLMTPR::Load(const string& filename)
{
    LoadForTraining(filename, false);
}

void MLMTPR::LoadForTraining(const string& filename, bool add_wbn)
{
	fast_sh_ = FastSHExecution{};
	scaling_init_mode_ = "legacy";
	scaling_elements_.clear();
	alpha_count = 0;
	energy_cmpnts = NULL;
	stress_cmpnts = NULL;
	has_shift_coeffs = false;
	has_scal_coeffs = false;
	has_radial_coeffs = false;
	has_linear_coeffs = false;
	outer_channel_mode_ = "cross-channel";
	outer_channel_block_size_ = 0;
	outer_radial_mode_ = "legacy-plus-mixer";
	readout_mode_ = "shared";
	adaptive_radial_projection_ = "full";
	adaptive_radial_amplitude_mode_ = "shared";
	adaptive_radial_shared_n_rank_ = 1;
	adaptive_radial_activation_ = "none";
	tensor_message_lmax_ = 0;
	tensor_message_coeffs_.clear();
	tensor_message_optimizer_scales_.clear();
	tensor_message_gate_moment_dense_indices_.clear();
	joint_readout_enabled_ = false;
	joint_readout_needs_calibration_ = false;
	joint_readout_graph_ = JointReadoutTopology();
	joint_readout_coeffs_.clear(); joint_readout_optimizer_scales_.clear();
	joint_readout_gate_dense_indices_.clear();

	ifstream ifs(filename);
	if (!ifs.is_open())
		ERROR((string)"Cannot open " + filename);


	char tmpline[1000];
	string tmpstr;

	ifs.getline(tmpline, 1000);
	int len = (int)((string)tmpline).length();
	if (len > 0 && tmpline[len - 1] == '\r')	// Ensures compatibility between Linux and Windows line endings
		tmpline[len - 1] = '\0';

	if ((string)tmpline == "MTP" ||
		((string)tmpline).compare(0, 10, "version = ") != 0)
	{
		// version reading block
		ifs.getline(tmpline, 1000);
		len = (int)((string)tmpline).length();
		if (len > 0 && tmpline[len - 1] == '\r')	// Ensures compatibility between Linux and Windows line endings
			tmpline[len - 1] = '\0';
	}
	if (((string)tmpline).compare(0, 10, "version = ") != 0)
		ERROR("MTP file must contain a version header");
	std::string model_file_version = ReadAssignmentTail(tmpline);
    dpa_lab_.clear();
    if (model_file_version=="D4A1.wbn_plain" || model_file_version=="D4A1.wbncross_plain") {
        dpa_lab_=model_file_version=="D4A1.wbn_plain" ? "wbn" : "wbncross";
        model_file_version="1.12.0";
    } else if (model_file_version.compare(0,5,"D4A1.")==0) {
        dpa_lab_=model_file_version.substr(5);
        if (!effect_attention::Layout::valid(dpa_lab_)) ERROR("Unknown D4A1 mode");
        model_file_version="1.24.0";
    }
    int attention_seen=0;
	const bool effect_v111 = model_file_version == "1.11.0";
	directional_gate_l_max_ = 0;
	directional_gate_weights_.clear();
	const bool channel_cross = model_file_version == "1.24.0";
	directional_gate_limits_.clear();
	directional_channel_width_ = 0;
	directional_gate_joint_ = channel_cross || model_file_version == "1.22.0" || model_file_version == "1.23.0";
	directional_gate_cross_ = directional_gate_joint_ || model_file_version == "1.20.0" || model_file_version == "1.21.0";
	directional_gate_azimuth_ = directional_gate_cross_ || model_file_version == "1.18.0" || model_file_version == "1.19.0";
	directional_gate_transverse_ = directional_gate_azimuth_ || model_file_version == "1.16.0" || model_file_version == "1.17.0";
	const bool directional_version = directional_gate_transverse_ || model_file_version == "1.14.0" || model_file_version == "1.15.0";
	const bool adaptive_mix_v113 = model_file_version == "1.21.0" || model_file_version == "1.23.0" || model_file_version == "1.19.0" || model_file_version == "1.13.0" || model_file_version == "1.15.0" || model_file_version == "1.17.0";
	const bool effect_mix_v112 = channel_cross || model_file_version == "1.20.0" || model_file_version == "1.22.0" || model_file_version == "1.18.0" || model_file_version == "1.12.0" || model_file_version == "1.14.0" || model_file_version == "1.16.0";
	effect_tanh_gate_ = false;
	effect_gate_hidden_values_cache_.clear();
	bool effect_projection_seen = false;
	int effect_projection_fields = 0, effect_scalar_count_fields = 0;
	int effect_inner_count_fields = 0, effect_inner_coeff_fields = 0;
	std::map<std::string, int> effect_outer_mix_fields;
	const bool shared_o_v110 = model_file_version == "1.10.0";
	const bool grouped_v19 = model_file_version == "1.9.0" || shared_o_v110 || effect_v111 || effect_mix_v112;
    bool grouped_adaptive=false;
    if (grouped_v19 && !effect_v111 && !effect_mix_v112) {
        const std::streampos here=ifs.tellg();std::string line;
        while(std::getline(ifs,line)) if(line.find("adaptive_radial_projection")!=std::string::npos) grouped_adaptive=true;
        ifs.clear();ifs.seekg(here);
    }
	if (shared_o_v110 && !grouped_adaptive) ERROR("Version 1.10.0 requires Adaptive shared-o metadata");
    const bool legacy_v18 = model_file_version == "1.8.0" || effect_v111 || effect_mix_v112
        || (grouped_v19 && !grouped_adaptive);
	const bool adaptive_v17 = adaptive_mix_v113 || model_file_version == "1.7.0" || (grouped_v19 && grouped_adaptive);
	const bool joint_v16 = model_file_version == "1.6.0" || adaptive_v17;
	const bool adaptive_v15 = model_file_version == "1.5.0" || joint_v16;
	bool readout_mode_seen = false;
	bool projection_seen = false, amplitude_mode_seen = false, tensor_lmax_seen = false;
	bool latent_rank_seen = false, activation_seen = false, joint_enabled_seen = false;
	bool amplitude_scales_seen = false, weight_scales_seen = false, tensor_scales_seen = false;
	auto read_adaptive_list = [&](std::vector<double>& values, int count, const char* name) {
		if (adaptive_v15) ReadDoubleListExact(ifs, values, count, name);
		else ReadDoubleList(ifs, values, count);
	};
	// Reject misplaced/duplicate new semantics even when the legacy ordered
	// parser would otherwise stop after the old coefficient fields. This scan
	// is model-load only; normal evaluation never reparses the file.
	const std::streampos metadata_start = ifs.tellg();
	int tensor_lmax_fields = 0, tensor_count_fields = 0, tensor_coeff_fields = 0;
	int tensor_scale_fields = 0, readout_fields = 0;
	std::map<std::string,int> adaptive_fields;
	std::map<std::string,int> joint_fields;
	std::string metadata_line;
	int scaling_init_fields=0, scaling_element_fields=0;
	bool declared_linear_readout = false;
	int legacy_outer_channel_fields = 0, legacy_outer_radial_fields = 0, grouped_block_fields=0;
	int directional_fields = 0;
	const char* directional_names[] = {"directional_gate_l_max", "directional_gate_limits",
	                                   "directional_gate_weight_count", "directional_gate_weights"};
	const int directional_expected = channel_cross ? 4 : 3;
	int directional_species_fields = 0, directional_moment_fields = 0;
	while (std::getline(ifs, metadata_line)) {
		if (metadata_line.find("sl_attention_")!=std::string::npos &&
            (dpa_lab_.empty() || ++attention_seen>1 ||
             TrimCopy(metadata_line.substr(0,metadata_line.find('=')))!="sl_attention_weights"))
            ERROR("Unexpected Effect attention field");
        const auto directional_key = metadata_line.find("directional_gate_");
		if (directional_key != std::string::npos &&
		    (TrimCopy(metadata_line.substr(0,directional_key)).empty() ||
		     metadata_line.find('}') < directional_key)) {
			const int pos = directional_fields + (!channel_cross && directional_fields > 0);
			if (!directional_version || directional_fields >= directional_expected ||
			    TrimCopy(metadata_line.substr(0,metadata_line.find('='))) != directional_names[pos])
				ERROR("Unexpected, duplicate or misplaced directional_gate_ field");
			++directional_fields;
		}
		const size_t equals = metadata_line.find('=');
		if (equals == std::string::npos) continue;
		const std::string key = TrimCopy(metadata_line.substr(0, equals));
		if (directional_version) {
			if (DirectionalGateTransverse() && key == "version")
				ERROR("Duplicate transverse model version");
			if (key == "species_coeffs") ++directional_species_fields;
			if (key == "moment_coeffs") ++directional_moment_fields;
		}
		if (key == "species_coeffs" || key == "moment_coeffs")
			declared_linear_readout = true;
		if (key == "scaling_elements") {
			if (++scaling_element_fields != 1) ERROR("Duplicate scaling_elements metadata");
			scaling_elements_ = ScalingInitialization::Elements(metadata_line.substr(equals+1), true);
		}
		if (key == "scaling_init") {
			if (++scaling_init_fields != 1) ERROR("Duplicate scaling_init metadata");
			scaling_init_mode_ = TrimCopy(metadata_line.substr(equals+1));
		}

        if (key=="outer_channel_block_size") {
            if((!grouped_v19 && !adaptive_mix_v113) || ++grouped_block_fields!=1) ERROR("Grouped block metadata requires unique version 1.9.0 field");
        }
		if (key == "effect_gate_projection") {
			if ((!effect_v111 && !effect_mix_v112) || ++effect_projection_fields != 1)
				ERROR("effect_gate_projection requires unique metadata and a compatible Effect version");
		}
		if (key == "effect_inner_mix_coeff_count") {
			if ((!effect_mix_v112 && !adaptive_mix_v113) || ++effect_inner_count_fields != 1)
				ERROR("effect_inner_mix_coeff_count requires unique version 1.12.0 metadata");
		}
		if (key == "effect_inner_mix_coeffs") {
			if ((!effect_mix_v112 && !adaptive_mix_v113) || ++effect_inner_coeff_fields != 1)
				ERROR("effect_inner_mix_coeffs requires unique version 1.12.0 metadata");
		}
		if (effect_mix_v112 || adaptive_mix_v113) {
			if (key == "two_layer_gate_radial_coeff_count" || key == "two_layer_gate_radial_coeffs")
				ERROR("Effect mix-basis cannot contain a factorized inner radial block");
			if (key.compare(0, std::string("two_layer_gate_radial_mixing").size(),
			                "two_layer_gate_radial_mixing") == 0 && ++effect_outer_mix_fields[key] != 1)
				ERROR("Effect mix-basis requires unique outer mixing metadata");
		}
		if (key == "two_layer_gate_scalar_count") ++effect_scalar_count_fields;
		if (adaptive_mix_v113 || legacy_v18) {
			if (key == "outer_channel_mode") ++legacy_outer_channel_fields;
			if (key == "outer_radial_mode") ++legacy_outer_radial_fields;
			if (legacy_v18 && (key.compare(0, 16, "adaptive_radial_") == 0 || key.compare(0, 15, "tensor_message_") == 0 || key.compare(0, 14, "joint_readout_") == 0))
				ERROR("Version 1.8.0 is reserved for Legacy scalar models");
		}
		if (key.compare(0, 14, "joint_readout_") == 0) {
			if (!joint_v16) ERROR("SUS2-SH joint readout fields require model version 1.6.0");
			if (++joint_fields[key] != 1) ERROR("SUS2-SH duplicate joint readout field");
		}
		if (key == "readout_mode") ++readout_fields;
		if ((key == "adaptive_radial_shared_n_rank" || key == "adaptive_radial_activation") && !adaptive_v17)
			ERROR("SUS2-SH adaptive rank/activation metadata requires version 1.7.0");
		if (key == "adaptive_radial_projection" || key == "adaptive_radial_amplitude_mode") {
			if (!adaptive_v15) ERROR("SUS2-SH adaptive radial layout metadata requires version 1.5.0");
		}
		if (adaptive_v15 && key.compare(0,16,"adaptive_radial_") == 0) {
			if (key != "adaptive_radial_projection" && key != "adaptive_radial_amplitude_mode"
			    && key != "adaptive_radial_shared_n_rank" && key != "adaptive_radial_activation"
			    && key != "adaptive_radial_amplitude_count" && key != "adaptive_radial_amplitudes"
			    && key != "adaptive_radial_weight_count" && key != "adaptive_radial_weights"
			    && key != "adaptive_radial_amplitude_optimizer_scales"
			    && key != "adaptive_radial_weight_optimizer_scales")
				ERROR("SUS2-SH unknown adaptive radial metadata field");
			if (++adaptive_fields[key] > 1) ERROR("SUS2-SH duplicate adaptive radial metadata field");
		}
		if (key.compare(0, 15, "tensor_message_") != 0) continue;
		if (model_file_version != "1.4.0" && !adaptive_v15)
			ERROR("SUS2-SH tensor message fields require model version 1.4.0 or 1.5.0");
		if (key == "tensor_message_lmax") ++tensor_lmax_fields;
		else if (key == "tensor_message_coeff_count") ++tensor_count_fields;
		else if (key == "tensor_message_coeffs") ++tensor_coeff_fields;
		else if (key == "tensor_message_optimizer_scales") ++tensor_scale_fields;
		else ERROR("SUS2-SH model contains an unknown tensor message field");
	}
	if (scaling_init_fields != scaling_element_fields) ERROR("scaling_init and scaling_elements metadata must occur together");
	ScalingInitialization::Validate(scaling_elements_, scaling_init_mode_);
	if (model_file_version == "1.9.0" && grouped_block_fields!=1) ERROR("Version 1.9.0 requires outer_channel_block_size");
	if (effect_v111 && (effect_projection_fields != 1 || effect_scalar_count_fields != 1))
		ERROR("Version 1.11.0 requires explicit effect projection and gate scalar count");
	if (!dpa_lab_.empty() && attention_seen!=1) ERROR("Missing sl_attention_weights");
    if (directional_version && directional_fields != directional_expected) ERROR("Missing directional gate metadata");
	if ((effect_mix_v112 || adaptive_mix_v113) && (effect_inner_count_fields != 1 || effect_inner_coeff_fields != 1
	    || effect_outer_mix_fields.size() != 4
	    || (effect_projection_fields == 1 && effect_scalar_count_fields != 1)))
		ERROR("Version 1.12.0 requires explicit, unique Effect mix-basis metadata");
	if ((adaptive_mix_v113 || legacy_v18) && (readout_fields != 1 || legacy_outer_channel_fields != 1 || legacy_outer_radial_fields != 1))
		ERROR("Version 1.8.0 requires unique readout and outer mode fields");
	if (model_file_version == "1.4.0"
	    && (tensor_lmax_fields != 1 || tensor_count_fields != 1
		|| tensor_coeff_fields != 1 || tensor_scale_fields > 1 || readout_fields != 1))
		ERROR("SUS2-SH model version 1.4.0 requires unique tensor message fields and explicit readout_mode");
	if (adaptive_v15) {
		if (readout_fields != 1 || tensor_lmax_fields != 1 || tensor_count_fields > 1
		    || tensor_coeff_fields > 1 || tensor_scale_fields > 1)
			ERROR("SUS2-SH version 1.5.0 requires unique tensor fields and explicit readout_mode");
		for (const char* field : {"adaptive_radial_projection", "adaptive_radial_amplitude_mode",
		     "adaptive_radial_amplitude_count", "adaptive_radial_amplitudes",
		     "adaptive_radial_weight_count", "adaptive_radial_weights"})
			if (adaptive_fields[field] != 1) ERROR("SUS2-SH version 1.5.0 is missing explicit adaptive radial metadata");
	}
	if (adaptive_v17 && (adaptive_fields["adaptive_radial_shared_n_rank"] != 1
	    || adaptive_fields["adaptive_radial_activation"] != 1 || joint_fields["joint_readout_enabled"] != 1))
		ERROR("SUS2-SH version 1.7.0 requires unique rank, activation and joint enable metadata");
	ifs.clear();
	ifs.seekg(metadata_start);
	if (joint_v16 && joint_fields.size() != 16 && !(adaptive_v17 && joint_fields.size() == 1))
		ERROR("SUS2-SH version 1.6.0 requires complete unique joint readout metadata");
	if (ifs.fail()) ERROR("Cannot seek while validating SUS2-SH model metadata");

		// name/description reading block
		ifs >> tmpstr;
		if (tmpstr == "potential_name") // optional 
		{
			ifs.ignore(2);
			ifs >> pot_desc;
			ifs >> tmpstr;
		}

		if (tmpstr == "scaling") // optional 
		{
			ifs.ignore(2);
			ifs >> scaling;
			ifs >> tmpstr;
		}
		if (tmpstr != "L") // optional 
		{
			ERROR("Error reading .sus2 file");
		}
		ifs.ignore(2);
		ifs >> L;
		ifs >> tmpstr;
		if (tmpstr != "scaling_map")
		{
			ERROR("Error reading .sus2 file");
		}
			ifs.ignore(2);
			ifs >> scaling_map;
			ifs >> tmpstr;
		L += 1;   // L=0,1 ...... L_max

	if (tmpstr != "species_count")
		ERROR("Error reading .sus2 file");
	ifs.ignore(2);
	ifs >> species_count;

			ifs >> tmpstr;
			potential_tag = "";
			is_sh_potential_ = false;
			ClearZBL();
			sh_products_.clear();
			outer_k_rank1_enabled_ = false;
			outer_k_rank_ = 0;
			outer_k_rank1_direct_radial_ = false;
			outer_channel_mode_ = "cross-channel";
	outer_channel_block_size_ = 0;
			outer_radial_mode_ = "legacy-plus-mixer";
			outer_k_rank1_basic_begin_ = 0;
		outer_k_rank1_basic_count_ = 0;
		outer_k_rank1_product_begin_ = 0;
		outer_k_rank1_weights_.clear();
		two_layer_gate_k_rank_ = 0;
		two_layer_gate_k_rank_basic_begin_ = 0;
		two_layer_gate_k_rank_basic_count_ = 0;
		two_layer_gate_k_rank_product_begin_ = 0;
		two_layer_gate_k_rank_product_end_ = 0;
		two_layer_gate_k_rank_weights_.clear();
		two_layer_gate_k_rank_raw_basic_indices_.clear();
		sh_product_rows_.clear();
		sh_product_row_terms_.clear();
		sh_scalar_index_by_moment_.clear();
		sh_scalar_terminal_product_.clear();
	sh_product_rows_trace_printed_ = false;
	sh_site_der_cache_trace_printed_ = false;
	has_sh_scalar_info_ = false;
	sh_scalar_info_.clear();
	two_layer_gate_enabled_ = false;
			two_layer_gate_body_order_max_ = 0;
				two_layer_gate_include_one_body_ = false;
				two_layer_gate_shared_radial_ = false;
				two_layer_gate_decoupled_scaling_ = false;
				two_layer_gate_mode_ = "mu-body-linear-combo";
		two_layer_gate_site_mode_ = "neighbor";
		two_layer_gate_factor_pruning_.clear();
		two_layer_residual_enabled_ = false;
	two_layer_gate_scale_mode_ = "legacy";
		two_layer_gate_bias_ = 1.0;
		two_layer_gate_tanh_amplitude_ = 0.8;
			two_layer_gate_scalar_indices_.clear();
			two_layer_gate_scalar_moment_indices_.clear();
			two_layer_gate_scalar_body_orders_.clear();
			two_layer_gate_body_order_weight_offsets_.clear();
			two_layer_gate_body_order_weight_indices_.clear();
					two_layer_gate_mu_body_orders_.clear();
					two_layer_gate_radial_coeffs_.clear();
					two_layer_gate_scaling_coeffs_.clear();
						two_layer_gate_additive_coeffs_.clear();
						two_layer_gate_type_coeffs_.clear();
						two_layer_gate_weights_.clear();
						two_layer_gate_body_mix_weights_.clear();
						two_layer_gate_radial_mixing_ = "none";
						two_layer_gate_radial_mixing_coeffs_.clear();
						two_layer_gate_radial_mixing_active_eval_ = false;
						two_layer_gate_readout_enabled_ = false;
 two_layer_gate_readout_include_constant_ = false;
					two_layer_gate_readout_coeffs_.clear();
				multi_layer_gate_enabled_ = false;
				second_layer_gate_shared_radial_ = false;
				second_layer_gate_body_order_max_ = 0;
				second_layer_gate_mode_ = "mu-body-linear-combo";
				second_layer_gate_scalar_indices_.clear();
				second_layer_gate_scalar_body_orders_.clear();
				second_layer_gate_body_order_weight_offsets_.clear();
				second_layer_gate_body_order_weight_indices_.clear();
				second_layer_gate_mu_body_orders_.clear();
				second_layer_gate_radial_coeffs_.clear();
				second_layer_gate_additive_coeffs_.clear();
				second_layer_gate_type_coeffs_.clear();
				second_layer_gate_weights_.clear();
				second_layer_gate_body_mix_weights_.clear();
			two_layer_gate_edge_l1_enabled_ = false;
				two_layer_gate_edge_l1_source_mu_indices_.clear();
				two_layer_gate_edge_l1_source_moment_indices_.clear();
				two_layer_gate_edge_l1_weights_.clear();
				two_layer_gate_edge_l1_values_.clear();
				two_layer_gate_edge_l1_weighted_values_.clear();
				two_layer_gate_edge_l1_adjoints_.clear();
			two_layer_gate_edge_l1_value_buffer_.clear();
			two_layer_gate_edge_l1_signal_buffer_.clear();
			two_layer_gate_edge_l1_chi_buffer_.clear();
			two_layer_gate_edge_l1_chi_adj_buffer_.clear();
			two_layer_residual_e0_coeffs_.clear();
	two_layer_gate_required_moments_.clear();
	two_layer_gate_required_moment_indices_.clear();
	two_layer_gate_required_basic_indices_.clear();
	two_layer_gate_required_basic_dense_mu_indices_.clear();
	two_layer_gate_required_product_indices_.clear();
		two_layer_gate_required_mu_indices_.clear();
		two_layer_gate_mu_dense_index_.clear();
		two_layer_gate_required_radial_eval_blocks_.clear();
		second_layer_gate_required_moments_.clear();
		second_layer_gate_required_moment_indices_.clear();
		second_layer_gate_required_basic_indices_.clear();
		second_layer_gate_required_basic_dense_mu_indices_.clear();
		second_layer_gate_required_product_indices_.clear();
		second_layer_gate_required_mu_indices_.clear();
		second_layer_gate_mu_dense_index_.clear();
		second_layer_gate_required_radial_eval_blocks_.clear();
		two_layer_gate_values_.clear();
		two_layer_gate_scalar_values_cache_.clear();
		two_layer_gate_body_values_cache_.clear();
			two_layer_gate_moment_values_cache_.clear();
			second_layer_gate_values_.clear();
			second_layer_gate_scalar_values_cache_.clear();
			second_layer_gate_body_values_cache_.clear();
			second_layer_gate_moment_values_cache_.clear();
			second_layer_gate_adjoints_.clear();
		two_layer_final_moment_values_cache_.clear();
		two_layer_final_moment_ders_cache_.clear();
		two_layer_forward_energy_gate_adjoints_cache_.clear();
		two_layer_gate_adjoints_.clear();
		two_layer_gate_values_from_edge_cache_ready_ = false;
		two_layer_forward_final_moment_cache_ready_ = false;
		two_layer_full_edge_cache_for_next_calc_ = false;
		two_layer_reuse_full_edge_cache_once_ = false;
			active_two_layer_gate_values_ = nullptr;
			active_two_layer_gate_adjoints_ = nullptr;
			active_second_layer_gate_values_ = nullptr;
			active_second_layer_gate_adjoints_ = nullptr;
			second_layer_gate_scope_ = false;
			ClearTwoLayerEdgePrimitiveCache();
		sh_body_l_max_.assign(7, 0);
			if (tmpstr == "potential_tag")
			{
				getline(ifs, tmpstr);
				potential_tag = ReadAssignmentTail(tmpstr);
				is_sh_potential_ = (potential_tag == "SUS2-SH");
				ifs >> tmpstr;
			}
		if (tmpstr == "zbl_enabled")
		{
			std::string bool_token;
			ifs.ignore(2);
			ifs >> bool_token;
			const bool zbl_enabled = ReadBoolToken(bool_token);
			ifs >> tmpstr;
			if (zbl_enabled) {
				double zbl_inner = DefaultZBLInnerCutoff();
				double zbl_outer = DefaultZBLOuterCutoff();
				bool zbl_typewise = false;
				double zbl_typewise_factor = DefaultZBLTypewiseCutoffFactor(ZBLRadiusTable::Legacy);
				std::vector<int> zbl_atomic_numbers;

				if (tmpstr != "zbl_inner")
					ERROR("ZBL section is missing zbl_inner");
				ifs.ignore(2);
				ifs >> zbl_inner;
				ifs >> tmpstr;
				if (tmpstr != "zbl_outer")
					ERROR("ZBL section is missing zbl_outer");
				ifs.ignore(2);
				ifs >> zbl_outer;
				ifs >> tmpstr;
				if (tmpstr != "zbl_typewise_cutoff_enabled")
					ERROR("ZBL section is missing zbl_typewise_cutoff_enabled");
				ifs.ignore(2);
				ifs >> bool_token;
				zbl_typewise = ReadBoolToken(bool_token);
				ifs >> tmpstr;
				if (tmpstr != "zbl_typewise_cutoff_factor")
					ERROR("ZBL section is missing zbl_typewise_cutoff_factor");
				ifs.ignore(2);
				ifs >> zbl_typewise_factor;
				ifs >> tmpstr;
				if (!ifs || !std::isfinite(zbl_inner) || !std::isfinite(zbl_outer)
				        || !std::isfinite(zbl_typewise_factor))
					ERROR("Malformed ZBL cutoffs");
				ZBLRadiusTable table = ZBLRadiusTable::Legacy;
				if (tmpstr == "zbl_radius_table") {
					std::string name;
					char eq;
					if (!(ifs >> eq >> name) || eq != '=' || !zbl_typewise || zbl_inner != 0.0)
						ERROR("V1 requires typewise ZBL with zero inner cutoff");
					table = ParseZBLRadiusTable(name);
					if (table != ZBLRadiusTable::V1)
						ERROR("Legacy ZBL files must use the original unversioned header");
					if (!(ifs >> tmpstr) || tmpstr != "zbl_atomic_numbers_v2")
						ERROR("Missing zbl_atomic_numbers_v2");
					ReadZBLList(ifs, zbl_atomic_numbers, species_count, tmpstr);
					if (!(ifs >> tmpstr) || tmpstr != "zbl_effective_radii")
						ERROR("Missing zbl_effective_radii");
					std::vector<double> radii;
					ReadZBLList(ifs, radii, species_count, tmpstr);
					for (int i = 0; i < species_count; ++i)
						if (!std::isfinite(radii[i])
						    || std::abs(radii[i] - ZBLRadius(zbl_atomic_numbers[i], table)) > 1.e-12)
							ERROR("ZBL V1 radius disagrees with its atomic number");
				} else {
					if (tmpstr != "zbl_atomic_numbers")
						ERROR("ZBL section is missing zbl_atomic_numbers");
					ReadZBLList(ifs, zbl_atomic_numbers, species_count, tmpstr);
				}
				ConfigureZBL(zbl_atomic_numbers, zbl_inner, zbl_outer,
				             zbl_typewise, zbl_typewise_factor, table);
				ifs >> tmpstr;
			}
		}
		if (tmpstr.compare(0, 4, "zbl_") == 0)
			ERROR("Unknown, misplaced or duplicate ZBL field: " + tmpstr);
		if (tmpstr == "potential_tag")
		{
			getline(ifs, tmpstr);
			potential_tag = ReadAssignmentTail(tmpstr);
			is_sh_potential_ = (potential_tag == "SUS2-SH");
			ifs >> tmpstr;
		}
	if (is_sh_potential_
	    && model_file_version != "1.1.0"
	    && model_file_version != "1.2.0"
	    && model_file_version != "1.3.0"
	    && model_file_version != "1.4.0" && !adaptive_v15 && !legacy_v18)
		ERROR("SUS2-SH model version must be 1.1.0, 1.2.0, 1.3.0, 1.4.0, or 1.5.0");
			if (is_sh_potential_)
			{
		if (tmpstr != "sh_l_max")
			ERROR("SUS2-SH model is missing sh_l_max");
		ifs.ignore(2);
		ifs >> sh_l_max_;
		ifs >> tmpstr;
		if (tmpstr != "sh_k_max")
			ERROR("SUS2-SH model is missing sh_k_max");
		ifs.ignore(2);
		ifs >> sh_k_max_;
		ifs >> tmpstr;
		if (tmpstr == "effect_gate_projection") {
			ifs.ignore(2);
			ifs >> tmpstr;
			effect_projection_seen = true;
			if ((!effect_v111 && !effect_mix_v112) || tmpstr != "tanh-gate")
				ERROR("Explicit effect_gate_projection must be tanh-gate in a compatible Effect version");
			effect_tanh_gate_ = true;
			ifs >> tmpstr;
		}
		if (tmpstr != "sh_body_order")
			ERROR("SUS2-SH model is missing sh_body_order");
		ifs.ignore(2);
		ifs >> sh_body_order_;
		ifs >> tmpstr;
		if (tmpstr != "sh_parity")
			ERROR("SUS2-SH model is missing sh_parity");
		ifs.ignore(2);
		ifs >> sh_parity_;
		ifs >> tmpstr;
			if (tmpstr == "sh_body_l_max") {
				std::vector<int> body_values;
				const int body_lmax_count = sh_body_order_ >= 6 ? 5 : 4;
				ReadIntList(ifs, body_values, body_lmax_count);
			sh_body_l_max_.assign(7, sh_l_max_);
			for (int body = 2; body <= 1 + body_lmax_count; ++body)
				sh_body_l_max_[body] = body_values[body - 2];
				ifs.ignore(1000, '\n');
				ifs >> tmpstr;
			} else {
				sh_body_l_max_.assign(7, sh_l_max_);
			}
		}

		if (tmpstr != "radial_basis_type")
			ERROR("Error reading .sus2 file");
		ifs.ignore(2);
		ifs >> rbasis_type;
	
	if (rbasis_type == "RBChebyshev")
		p_RadialBasis = new RadialBasis_Chebyshev(ifs);
	else if (rbasis_type == "RBChebyshev_repuls")
		p_RadialBasis = new RadialBasis_Chebyshev_repuls(ifs);
        else if (rbasis_type == "RBChebyshev_s")
                p_RadialBasis = new RadialBasis_Chebyshev_s(ifs);
        else if (rbasis_type == "RBChebyshev_ss")
                p_RadialBasis = new RadialBasis_Chebyshev_ss(ifs);
        else if (rbasis_type == "RBChebyshev_ssw")
                p_RadialBasis = new RadialBasis_Chebyshev_ssw(ifs);
        else if (rbasis_type == "RBChebyshev_sss")
                p_RadialBasis = new RadialBasis_Chebyshev_sss(ifs);
        else if (rbasis_type == "RBChebyshev_sss_asym")
                {
                    auto* asymmetric = new RadialBasis_Chebyshev_sss_asym(ifs);
                    asymmetric->SetChannelCount(sh_k_max_);
                    p_RadialBasis = asymmetric;
                }
        else if (rbasis_type == "RBChebyshev_sss_rational")
                p_RadialBasis = new RadialBasis_Chebyshev_sss_rational(ifs);
        else if (rbasis_type == "RBChebyshev_sssw")
                p_RadialBasis = new RadialBasis_Chebyshev_sssw(ifs);
		else if (rbasis_type == "RBChebyshev_sss_lmp")
                p_RadialBasis = new RadialBasis_Chebyshev_sss_lmp(ifs);
		else if (rbasis_type == "RBChebyshev_sss_rational_lmp")
                p_RadialBasis = new RadialBasis_Chebyshev_sss_rational_lmp(ifs);
        else if (rbasis_type == "RBChebyshev_ss_lmp")
                p_RadialBasis = new RadialBasis_Chebyshev_ss_lmp(ifs);
        else if (rbasis_type == "RBChebyshev_ssw_lmp")
                p_RadialBasis = new RadialBasis_Chebyshev_ssw_lmp(ifs);
        else if (rbasis_type == "RBChebyshev_sssw_lmp")
                p_RadialBasis = new RadialBasis_Chebyshev_sssw_lmp(ifs);
        else if (rbasis_type == "RBChebyshev_s_lmp")
                p_RadialBasis = new RadialBasis_Chebyshev_s_lmp(ifs);
        else if (rbasis_type == "RBChebyshev_ssss")
                p_RadialBasis = new RadialBasis_Chebyshev_ssss(ifs);
        else if (rbasis_type == "RBChebyshev_sssss")
                p_RadialBasis = new RadialBasis_Chebyshev_sssss(ifs);
        else if (rbasis_type == "RBChebyshev_tanhexp")
                p_RadialBasis = new RadialBasis_Chebyshev_tanhexp(ifs);
        else if (rbasis_type == "RBChebyshev_tanhexp_w")
                p_RadialBasis = new RadialBasis_Chebyshev_tanhexp_w(ifs);
	        else if (rbasis_type == "RBChebyshev_sigma")
	                p_RadialBasis = new RadialBasis_Chebyshev_sigma(ifs);
	        else if (rbasis_type == "RBLaguerre_log1p")
	                p_RadialBasis = new RadialBasis_Laguerre_log1p(ifs);
	        else if (rbasis_type == "RBLaguerre_log1p_lmp")
	                p_RadialBasis = new RadialBasis_Laguerre_log1p_lmp(ifs);
	        else if (rbasis_type == "RBLaguerre_log1p_pos")
	                p_RadialBasis = new RadialBasis_Laguerre_log1p_pos(ifs);
	        else if (rbasis_type == "RBLaguerre_log1p_pos_lmp")
	                p_RadialBasis = new RadialBasis_Laguerre_log1p_pos_lmp(ifs);
	        else if (rbasis_type == "RBLaguerre_log1p_noenv")
	                p_RadialBasis = new RadialBasis_Laguerre_log1p_noenv(ifs);
	        else if (rbasis_type == "RBLaguerre_log1p_noenv_lmp")
	                p_RadialBasis = new RadialBasis_Laguerre_log1p_noenv_lmp(ifs);
	        else if (rbasis_type == "RBJacobi_sss")
	                p_RadialBasis = new RadialBasis_Jacobi_sss(ifs);
	        else if (rbasis_type == "RBJacobi_sss_lmp")
	                p_RadialBasis = new RadialBasis_Jacobi_sss_lmp(ifs);
	        else if (rbasis_type == "RBJacobi_sss_noweight")
	                p_RadialBasis = new RadialBasis_Jacobi_sss_noweight(ifs);
	        else if (rbasis_type == "RBJacobi_sss_noweight_lmp")
	                p_RadialBasis = new RadialBasis_Jacobi_sss_noweight_lmp(ifs);
	        else if (rbasis_type == "RBBessel")
	                p_RadialBasis = new RadialBasis_Bessel(ifs);
	        else if (rbasis_type == "RBBessel_sss")
	                p_RadialBasis = new RadialBasis_Bessel_sss(ifs);
        else if (rbasis_type == "RBBesselw")
                p_RadialBasis = new RadialBasis_Besselw(ifs);
        else if (rbasis_type == "RBBessel_sssw")
                p_RadialBasis = new RadialBasis_Bessel_sssw(ifs);
        else if (rbasis_type == "RBChebyshev_Tri")
                p_RadialBasis = new RadialBasis_Chebyshev_Tri(ifs);
	else if (rbasis_type == "RBShapeev")
		p_RadialBasis = new RadialBasis_Shapeev(ifs);
	else if (rbasis_type == "RBTaylor")
		p_RadialBasis = new RadialBasis_Taylor(ifs);
		else
			ERROR("Wrong radial basis type");

    if(p_RadialBasis->angular_max_dist != p_RadialBasis->max_dist) {
        if(!is_sh_potential_ || (rbasis_type!="RBChebyshev_sss" && rbasis_type!="RBChebyshev_sss_asym" && rbasis_type!="RBLaguerre_log1p"))
            ERROR("angular_max_dist currently supports SUS2-SH RBChebyshev_sss, RBChebyshev_sss_asym and RBLaguerre_log1p only");
    }
	if (p_RadialBasis->radial_cutoff_type != "legacy") {
		if (!is_sh_potential_)
			ERROR("radial_cutoff_type is supported only by SUS2-SH models");
		if (!SupportsSelectableRadialCutoff(rbasis_type))
			ERROR("radial_cutoff_type=polynomial is not implemented for radial basis type "
			      + rbasis_type);
	}

	// We do not need double scaling
	if (p_RadialBasis->scaling != 1.0) {
		scaling *= p_RadialBasis->scaling;
		p_RadialBasis->scaling = 1.0;
	}


	ifs >> tmpstr;
	if (tmpstr != "radial_funcs_count")
		ERROR("Error reading .sus2 file");
	ifs.ignore(2);
		ifs >> radial_func_count;
	mu_to_K.resize(radial_func_count);
	mu_to_sigma.resize(radial_func_count);
	for (int n = 0; n < radial_func_count;n++)
	{
		mu_to_sigma[n] = n / L;
	}
	if (scaling_map=="K")
	{
		if (L <= 0 || radial_func_count % L != 0)
			ERROR("scaling_map = K requires radial_funcs_count to be divisible by the number of L channels");
		K_ = radial_func_count / L;
	
	for (int n = 0; n < radial_func_count;n++)
	{
		mu_to_K[n] = n / L;
	}
	}
	else if (scaling_map=="L")
	{
		K_ = L;
		for (int n = 0; n < radial_func_count;n++)
	{
		mu_to_K[n] = n % L;
	}

	}
	else if (scaling_map=="pair")
	{
		K_ = 1;
		std::fill(mu_to_K.begin(), mu_to_K.end(), 0);
	}
	else if (scaling_map=="LK")
	{
		K_ = radial_func_count;
		for (int n = 0; n < radial_func_count;n++)
	{
		mu_to_K[n] = n;
	}

	}
	else 
	{
		ERROR("Wrong scaling map");
	}

	if (is_sh_potential_)
	{
		if (scaling_map != "K" && scaling_map != "L" && scaling_map != "LK" && scaling_map != "pair")
			ERROR("SUS2-SH scaling_map should be K, L, LK, or pair");
		if (sh_l_max_ < 0 || sh_l_max_ > 4)
			ERROR("SUS2-SH runtime currently supports sh_l_max in [0,4]");
		if (sh_k_max_ <= 0)
			ERROR("SUS2-SH requires positive sh_k_max");
		if (L != sh_l_max_ + 1)
			ERROR("SUS2-SH L header is inconsistent with sh_l_max");
		if (radial_func_count != sh_k_max_ * L)
			ERROR("SUS2-SH radial_funcs_count must equal sh_k_max * (sh_l_max + 1)");
		if (sh_body_order_ < 2 || sh_body_order_ > 6)
			ERROR("SUS2-SH sh_body_order should be in [2,6]");
		if (sh_parity_ != "even")
			ERROR("SUS2-SH currently supports even parity only");
		if (sh_body_l_max_.size() < 7)
			sh_body_l_max_.assign(7, sh_l_max_);
		for (int body = 2; body <= sh_body_order_; ++body)
			if (sh_body_l_max_[body] < 0 || sh_body_l_max_[body] > sh_l_max_)
				ERROR("SUS2-SH sh_body_l_max entry is out of range");
	}



	ConfigureScalingInitialization(scaling_elements_, scaling_init_mode_);

	//Radial coeffs initialization
	int pairs_count = species_count*species_count;           //number of species pairs

	char foo = ' ';
	int foo_int = 0;

	regression_coeffs.resize(species_count +2*pairs_count* K_ +radial_func_count*(p_RadialBasis->rb_size + species_count));

	inited = true;
        
        ifs >> tmpstr;
        if (tmpstr != "shift_coeffs")
        {

                for (int i = 0; i <species_count; i++)
                regression_coeffs[i] = -1.0;

                }
        else
        {has_shift_coeffs = true;
		ifs.ignore(4);

                for (int i = 0; i < species_count; i++){
                        ifs >> regression_coeffs[i] >> foo;}
                        ifs >> tmpstr; }
    
        
//	ifs >> tmpstr;
        if (tmpstr != "scal_coeffs")
        {
           InitializeDefaultScalingCoeffs();
                }
        else
        {has_scal_coeffs = true;
		ifs.ignore(4);
                
                for (int i = 0; i < 2*pairs_count* K_; i++){
                        ifs >> regression_coeffs[species_count+i] >> foo;}
                        ifs >> tmpstr; }
                
	if (tmpstr == "radial_coeffs")
	{
		has_radial_coeffs = true;

		for (int s1 = 0; s1 < 1; s1++)
			for (int s2 = 0; s2 < 1; s2++)
			{
				ifs >> foo_int >> foo >> foo_int;

				double t;

				for (int i = 0; i < radial_func_count; i++)
				{
					ifs >> foo;
					for (int j = 0; j < p_RadialBasis->rb_size + species_count ; j++)
					{
						ifs >> t >> foo;
						regression_coeffs[species_count+2*pairs_count* K_ +i*(p_RadialBasis->rb_size + species_count) + j] = t;

					}

				}

			}

		ifs >> tmpstr;

	}
	else
	{
		//cout << "Radial coeffs not found, initializing defaults" << endl;
		inited = false;
		has_radial_coeffs = false;

		regression_coeffs.resize(species_count+2*species_count*species_count* K_ +radial_func_count*(p_RadialBasis->rb_size + species_count));


		for (pairs_count = 0; pairs_count < 1; pairs_count++)
			for (int i = 0; i < radial_func_count; i++)
			{

				for (int j = 0; j < p_RadialBasis->rb_size + species_count; j++)
				{	regression_coeffs[species_count+2*species_count*species_count* K_ +pairs_count*radial_func_count*(p_RadialBasis->rb_size + species_count) +
					i*(p_RadialBasis->rb_size + species_count) + j] = 1e-2;
	                                        if (j >= p_RadialBasis->rb_size) {regression_coeffs[species_count+2*species_count*species_count* K_ +pairs_count*radial_func_count*(p_RadialBasis->rb_size + species_count) +
	                                        i*(p_RadialBasis->rb_size + species_count) + j] = 2.0; }
                                }             
			//	regression_coeffs[pairs_count*radial_func_count*(p_RadialBasis->rb_size) +
			//		i*(p_RadialBasis->rb_size) + min(i, p_RadialBasis->rb_size)] = 1e-3;


			}
	}

	if (tmpstr != "alpha_moments_count")
		ERROR("Error reading .sus2 file");
	ifs.ignore(2);
	ifs >> alpha_moments_count;
	if (ifs.fail())
		ERROR("Error reading .sus2 file");

	ifs >> tmpstr;
	if (tmpstr != "alpha_index_basic_count")
		ERROR("Error reading .sus2 file");
	ifs.ignore(2);
	ifs >> alpha_index_basic_count;
	if (ifs.fail())
		ERROR("Error reading .sus2 file");

	ifs >> tmpstr;
	if (tmpstr != "alpha_index_basic")
		ERROR("Error reading .sus2 file");
	ifs.ignore(4);

	alpha_index_basic = new int[alpha_index_basic_count][4];
	alpha_index_basic_.comp0.resize(alpha_index_basic_count);
	alpha_index_basic_.comp1.resize(alpha_index_basic_count);
	alpha_index_basic_.comp2.resize(alpha_index_basic_count);
	alpha_index_basic_.comp3.resize(alpha_index_basic_count);
	if (alpha_index_basic == nullptr)
		ERROR("Memory allocation error");

	int radial_func_max = -1;
	for (int i = 0; i < alpha_index_basic_count; i++)
	{
		char tmpch;
		ifs.ignore(1000, '{');
		if (is_sh_potential_) {
			int k = 0, l = 0, m = 0;
			ifs >> k >> tmpch >> l >> tmpch >> m;
			if (k < 0 || k >= sh_k_max_ || l < 0 || l > sh_l_max_ || std::abs(m) > l)
				ERROR("Invalid SUS2-SH alpha_index_basic entry");
			alpha_index_basic[i][0] = k * L + l;
			alpha_index_basic[i][1] = l;
			alpha_index_basic[i][2] = m;
			alpha_index_basic[i][3] = 0;
		} else {
			ifs >> alpha_index_basic[i][0]  >> tmpch >> alpha_index_basic[i][1] >> tmpch >> alpha_index_basic[i][2] >> tmpch >> alpha_index_basic[i][3];
		}
		alpha_index_basic_.comp0[i]=alpha_index_basic[i][0];
		alpha_index_basic_.comp1[i]=alpha_index_basic[i][1];
		alpha_index_basic_.comp2[i]=alpha_index_basic[i][2];
		alpha_index_basic_.comp3[i]=alpha_index_basic[i][3];
		if (ifs.fail())
			ERROR("Error reading .sus2 file");

		if (alpha_index_basic[i][0]>radial_func_max)
			radial_func_max = alpha_index_basic[i][0];
	}
	

	//cout << radial_func_count << endl;

	if (!is_sh_potential_ && radial_func_max!=radial_func_count-1)
		ERROR("Wrong number of radial functions specified");
	if (is_sh_potential_ && radial_func_max >= radial_func_count)
		ERROR("SUS2-SH alpha_index_basic references an out-of-range radial function");

	ifs.ignore(1000, '\n');

	ifs >> tmpstr;
	if (tmpstr != "alpha_index_times_count")
		ERROR("Error reading .sus2 file");
	ifs.ignore(2);
	ifs >> alpha_index_times_count;
	if (ifs.fail())
		ERROR("Error reading .sus2 file");

	ifs >> tmpstr;
	if (tmpstr != "alpha_index_times")
		ERROR("Error reading .sus2 file");
	ifs.ignore(4);

	alpha_index_times = new int[alpha_index_times_count][4];
	alpha_index_times_.comp0.resize(alpha_index_times_count);
	alpha_index_times_.comp1.resize(alpha_index_times_count);
	alpha_index_times_.comp2.resize(alpha_index_times_count);
	alpha_index_times_.comp3.resize(alpha_index_times_count);
	if (alpha_index_times == nullptr)
		ERROR("Memory allocation error");

	for (int i = 0; i < alpha_index_times_count; i++)
	{
		char tmpch;
		ifs.ignore(1000, '{');
		ifs >> alpha_index_times[i][0] >> tmpch >> alpha_index_times[i][1] >> tmpch >> alpha_index_times[i][2] >> tmpch >> alpha_index_times[i][3];
		alpha_index_times_.comp0[i]=alpha_index_times[i][0];
		alpha_index_times_.comp1[i]=alpha_index_times[i][1];
		alpha_index_times_.comp2[i]=alpha_index_times[i][2];
		alpha_index_times_.comp3[i]=alpha_index_times[i][3];
		if (ifs.fail())
			ERROR("Error reading .sus2 file");
	}

	ifs.ignore(1000, '\n');

	ifs >> tmpstr;
	if (is_sh_potential_ && tmpstr == "sh_product_count")
		ReadSHProductGraph(ifs, tmpstr);
	if (tmpstr != "alpha_scalar_moments")
		ERROR("Error reading .sus2 file");
	ifs.ignore(2);
	ifs >> alpha_scalar_moments;
	if (alpha_scalar_moments < 0)
		ERROR("Error reading .sus2 file");

	alpha_moment_mapping = new int[alpha_scalar_moments];
	if (alpha_moment_mapping == nullptr)
		ERROR("Memory allocation error");

	ifs >> tmpstr;
	if (tmpstr != "alpha_moment_mapping")
		ERROR("Error reading .sus2 file");
	ifs.ignore(4);
		for (int i = 0; i < alpha_scalar_moments; i++)
		{
			char tmpch = ' ';
			ifs >> alpha_moment_mapping[i] >> tmpch;
			if (ifs.fail())
				ERROR("Error reading .sus2 file");
		}
		if (is_sh_potential_) {
			for (int i = 0; i < alpha_scalar_moments; ++i) {
				const int node = alpha_moment_mapping[i];
				if (node < 0 || node >= alpha_moments_count)
					ERROR("SUS2-SH alpha_moment_mapping index out of range");
			}
		}
		ifs.ignore(1000, '\n');

	alpha_count = alpha_scalar_moments + 1;


	//Reading linear coeffs
	ifs >> tmpstr;
	if (is_sh_potential_ && tmpstr == "sh_scalar_info_count") {
		int sh_scalar_info_count = 0;
		ifs.ignore(2);
		ifs >> sh_scalar_info_count;
		if (sh_scalar_info_count != alpha_scalar_moments)
			ERROR("SUS2-SH sh_scalar_info_count should match alpha_scalar_moments");
		ifs >> tmpstr;
		if (tmpstr != "sh_scalar_info")
			ERROR("Cannot read SUS2-SH scalar metadata");
		ifs.ignore(4);
		sh_scalar_info_.resize(sh_scalar_info_count);
		for (int i = 0; i < sh_scalar_info_count; ++i) {
			char tmpch = ' ';
			ifs.ignore(1000, '{');
			SHScalarInfo& info = sh_scalar_info_[i];
			ifs >> info.body_order >> tmpch
			    >> info.q[0] >> tmpch
			    >> info.q[1] >> tmpch
			    >> info.q[2] >> tmpch
			    >> info.q[3] >> tmpch
			    >> info.q[4] >> tmpch
			    >> info.intermediate_l;
			if (ifs.fail())
				ERROR("Error reading SUS2-SH scalar metadata");
		}
		ifs.ignore(1000, '\n');
		has_sh_scalar_info_ = true;
		ifs >> tmpstr;
	}
	if (is_sh_potential_ && tmpstr == "outer_k_rank1_enabled") {
		std::string bool_token;
		ifs.ignore(2);
		ifs >> bool_token;
		outer_k_rank1_enabled_ = ReadBoolToken(bool_token);
		if (!outer_k_rank1_enabled_)
			ERROR("SUS2-SH disabled outer_k_rank1_enabled metadata should be omitted");

		ifs >> tmpstr;
		if (tmpstr == "outer_k_rank") {
			ifs.ignore(2);
			ifs >> outer_k_rank_;
			ifs >> tmpstr;
		} else {
			// Models written by the original rank-1 prototype did not carry an
			// explicit rank field.
			outer_k_rank_ = 1;
		}
		// The optional modes follow the explicit rank (or the legacy implicit
		// rank-1 marker) and precede all primitive/weight metadata.
		if (tmpstr == "outer_channel_mode") {
			ifs.ignore(2);
			ifs >> outer_channel_mode_;
			ifs >> tmpstr;
		}
		if (tmpstr == "outer_channel_block_size") {
            if (!grouped_v19 && !adaptive_mix_v113) ERROR("Grouped metadata requires version 1.9.0");
            ifs.ignore(2);ifs >> outer_channel_block_size_;ifs >> tmpstr;
        }
        if (tmpstr == "outer_radial_mode") {
			ifs.ignore(2);
			ifs >> outer_radial_mode_;
			ifs >> tmpstr;
		}
		if (tmpstr == "readout_mode") {
			ifs.ignore(2);
			ifs >> readout_mode_;
			readout_mode_seen = true;
			ifs >> tmpstr;
		}
		if (tmpstr == "adaptive_radial_projection") {
			ifs.ignore(2);
			ifs >> adaptive_radial_projection_;
			if (!adaptive_mix_v113 && (adaptive_radial_projection_ == "shared-o") != shared_o_v110)
				ERROR("shared-o projection requires model format 1.10.0 and vice versa");
			projection_seen = true;
			ifs >> tmpstr;
		}
		if (tmpstr == "adaptive_radial_amplitude_mode") {
			ifs.ignore(2);
			ifs >> adaptive_radial_amplitude_mode_;
			amplitude_mode_seen = true;
			ifs >> tmpstr;
		}
		if (tmpstr == "adaptive_radial_shared_n_rank") {
			ifs.ignore(2);
			ifs >> adaptive_radial_shared_n_rank_;
			latent_rank_seen = true;
			if (ifs.fail() || adaptive_radial_shared_n_rank_ < 1
			    || adaptive_radial_shared_n_rank_ > p_RadialBasis->rb_size
			    || (!AdaptiveRadialSharedN() && adaptive_radial_shared_n_rank_ != 1))
				ERROR("Invalid adaptive radial shared-n rank in model");
			ifs >> tmpstr;
		}
		if (tmpstr == "adaptive_radial_activation") {
			ifs.ignore(2);
			ifs >> adaptive_radial_activation_;
			activation_seen = true;
			if (adaptive_radial_activation_ != "none" && adaptive_radial_activation_ != "tanh")
				ERROR("Invalid adaptive radial activation in model");
			ifs >> tmpstr;
		}
		if (tmpstr == "tensor_message_lmax") {
			ifs.ignore(2);
			ifs >> tensor_message_lmax_;
			tensor_lmax_seen = true;
			if (ifs.fail() || tensor_message_lmax_ < (adaptive_v15 ? 0 : 1) || tensor_message_lmax_ > 2
			    || tensor_message_lmax_ > sh_l_max_)
				ERROR("SUS2-SH tensor_message_lmax must be 0/1/2 (0 requires v1.5) and not exceed sh_l_max");
			ifs >> tmpstr;
		}
		if (tmpstr == "joint_readout_enabled") {
			if (!joint_v16 || !OuterUsesAdaptiveRadialCoefficients())
				ERROR("SUS2-SH joint readout requires version 1.6.0 and adaptive radial coefficients");
			joint_enabled_seen = true;
			const std::streampos enable_start = ifs.tellg();
			std::string equals, enabled;
			ifs >> equals >> enabled;
			if (equals != "=" || (enabled != "true" && enabled != "false"))
				ERROR("Invalid joint readout enable field");
			if (enabled == "false") {
				if (!adaptive_v17 || joint_fields.size() != 1)
					ERROR("Disabled joint readout requires v1.7 and no joint graph fields");
			} else {
				ifs.seekg(enable_start);
				ReadJointReadoutSection(ifs, joint_readout_graph_, joint_readout_coeffs_,
					joint_readout_optimizer_scales_, species_count, UsesSpeciesReadout(),
					sh_l_max_, sh_body_order_, sh_body_l_max_);
				joint_readout_enabled_ = true;
			}
			ifs >> tmpstr;
		}
		if (outer_channel_mode_ != "cross-channel" && outer_channel_mode_ != "same-channel" && outer_channel_mode_ != "grouped-cross")
			ERROR("SUS2-SH outer_channel_mode should be cross-channel or same-channel");
		if (outer_radial_mode_ != "legacy-plus-mixer"
		    && outer_radial_mode_ != "pure-matrix"
		    && outer_radial_mode_ != "adaptive-coefficients"
		    && !EffectUsesMixBasis())
			ERROR("SUS2-SH outer_radial_mode should be legacy-plus-mixer, pure-matrix, adaptive-coefficients, or effect-mix-basis");
		if (readout_mode_ != "shared" && readout_mode_ != "species")
			ERROR("SUS2-SH readout_mode should be shared or species");
		if (outer_radial_mode_ == "pure-matrix"
		    && outer_channel_mode_ != "same-channel")
			ERROR("SUS2-SH pure-matrix outer requires same-channel outer mode");
		if (outer_k_rank_ <= 0
		    || (!OuterUsesPureRadialMatrix()
		        && !OuterUsesAdaptiveRadialCoefficients()
		        && outer_channel_mode_!="grouped-cross" && outer_k_rank_ > sh_k_max_))
			ERROR("SUS2-SH outer K-rank must be positive; only same-channel radial modes allow rank above sh_k_max");
		if (AdaptiveUsesMixBasis() != adaptive_mix_v113 || EffectUsesMixBasis() != (effect_mix_v112 || adaptive_mix_v113))
			ERROR("Effect mix-basis outer mode and model version 1.12.0 must occur together");
		if (readout_mode_ == "species" && !OuterUsesAdaptiveRadialCoefficients() && !legacy_v18)
			ERROR("Legacy species readout requires model version 1.8.0");
		if (outer_k_rank_ > std::numeric_limits<int>::max()
			/ ((sh_l_max_ + 1) * (sh_l_max_ + 1)) / (WBNCross() ? 2 : 1))
			ERROR("SUS2-SH outer primitive count exceeds supported index range");
		if (tmpstr != "outer_k_rank1_basic_begin")
			ERROR("SUS2-SH outer K-rank metadata is missing outer_k_rank1_basic_begin");
		ifs.ignore(2);
		ifs >> outer_k_rank1_basic_begin_;

		ifs >> tmpstr;
		if (tmpstr != "outer_k_rank1_basic_count")
			ERROR("SUS2-SH outer K-rank1 metadata is missing outer_k_rank1_basic_count");
		ifs.ignore(2);
		ifs >> outer_k_rank1_basic_count_;

		ifs >> tmpstr;
		if (tmpstr != "outer_k_rank1_product_begin")
			ERROR("SUS2-SH outer K-rank1 metadata is missing outer_k_rank1_product_begin");
		ifs.ignore(2);
		ifs >> outer_k_rank1_product_begin_;

		ifs >> tmpstr;
		if (tmpstr != "outer_k_rank1_weight_count")
			ERROR("SUS2-SH outer K-rank1 metadata is missing outer_k_rank1_weight_count");
		ifs.ignore(2);
		int outer_weight_count = 0;
		ifs >> outer_weight_count;
		if (outer_weight_count != OuterKRank1WeightCount())
			ERROR("SUS2-SH outer K-rank1 weight count is inconsistent");

		ifs >> tmpstr;
		if (tmpstr != "outer_k_rank1_weights")
			ERROR("SUS2-SH outer K-rank1 metadata is missing outer_k_rank1_weights");
		ReadDoubleList(ifs, outer_k_rank1_weights_, outer_weight_count);
		if (OuterUsesPureRadialMatrix() || OuterUsesAdaptiveRadialCoefficients()) {
			char closing_brace = '\0';
			if (!(ifs >> closing_brace) || closing_brace != '}')
				ERROR("SUS2-SH direct-radial outer weights must be an empty list");
		}
		ifs.ignore(1000, '\n');
		ifs >> tmpstr;

		const int expected_basic_count =
			OuterGraphChannels() * (sh_l_max_ + 1) * (sh_l_max_ + 1);
		if (outer_k_rank1_basic_count_ != expected_basic_count)
			ERROR("SUS2-SH outer K-rank contracted primitive count is inconsistent");
		if (outer_k_rank1_basic_begin_ < alpha_index_basic_count
		    || outer_k_rank1_basic_begin_ > alpha_moments_count
		    || outer_k_rank1_basic_count_
		       > alpha_moments_count - outer_k_rank1_basic_begin_)
			ERROR("SUS2-SH outer K-rank1 contracted primitive range is invalid");
		if (outer_k_rank1_product_begin_ < 0
		    || outer_k_rank1_product_begin_ > static_cast<int>(sh_products_.size()))
			ERROR("SUS2-SH outer K-rank1 product range is invalid");
	}
	if (legacy_v18 && !OuterKRankEnabled()
	    && (tmpstr == "readout_mode" || tmpstr == "outer_channel_mode")) {
		// Native Save writes readout first; the PT exporter writes outer modes
		// first. Both existing layouts carry the same three explicit fields.
		const bool readout_first = tmpstr == "readout_mode";
		if (readout_first) {
			ifs.ignore(2); ifs >> readout_mode_; readout_mode_seen = true; ifs >> tmpstr;
		}
		if (tmpstr != "outer_channel_mode") ERROR("Legacy readout metadata order is invalid");
		ifs.ignore(2); ifs >> outer_channel_mode_; ifs >> tmpstr;
        if (tmpstr=="outer_channel_block_size") {
            ifs.ignore(2);ifs >> outer_channel_block_size_;ifs >> tmpstr;
        }
		if (tmpstr != "outer_radial_mode") ERROR("Legacy radial metadata order is invalid");
		ifs.ignore(2); ifs >> outer_radial_mode_; ifs >> tmpstr;
		if (!readout_first) {
			if (tmpstr != "readout_mode") ERROR("Legacy readout metadata order is invalid");
			ifs.ignore(2); ifs >> readout_mode_; readout_mode_seen = true; ifs >> tmpstr;
		}
	}
	if (is_sh_potential_ && tmpstr == "two_layer_gate_k_rank") {
		ifs.ignore(2);
		ifs >> two_layer_gate_k_rank_;
		if (two_layer_gate_k_rank_ <= 0
		    || (!EffectUsesMixBasis() && two_layer_gate_k_rank_ > sh_k_max_))
			ERROR("SUS2-SH gate K-rank should be positive and at most sh_k_max for legacy radial layouts");
		CheckedIntProduct(two_layer_gate_k_rank_, (sh_l_max_ + 1) * (sh_l_max_ + 1),
			"SUS2-SH gate primitive count");
		if (!OuterKRankEnabled())
			ERROR("SUS2-SH gate K-rank currently requires outer K-rank metadata");

		ifs >> tmpstr;
		if (tmpstr != "two_layer_gate_k_rank_basic_begin")
			ERROR("SUS2-SH gate K-rank metadata is missing its basic begin");
		ifs.ignore(2);
		ifs >> two_layer_gate_k_rank_basic_begin_;

		ifs >> tmpstr;
		if (tmpstr != "two_layer_gate_k_rank_basic_count")
			ERROR("SUS2-SH gate K-rank metadata is missing its basic count");
		ifs.ignore(2);
		ifs >> two_layer_gate_k_rank_basic_count_;

		ifs >> tmpstr;
		if (tmpstr != "two_layer_gate_k_rank_product_begin")
			ERROR("SUS2-SH gate K-rank metadata is missing its product begin");
		ifs.ignore(2);
		ifs >> two_layer_gate_k_rank_product_begin_;

		ifs >> tmpstr;
		if (tmpstr != "two_layer_gate_k_rank_product_end")
			ERROR("SUS2-SH gate K-rank metadata is missing its product end");
		ifs.ignore(2);
		ifs >> two_layer_gate_k_rank_product_end_;

		ifs >> tmpstr;
		if (tmpstr != "two_layer_gate_k_rank_weight_count")
			ERROR("SUS2-SH gate K-rank metadata is missing its weight count");
		ifs.ignore(2);
		int gate_k_weight_count = 0;
		ifs >> gate_k_weight_count;
		if (gate_k_weight_count != TwoLayerGateKRankWeightCount())
			ERROR("SUS2-SH gate K-rank weight count is inconsistent");

		ifs >> tmpstr;
		if (tmpstr != "two_layer_gate_k_rank_weights")
			ERROR("SUS2-SH gate K-rank metadata is missing its weights");
		ReadDoubleList(ifs, two_layer_gate_k_rank_weights_, gate_k_weight_count);
		if (EffectUsesMixBasis()) {
			char closing_brace = '\0';
			if (!(ifs >> closing_brace) || closing_brace != '}')
				ERROR("Effect mix-basis gate rank weights must be an empty list");
		}
		ifs.ignore(1000, '\n');
		ifs >> tmpstr;

		const int expected_gate_basic_count =
			two_layer_gate_k_rank_ * (sh_l_max_ + 1) * (sh_l_max_ + 1);
		if (two_layer_gate_k_rank_basic_count_ != expected_gate_basic_count)
			ERROR("SUS2-SH gate K-rank primitive count is inconsistent");
		if (two_layer_gate_k_rank_basic_begin_ != alpha_index_basic_count
		    || two_layer_gate_k_rank_basic_begin_ > outer_k_rank1_basic_begin_
		    || two_layer_gate_k_rank_basic_count_
		       > outer_k_rank1_basic_begin_ - two_layer_gate_k_rank_basic_begin_)
			ERROR("SUS2-SH gate K-rank primitive range is invalid");
		if (two_layer_gate_k_rank_product_begin_ != 0
		    || two_layer_gate_k_rank_product_begin_
		       > two_layer_gate_k_rank_product_end_
		    || two_layer_gate_k_rank_product_end_
		       != outer_k_rank1_product_begin_)
			ERROR("SUS2-SH gate K-rank product range is invalid");
	}
	if (is_sh_potential_ && sh_body_order_ > 2 && sh_products_.empty() && alpha_scalar_moments > 0)
		ERROR("SUS2-SH model has scalar moments but no sh_products graph");
	if (is_sh_potential_) {
		ValidateSHProductGraphDefinitions();
		BuildSHProductProgram();
	}

	if (is_sh_potential_ && tmpstr == "two_layer_gate_enabled") {
		std::string bool_token;
		ifs.ignore(2);
		ifs >> bool_token;
		two_layer_gate_enabled_ = ReadBoolToken(bool_token);

		ifs >> tmpstr;
			if (tmpstr != "two_layer_gate_mode")
				ERROR("SUS2-SH legacy two-layer gate models are not compatible with mu-body-order gate mode");
			ifs.ignore(2);
			std::string loaded_gate_mode;
			ifs >> loaded_gate_mode;
			SetTwoLayerGateMode(loaded_gate_mode);

		ifs >> tmpstr;
		if (tmpstr != "two_layer_gate_body_order_max")
			ERROR("SUS2-SH two-layer gate is missing two_layer_gate_body_order_max");
		ifs.ignore(2);
		ifs >> two_layer_gate_body_order_max_;

		ifs >> tmpstr;
		if (tmpstr != "two_layer_gate_include_one_body")
			ERROR("SUS2-SH two-layer gate is missing two_layer_gate_include_one_body");
		ifs.ignore(2);
			ifs >> bool_token;
			two_layer_gate_include_one_body_ = ReadBoolToken(bool_token);

			ifs >> tmpstr;
				if (tmpstr == "two_layer_gate_site_mode") {
					ifs.ignore(2);
					ifs >> two_layer_gate_site_mode_;
					if (two_layer_gate_site_mode_ != "neighbor")
						ERROR("SUS2-SH two-layer gate has an unknown site mode: " + two_layer_gate_site_mode_);
					ifs >> tmpstr;
				} else {
					two_layer_gate_site_mode_ = "neighbor";
			}
			if (tmpstr == "two_layer_gate_factor_pruning") {
				ifs.ignore(2);
				std::string loaded_gate_factor_pruning;
				ifs >> loaded_gate_factor_pruning;
				SetTwoLayerGateFactorPruning(loaded_gate_factor_pruning);
				ifs >> tmpstr;
			} else {
				two_layer_gate_factor_pruning_.clear();
			}
			if (tmpstr == "two_layer_residual_enabled") {
				ifs.ignore(2);
			ifs >> bool_token;
			two_layer_residual_enabled_ = ReadBoolToken(bool_token);
			if (two_layer_residual_enabled_)
				ERROR("SUS2-SH residual two-layer mode is not supported by mu-body-order gate models");
			ifs >> tmpstr;
			}
			if (tmpstr == "two_layer_gate_scale_mode") {
				ifs.ignore(2);
				ifs >> two_layer_gate_scale_mode_;
				if (two_layer_gate_scale_mode_ != "additive-node"
				    && two_layer_gate_scale_mode_ != "legacy")
					ERROR("SUS2-SH release gate supports two_layer_gate_scale_mode = additive-node");
				two_layer_gate_scale_mode_ = "additive-node";
				ifs >> tmpstr;
			}
		if (tmpstr == "two_layer_gate_bias") {
			ERROR("SUS2-SH mu-body-order gate models do not use two_layer_gate_bias");
		}
		if (tmpstr == "two_layer_gate_tanh_amplitude") {
			ifs.ignore(2);
			ifs >> two_layer_gate_tanh_amplitude_;
			if (!std::isfinite(two_layer_gate_tanh_amplitude_)
			    || two_layer_gate_tanh_amplitude_ < 0.0
			    || two_layer_gate_tanh_amplitude_ > 1.0)
				ERROR("SUS2-SH two_layer_gate_tanh_amplitude should be finite and in [0, 1]");
			ifs >> tmpstr;
		}
		if (tmpstr == "two_layer_gate_radial_mode") {
			std::string radial_mode;
			ifs.ignore(2);
				ifs >> radial_mode;
				if (radial_mode == "shared-radial") {
					two_layer_gate_shared_radial_ = true;
				} else if (radial_mode == "base-radial" || radial_mode == "legacy") {
					two_layer_gate_shared_radial_ = false;
				} else {
					ERROR("SUS2-SH two-layer gate has an unknown radial mode: " + radial_mode);
				}

				ifs >> tmpstr;
				const char* radial_count_field = EffectUsesMixBasis()
					? "effect_inner_mix_coeff_count" : "two_layer_gate_radial_coeff_count";
				if (tmpstr != radial_count_field)
					ERROR(std::string("SUS2-SH two-layer shared-radial gate is missing ") + radial_count_field);
				ifs.ignore(2);
				int gate_radial_count = 0;
				ifs >> gate_radial_count;
				const int expected_gate_radial_count = TwoLayerGateRadialCoeffCount();
				if (gate_radial_count != expected_gate_radial_count)
					ERROR("SUS2-SH two-layer shared-radial gate radial coefficient count is inconsistent");

				ifs >> tmpstr;
				const char* radial_coeff_field = EffectUsesMixBasis()
						? "effect_inner_mix_coeffs" : "two_layer_gate_radial_coeffs";
					if (tmpstr != radial_coeff_field)
						ERROR(std::string("SUS2-SH two-layer shared-radial gate is missing ") + radial_coeff_field);
					if (EffectUsesMixBasis())
						ReadDoubleListExact(ifs, two_layer_gate_radial_coeffs_, gate_radial_count, radial_coeff_field);
					else
						ReadDoubleList(ifs, two_layer_gate_radial_coeffs_, gate_radial_count);
					ifs.ignore(1000, '\n');
					ifs >> tmpstr;
				}
				if (tmpstr == "two_layer_gate_scaling_mode") {
					std::string scaling_mode;
					ifs.ignore(2);
					ifs >> scaling_mode;
					if (scaling_mode == "decoupled") {
						two_layer_gate_decoupled_scaling_ = true;
					} else if (scaling_mode == "shared-scaling"
					           || scaling_mode == "legacy") {
						two_layer_gate_decoupled_scaling_ = false;
					} else {
						ERROR("SUS2-SH two-layer gate has an unknown scaling mode: " + scaling_mode);
					}
					ifs >> tmpstr;
					if (two_layer_gate_decoupled_scaling_) {
						if (tmpstr != "two_layer_gate_scaling_coeff_count")
							ERROR("SUS2-SH decoupled two-layer gate is missing two_layer_gate_scaling_coeff_count");
						ifs.ignore(2);
						int gate_scaling_count = 0;
						ifs >> gate_scaling_count;
						const int expected_gate_scaling_count =
							TwoLayerGateScalingCoeffCount();
						if (gate_scaling_count != expected_gate_scaling_count)
							ERROR("SUS2-SH decoupled two-layer gate scaling coefficient count is inconsistent");
						ifs >> tmpstr;
						if (tmpstr != "two_layer_gate_scaling_coeffs")
							ERROR("SUS2-SH decoupled two-layer gate is missing two_layer_gate_scaling_coeffs");
						ReadDoubleList(ifs,
						               two_layer_gate_scaling_coeffs_,
						               gate_scaling_count);
						ifs.ignore(1000, '\n');
						ifs >> tmpstr;
					} else {
						two_layer_gate_scaling_coeffs_.clear();
					}
				} else {
					two_layer_gate_decoupled_scaling_ = false;
					two_layer_gate_scaling_coeffs_.clear();
				}
				if (tmpstr == "two_layer_gate_additive_coeff_count") {
					ifs.ignore(2);
					int gate_additive_count = 0;
					ifs >> gate_additive_count;
					const int expected_gate_additive_count =
						TwoLayerGateAdditiveCoeffCount();
					const int legacy_gate_additive_count = species_count;
					if (gate_additive_count != expected_gate_additive_count
					    && gate_additive_count != legacy_gate_additive_count)
						ERROR("SUS2-SH two-layer gate additive coefficient count is inconsistent");
					ifs >> tmpstr;
					if (tmpstr != "two_layer_gate_additive_coeffs")
						ERROR("SUS2-SH two-layer gate is missing two_layer_gate_additive_coeffs");
					std::vector<double> loaded_additive_coeffs;
					ReadDoubleList(ifs, loaded_additive_coeffs, gate_additive_count);
					if (gate_additive_count == expected_gate_additive_count) {
						two_layer_gate_additive_coeffs_.swap(loaded_additive_coeffs);
					} else {
						two_layer_gate_additive_coeffs_.assign(
							expected_gate_additive_count, 0.0);
						for (int type = 0; type < species_count; ++type)
							for (int mu = 0; mu < radial_func_count; ++mu)
								two_layer_gate_additive_coeffs_[
									type * radial_func_count + mu] =
									loaded_additive_coeffs[type];
					}
					ifs.ignore(1000, '\n');
					ifs >> tmpstr;
				} else {
					InitializeTwoLayerGateAdditiveCoeffs();
				}
				if (tmpstr == "two_layer_gate_type_coeff_count") {
					ifs.ignore(2);
					int gate_type_count = 0;
					ifs >> gate_type_count;
					const int expected_gate_type_count = TwoLayerGateTypeCoeffCount();
					const int legacy_gate_type_count = species_count;
					if (gate_type_count != expected_gate_type_count
					    && gate_type_count != legacy_gate_type_count)
						ERROR("SUS2-SH two-layer gate type coefficient count is inconsistent");
					ifs >> tmpstr;
					if (tmpstr != "two_layer_gate_type_coeffs")
						ERROR("SUS2-SH two-layer gate is missing two_layer_gate_type_coeffs");
					std::vector<double> loaded_gate_type_coeffs;
					ReadDoubleList(ifs, loaded_gate_type_coeffs, gate_type_count);
					if (gate_type_count == expected_gate_type_count) {
						two_layer_gate_type_coeffs_.swap(loaded_gate_type_coeffs);
					} else {
						two_layer_gate_type_coeffs_.assign(
							expected_gate_type_count, 0.0);
						for (int type = 0; type < species_count; ++type)
							for (int mu = 0; mu < radial_func_count; ++mu)
								two_layer_gate_type_coeffs_[
									type * radial_func_count + mu] =
									loaded_gate_type_coeffs[type];
					}
					ifs.ignore(1000, '\n');
					ifs >> tmpstr;
				} else {
					InitializeTwoLayerGateTypeCoeffsFromBase();
				}
				int explicit_gate_scalar_count = -1;
				if (tmpstr == "two_layer_gate_scalar_count") {
					if (!OuterUsesAdaptiveRadialCoefficients() && !EffectGateTanhProjection())
						ERROR("two_layer_gate_scalar_count requires adaptive or tanh-gate projection");
					ifs.ignore(2);
					ifs >> explicit_gate_scalar_count;
					if (explicit_gate_scalar_count <= 0)
						ERROR("SUS2-SH adaptive radial gate scalar count should be positive");
					ifs >> tmpstr;
				}
				if (tmpstr != "two_layer_gate_weight_count")
					ERROR("SUS2-SH two-layer gate is missing two_layer_gate_weight_count");
				ifs.ignore(2);
				int gate_weight_count = 0;
				ifs >> gate_weight_count;
				if (OuterUsesAdaptiveRadialCoefficients()) {
					if (gate_weight_count != 0)
						ERROR("SUS2-SH adaptive radial gate should not contain obsolete full-mu scalar weights");
					if (explicit_gate_scalar_count <= 0)
						ERROR("SUS2-SH adaptive radial gate is missing two_layer_gate_scalar_count");
				} else if (gate_weight_count <= 0) {
					ERROR("SUS2-SH two-layer gate should contain at least one scalar weight");
				}
				int gate_scalar_count =
					explicit_gate_scalar_count >= 0
						? explicit_gate_scalar_count : gate_weight_count;
				if (TwoLayerGateUsesFullScalarWeights() && !EffectGateTanhProjection()) {
					if (!OuterUsesAdaptiveRadialCoefficients()
					    && (radial_func_count <= 0
					        || gate_weight_count % radial_func_count != 0))
						ERROR("SUS2-SH full mu/scalar gate weight count is inconsistent");
					if (!OuterUsesAdaptiveRadialCoefficients())
						gate_scalar_count = gate_weight_count / radial_func_count;
				}

		ifs >> tmpstr;
		if (tmpstr != "two_layer_gate_scalar_indices")
			ERROR("SUS2-SH two-layer gate is missing two_layer_gate_scalar_indices");
		ReadIntList(ifs, two_layer_gate_scalar_indices_, gate_scalar_count);
		ifs.ignore(1000, '\n');
		if (OuterKRankEnabled() || TwoLayerGateKRankEnabled())
			for (int q = 0; q < gate_scalar_count; ++q)
				if (two_layer_gate_scalar_indices_[q] != q)
					ERROR("SUS2-SH separate gate graph requires canonical scalar ordinals");

		ifs >> tmpstr;
		if (OuterKRankEnabled() || TwoLayerGateKRankEnabled()) {
			if (tmpstr != "two_layer_gate_scalar_moment_indices")
				ERROR("SUS2-SH separate gate graph is missing explicit scalar moment indices");
			ReadIntList(ifs,
			            two_layer_gate_scalar_moment_indices_,
			            gate_scalar_count);
			ifs.ignore(1000, '\n');
			for (int moment : two_layer_gate_scalar_moment_indices_) {
				if (TwoLayerGateKRankEnabled()) {
					if (moment < two_layer_gate_k_rank_basic_begin_
					    || moment >= outer_k_rank1_basic_begin_)
						ERROR("SUS2-SH gate K-rank scalar moment must belong to the gate graph");
				} else if (moment < 0 || moment >= outer_k_rank1_basic_begin_) {
					ERROR("SUS2-SH gate scalar moment must belong to the preserved raw graph");
				}
			}

			ifs >> tmpstr;
			if (tmpstr != "two_layer_gate_scalar_body_orders")
				ERROR("SUS2-SH outer K-rank1 gate is missing explicit scalar body orders");
			ReadIntList(ifs,
			            two_layer_gate_scalar_body_orders_,
			            gate_scalar_count);
			ifs.ignore(1000, '\n');
			ifs >> tmpstr;
		}
		if (two_layer_gate_factor_pruning_.empty()) {
			if (OuterKRankEnabled() || TwoLayerGateKRankEnabled()) {
				// All ranked gate models written before explicit gate-pruning
				// metadata used q-total.  New same-k ranked gates are tagged.
				two_layer_gate_factor_pruning_ = "q-total";
			} else if (has_sh_scalar_info_) {
				two_layer_gate_factor_pruning_ =
					InferGateScalarFactorPruning(
						sh_scalar_info_,
						two_layer_gate_scalar_indices_,
						two_layer_gate_body_order_max_,
						sh_l_max_,
						sh_k_max_);
			} else {
				two_layer_gate_factor_pruning_ = "q-total";
			}
		}
		if (tmpstr != "two_layer_gate_weights")
			ERROR("SUS2-SH two-layer gate is missing two_layer_gate_weights");
		if (EffectGateTanhProjection()) {
			if (explicit_gate_scalar_count <= 0 || gate_weight_count != TwoLayerGateWeightCount())
				ERROR("tanh-gate weights must be Wdown[K,Q] followed by Wup[D,K]");
			ReadDoubleListExact(ifs, two_layer_gate_weights_, gate_weight_count, "two_layer_gate_weights");
			for (double value : two_layer_gate_weights_) if (!std::isfinite(value))
				ERROR("tanh-gate projection weights must be finite");
		} else ReadDoubleList(ifs, two_layer_gate_weights_, gate_weight_count);
		ifs.ignore(1000, '\n');

			if (!(ifs >> tmpstr))
				tmpstr = "";
			if (TwoLayerGateUsesBodyLinearCombo()) {
				if (tmpstr != "two_layer_gate_body_mix_weight_count")
					ERROR("SUS2-SH two-layer gate is missing two_layer_gate_body_mix_weight_count");
				ifs.ignore(2);
				int gate_body_mix_weight_count = 0;
				ifs >> gate_body_mix_weight_count;
				const int expected_gate_body_mix_weight_count =
					radial_func_count * (two_layer_gate_body_order_max_ - 1);
				if (gate_body_mix_weight_count != expected_gate_body_mix_weight_count)
					ERROR("SUS2-SH two-layer gate body mix weight count is inconsistent");

				ifs >> tmpstr;
				if (tmpstr != "two_layer_gate_body_mix_weights")
					ERROR("SUS2-SH two-layer gate is missing two_layer_gate_body_mix_weights");
				ReadDoubleList(ifs,
				               two_layer_gate_body_mix_weights_,
				               gate_body_mix_weight_count);
				ifs.ignore(1000, '\n');
				if (!(ifs >> tmpstr))
					tmpstr = "";
					} else {
						two_layer_gate_body_mix_weights_.clear();
						if (tmpstr == "two_layer_gate_body_mix_weight_count")
							ERROR("SUS2-SH mu-scalar-full gate models should not contain body mix weights");
					}
				if (tmpstr == "two_layer_gate_radial_mixing") {
					ifs.ignore(2);
					ifs >> two_layer_gate_radial_mixing_;
					if (two_layer_gate_radial_mixing_ != "full")
						ERROR("SUS2-SH two_layer_gate_radial_mixing should be full when present");
					if (two_layer_gate_edge_l1_enabled_ || multi_layer_gate_enabled_)
						ERROR("SUS2-SH two-layer gate radial mixing is not compatible with edge-L1 or multi-layer gate");
					if (OuterKRankUsesDirectRadial() || TwoLayerGateUsesDirectScale())
						ERROR("SUS2-SH two-layer gate radial mixing is not compatible with direct radial/gate shortcuts");
					ifs >> tmpstr;
					if (tmpstr != "two_layer_gate_radial_mixing_layout")
						ERROR("SUS2-SH legacy gate-rank radial mixer models are not compatible with the direct K-to-outer mixer; recreate or reinitialize the radial mixer");
					ifs.ignore(2);
					std::string mixing_layout;
					ifs >> mixing_layout;
					if (mixing_layout != "direct-k")
						ERROR("SUS2-SH two-layer gate radial mixing layout should be direct-k");
					ifs >> tmpstr;
					if (tmpstr != "two_layer_gate_radial_mixing_coeff_count")
						ERROR("SUS2-SH two-layer gate radial mixing is missing coefficient count metadata");
					ifs.ignore(2);
					int mixing_count = 0;
					ifs >> mixing_count;
					const int expected_mixing_count =
						TwoLayerGateRadialMixingCoeffCount();
					if (mixing_count != expected_mixing_count)
						ERROR("SUS2-SH two-layer gate radial mixing coefficient count is inconsistent");
					ifs >> tmpstr;
					if (tmpstr != "two_layer_gate_radial_mixing_coeffs")
						ERROR("SUS2-SH two-layer gate radial mixing is missing coefficients");
					if (EffectUsesMixBasis())
						ReadDoubleListExact(ifs, two_layer_gate_radial_mixing_coeffs_, mixing_count,
							"two_layer_gate_radial_mixing_coeffs");
					else
						ReadDoubleList(ifs, two_layer_gate_radial_mixing_coeffs_, mixing_count);
					ifs.ignore(1000, '\n');
					if (directional_version || !dpa_lab_.empty()) {
						auto read_line = [&](const char* name) {
							std::string line;
							if (!std::getline(ifs,line) || line.find('=') == std::string::npos ||
							    TrimCopy(line.substr(0,line.find('='))) != name)
								ERROR(std::string("Missing ordered field ") + name);
							return TrimCopy(line.substr(line.find('=') + 1));
						};
						if (directional_version) {
						auto read_positive = [&](const char* name) {
							const auto text = read_line(name);
							std::istringstream stream(text);
							int value;
							if (text.find_first_not_of("0123456789") != std::string::npos ||
							    !(stream >> value) || value <= 0)
								ERROR(std::string("Invalid positive integer ") + name);
							return value;
						};
						directional_gate_l_max_ = read_positive("directional_gate_l_max");
						if (DirectionalGateAzimuth() && directional_gate_l_max_ > 4)
							ERROR("Azimuth-resolved directional gate requires J <= 4");
						if (directional_gate_l_max_ > sh_l_max_)
							ERROR("directional_gate_l_max exceeds sh_l_max");
						if (channel_cross) {
							const auto text = read_line("directional_gate_limits");
							if (text.size() < 7 || text.front() != '{' || text.back() != '}' ||
							    std::count(text.begin(),text.end(),',') != 2)
								ERROR("Expected directional_gate_limits = {Jmax,Hmax,lambda_max}");
							const auto limits = sus2::directional::Limits::Parse(text.substr(1,text.size()-2));
							limits.CheckModel(sh_l_max_);
							if (limits.order() != directional_gate_l_max_)
								ERROR("directional_gate_limits and directional_gate_l_max disagree");
							directional_gate_limits_ = limits.text();
							directional_channel_width_ = limits.CrossWidth(two_layer_gate_k_rank_);
						}
						const int count = read_positive("directional_gate_weight_count");
						if (count != DirectionalGateWeightCount())
							ERROR("Invalid directional gate weight count");
						std::istringstream stream(read_line("directional_gate_weights"));
						char token;
						if (!(stream >> token) || token != '{') ERROR("Malformed directional gate weights");
						for (int i=0; i<count; ++i) {
							double value;
							if (!(stream >> value >> token) || !std::isfinite(value) ||
							    token != (i+1 == count ? '}' : ','))
								ERROR("Malformed directional gate weight list");
							directional_gate_weights_.push_back(value);
						}
						if (stream >> token) ERROR("Trailing data in directional gate weights");
                        }
                        if (!dpa_lab_.empty()) {
                            char token;
                            const int extra=AttentionLayout().count();
                            std::istringstream extension(read_line("sl_attention_weights"));
                            if (!(extension >> token) || token!='{') ERROR("Malformed attention weights");
                            for (int k=0;k<extra;++k) {
                                double value;
                                if (!(extension >> value >> token) || !std::isfinite(value)
                                    || token!=(k==extra-1 ? '}' : ','))
                                    ERROR("Wrong count or invalid value in attention weights");
                                directional_gate_weights_.push_back(value);
                            }
                            if (extension >> token) ERROR("Trailing data in attention weights");
                        }
					}
					if (!(ifs >> tmpstr))
						tmpstr = "";
				} else {
					two_layer_gate_radial_mixing_ = "none";
					two_layer_gate_radial_mixing_coeffs_.clear();
				}
				if (tmpstr == "adaptive_radial_amplitude_count") {
					if (!OuterUsesAdaptiveRadialCoefficients())
						ERROR("SUS2-SH found adaptive radial coefficients without adaptive outer mode");
					ifs.ignore(2);
					int amplitude_count = 0;
					ifs >> amplitude_count;
					if (amplitude_count != AdaptiveRadialAmplitudeCount())
						ERROR("SUS2-SH adaptive radial amplitude count is inconsistent");
					ifs >> tmpstr;
					if (tmpstr != "adaptive_radial_amplitudes")
						ERROR("SUS2-SH adaptive radial model is missing amplitudes");
					read_adaptive_list(adaptive_radial_amplitudes_, amplitude_count, "adaptive_radial_amplitudes");
					ifs.ignore(1000, '\n');
					if (!(ifs >> tmpstr))
						tmpstr = "";
					if (tmpstr != "adaptive_radial_weight_count")
						ERROR("SUS2-SH adaptive radial model is missing weight count");
					ifs.ignore(2);
					int weight_count = 0;
					ifs >> weight_count;
					const int expected_weight_count =
						AdaptiveRadialWeightCount();
					if (weight_count != expected_weight_count)
						ERROR("SUS2-SH adaptive radial weight count is inconsistent");
					ifs >> tmpstr;
					if (tmpstr != "adaptive_radial_weights")
						ERROR("SUS2-SH adaptive radial model is missing weights");
						read_adaptive_list(adaptive_radial_weights_, weight_count, "adaptive_radial_weights");
						ifs.ignore(1000, '\n');
						if (!(ifs >> tmpstr))
							tmpstr = "";
						if (tmpstr == "adaptive_radial_amplitude_optimizer_scales") {
							amplitude_scales_seen = true;
							read_adaptive_list(adaptive_radial_amplitude_optimizer_scales_,
							               amplitude_count, "adaptive_radial_amplitude_optimizer_scales");
							ifs.ignore(1000, '\n');
							if (!(ifs >> tmpstr))
								tmpstr = "";
						} else {
							adaptive_radial_amplitude_optimizer_scales_.assign(
								amplitude_count, 1.0);
						}
						if (tmpstr == "adaptive_radial_weight_optimizer_scales") {
							weight_scales_seen = true;
							read_adaptive_list(adaptive_radial_weight_optimizer_scales_,
							               TwoLayerGateScalarCount(), "adaptive_radial_weight_optimizer_scales");
							ifs.ignore(1000, '\n');
							if (!(ifs >> tmpstr))
								tmpstr = "";
							} else {
								adaptive_radial_weight_optimizer_scales_.assign(
									TwoLayerGateScalarCount(), 1.0);
							}
							if (tmpstr == "tensor_message_coeff_count") {
								if (!TensorMessageEnabled())
									ERROR("SUS2-SH found tensor message coefficients without tensor_message_lmax");
								if (model_file_version != "1.4.0" && !adaptive_v15)
									ERROR("SUS2-SH tensor message coefficients require model version 1.4.0 or 1.5.0");
								ifs.ignore(2);
								int tensor_count = 0;
								ifs >> tensor_count;
								if (tensor_count != TensorMessageCoeffCount())
									ERROR("SUS2-SH tensor message coefficient count is inconsistent");
								ifs >> tmpstr;
								if (tmpstr != "tensor_message_coeffs")
									ERROR("SUS2-SH tensor message model is missing coefficients");
								ReadDoubleListExact(
									ifs,
									tensor_message_coeffs_,
									tensor_count,
									"tensor_message_coeffs");
								ifs.ignore(1000, '\n');
								if (!(ifs >> tmpstr))
									tmpstr = "";
								if (tmpstr == "tensor_message_optimizer_scales") {
									tensor_scales_seen = true;
									ReadDoubleListExact(
										ifs,
										tensor_message_optimizer_scales_,
										tensor_count,
										"tensor_message_optimizer_scales");
									ifs.ignore(1000, '\n');
									if (!(ifs >> tmpstr))
										tmpstr = "";
								} else {
									tensor_message_optimizer_scales_.assign(tensor_count, 1.0);
								}
								ValidateOuterModeConfiguration();
							} else if (TensorMessageEnabled()) {
								ERROR("SUS2-SH tensor message model is missing tensor_message_coeff_count");
							}
						} else if (OuterUsesAdaptiveRadialCoefficients()) {
							ERROR("SUS2-SH adaptive radial coefficient model is missing adaptive radial arrays");
						}
				if (tmpstr == "two_layer_gate_readout_include_constant") {
                    ifs.ignore(2);
                    ifs >> bool_token;
                    two_layer_gate_readout_include_constant_ = ReadBoolToken(bool_token);
                    ifs >> tmpstr;
                }
                if (tmpstr == "two_layer_gate_readout_enabled") {
				ifs.ignore(2);
				ifs >> bool_token;
				two_layer_gate_readout_enabled_ = ReadBoolToken(bool_token);
				if (!two_layer_gate_readout_enabled_)
					ERROR("SUS2-SH model should omit disabled two_layer_gate_readout_enabled");
				if (two_layer_residual_enabled_)
					ERROR("SUS2-SH gate readout is not compatible with residual mode");

				ifs >> tmpstr;
                if (tmpstr == "two_layer_gate_readout_include_constant") {
                    ifs.ignore(2);
                    ifs >> bool_token;
                    two_layer_gate_readout_include_constant_ = ReadBoolToken(bool_token);
                    ifs >> tmpstr;
                }
				if (tmpstr != "two_layer_gate_readout_coeff_count")
					ERROR("SUS2-SH gate readout is missing coefficient count metadata");
				ifs.ignore(2);
				int readout_count = 0;
				ifs >> readout_count;
				if (readout_count != TwoLayerGateReadoutCoeffCount())
					ERROR("SUS2-SH gate readout coefficient count should match gate scalar count");

				ifs >> tmpstr;
				if (tmpstr != "two_layer_gate_readout_coeffs")
					ERROR("SUS2-SH gate readout is missing coefficients");
				ReadDoubleList(ifs, two_layer_gate_readout_coeffs_, readout_count);
				ifs.ignore(1000, '\n');
				if (!(ifs >> tmpstr))
					tmpstr = "";
			}
			if (tmpstr == "two_layer_gate_edge_l1_enabled") {
				ifs.ignore(2);
				ifs >> bool_token;
				two_layer_gate_edge_l1_enabled_ = ReadBoolToken(bool_token);
				if (!(ifs >> tmpstr))
					tmpstr = "";
				if (two_layer_gate_edge_l1_enabled_) {
					if (two_layer_gate_site_mode_ != "neighbor")
						ERROR("SUS2-SH edge L1 gate first version supports neighbor site mode only");
					if (sh_l_max_ < 1)
						ERROR("SUS2-SH edge L1 gate requires sh_l_max >= 1");

					const bool has_full_l1_sources =
						tmpstr == "two_layer_gate_edge_l1_source_moment_count";
					const bool has_legacy_raw_sources =
						tmpstr == "two_layer_gate_edge_l1_source_mu_count";
					if (!has_full_l1_sources && !has_legacy_raw_sources)
						ERROR("SUS2-SH edge L1 gate is missing source count metadata");
					if (has_legacy_raw_sources && TwoLayerGateKRankEnabled())
						ERROR("SUS2-SH gate-ranked edge L1 models require full source-moment metadata");
					ifs.ignore(2);
					int edge_l1_source_count = 0;
					ifs >> edge_l1_source_count;
					if (edge_l1_source_count <= 0)
						ERROR("SUS2-SH edge L1 gate source count should be positive");

					ifs >> tmpstr;
					std::vector<int> loaded_source_indices;
					if (has_full_l1_sources) {
						if (tmpstr != "two_layer_gate_edge_l1_source_moment_indices")
							ERROR("SUS2-SH edge L1 gate is missing two_layer_gate_edge_l1_source_moment_indices");
					} else if (tmpstr != "two_layer_gate_edge_l1_source_mu_indices") {
						ERROR("SUS2-SH edge L1 gate is missing two_layer_gate_edge_l1_source_mu_indices");
					}
					ReadIntList(ifs, loaded_source_indices, edge_l1_source_count);
					ifs.ignore(1000, '\n');

					ifs >> tmpstr;
					if (tmpstr != "two_layer_gate_edge_l1_weight_count")
						ERROR("SUS2-SH edge L1 gate is missing two_layer_gate_edge_l1_weight_count");
					ifs.ignore(2);
					int edge_l1_weight_count = 0;
					ifs >> edge_l1_weight_count;
					if (edge_l1_weight_count != radial_func_count * edge_l1_source_count)
						ERROR("SUS2-SH edge L1 gate weight count is inconsistent");

					ifs >> tmpstr;
					if (tmpstr != "two_layer_gate_edge_l1_weights")
						ERROR("SUS2-SH edge L1 gate is missing two_layer_gate_edge_l1_weights");
					ReadDoubleList(ifs, two_layer_gate_edge_l1_weights_, edge_l1_weight_count);
					ifs.ignore(1000, '\n');

					two_layer_gate_edge_l1_source_mu_indices_.clear();
					two_layer_gate_edge_l1_source_moment_indices_.clear();
					if (has_full_l1_sources) {
						for (int base : loaded_source_indices) {
							if (base < 0 || base + 2 >= alpha_moments_count)
								ERROR("SUS2-SH edge L1 gate source moment index is out of range");
							if (TwoLayerGateKRankEnabled()
							    && (base < two_layer_gate_k_rank_basic_begin_
							        || base + 2 >= outer_k_rank1_basic_begin_))
								ERROR("SUS2-SH ranked edge L1 source moment must belong to the gate K-rank graph");
							if (!TwoLayerGateKRankEnabled() && OuterKRankEnabled()
							    && base + 2 >= outer_k_rank1_basic_begin_)
								ERROR("SUS2-SH outer-ranked edge L1 source moment must belong to the preserved raw gate graph");
							two_layer_gate_edge_l1_source_moment_indices_.push_back(base);
						}
					} else {
						two_layer_gate_edge_l1_source_mu_indices_ = loaded_source_indices;
						for (int mu : two_layer_gate_edge_l1_source_mu_indices_)
							two_layer_gate_edge_l1_source_moment_indices_.push_back(
								FindTwoLayerGateEdgeL1RawSourceMomentIndex(mu));
					}
					if (!(ifs >> tmpstr))
						tmpstr = "";
				} else {
					two_layer_gate_edge_l1_source_mu_indices_.clear();
					two_layer_gate_edge_l1_source_moment_indices_.clear();
					two_layer_gate_edge_l1_weights_.clear();
				}
			}
			if (two_layer_gate_readout_enabled_
			    && two_layer_gate_edge_l1_enabled_)
				ERROR("SUS2-SH gate readout first version does not include edge-L1");

			if (!has_sh_scalar_info_ && !outer_k_rank1_enabled_)
				ERROR("SUS2-SH two-layer gate requires sh_scalar_info metadata");
		for (int q = 0; q < TwoLayerGateScalarCount(); ++q) {
			(void)TwoLayerGateScalarMomentIndex(q);
			const int body_order = TwoLayerGateScalarBodyOrder(q);
			if (body_order < 2 || body_order > two_layer_gate_body_order_max_)
				ERROR("SUS2-SH mu-body-order gate scalar index has wrong body order");
		}
			if (two_layer_gate_include_one_body_)
				ERROR("SUS2-SH two-layer gate currently requires two_layer_gate_include_one_body = false");
				if (two_layer_gate_body_order_max_ < 2
				    || two_layer_gate_body_order_max_ >
				       ((OuterUsesPureRadialMatrix() || OuterUsesAdaptiveRadialCoefficients()) ? 6 : sh_body_order_))
					ERROR("SUS2-SH mu-body-order gate body order is out of range");
				BuildTwoLayerGateBodyOrderBuckets();
			if (outer_k_rank1_enabled_) {
				if (two_layer_gate_readout_enabled_ && !two_layer_gate_readout_include_constant_)
					ERROR("SUS2-SH outer K-rank1 does not support gate readout");
				if (tmpstr == "multi_layer_gate_enabled")
					ERROR("SUS2-SH outer K-rank1 first version supports one gate only");
			}
			if (tmpstr == "multi_layer_gate_enabled") {
				ifs.ignore(2);
				ifs >> bool_token;
				multi_layer_gate_enabled_ = ReadBoolToken(bool_token);
				if (!multi_layer_gate_enabled_)
					ERROR("SUS2-SH release3 model should omit disabled multi_layer_gate_enabled");
					if (!two_layer_gate_enabled_)
						ERROR("SUS2-SH multi-layer gate requires two-layer gate metadata");
					if (two_layer_gate_readout_enabled_)
						ERROR("SUS2-SH multi-layer gate is not compatible with gate readout");
					if (two_layer_gate_edge_l1_enabled_)
						ERROR("SUS2-SH multi-layer gate is not compatible with edge-L1 gate metadata");
					if (TwoLayerGateUsesDecoupledScaling())
						ERROR("SUS2-SH multi-layer gate is not compatible with decoupled first-layer gate scaling");

					ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_mode")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_mode");
				ifs.ignore(2);
				ifs >> second_layer_gate_mode_;
				if (second_layer_gate_mode_ == "mu-body-order")
					second_layer_gate_mode_ = "mu-scalar-full";
				if (!SecondLayerGateUsesBodyLinearCombo()
				    && !SecondLayerGateUsesFullScalarWeights())
					ERROR("SUS2-SH second-layer gate has an unknown mode: "
					      + second_layer_gate_mode_);

				ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_body_order_max")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_body_order_max");
				ifs.ignore(2);
				ifs >> second_layer_gate_body_order_max_;
				if (second_layer_gate_body_order_max_ < 2
				    || second_layer_gate_body_order_max_ > sh_body_order_)
					ERROR("SUS2-SH second-layer gate body order is out of range");

				ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_radial_mode")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_radial_mode");
				ifs.ignore(2);
				std::string second_radial_mode;
				ifs >> second_radial_mode;
				if (second_radial_mode != "shared-radial")
					ERROR("SUS2-SH second-layer gate supports shared-radial mode only");
				second_layer_gate_shared_radial_ = true;

				ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_radial_coeff_count")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_radial_coeff_count");
				ifs.ignore(2);
				int second_gate_radial_count = 0;
				ifs >> second_gate_radial_count;
				if (second_gate_radial_count != SecondLayerGateRadialCoeffCount())
					ERROR("SUS2-SH second-layer gate radial coefficient count is inconsistent");
				ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_radial_coeffs")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_radial_coeffs");
				ReadDoubleList(ifs,
				               second_layer_gate_radial_coeffs_,
				               second_gate_radial_count);
				ifs.ignore(1000, '\n');

				ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_additive_coeff_count")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_additive_coeff_count");
				ifs.ignore(2);
				int second_gate_additive_count = 0;
				ifs >> second_gate_additive_count;
				if (second_gate_additive_count != SecondLayerGateAdditiveCoeffCount())
					ERROR("SUS2-SH second-layer gate additive coefficient count is inconsistent");
				ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_additive_coeffs")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_additive_coeffs");
				ReadDoubleList(ifs,
				               second_layer_gate_additive_coeffs_,
				               second_gate_additive_count);
				ifs.ignore(1000, '\n');

				ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_type_coeff_count")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_type_coeff_count");
				ifs.ignore(2);
				int second_gate_type_count = 0;
				ifs >> second_gate_type_count;
				if (second_gate_type_count != SecondLayerGateTypeCoeffCount())
					ERROR("SUS2-SH second-layer gate type coefficient count is inconsistent");
				ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_type_coeffs")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_type_coeffs");
				ReadDoubleList(ifs,
				               second_layer_gate_type_coeffs_,
				               second_gate_type_count);
				ifs.ignore(1000, '\n');

				ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_weight_count")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_weight_count");
				ifs.ignore(2);
				int second_gate_weight_count = 0;
				ifs >> second_gate_weight_count;
				if (second_gate_weight_count <= 0)
					ERROR("SUS2-SH second-layer gate should contain at least one scalar weight");
				int second_gate_scalar_count = second_gate_weight_count;
				if (SecondLayerGateUsesFullScalarWeights()) {
					if (radial_func_count <= 0
					    || second_gate_weight_count % radial_func_count != 0)
						ERROR("SUS2-SH second-layer full mu/scalar weight count is inconsistent");
					second_gate_scalar_count =
						second_gate_weight_count / radial_func_count;
				}

				ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_scalar_indices")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_scalar_indices");
				ReadIntList(ifs,
				            second_layer_gate_scalar_indices_,
				            second_gate_scalar_count);
				ifs.ignore(1000, '\n');

				ifs >> tmpstr;
				if (tmpstr != "second_layer_gate_weights")
					ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_weights");
				ReadDoubleList(ifs,
				               second_layer_gate_weights_,
				               second_gate_weight_count);
				ifs.ignore(1000, '\n');
				if (second_gate_weight_count != SecondLayerGateWeightCount())
					ERROR("SUS2-SH second-layer gate weight count is inconsistent");

				if (!(ifs >> tmpstr))
					tmpstr = "";
				if (SecondLayerGateUsesBodyLinearCombo()) {
					if (tmpstr != "second_layer_gate_body_mix_weight_count")
						ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_body_mix_weight_count");
					ifs.ignore(2);
					int second_gate_body_mix_weight_count = 0;
					ifs >> second_gate_body_mix_weight_count;
					if (second_gate_body_mix_weight_count
					    != SecondLayerGateBodyMixWeightCount())
						ERROR("SUS2-SH second-layer gate body mix weight count is inconsistent");
					ifs >> tmpstr;
					if (tmpstr != "second_layer_gate_body_mix_weights")
						ERROR("SUS2-SH multi-layer gate is missing second_layer_gate_body_mix_weights");
					ReadDoubleList(ifs,
					               second_layer_gate_body_mix_weights_,
					               second_gate_body_mix_weight_count);
					ifs.ignore(1000, '\n');
					if (!(ifs >> tmpstr))
						tmpstr = "";
				} else {
					second_layer_gate_body_mix_weights_.clear();
					if (tmpstr == "second_layer_gate_body_mix_weight_count")
						ERROR("SUS2-SH second-layer mu-scalar-full gate should not contain body mix weights");
				}

				if (!has_sh_scalar_info_)
					ERROR("SUS2-SH multi-layer gate requires sh_scalar_info metadata");
				for (int index : second_layer_gate_scalar_indices_) {
					if (index < 0 || index >= alpha_scalar_moments)
						ERROR("SUS2-SH second-layer gate scalar index is out of range");
					if (sh_scalar_info_[index].body_order < 2
					    || sh_scalar_info_[index].body_order
					       > second_layer_gate_body_order_max_)
						ERROR("SUS2-SH second-layer gate scalar index has wrong body order");
				}
				BuildSecondLayerGateBodyOrderBuckets();
				BuildSecondLayerGateProductProgram();
			}
			if (tmpstr == "two_layer_residual_e0_coeff_count") {
				ifs.ignore(2);
				int e0_count = 0;
			ifs >> e0_count;
			if (!two_layer_residual_enabled_)
				ERROR("SUS2-SH found residual E0 coefficients without two_layer_residual_enabled");
			if (e0_count != alpha_scalar_moments)
				ERROR("SUS2-SH residual E0 coefficient count should match alpha_scalar_moments");
			ifs >> tmpstr;
			if (tmpstr != "two_layer_residual_e0_coeffs")
				ERROR("SUS2-SH residual mode is missing two_layer_residual_e0_coeffs");
			ReadDoubleList(ifs, two_layer_residual_e0_coeffs_, e0_count);
			ifs.ignore(1000, '\n');
			if (!(ifs >> tmpstr))
				tmpstr = "";
		}
		if (two_layer_residual_enabled_) {
			if (two_layer_gate_scale_mode_ != "direct")
				ERROR("SUS2-SH residual two-layer mode requires two_layer_gate_scale_mode = direct");
			if (static_cast<int>(two_layer_residual_e0_coeffs_.size()) != alpha_scalar_moments)
				two_layer_residual_e0_coeffs_.assign(alpha_scalar_moments, 0.0);
		}
		}

			ValidateOuterModeConfiguration();
			if (model_file_version == "1.3.0" && readout_mode_ != "species")
				ERROR("SUS2-SH model version 1.3.0 requires readout_mode = species");
			if (legacy_v18 && (OuterUsesAdaptiveRadialCoefficients()
			    || (OuterUsesPureRadialMatrix() && !EffectUsesMixBasis()) || !readout_mode_seen))
				ERROR("Version 1.8.0 requires explicit Legacy readout metadata");
			if (readout_mode_ == "species"
			    && model_file_version != "1.3.0"
			    && model_file_version != "1.4.0" && !adaptive_v15 && !legacy_v18)
				ERROR("SUS2-SH species readout requires model version 1.3.0, 1.4.0, or 1.5.0");
			if (model_file_version == "1.4.0") {
				if (!readout_mode_seen)
					ERROR("SUS2-SH model version 1.4.0 requires explicit readout_mode");
				if (tensor_message_lmax_ <= 0)
					ERROR("SUS2-SH model version 1.4.0 requires tensor_message_lmax > 0");
				if (readout_mode_ != "shared" && readout_mode_ != "species")
					ERROR("SUS2-SH model version 1.4.0 requires explicit readout_mode");
			} else if (adaptive_v15) {
				if (!readout_mode_seen || !projection_seen || !amplitude_mode_seen || !tensor_lmax_seen
				    || !OuterUsesAdaptiveRadialCoefficients())
					ERROR("SUS2-SH version 1.5.0 requires explicit ordered adaptive/readout/tensor metadata");
				if (TensorMessageEnabled() ? (tensor_count_fields != 1 || tensor_coeff_fields != 1)
				    : (tensor_count_fields != 0 || tensor_coeff_fields != 0 || tensor_scale_fields != 0))
					ERROR("SUS2-SH version 1.5.0 tensor arrays do not match tensor_message_lmax");
			} else if (tensor_message_lmax_ != 0) {
				ERROR("SUS2-SH tensor message requires model version 1.4.0");
			}
			if (OuterKRankEnabled() && outer_k_rank_ == 1
			    && !OuterUsesPureRadialMatrix() && !OuterUsesAdaptiveRadialCoefficients()) {
			// A rank-1 K contraction has no independent matrix degree of
			// freedom: W(l,k) multiplies exactly one freely trainable radial
			// row c(k,l,:).  Canonicalize legacy files to
			// d(k,l,:)=W(l,k)c(k,l,:) after all gate metadata is known.
			// A gate that reuses the base radial rows would otherwise change
			// under this transformation; current K-rank models carry their own
			// gate radial block, so reject unsupported legacy layouts explicitly.
			if (two_layer_gate_enabled_ && !TwoLayerGateUsesSharedRadial())
				ERROR("SUS2-SH rank-1 outer K direct-radial migration requires an independent gate radial block");
			AbsorbOuterKRank1WeightsIntoRadialCoeffs();
		}

	// The PT writer can put scaling metadata before the readout. Native
	// files normally put it at EOF. Its contents and uniqueness were
	// already checked in the metadata pass. Consume only these two keys.
	auto skip_scaling_metadata = [&]() {
		while (tmpstr == "scaling_elements" || tmpstr == "scaling_init") {
			std::getline(ifs, metadata_line);
			if (!(ifs >> tmpstr)) {
				tmpstr.clear();
				break;
			}
		}
	};
	skip_scaling_metadata();
	if (directional_version) {
		const int expected = has_shift_coeffs || directional_species_fields || directional_moment_fields ? 1 : 0;
		if (directional_species_fields != expected || directional_moment_fields != expected ||
		    (expected && tmpstr != "species_coeffs"))
			ERROR("Missing, duplicate or misplaced directional model readout");
	}
	if (tmpstr != "species_coeffs")
	{
		if (declared_linear_readout)
			ERROR("Cannot reach declared species_coeffs and moment_coeffs in model");
		inited = false;
		//cout << "Linear coeffs not found, initializing defaults, species_count = " << species_count << endl;
		linear_coeffs.resize(LinearCoeffCount());
		for (int i = 0; i < LinearCoeffCount(); i++)
			linear_coeffs[i] = 1e-3;
		if (UsesSpeciesReadout()) {
			for (int type = 0; type < species_count; ++type)
				for (int q = 0; q < alpha_scalar_moments; ++q)
					linear_coeffs[species_count + type * alpha_scalar_moments + q] =
						1e-6;
		}
	}
	else
	{
		has_linear_coeffs = true;
		ifs.ignore(4);

		linear_coeffs.resize(species_count);
		for (int i = 0; i < species_count; i++)
			ifs >> linear_coeffs[i] >> foo;


		ifs >> tmpstr;
		skip_scaling_metadata();
		if (tmpstr != "moment_coeffs")
			ERROR("Cannot read linear coeffs");

			ifs.ignore(2);

			linear_coeffs.resize(LinearCoeffCount());

			if (UsesSpeciesReadout() || adaptive_v15 || legacy_v18) {
				std::vector<double> readout_coeffs;
				ReadDoubleListExact(
					ifs, readout_coeffs, ScalarReadoutCoeffCount(), "moment_coeffs");
				std::copy(readout_coeffs.begin(),
				          readout_coeffs.end(),
				          linear_coeffs.begin() + species_count);
			} else {
				ifs.ignore(10, '{');
				for (int i = 0; i < ScalarReadoutCoeffCount(); i++)
					ifs >> linear_coeffs[i + species_count] >> foo;
				if (ifs.fail())
					ERROR("Cannot read linear coeffs");
			}

		}
    if (two_layer_gate_readout_include_constant_ && UsesSpeciesReadout())
        ERROR("Inner readout requires shared outer readout");
    if (two_layer_gate_readout_include_constant_ && !two_layer_gate_readout_enabled_)
        ERROR("Inner readout constant metadata requires an enabled readout");
    {
        std::string trailing_line;
        while (std::getline(ifs, trailing_line)) {
            const size_t start = trailing_line.find_first_not_of(" \t\r");
            if (start != std::string::npos && trailing_line.compare(start, 4, "zbl_") == 0)
                ERROR("Duplicate or misplaced ZBL metadata");
            if (trailing_line.find("two_layer_gate_readout_") != std::string::npos)
                ERROR("Readout metadata must precede species_coeffs and moment_coeffs");
        }
    }
	if (UsesPrecomputedLmpTable(rbasis_type))
	{
		if (EffectUsesMixBasis())
			ERROR("Effect mix-basis requires an analytic radial basis");
		radial_list.resize(species_count * species_count, 200002, radial_func_count);
		radial_der_list.resize(species_count * species_count, 200002, radial_func_count);
		radial_list.set(0);
		radial_der_list.set(0);
		if (is_sh_potential_ && TwoLayerGateUsesSharedRadial()) {
			two_layer_gate_radial_list.resize(species_count * species_count, 200002, radial_func_count);
			two_layer_gate_radial_der_list.resize(species_count * species_count, 200002, radial_func_count);
			two_layer_gate_radial_list.set(0);
			two_layer_gate_radial_der_list.set(0);
		} else {
			two_layer_gate_radial_list.resize(0, 0, 0);
			two_layer_gate_radial_der_list.resize(0, 0, 0);
		}

		inv_dr = 200000 / p_RadialBasis->max_dist;
		double dr = 1 / inv_dr;
			const int C = species_count;
			const int R = p_RadialBasis->rb_size;
			std::vector<double> base_rb_vals(R, 0.0);
			std::vector<double> base_rb_ders(R, 0.0);
			int k_;
			double factor;
		for (int i = 0; i < C; i++)
		{
			for (int j = 0; j < C; j++)
			{
					for (int n = 0; n < 200001; n++)
					{
						for (int mu = 0; mu < radial_func_count; mu++)
						{
							k_ = mu_to_K[mu];
							const int basis_k = RadialBasisKForMu(mu);

								p_RadialBasis->RB_CalcForCutoff(dr * n,
									regression_coeffs[C + 2 * k_ * C * C + C * i + j],
									1.0 * regression_coeffs[C + 2 * k_ * C * C + C * C + C * i + j],
									basis_k, RadialCutoffForMu(mu), 2);
								const bool decoupled_gate_scaling =
									is_sh_potential_ && TwoLayerGateUsesDecoupledScaling();
								if (decoupled_gate_scaling) {
									for (int xi = 0; xi < R; ++xi) {
										base_rb_vals[xi] = p_RadialBasis->rb_vals[xi];
										base_rb_ders[xi] = p_RadialBasis->rb_ders[xi];
									}
									p_RadialBasis->RB_CalcForCutoff(
										dr * n,
										TwoLayerGateScalingSlope(k_, i, j),
										TwoLayerGateScalingShift(k_, i, j),
										basis_k, RadialCutoffForMu(mu), 2);
								}
							for (int xi = 0; xi < R; xi++)
							{
								factor = regression_coeffs[C + 2 * C * C * K_ + mu * (R + C) + xi];
								if (!is_sh_potential_) {
									factor *= regression_coeffs[C + 2 * C * C * K_ + R + i]
									       * regression_coeffs[C + 2 * C * C * K_ + R + j];
								}
								const double base_val = decoupled_gate_scaling
									? base_rb_vals[xi]
									: p_RadialBasis->rb_vals[xi];
								const double base_der = decoupled_gate_scaling
									? base_rb_ders[xi]
									: p_RadialBasis->rb_ders[xi];
								radial_list(i * C + j, n, mu) += base_val * scaling * factor;
								radial_der_list(i * C + j, n, mu) += base_der * scaling * factor;
								if (is_sh_potential_ && TwoLayerGateUsesSharedRadial()) {
									const double gate_factor = TwoLayerGateRadialCoeff(mu, xi);
									two_layer_gate_radial_list(i * C + j, n, mu) +=
									p_RadialBasis->rb_vals[xi] * scaling * gate_factor;
								two_layer_gate_radial_der_list(i * C + j, n, mu) +=
									p_RadialBasis->rb_ders[xi] * scaling * gate_factor;
							}
						}
					}
				}
			}
		}
	}
	else
	{
		radial_list.resize(0, 0, 0);
		radial_der_list.resize(0, 0, 0);
		two_layer_gate_radial_list.resize(0, 0, 0);
		two_layer_gate_radial_der_list.resize(0, 0, 0);
	}
		if (adaptive_v15) {
			if (!is_sh_potential_ || !OuterUsesAdaptiveRadialCoefficients()
			    || !readout_mode_seen || !projection_seen || !amplitude_mode_seen || !tensor_lmax_seen)
				ERROR("SUS2-SH version 1.5.0 requires explicit ordered adaptive/readout/tensor metadata");
			if (amplitude_scales_seen != (adaptive_fields["adaptive_radial_amplitude_optimizer_scales"] == 1)
			    || weight_scales_seen != (adaptive_fields["adaptive_radial_weight_optimizer_scales"] == 1)
			    || tensor_scales_seen != (tensor_scale_fields == 1))
				ERROR("SUS2-SH version 1.5.0 has misplaced optimizer-scale metadata");
		}
		if (directional_version && (!DirectionalGateLMax() || !EffectUsesMixBasis()))
			ERROR("Missing ordered directional gate coefficients");
		if (effect_v111 && (!is_sh_potential_ || !effect_projection_seen))
			ERROR("Version 1.11.0 requires ordered tanh-gate metadata");
		if (effect_mix_v112 && (!is_sh_potential_ || !EffectUsesMixBasis()
		    || effect_projection_seen != (effect_projection_fields == 1)))
			ERROR("Version 1.12.0 requires ordered Effect mix-basis metadata");
		if (EffectGateTanhProjection())
			ValidateEffectTanhGate();
        // Add only the on-site block at the existing mixing/readout boundary.
        // All base and any directional coefficients retain their saved values.
        if (add_wbn && dpa_lab_.empty()) {
            if ((model_file_version!="1.12.0" && model_file_version!="1.24.0") ||
                !EffectUsesMixBasis() || AdaptiveUsesMixBasis())
                ERROR("Adding WBN requires Effect mix-basis 1.12.0 or 1.24.0");
            dpa_lab_="wbn";
            directional_gate_weights_.resize(DirectionalStorageCount(),0.);
        }
        if (SiteOnlyWBN() && (sh_l_max_<1 || sh_l_max_>4 || !UseStreamedMix(true)))
            ERROR("Standalone WBN requires standard Effect mix-basis L=1..4");
		MemAlloc();
		if (adaptive_v17 && (!latent_rank_seen || !activation_seen || !joint_enabled_seen))
			ERROR("SUS2-SH version 1.7.0 rank/activation/joint metadata is misplaced");
		if (joint_v16 && !adaptive_v17 && !JointReadoutEnabled()) ERROR("SUS2-SH version 1.6.0 joint readout block is misplaced");
		DistributeCoeffs();
}



void MLMTPR::CalcDescriptors(Configuration& cfg, ofstream& ofs)
{
	// Descriptor files are often consumed by linear solves and diagnostics.
	// Preserve the evaluator's double-precision values when serializing them.
	ofs.setf(ios::scientific);
	ofs.precision(15);
	Neighborhoods neighborhoods(cfg,p_RadialBasis->max_dist);
	if (NeedsOuterUpdate()) {
		std::vector<double> values;
		DirectionalRequest request;
		request.descriptors = &values;
		EvaluateDirectionalGate(cfg, neighborhoods, request);
		ofs << "#start  " << cfg.size() << '\n';
		const int width=alpha_scalar_moments+JointReadoutScalarCount();
		for (int i=0;i<cfg.size();++i) {
			ofs << neighborhoods[i].my_type;
			for (int q=0;q<width;++q) ofs << '\t' << values[size_t(i)*width+q];
			ofs << '\n';
		}
		return;
	}
	PrepareEvalCaches();
	if (OuterUsesAdaptiveRadialCoefficients()) {
		// Use the same configuration-level coefficient preparation and physical
		// outer forward pass as energy evaluation, not the legacy basis path.
		PrepareAdaptiveRadial(neighborhoods, false, false);
		AdaptiveRadialExecution& ex = adaptive_radial_execution_;
		ofs << "#start  " << cfg.size() << endl;
		for (int ind = 0; ind < cfg.size(); ++ind) {
			const Neighborhood& nbh = neighborhoods[ind];
			ForwardAdaptiveRadialSite(nbh, ind, nullptr);
			ofs << nbh.my_type;
			for (int q = 0; q < alpha_scalar_moments; ++q)
				ofs << '\t' << ex.values[alpha_moment_mapping[q]];
			if (JointReadoutEnabled())
				for (int q = 0; q < JointReadoutScalarCount(); ++q)
					ofs << '\t' << ex.joint_values[joint_readout_graph_.scalar_mapping[q]];
			ofs << endl;
		}
		return;
	}
	const bool use_two_layer_gate = RequiresTwoLayerGateEvaluation();
	if (!use_two_layer_gate) {
		active_two_layer_gate_values_ = nullptr;
		active_two_layer_gate_adjoints_ = nullptr;
		active_two_layer_edge_cache_atom_index_ = -1;
	} else {
		BuildTwoLayerEdgePrimitiveCache(neighborhoods, false, false);
		PrepareTwoLayerGateValues(cfg, neighborhoods);
		active_two_layer_gate_values_ = &two_layer_gate_values_;
		active_two_layer_gate_adjoints_ = nullptr;
	}
	ofs << "#start  ";
	ofs << cfg.size() << endl;
//	ofs <<  "cell_vec1 " << cfg.lattice[0][0] << " " << cfg.lattice[0][1] << " " << cfg.lattice[0][2]
//	    << " cell_vec2 " << cfg.lattice[1][0] << " " << cfg.lattice[1][1] << " " << cfg.lattice[1][2]
//	    << " cell_vec3 " << cfg.lattice[2][0] << " " << cfg.lattice[2][1] << " " << cfg.lattice[2][2]
//	    << " pbc 1 1 1 " << "alpha_scalar_moments " << alpha_scalar_moments << endl;
	for (int ind = 0; ind < cfg.size(); ind++) {
		Neighborhood& nbh = neighborhoods[ind];
		if (nbh.my_type>=species_count)
			throw MlipException("Too few species count in the MTP potential!");
		if (use_two_layer_gate)
			active_two_layer_edge_cache_atom_index_ = ind;
		CalcBasisFuncs(nbh, basis_vals);

		ofs << nbh.my_type;
//		ofs << '\t' << cfg.pos(ind, 0)
//		    << '\t' << cfg.pos(ind, 1)
//		    << '\t' << cfg.pos(ind, 2);
		for (int i = 0; i < alpha_scalar_moments; i++) {
			ofs << '\t' << basis_vals[1 + i] ;
		}
		if (TwoLayerGateReadoutEnabled()) {
			const int gate_count = TwoLayerGateScalarCount();
			const size_t value_offset = static_cast<size_t>(ind) * gate_count;
			if (value_offset + gate_count
			    > two_layer_gate_scalar_values_cache_.size())
				ERROR("SUS2-SH gate readout scalar cache has inconsistent size");
			for (int q = 0; q < gate_count; ++q)
				ofs << '\t'
				    << two_layer_gate_scalar_values_cache_[value_offset + q];
		}
//		ofs << '\t' << nbh.count;
//		for (int i = 0; i < alpha_scalar_moments; i++) {
//			for (int j = 0; j < nbh.count; j++) {
//				ofs << '\t' << basis_ders(1 + i, j, 0) / linear_coeffs[1 + i]
//				    << '\t' << basis_ders(1 + i, j, 1) / linear_coeffs[1 + i]
//				    << '\t' << basis_ders(1 + i, j, 2) / linear_coeffs[1 + i];
//			}
//		}
		ofs << endl;
	}
	active_two_layer_edge_cache_atom_index_ = -1;
	if (use_two_layer_gate)
		active_two_layer_gate_values_ = nullptr;
	active_two_layer_gate_adjoints_ = nullptr;
}

void MLMTPR::CalcpartialE(Configuration& cfg, ofstream& ofs)
{
	if (NeedsOuterUpdate()) ERROR("This model requires configuration-level E/F/S or descriptors for CalcpartialE");
	if (UsesSpeciesReadout())
		ERROR("calc-partialE is not qualified for species readout; use calc-efs for total predictions");
	ofs.setf(ios::scientific);
	ofs.precision(15);
	int n = LinearCoeffCount();

	Neighborhoods neighborhoods(cfg,p_RadialBasis->max_dist);
	// calc-partialE must evaluate the same v_j + gate_j moments as CalcEFS,
	// descriptors, and calc-eij for every gate model, independently of whether
	// an optional K-rank contraction is enabled.
	const bool use_two_layer_gate = RequiresTwoLayerGateEvaluation();
	if (use_two_layer_gate) {
		PrepareEvalCaches();
		BuildTwoLayerEdgePrimitiveCache(neighborhoods, false, false);
		PrepareTwoLayerGateValues(cfg, neighborhoods);
		active_two_layer_gate_values_ = &two_layer_gate_values_;
		active_two_layer_gate_adjoints_ = nullptr;
	}
        ofs << "#start  ";
	ofs << cfg.size() << endl;
//	ofs <<  "cell_vec1 " << cfg.lattice[0][0] << " " << cfg.lattice[0][1] << " " << cfg.lattice[0][2]
//	    << " cell_vec2 " << cfg.lattice[1][0] << " " << cfg.lattice[1][1] << " " << cfg.lattice[1][2]
//	    << " cell_vec3 " << cfg.lattice[2][0] << " " << cfg.lattice[2][1] << " " << cfg.lattice[2][2]
//	    << " pbc 1 1 1 " << "alpha_scalar_moments " << alpha_scalar_moments << endl;
	for (int ind = 0; ind < cfg.size(); ind++) {
		Neighborhood& nbh = neighborhoods[ind];
		if (use_two_layer_gate)
			active_two_layer_edge_cache_atom_index_ = ind;
		CalcBasisFuncs(nbh, basis_vals);

		ofs << regression_coeffs[nbh.my_type]+ linear_coeffs[nbh.my_type];
//		ofs << '\t' << cfg.pos(ind, 0)
//		    << '\t' << cfg.pos(ind, 1)
//		    << '\t' << cfg.pos(ind, 2);
		for (int i = 0; i < alpha_scalar_moments; i++) {
			ofs << '\t' << linear_coeffs[species_count + i]*basis_vals[1 + i]*linear_coeffs[nbh.my_type] ;
		}
		if (TwoLayerGateReadoutEnabled()) {
			const int gate_count = TwoLayerGateScalarCount();
			const size_t value_offset = static_cast<size_t>(ind) * gate_count;
			if (value_offset + gate_count
			    > two_layer_gate_scalar_values_cache_.size())
				ERROR("SUS2-SH gate readout scalar cache has inconsistent size");
			const double center_linear = linear_coeffs[nbh.my_type];
			for (int q = 0; q < gate_count; ++q)
				ofs << '\t'
				    << center_linear
				       * TwoLayerGateReadoutCoeff(q + InnerReadoutScalarOffset())
				       * two_layer_gate_scalar_values_cache_[value_offset + q];
		}
//		ofs << '\t' << nbh.count;
//		for (int i = 0; i < alpha_scalar_moments; i++) {
//			for (int j = 0; j < nbh.count; j++) {
//				ofs << '\t' << basis_ders(1 + i, j, 0) / linear_coeffs[1 + i]
//				    << '\t' << basis_ders(1 + i, j, 1) / linear_coeffs[1 + i]
//				    << '\t' << basis_ders(1 + i, j, 2) / linear_coeffs[1 + i];
//			}
//		}
		ofs << endl;

		if (nbh.my_type>=species_count)
			throw MlipException("Too few species count in the MTP potential!");
	}
	if (use_two_layer_gate) {
		active_two_layer_edge_cache_atom_index_ = -1;
		active_two_layer_gate_values_ = nullptr;
		active_two_layer_gate_adjoints_ = nullptr;
	}
}

void MLMTPR::CalcEij(Configuration& cfg, ofstream& ofs)
{
 if (TwoLayerGateReadoutIncludesConstant()) ERROR("calc-eij is not qualified for inner readout with a constant; use calc-efs");
	if (UsesSpeciesReadout())
		ERROR("calc-eij is not qualified for species readout; use calc-efs for total predictions");
	if (!is_sh_potential_)
		ERROR("calc-eij currently supports SUS2-SH models only");
	if (OuterUsesPureRadialMatrix() || OuterUsesAdaptiveRadialCoefficients())
		ERROR("calc-eij does not yet support distance-matrix or adaptive radial models; use calc-efs for their physical energies and forces");
	if (!has_sh_scalar_info_)
		ERROR("calc-eij requires sh_scalar_info metadata; initialize or rewrite the model with --write-sh-scalar-info");
	if (TwoLayerResidualEnabled())
		ERROR("calc-eij does not support two-layer residual models");
	ofs.setf(ios::scientific);
	ofs.precision(15);

	struct DirectedPair {
		int center = -1;
		int neighbor = -1;
		int type_center = -1;
		int type_neighbor = -1;
		Vector3 vec;
		double dist = 0.0;
		double energy = 0.0;
	};

	Neighborhoods neighborhoods(cfg, CutOff());
	PrepareEvalCaches();

	const bool use_two_layer_gate = RequiresTwoLayerGateEvaluation();
	if (!use_two_layer_gate) {
		two_layer_full_edge_cache_for_next_calc_ = false;
		two_layer_reuse_full_edge_cache_once_ = false;
		two_layer_forward_final_moment_cache_ready_ = false;
		active_two_layer_gate_values_ = nullptr;
		active_two_layer_gate_adjoints_ = nullptr;
		active_two_layer_edge_cache_atom_index_ = -1;
	} else {
		two_layer_full_edge_cache_for_next_calc_ = false;
		two_layer_reuse_full_edge_cache_once_ = false;
		two_layer_forward_final_moment_cache_ready_ = false;
		BuildTwoLayerEdgePrimitiveCache(neighborhoods, false, false);
		PrepareTwoLayerGateValues(cfg, neighborhoods);
		active_two_layer_gate_values_ = &two_layer_gate_values_;
		active_two_layer_gate_adjoints_ = nullptr;
	}

	std::vector<DirectedPair> directed_pairs;
	std::vector<double> edge_basic_values;
	std::vector<double> edge_basic_weights;
	std::vector<double> readout_edge_basic_values;
	std::vector<double> readout_edge_basic_weights;
	std::vector<double> readout_scalar_coeffs;
	const bool use_fast_projection = UseFastCalcEijProjection();
	for (int ind = 0; ind < cfg.size(); ++ind) {
		if (use_two_layer_gate)
			active_two_layer_edge_cache_atom_index_ = ind;
		const Neighborhood& nbh = neighborhoods[ind];
		CalcSHMomentValuesOnly(nbh);
		if (use_fast_projection)
			CalcSHDirectedEffectivePairWeights(nbh, edge_basic_weights);
		const size_t pair_offset = directed_pairs.size();
		for (int j = 0; j < nbh.count; ++j) {
			DirectedPair pair;
			pair.center = ind;
			pair.neighbor = nbh.inds[j];
			pair.type_center = nbh.my_type;
			pair.type_neighbor = nbh.types[j];
			pair.vec = nbh.vecs[j];
			pair.dist = nbh.dists[j];
			pair.energy = use_fast_projection
				? CalcSHDirectedEffectivePairEnergyFromWeights(
					nbh, j, edge_basic_values, edge_basic_weights)
				: CalcSHDirectedEffectivePairEnergy(
					nbh, j, edge_basic_values);
				directed_pairs.push_back(pair);
		}

		if (TwoLayerGateReadoutEnabled()) {
			const int gate_count = TwoLayerGateScalarCount();
			readout_scalar_coeffs.resize(gate_count);
			const double center_linear = linear_coeffs[nbh.my_type];
			bool has_nonzero_readout = false;
			for (int q = 0; q < gate_count; ++q) {
				readout_scalar_coeffs[q] =
					center_linear * TwoLayerGateReadoutCoeff(q + InnerReadoutScalarOffset());
				has_nonzero_readout = has_nonzero_readout
					|| readout_scalar_coeffs[q] != 0.0;
			}
			if (has_nonzero_readout) {
				bool loaded_gate_moments = false;
				const int cached_moment_count = static_cast<int>(
					two_layer_gate_required_moment_indices_.size());
				const size_t moment_offset =
					static_cast<size_t>(ind) * cached_moment_count;
				if (cached_moment_count > 0
				    && moment_offset + cached_moment_count
				        <= two_layer_gate_moment_values_cache_.size()) {
					const double* cached_moments =
						two_layer_gate_moment_values_cache_.data() + moment_offset;
					for (int m = 0; m < cached_moment_count; ++m)
						moment_vals[two_layer_gate_required_moment_indices_[m]] =
							cached_moments[m];
					loaded_gate_moments = true;
				}
				if (!loaded_gate_moments)
					CalcTwoLayerGateScalarValuesOnly(
						nbh, sh_gate_scalar_values_, ind);
				CalcSHDirectedEffectivePairWeights(
					nbh,
					readout_edge_basic_weights,
					&two_layer_gate_scalar_indices_,
					&readout_scalar_coeffs);
				for (int j = 0; j < nbh.count; ++j) {
					CalcTwoLayerGateEdgeBasicValues(
						nbh, j, ind, readout_edge_basic_values);
					double readout_pair_energy = 0.0;
					for (int basic = 0; basic < alpha_index_basic_count; ++basic)
						readout_pair_energy +=
							readout_edge_basic_weights[basic]
							* readout_edge_basic_values[basic];
					directed_pairs[pair_offset + static_cast<size_t>(j)].energy +=
						readout_pair_energy;
				}
			}
		}
	}

	active_two_layer_edge_cache_atom_index_ = -1;
	if (use_two_layer_gate)
		active_two_layer_gate_values_ = nullptr;
	active_two_layer_gate_adjoints_ = nullptr;

	std::vector<char> used(directed_pairs.size(), 0);
	const double base_tol = 1.0e-8;
	for (size_t i = 0; i < directed_pairs.size(); ++i) {
		if (used[i])
			continue;
		used[i] = 1;
		const DirectedPair& first = directed_pairs[i];
		double pair_energy = first.energy;

		if (first.center != first.neighbor) {
			int reverse_index = -1;
			for (size_t k = i + 1; k < directed_pairs.size(); ++k) {
				if (used[k])
					continue;
				const DirectedPair& candidate = directed_pairs[k];
				if (candidate.center != first.neighbor
				    || candidate.neighbor != first.center)
					continue;
				const double dist_tol =
					base_tol * std::max(1.0, std::max(first.dist, candidate.dist));
				if (std::abs(candidate.dist - first.dist) > dist_tol)
					continue;
				double vec_err = 0.0;
				for (int a = 0; a < 3; ++a) {
					const double sum = candidate.vec[a] + first.vec[a];
					vec_err += sum * sum;
				}
				if (std::sqrt(vec_err) > dist_tol)
					continue;
				reverse_index = static_cast<int>(k);
				break;
			}
			if (reverse_index >= 0) {
				used[reverse_index] = 1;
				pair_energy += directed_pairs[reverse_index].energy;
			}
		}

		const int type0 = std::min(first.type_center, first.type_neighbor);
		const int type1 = std::max(first.type_center, first.type_neighbor);
		ofs << type0 << ' ' << type1 << ' '
		    << first.dist << ' ' << pair_energy << '\n';
	}
}






void MLMTPR::Save(const string& filename)
{
	sus2::ValidateModelOutputPath(filename);
	if (outer_channel_mode_=="grouped-cross" || OuterUsesPureRadialMatrix() || OuterUsesAdaptiveRadialCoefficients() || UsesSpeciesReadout() || OuterUsesSameChannelGraph() || (TwoLayerGateKRankEnabled() && two_layer_gate_factor_pruning_ == "same-k")) {
		ValidateOuterModeConfiguration();
		ValidateSHProductGraphDefinitions();
	}
	ofstream ofs(filename);
	if (!ofs.is_open())
		ERROR("MLMTPR::Save(): Cannot open file \"" + filename + "\"");
	ofs.setf(ios::scientific);
	ofs.precision(15);

	ofs << "MTP\n";
	const bool uses_extended_sh_format =
		is_sh_potential_
		&& (OuterKRankEnabled() || TwoLayerGateKRankEnabled()
		    || TwoLayerGateReadoutEnabled());
	if (SiteOnlyWBN()) ofs << "version = D4A1." << dpa_lab_ << "_plain\n";
    else if (!dpa_lab_.empty()) ofs << "version = D4A1." << dpa_lab_ << '\n';
    else ofs << "version = "
        << (DirectionalChannelsCross() ? "1.24.0" : DirectionalGateJoint() ? (AdaptiveUsesMixBasis() ? "1.23.0" : "1.22.0") :
	        DirectionalGateCross() ? (AdaptiveUsesMixBasis() ? "1.21.0" : "1.20.0") :
	        DirectionalGateAzimuth() ? (AdaptiveUsesMixBasis() ? "1.19.0" : "1.18.0") : DirectionalGateTransverse() ? (AdaptiveUsesMixBasis() ? "1.17.0" : "1.16.0") : DirectionalGateLMax() ? (AdaptiveUsesMixBasis() ? "1.15.0" : "1.14.0") : AdaptiveUsesMixBasis() ? "1.13.0" : EffectUsesMixBasis() ? "1.12.0" : EffectGateTanhProjection() ? "1.11.0" : AdaptiveRadialSharedO() ? "1.10.0" : outer_channel_mode_ == "grouped-cross" ? "1.9.0" : ((!OuterUsesAdaptiveRadialCoefficients() && !OuterUsesPureRadialMatrix()
	         && (UsesSpeciesReadout() || outer_channel_mode_=="grouped-cross" || OuterUsesSameChannelGraph() || (TwoLayerGateKRankEnabled() && two_layer_gate_factor_pruning_ == "same-k"))) ? "1.8.0" :
	        (AdaptiveRadialV17() ? "1.7.0" : (JointReadoutEnabled() ? "1.6.0" : (AdaptiveRadialExtendedLayout() ? "1.5.0" : (TensorMessageEnabled() ? "1.4.0" : (UsesSpeciesReadout() ? "1.3.0"
	        : (uses_extended_sh_format ? "1.2.0" : "1.1.0")))))))) << '\n';
	ofs << "potential_name = " << pot_desc << endl;
	if(scaling != 1.0)
		ofs << "scaling = " << scaling << endl;
	ofs << "L = " << L-1 << endl;
	ofs << "scaling_map = " << scaling_map << endl;
	ofs << "species_count = " << species_count << endl;
	if (HasZBL()) {
		const ZBLPotential& zbl = ZBL();
		ofs << "zbl_enabled = true\n";
		ofs << "zbl_inner = " << zbl.InnerCutoff() << '\n';
		ofs << "zbl_outer = " << zbl.OuterCutoff() << '\n';
		ofs << "zbl_typewise_cutoff_enabled = "
		    << (zbl.TypewiseCutoffEnabled() ? "true" : "false") << '\n';
		ofs << "zbl_typewise_cutoff_factor = "
		    << zbl.TypewiseCutoffFactor() << '\n';
		WriteZBLElements(ofs, zbl.AtomicNumbers(), zbl.RadiusTable());
	}
	if (is_sh_potential_)
	{
		ofs << "potential_tag = SUS2-SH" << endl;
		ofs << "sh_l_max = " << sh_l_max_ << endl;
		ofs << "sh_k_max = " << sh_k_max_ << endl;
		if (EffectGateTanhProjection()) ofs << "effect_gate_projection = tanh-gate\n";
		ofs << "sh_body_order = " << sh_body_order_ << endl;
		ofs << "sh_parity = " << sh_parity_ << endl;
		std::vector<int> body_lmax = sh_body_l_max_;
		if (body_lmax.size() < 7)
			body_lmax.assign(7, sh_l_max_);
		ofs << "sh_body_l_max = {" << body_lmax[2] << ", " << body_lmax[3]
		    << ", " << body_lmax[4] << ", " << body_lmax[5];
		if (sh_body_order_ >= 6)
			ofs << ", " << body_lmax[6];
		ofs << "}" << endl;
	}
	else
		ofs << "potential_tag = " << "" << endl;
	p_RadialBasis->WriteRadialBasis(ofs);
	ofs << "\tradial_funcs_count = " << radial_func_count << '\n';
             
        ofs << "shift_coeffs = {";
        for (int i = 0; i < species_count; i++)
        {
                if (i != 0)
                        ofs << ", ";
                ofs << regression_coeffs[i];
        }
        ofs << '}' << endl;


//        ofs << "\tradial_coeffs" << '\n';


        ofs << "scal_coeffs = {";
        for (int i = 0; i < 2*species_count*species_count* K_; i++)
        {
                if (i != 0)
                        ofs << ", ";
                ofs << regression_coeffs[species_count+i];
        }
        ofs << '}' << endl;


	ofs << "\tradial_coeffs" << '\n';

	int q = species_count+2*species_count*species_count* K_;
	for (int i = 0; i < 1; i++)
		for (int j = 0; j < 1; j++)
		{
			ofs <<"\t\t"<< i << "-" << j << "\n";

			for (int k = 0; k < radial_func_count; k++)
			{
				ofs << "\t\t\t{";
				for (int l = 0; l < p_RadialBasis->rb_size + species_count; l++)
				{
					ofs << regression_coeffs[q++];
					if (l != p_RadialBasis->rb_size - 1 + species_count)
						ofs << ", ";
					else
						ofs << "}" << endl;
				}
			}
		}

	ofs << "alpha_moments_count = " << alpha_moments_count << '\n';
	ofs << "alpha_index_basic_count = " << alpha_index_basic_count << '\n';

	ofs << "alpha_index_basic = {";
	for (int i = 0; i < alpha_index_basic_count; i++)
	{
		if (is_sh_potential_) {
			const int mu = alpha_index_basic[i][0];
			const int k = mu / L;
			ofs << '{' << k << ", "
				<< alpha_index_basic[i][1] << ", "
				<< alpha_index_basic[i][2] << "}";
		} else {
			ofs << '{'
				<< alpha_index_basic[i][0] << ", "
				<< alpha_index_basic[i][1] << ", "
				<< alpha_index_basic[i][2] << ", "
				<< alpha_index_basic[i][3] << "}";
		}
		if (i < alpha_index_basic_count - 1)
			ofs << ", ";
	}
	ofs << "}\n";

	ofs << "alpha_index_times_count = " << alpha_index_times_count << '\n';

	ofs << "alpha_index_times = {";
	for (int i = 0; i < alpha_index_times_count; i++)
	{
		ofs << '{'
			<< alpha_index_times[i][0] << ", "
			<< alpha_index_times[i][1] << ", "
			<< alpha_index_times[i][2] << ", "
			<< alpha_index_times[i][3] << "}";
		if (i < alpha_index_times_count - 1)
			ofs << ", ";
	}
	ofs << "}\n";

	if (is_sh_potential_)
		WriteSHProductGraph(ofs);

	ofs << "alpha_scalar_moments = " << alpha_scalar_moments << '\n';

	ofs << "alpha_moment_mapping = {";
	for (int i = 0; i < alpha_scalar_moments; i++) {
		if (i > 0)
			ofs << ", ";
		ofs << alpha_moment_mapping[i];
	}
	ofs << "}\n";
	if (is_sh_potential_ && has_sh_scalar_info_) {
		ofs << "sh_scalar_info_count = " << sh_scalar_info_.size() << '\n';
		ofs << "sh_scalar_info = {";
		for (int i = 0; i < static_cast<int>(sh_scalar_info_.size()); ++i) {
			if (i > 0)
				ofs << ", ";
			const SHScalarInfo& info = sh_scalar_info_[i];
			ofs << "{" << info.body_order << ", "
			    << info.q[0] << ", " << info.q[1] << ", " << info.q[2] << ", "
			    << info.q[3] << ", " << info.q[4] << ", " << info.intermediate_l << "}";
		}
		ofs << "}\n";
	}
	if (is_sh_potential_ && OuterKRankEnabled()) {
		ValidateOuterModeConfiguration();
		if (outer_k_rank_ > sh_k_max_ && !OuterUsesPureRadialMatrix() && !AdaptiveUsesMixBasis() && outer_channel_mode_!="grouped-cross")
			ERROR("SUS2-SH outer K-rank exceeds sh_k_max");
		if (outer_k_rank1_basic_count_
		    != OuterGraphChannels() * (sh_l_max_ + 1) * (sh_l_max_ + 1))
			ERROR("SUS2-SH outer K-rank contracted primitive count is inconsistent");
		ValidateSHProductGraphDefinitions();
		ofs << "outer_k_rank1_enabled = true\n";
		// Omit the explicit rank for R=1 so files remain readable by the
		// original rank-1 experimental binary.
		if (outer_k_rank_ != 1)
			ofs << "outer_k_rank = " << outer_k_rank_ << '\n';
			if (EffectGateTanhProjection() || outer_channel_mode_=="grouped-cross" || OuterUsesPureRadialMatrix() || OuterUsesAdaptiveRadialCoefficients() || UsesSpeciesReadout() || OuterUsesSameChannelGraph() || (TwoLayerGateKRankEnabled() && two_layer_gate_factor_pruning_ == "same-k")) {
			ofs << "outer_channel_mode = " << outer_channel_mode_ << '\n';
            if (outer_channel_mode_=="grouped-cross") ofs << "outer_channel_block_size = " << outer_channel_block_size_ << '\n';
				ofs << "outer_radial_mode = " << outer_radial_mode_ << '\n';
				if (EffectUsesMixBasis() || EffectGateTanhProjection() || UsesSpeciesReadout() || outer_channel_mode_=="grouped-cross" || OuterUsesSameChannelGraph() || (TwoLayerGateKRankEnabled() && two_layer_gate_factor_pruning_ == "same-k") || TensorMessageEnabled() || AdaptiveRadialExtendedLayout() || JointReadoutEnabled())
					ofs << "readout_mode = " << readout_mode_ << '\n';
				if (AdaptiveRadialExtendedLayout() || JointReadoutEnabled()) {
					ofs << "adaptive_radial_projection = " << adaptive_radial_projection_ << '\n';
					ofs << "adaptive_radial_amplitude_mode = " << adaptive_radial_amplitude_mode_ << '\n';
				}
				if (AdaptiveRadialV17()) {
					ofs << "adaptive_radial_shared_n_rank = " << adaptive_radial_shared_n_rank_ << '\n';
					ofs << "adaptive_radial_activation = " << adaptive_radial_activation_ << '\n';
				}
				if (TensorMessageEnabled() || AdaptiveRadialExtendedLayout() || JointReadoutEnabled())
					ofs << "tensor_message_lmax = " << tensor_message_lmax_ << '\n';
				if (JointReadoutEnabled()) {
					const int off = JointReadoutCoeffOffset();
					WriteJointReadoutSection(ofs, joint_readout_graph_,
						std::vector<double>(regression_coeffs.begin() + off,
							regression_coeffs.begin() + off + JointReadoutCoeffCount()),
						joint_readout_optimizer_scales_);
				}
				else if (AdaptiveRadialV17()) ofs << "joint_readout_enabled = false\n";
			}
		ofs << "outer_k_rank1_basic_begin = " << outer_k_rank1_basic_begin_ << '\n';
		ofs << "outer_k_rank1_basic_count = " << outer_k_rank1_basic_count_ << '\n';
		ofs << "outer_k_rank1_product_begin = " << outer_k_rank1_product_begin_ << '\n';
		// Keep a fixed all-ones compatibility shell in rank-1 files so older
		// experimental readers can still load them. These are not runtime or
		// optimizer parameters in the direct-radial representation.
		const int serialized_outer_weight_count =
			(OuterUsesPureRadialMatrix() || OuterUsesAdaptiveRadialCoefficients())
			? 0 : outer_k_rank_ * (sh_l_max_ + 1) * sh_k_max_;
		ofs << "outer_k_rank1_weight_count = "
		    << serialized_outer_weight_count << '\n';
		ofs << "outer_k_rank1_weights = {";
		for (int l = 0; serialized_outer_weight_count > 0 && l <= sh_l_max_; ++l) {
			for (int channel = 0; channel < outer_k_rank_; ++channel) {
				for (int k = 0; k < sh_k_max_; ++k) {
					if (l != 0 || channel != 0 || k != 0)
						ofs << ", ";
					ofs << (OuterKRankUsesDirectRadial()
						? 1.0 : OuterKRank1Weight(channel, l, k));
				}
			}
		}
		ofs << "}\n";
	}
	if (is_sh_potential_ && UsesSpeciesReadout() && !OuterKRankEnabled()) {
		ofs << "readout_mode = " << readout_mode_ << '\n';
		ofs << "outer_channel_mode = " << outer_channel_mode_ << '\n';
            if (outer_channel_mode_=="grouped-cross") ofs << "outer_channel_block_size = " << outer_channel_block_size_ << '\n';
		ofs << "outer_radial_mode = " << outer_radial_mode_ << '\n';
	}
	if (is_sh_potential_ && TwoLayerGateKRankEnabled()) {
		if (!OuterKRankEnabled())
			ERROR("SUS2-SH gate K-rank currently requires outer K-rank");
		if (two_layer_gate_k_rank_ > sh_k_max_ && !EffectUsesMixBasis())
			ERROR("SUS2-SH gate K-rank exceeds sh_k_max");
		if (two_layer_gate_k_rank_basic_count_
		    != two_layer_gate_k_rank_ * (sh_l_max_ + 1) * (sh_l_max_ + 1))
			ERROR("SUS2-SH gate K-rank primitive count is inconsistent");
		ofs << "two_layer_gate_k_rank = " << two_layer_gate_k_rank_ << '\n';
		ofs << "two_layer_gate_k_rank_basic_begin = "
		    << two_layer_gate_k_rank_basic_begin_ << '\n';
		ofs << "two_layer_gate_k_rank_basic_count = "
		    << two_layer_gate_k_rank_basic_count_ << '\n';
		ofs << "two_layer_gate_k_rank_product_begin = "
		    << two_layer_gate_k_rank_product_begin_ << '\n';
		ofs << "two_layer_gate_k_rank_product_end = "
		    << two_layer_gate_k_rank_product_end_ << '\n';
		ofs << "two_layer_gate_k_rank_weight_count = "
		    << TwoLayerGateKRankWeightCount() << '\n';
		ofs << "two_layer_gate_k_rank_weights = {";
		for (int l = 0; !EffectUsesMixBasis() && l <= sh_l_max_; ++l) {
			for (int channel = 0; channel < two_layer_gate_k_rank_; ++channel) {
				for (int k = 0; k < sh_k_max_; ++k) {
					if (l != 0 || channel != 0 || k != 0)
						ofs << ", ";
					ofs << TwoLayerGateKRankWeight(channel, l, k);
				}
			}
		}
		ofs << "}\n";
	}
	if (is_sh_potential_ && two_layer_gate_enabled_) {
		if (!has_sh_scalar_info_ && !outer_k_rank1_enabled_)
			ERROR("SUS2-SH two-layer gate requires sh_scalar_info metadata");
		if (static_cast<int>(two_layer_gate_weights_.size()) != TwoLayerGateWeightCount())
			ERROR("SUS2-SH two-layer gate metadata has inconsistent sizes");
		for (int q = 0; q < TwoLayerGateScalarCount(); ++q) {
			(void)TwoLayerGateScalarMomentIndex(q);
			const int body_order = TwoLayerGateScalarBodyOrder(q);
			if (body_order < 2 || body_order > two_layer_gate_body_order_max_)
				ERROR("SUS2-SH mu-body-order gate scalar index has wrong body order");
		}
		ofs << "two_layer_gate_enabled = true\n";
		ofs << "two_layer_gate_mode = " << two_layer_gate_mode_ << '\n';
		ofs << "two_layer_gate_body_order_max = " << two_layer_gate_body_order_max_ << '\n';
		ofs << "two_layer_gate_include_one_body = false\n";
		ofs << "two_layer_gate_site_mode = " << two_layer_gate_site_mode_ << '\n';
		ofs << "two_layer_gate_factor_pruning = "
		    << (two_layer_gate_factor_pruning_.empty()
		        ? "q-total" : two_layer_gate_factor_pruning_) << '\n';
		ofs << "two_layer_gate_scale_mode = additive-node\n";
		if (multi_layer_gate_enabled_ && TwoLayerGateUsesDecoupledScaling())
			ERROR("SUS2-SH cannot save multi-layer gate with decoupled first-layer gate scaling");
		if (TwoLayerGateUsesSharedRadial()) {
			const int gate_radial_count = TwoLayerGateRadialCoeffCount();
			if (gate_radial_count <= 0)
				ERROR("SUS2-SH two-layer shared-radial gate has no radial coefficients");
			ofs << "two_layer_gate_radial_mode = shared-radial\n";
			ofs << (EffectUsesMixBasis() ? "effect_inner_mix_coeff_count = " : "two_layer_gate_radial_coeff_count = ")
			    << gate_radial_count << '\n';
			ofs << (EffectUsesMixBasis() ? "effect_inner_mix_coeffs = {" : "two_layer_gate_radial_coeffs = {");
			const int R = p_RadialBasis->rb_size;
			for (int i = 0; i < gate_radial_count; ++i) {
				if (i > 0)
					ofs << ", ";
				const int mu = i / R;
				const int xi = i % R;
				ofs << (EffectUsesMixBasis() ? regression_coeffs[EffectInnerMixCoeffOffset() + i]
				                            : TwoLayerGateRadialCoeff(mu, xi));
			}
			ofs << "}\n";
		}
		if (TwoLayerGateUsesDecoupledScaling()) {
			const int gate_scaling_count = TwoLayerGateScalingCoeffCount();
			if (gate_scaling_count <= 0)
				ERROR("SUS2-SH decoupled two-layer gate has no scaling coefficients");
			ofs << "two_layer_gate_scaling_mode = decoupled\n";
			ofs << "two_layer_gate_scaling_coeff_count = "
			    << gate_scaling_count << '\n';
			ofs << "two_layer_gate_scaling_coeffs = {";
			for (int i = 0; i < gate_scaling_count; ++i) {
				if (i > 0)
					ofs << ", ";
				ofs << regression_coeffs[TwoLayerGateScalingCoeffOffset() + i];
			}
			ofs << "}\n";
		}
		const int gate_additive_count = TwoLayerGateAdditiveCoeffCount();
		if (gate_additive_count <= 0 && !OuterUsesAdaptiveRadialCoefficients())
			ERROR("SUS2-SH two-layer gate has no additive coefficients");
		if (gate_additive_count > 0) {
			ofs << "two_layer_gate_additive_coeff_count = "
			    << gate_additive_count << '\n';
			ofs << "two_layer_gate_additive_coeffs = {";
			for (int i = 0; i < gate_additive_count; ++i) {
				if (i > 0)
					ofs << ", ";
				const int type = i / radial_func_count;
				const int mu = i % radial_func_count;
				ofs << TwoLayerGateAdditiveCoeff(type, mu);
			}
			ofs << "}\n";
		}
		const int gate_type_count = TwoLayerGateTypeCoeffCount();
		if (gate_type_count <= 0 && !OuterUsesAdaptiveRadialCoefficients())
			ERROR("SUS2-SH two-layer gate has no gate type coefficients");
		if (gate_type_count > 0) {
			ofs << "two_layer_gate_type_coeff_count = "
			    << gate_type_count << '\n';
			ofs << "two_layer_gate_type_coeffs = {";
			for (int i = 0; i < gate_type_count; ++i) {
				if (i > 0)
					ofs << ", ";
				const int type = i / radial_func_count;
				const int mu = i % radial_func_count;
				ofs << TwoLayerGateTypeCoeff(type, mu);
			}
			ofs << "}\n";
		}
		if (OuterUsesAdaptiveRadialCoefficients() || EffectGateTanhProjection())
			ofs << "two_layer_gate_scalar_count = "
			    << TwoLayerGateScalarCount() << '\n';
		ofs << "two_layer_gate_weight_count = " << TwoLayerGateWeightCount() << '\n';
		ofs << "two_layer_gate_scalar_indices = {";
		for (int i = 0; i < static_cast<int>(two_layer_gate_scalar_indices_.size()); ++i) {
			if (i > 0)
				ofs << ", ";
			ofs << two_layer_gate_scalar_indices_[i];
		}
		ofs << "}\n";
		if (OuterKRankEnabled() || TwoLayerGateKRankEnabled()) {
			ofs << "two_layer_gate_scalar_moment_indices = {";
			for (int q = 0; q < TwoLayerGateScalarCount(); ++q) {
				if (q != 0)
					ofs << ", ";
				ofs << TwoLayerGateScalarMomentIndex(q);
			}
			ofs << "}\n";
			ofs << "two_layer_gate_scalar_body_orders = {";
			for (int q = 0; q < TwoLayerGateScalarCount(); ++q) {
				if (q != 0)
					ofs << ", ";
				ofs << TwoLayerGateScalarBodyOrder(q);
			}
			ofs << "}\n";
		}
		ofs << "two_layer_gate_weights = {";
		for (int i = 0; i < TwoLayerGateWeightCount(); ++i) {
			if (i > 0)
				ofs << ", ";
			ofs << TwoLayerGateWeight(i);
		}
		ofs << "}\n";
			if (TwoLayerGateUsesBodyLinearCombo()) {
				ofs << "two_layer_gate_body_mix_weight_count = "
				    << TwoLayerGateBodyMixWeightCount() << '\n';
			ofs << "two_layer_gate_body_mix_weights = {";
			for (int i = 0; i < TwoLayerGateBodyMixWeightCount(); ++i) {
				if (i > 0)
					ofs << ", ";
				ofs << TwoLayerGateBodyMixWeight(i);
				}
				ofs << "}\n";
			}
				if (TwoLayerGateRadialMixingEnabled()) {
					const int mixing_count = TwoLayerGateRadialMixingCoeffCount();
					if (mixing_count <= 0)
						ERROR("SUS2-SH two-layer gate radial mixing has no coefficients");
				ofs << "two_layer_gate_radial_mixing = full\n";
				ofs << "two_layer_gate_radial_mixing_layout = direct-k\n";
				ofs << "two_layer_gate_radial_mixing_coeff_count = "
				    << mixing_count << '\n';
				ofs << "two_layer_gate_radial_mixing_coeffs = {";
				const int R = p_RadialBasis->rb_size;
				for (int i = 0; i < mixing_count; ++i) {
					if (i > 0)
						ofs << ", ";
					const int xi = i % R;
					const int q = i / R;
					const int k_channel = q % sh_k_max_;
					const int outer_channel =
						(q / sh_k_max_) % outer_k_rank_;
					const int l =
						q / (sh_k_max_ * outer_k_rank_);
					ofs << TwoLayerGateRadialMixingCoeff(
						l, outer_channel, k_channel, xi);
				}
				ofs << "}\n";
			}
				if (DirectionalGateLMax()) {
					ofs << "directional_gate_l_max = " << DirectionalGateLMax() << '\n';
					if (DirectionalChannelsCross())
						ofs << "directional_gate_limits = {" << DirectionalGateLimits() << "}\n";
					ofs << "directional_gate_weight_count = " << DirectionalGateWeightCount() << '\n'
					    << "directional_gate_weights = {";
					for (int i=0; i<DirectionalGateWeightCount(); ++i)
						ofs << (i ? ", " : "") << regression_coeffs[DirectionalGateWeightOffset()+i];
                    ofs << "}\n";
                }
                if (!dpa_lab_.empty()) {
                        const int extra=AttentionLayout().count();
                        ofs << "sl_attention_weights = {";
                        for (int i=0;i<extra;++i)
                            ofs << (i ? ", " : "") << regression_coeffs[AttentionWeightOffset()+i];
                        ofs << "}\n";
                }
				if (OuterUsesAdaptiveRadialCoefficients()) {
					const int row_count = AdaptiveRadialAmplitudeCount();
					const int weight_count = AdaptiveRadialWeightCount();
					ofs << "adaptive_radial_amplitude_count = "
					    << row_count << '\n';
					ofs << "adaptive_radial_amplitudes = {";
					for (int row = 0; row < row_count; ++row) {
						if (row > 0)
							ofs << ", ";
						ofs << regression_coeffs[AdaptiveRadialAmplitudeOffset() + row];
					}
					ofs << "}\n";
					ofs << "adaptive_radial_weight_count = "
					    << weight_count << '\n';
					ofs << "adaptive_radial_weights = {";
					for (int i = 0; i < weight_count; ++i) {
						if (i > 0)
							ofs << ", ";
						ofs << regression_coeffs[AdaptiveRadialWeightOffset() + i];
					}
					ofs << "}\n";
					ofs << "adaptive_radial_amplitude_optimizer_scales = {";
					for (int row = 0; row < row_count; ++row) {
						if (row > 0)
							ofs << ", ";
						ofs << AdaptiveRadialAmplitudeOptimizerScale(row);
					}
					ofs << "}\n";
						ofs << "adaptive_radial_weight_optimizer_scales = {";
						for (int q = 0; q < TwoLayerGateScalarCount(); ++q) {
							if (q > 0)
								ofs << ", ";
							ofs << AdaptiveRadialWeightOptimizerScale(q);
						}
						ofs << "}\n";
						if (TensorMessageEnabled()) {
							const int tensor_count = TensorMessageCoeffCount();
							ofs << "tensor_message_coeff_count = "
							    << tensor_count << '\n';
							ofs << "tensor_message_coeffs = {";
							for (int i = 0; i < tensor_count; ++i) {
								if (i > 0)
									ofs << ", ";
								ofs << regression_coeffs[TensorMessageCoeffOffset() + i];
							}
							ofs << "}\n";
							ofs << "tensor_message_optimizer_scales = {";
							for (int i = 0; i < tensor_count; ++i) {
								if (i > 0)
									ofs << ", ";
								ofs << TensorMessageOptimizerScale(i);
							}
							ofs << "}\n";
						}
					}
				if (TwoLayerGateReadoutEnabled()) {
				const int readout_count = TwoLayerGateReadoutCoeffCount();
ofs << "two_layer_gate_readout_enabled = true\n";
 if (TwoLayerGateReadoutIncludesConstant()) ofs << "two_layer_gate_readout_include_constant = true\n";
			ofs << "two_layer_gate_readout_coeff_count = "
			    << readout_count << '\n';
			ofs << "two_layer_gate_readout_coeffs = {";
			for (int q = 0; q < readout_count; ++q) {
				if (q > 0)
					ofs << ", ";
				ofs << TwoLayerGateReadoutCoeff(q);
			}
			ofs << "}\n";
		}
			if (TwoLayerGateEdgeL1Enabled()) {
				if (two_layer_gate_site_mode_ != "neighbor")
					ERROR("SUS2-SH edge L1 gate first version supports neighbor site mode only");
				if (static_cast<int>(two_layer_gate_edge_l1_weights_.size())
				    != TwoLayerGateEdgeL1WeightCount())
					ERROR("SUS2-SH edge L1 gate metadata has inconsistent sizes");
				ofs << "two_layer_gate_edge_l1_enabled = true\n";
				ofs << "two_layer_gate_edge_l1_source_moment_count = "
				    << TwoLayerGateEdgeL1SourceCount() << '\n';
				ofs << "two_layer_gate_edge_l1_source_moment_indices = {";
				for (int i = 0; i < TwoLayerGateEdgeL1SourceCount(); ++i) {
					if (i > 0)
						ofs << ", ";
					ofs << TwoLayerGateEdgeL1SourceMomentIndex(i);
				}
				ofs << "}\n";
				ofs << "two_layer_gate_edge_l1_weight_count = "
				    << TwoLayerGateEdgeL1WeightCount() << '\n';
				ofs << "two_layer_gate_edge_l1_weights = {";
				for (int mu = 0; mu < radial_func_count; ++mu) {
					for (int source = 0; source < TwoLayerGateEdgeL1SourceCount(); ++source) {
						const int flat = mu * TwoLayerGateEdgeL1SourceCount() + source;
						if (flat > 0)
							ofs << ", ";
						ofs << TwoLayerGateEdgeL1Weight(mu, source);
					}
				}
				ofs << "}\n";
			}
			if (multi_layer_gate_enabled_) {
				if (TwoLayerGateEdgeL1Enabled())
					ERROR("SUS2-SH multi-layer gate is not compatible with edge-L1 gate");
				if (second_layer_gate_body_order_max_ < 2
				    || second_layer_gate_body_order_max_ > sh_body_order_)
					ERROR("SUS2-SH second-layer gate body order is out of range");
				if (static_cast<int>(second_layer_gate_weights_.size())
				    != SecondLayerGateWeightCount())
					ERROR("SUS2-SH second-layer gate metadata has inconsistent sizes");
				if (static_cast<int>(second_layer_gate_scalar_body_orders_.size())
				    != static_cast<int>(second_layer_gate_scalar_indices_.size()))
					BuildSecondLayerGateBodyOrderBuckets();
				for (int index : second_layer_gate_scalar_indices_) {
					if (index < 0 || index >= static_cast<int>(sh_scalar_info_.size()))
						ERROR("SUS2-SH second-layer gate scalar index is out of range");
					if (sh_scalar_info_[index].body_order < 2
					    || sh_scalar_info_[index].body_order
					       > second_layer_gate_body_order_max_)
						ERROR("SUS2-SH second-layer gate scalar index has wrong body order");
				}
				ofs << "multi_layer_gate_enabled = true\n";
				ofs << "second_layer_gate_mode = " << second_layer_gate_mode_ << '\n';
				ofs << "second_layer_gate_body_order_max = "
				    << second_layer_gate_body_order_max_ << '\n';
				ofs << "second_layer_gate_radial_mode = shared-radial\n";
				const int second_gate_radial_count =
					SecondLayerGateRadialCoeffCount();
				ofs << "second_layer_gate_radial_coeff_count = "
				    << second_gate_radial_count << '\n';
				ofs << "second_layer_gate_radial_coeffs = {";
				const int R = p_RadialBasis->rb_size;
				for (int i = 0; i < second_gate_radial_count; ++i) {
					if (i > 0)
						ofs << ", ";
					const int mu = i / R;
					const int xi = i % R;
					ofs << SecondLayerGateRadialCoeff(mu, xi);
				}
				ofs << "}\n";
				const int second_gate_additive_count =
					SecondLayerGateAdditiveCoeffCount();
				ofs << "second_layer_gate_additive_coeff_count = "
				    << second_gate_additive_count << '\n';
				ofs << "second_layer_gate_additive_coeffs = {";
				for (int i = 0; i < second_gate_additive_count; ++i) {
					if (i > 0)
						ofs << ", ";
					const int type = i / radial_func_count;
					const int mu = i % radial_func_count;
					ofs << SecondLayerGateAdditiveCoeff(type, mu);
				}
				ofs << "}\n";
				const int second_gate_type_count =
					SecondLayerGateTypeCoeffCount();
				ofs << "second_layer_gate_type_coeff_count = "
				    << second_gate_type_count << '\n';
				ofs << "second_layer_gate_type_coeffs = {";
				for (int i = 0; i < second_gate_type_count; ++i) {
					if (i > 0)
						ofs << ", ";
					const int type = i / radial_func_count;
					const int mu = i % radial_func_count;
					ofs << SecondLayerGateTypeCoeff(type, mu);
				}
				ofs << "}\n";
				ofs << "second_layer_gate_weight_count = "
				    << SecondLayerGateWeightCount() << '\n';
				ofs << "second_layer_gate_scalar_indices = {";
				for (int i = 0;
				     i < static_cast<int>(second_layer_gate_scalar_indices_.size());
				     ++i) {
					if (i > 0)
						ofs << ", ";
					ofs << second_layer_gate_scalar_indices_[i];
				}
				ofs << "}\n";
				ofs << "second_layer_gate_weights = {";
				for (int i = 0; i < SecondLayerGateWeightCount(); ++i) {
					if (i > 0)
						ofs << ", ";
					ofs << SecondLayerGateWeight(i);
				}
				ofs << "}\n";
				if (SecondLayerGateUsesBodyLinearCombo()) {
					ofs << "second_layer_gate_body_mix_weight_count = "
					    << SecondLayerGateBodyMixWeightCount() << '\n';
					ofs << "second_layer_gate_body_mix_weights = {";
					for (int i = 0; i < SecondLayerGateBodyMixWeightCount(); ++i) {
						if (i > 0)
							ofs << ", ";
						ofs << SecondLayerGateBodyMixWeight(i);
					}
					ofs << "}\n";
				}
			}
			if (two_layer_residual_enabled_) {
				const int e0_count = TwoLayerResidualE0CoeffCount();
			if (e0_count != alpha_scalar_moments)
				ERROR("SUS2-SH residual E0 coefficient count is inconsistent");
			ofs << "two_layer_residual_e0_coeff_count = " << e0_count << '\n';
			ofs << "two_layer_residual_e0_coeffs = {";
			for (int i = 0; i < e0_count; ++i) {
				if (i > 0)
					ofs << ", ";
				ofs << TwoLayerResidualE0Coeff(i);
			}
			ofs << "}\n";
		}
	}

	ofs << "species_coeffs = {";
	for (int i = 0; i < species_count; i++)
	{
		if (i != 0)
			ofs << ", ";
		ofs << LinCoeff()[i];
	}
	ofs << '}' << endl;

	ofs << "moment_coeffs = {";
	for (int i = 0; i < ScalarReadoutCoeffCount(); i++)
	{
		if (i != 0)
			ofs << ", ";
		ofs << LinCoeff()[i + species_count];
	}
	ofs << '}';

	ScalingInitialization::Write(ofs, scaling_elements_, scaling_init_mode_);
	ofs.flush();
	if (!ofs.good())
		ERROR("MLMTPR::Save(): Failed while writing file \"" + filename + "\"");
	ofs.close();
	if (ofs.fail())
		ERROR("MLMTPR::Save(): Failed while closing file \"" + filename + "\"");
}


void MLMTPR::Save_2(const string& filename)
{
	sus2::ValidateModelOutputPath(filename);
	if (is_sh_potential_)
		ERROR("SUS2-SH models should be saved with Save(), not Save_2().");
        ofstream ofs(filename);
        ofs.setf(ios::scientific);
        ofs.precision(15);

        ofs << "MTP\n";
        ofs << "version = 1.1.0\n";
        ofs << "potential_name = " << pot_desc << endl;
        if(scaling != 1.0)
                ofs << "scaling = " << scaling << endl;
        ofs << "species_count = " << species_count << endl;
        ofs << "potential_tag = " << "" << endl;
        p_RadialBasis->WriteRadialBasis(ofs);
        ofs << "\tradial_funcs_count = " << radial_func_count << '\n';

        ofs << "shift_coeffs = {";
        for (int i = 0; i < species_count; i++)
        {
                if (i != 0)
                        ofs << ", ";
                ofs << regression_coeffs[i];
        }
        ofs << '}' << endl;
  

        ofs << "scal_coeffs = {";
        for (int i = 0; i < 2*species_count*species_count; i++)
        {
                if (i != 0)
                        ofs << ", ";
                ofs << regression_coeffs[i+species_count];
        }
        ofs << '}' << endl;


        ofs << "\tradial_coeffs" << '\n';

        int q = species_count*species_count;

        for (int i = 0; i < species_count; i++)
                for (int j = 0; j < species_count; j++)
                {
                        ofs <<"\t\t"<< i << "-" << j << "\n";

                        for (int k = 0; k < radial_func_count; k++)
                        {
                                ofs << "\t\t\t{";
                                for (int l = 0; l < p_RadialBasis->rb_size ; l++)
                                {
                                        ofs << regression_coeffs[species_count+2*species_count*species_count+k*(p_RadialBasis->rb_size+species_count)+l]*regression_coeffs[species_count+2*species_count*species_count+k*(p_RadialBasis->rb_size+species_count)+p_RadialBasis->rb_size+i]
                                               *regression_coeffs[species_count+2*species_count*species_count+k*(p_RadialBasis->rb_size+species_count)+p_RadialBasis->rb_size+j] ;
                                        if (l != p_RadialBasis->rb_size - 1)
                                                ofs << ", ";
                                        else
                                                ofs << "}" << endl;
                                }
                        }
                }

        ofs << "alpha_moments_count = " << alpha_moments_count << '\n';
        ofs << "alpha_index_basic_count = " << alpha_index_basic_count << '\n';

        ofs << "alpha_index_basic = {";
        for (int i = 0; i < alpha_index_basic_count; i++)
        {
                ofs << '{'
                        << alpha_index_basic[i][0] << ", "
                        << alpha_index_basic[i][1] << ", "
                        << alpha_index_basic[i][2] << ", "
                        << alpha_index_basic[i][3] << "}";
                if (i < alpha_index_basic_count - 1)
                        ofs << ", ";
        }
        ofs << "}\n";

        ofs << "alpha_index_times_count = " << alpha_index_times_count << '\n';

        ofs << "alpha_index_times = {";
        for (int i = 0; i < alpha_index_times_count; i++)
        {
                ofs << '{'
                        << alpha_index_times[i][0] << ", "
                        << alpha_index_times[i][1] << ", "
                        << alpha_index_times[i][2] << ", "
                        << alpha_index_times[i][3] << "}";
                if (i < alpha_index_times_count - 1)
                        ofs << ", ";
        }
        ofs << "}\n";

        ofs << "alpha_scalar_moments = " << alpha_scalar_moments << '\n';

        ofs << "alpha_moment_mapping = {";
        for (int i = 0; i < alpha_scalar_moments; i++) {
                if (i > 0)
                        ofs << ", ";
                ofs << alpha_moment_mapping[i];
        }
        ofs << "}\n";

        ofs << "species_coeffs = {";
        for (int i = 0; i < species_count; i++)
        {
                if (i != 0)
                        ofs << ", ";
                ofs << LinCoeff()[i];
        }
        ofs << '}' << endl;

        ofs << "moment_coeffs = {";
        for (int i = 0; i < ScalarReadoutCoeffCount(); i++)
        {
                if (i != 0)
                        ofs << ", ";
                ofs << LinCoeff()[i + species_count];
        }
        ofs << '}';

	ofs.close();
}

bool MLMTPR::HasNonzeroTwoLayerGateWeights() const
{
	if (!two_layer_gate_enabled_)
		return false;
	for (int i = 0; i < TwoLayerGateWeightCount(); ++i)
		if (std::abs(TwoLayerGateWeight(i)) > 0.0)
			return true;
	return false;
}

bool MLMTPR::HasNonzeroTwoLayerGateEdgeL1Weights() const
{
	if (!TwoLayerGateEdgeL1Enabled())
		return false;
	const int weight_count = TwoLayerGateEdgeL1WeightCount();
	const double* weights = TwoLayerGateEdgeL1WeightData();
	if (weights == nullptr)
		return false;
	for (int i = 0; i < weight_count; ++i) {
		if (std::abs(weights[i]) > 0.0)
			return true;
	}
	return false;
}

bool MLMTPR::RequiresTwoLayerGateEvaluation() const
{
	return two_layer_gate_enabled_
	    && (HasNonzeroTwoLayerGateWeights()
	        || HasNonzeroTwoLayerGateEdgeL1Weights()
	        || TwoLayerGateReadoutEnabled()
	        || TwoLayerResidualEnabled()
	        || multi_layer_gate_enabled_);
}

void MLMTPR::PrepareTwoLayerGateValues(Configuration& cfg, const Neighborhoods& neighborhoods)
{
	const std::vector<double>* saved_second_gate_values =
		active_second_layer_gate_values_;
	if (multi_layer_gate_enabled_) {
		PrepareSecondLayerGateValues(cfg, neighborhoods);
		active_second_layer_gate_values_ = &second_layer_gate_values_;
	} else {
		active_second_layer_gate_values_ = nullptr;
	}
	if (static_cast<int>(two_layer_gate_weights_.size()) != TwoLayerGateWeightCount())
		ERROR("SUS2-SH two-layer gate metadata has inconsistent sizes");
	if (static_cast<int>(two_layer_gate_scalar_body_orders_.size())
	    != static_cast<int>(two_layer_gate_scalar_indices_.size())
	    || static_cast<int>(two_layer_gate_mu_body_orders_.size()) != radial_func_count)
		BuildTwoLayerGateBodyOrderBuckets();
		const bool body_linear_combo = TwoLayerGateUsesBodyLinearCombo();
		const bool edge_l1_active = TwoLayerGateEdgeL1Enabled();
		size_t edge_l1_edge_use_count = 0;
		if (edge_l1_active)
			for (int ind = 0; ind < neighborhoods.size(); ++ind)
				edge_l1_edge_use_count +=
					static_cast<size_t>(neighborhoods[ind].count);
		const int gate_count = TwoLayerGateScalarCount();
		if (gate_count == 0) {
			two_layer_gate_values_.assign(
			static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
		two_layer_gate_scalar_values_cache_.clear();
		two_layer_gate_body_values_cache_.clear();
		two_layer_gate_moment_values_cache_.clear();
		if (edge_l1_active) {
			two_layer_gate_edge_l1_values_.assign(
				static_cast<size_t>(cfg.size())
				* TwoLayerGateEdgeL1SourceCount() * 3, 0.0);
			for (int ind = 0; ind < cfg.size(); ++ind) {
				CalcTwoLayerGateEdgeL1ValuesOnly(
					neighborhoods[ind],
					two_layer_gate_edge_l1_value_buffer_,
					ind);
				double* dst = two_layer_gate_edge_l1_values_.data()
					+ static_cast<size_t>(ind)
						* TwoLayerGateEdgeL1SourceCount() * 3;
					std::copy(two_layer_gate_edge_l1_value_buffer_.begin(),
					          two_layer_gate_edge_l1_value_buffer_.end(),
					          dst);
				}
				PrepareTwoLayerGateEdgeL1WeightedValues(
					cfg.size(), edge_l1_edge_use_count);
				PrepareTwoLayerEdgeGateTypeScaleCache(neighborhoods);
			} else {
				two_layer_gate_edge_l1_values_.clear();
				two_layer_gate_edge_l1_weighted_values_.clear();
				two_layer_gate_edge_l1_weights_by_source_.clear();
				PrepareTwoLayerEdgeGateTypeScaleCache(neighborhoods);
				}
				two_layer_gate_values_from_edge_cache_ready_ = false;
				InvalidateTwoLayerGateTanhMuCache();
			active_second_layer_gate_values_ = saved_second_gate_values;
			return;
		}
	if (two_layer_gate_required_moments_.empty()
	    || two_layer_gate_required_moment_indices_.empty())
		BuildTwoLayerGateProductProgram();
	const int cached_moment_count =
		static_cast<int>(two_layer_gate_required_moment_indices_.size());
	const size_t expected_scalar_size =
		static_cast<size_t>(cfg.size()) * gate_count;
	const size_t expected_body_size =
		body_linear_combo
			? static_cast<size_t>(cfg.size()) * TwoLayerGateBodyOrderCount()
			: 0;
	const size_t expected_moment_size =
		static_cast<size_t>(cfg.size()) * cached_moment_count;
	const size_t expected_gate_value_size =
		static_cast<size_t>(cfg.size()) * radial_func_count;
	const size_t expected_edge_l1_size =
		edge_l1_active
			? static_cast<size_t>(cfg.size())
				* TwoLayerGateEdgeL1SourceCount() * 3
			: 0;
		if (!multi_layer_gate_enabled_
		    && two_layer_gate_values_from_edge_cache_ready_
		    && two_layer_gate_values_.size() == expected_gate_value_size
	    && two_layer_gate_scalar_values_cache_.size() == expected_scalar_size
		    && two_layer_gate_body_values_cache_.size() == expected_body_size
		    && two_layer_gate_moment_values_cache_.size() == expected_moment_size
		    && two_layer_gate_edge_l1_values_.size() == expected_edge_l1_size) {
			if (edge_l1_active)
				PrepareTwoLayerGateEdgeL1WeightedValues(
					cfg.size(), edge_l1_edge_use_count);
			else
				two_layer_gate_edge_l1_weighted_values_.clear();
				PrepareTwoLayerEdgeGateTypeScaleCache(neighborhoods);
				InvalidateTwoLayerGateTanhMuCache();
				active_second_layer_gate_values_ = saved_second_gate_values;
				return;
			}
	two_layer_gate_values_from_edge_cache_ready_ = false;
	InvalidateTwoLayerGateTanhMuCache();
	two_layer_gate_values_.resize(expected_gate_value_size);
	two_layer_gate_scalar_values_cache_.resize(expected_scalar_size);
	if (body_linear_combo)
		two_layer_gate_body_values_cache_.resize(expected_body_size);
	else
		two_layer_gate_body_values_cache_.clear();
	two_layer_gate_moment_values_cache_.resize(expected_moment_size);
		if (edge_l1_active)
			two_layer_gate_edge_l1_values_.assign(expected_edge_l1_size, 0.0);
		else {
			two_layer_gate_edge_l1_values_.clear();
			two_layer_gate_edge_l1_weighted_values_.clear();
			two_layer_gate_edge_l1_weights_by_source_.clear();
		}

	const std::vector<double>* saved_gate_values = active_two_layer_gate_values_;
	active_two_layer_gate_values_ = nullptr;
	for (int ind = 0; ind < cfg.size(); ++ind) {
		CalcTwoLayerGateScalarValuesOnly(neighborhoods[ind],
		                                  sh_gate_scalar_values_,
		                                  ind);
		double* cached_scalars = two_layer_gate_scalar_values_cache_.data()
			+ static_cast<size_t>(ind) * gate_count;
		double* cached_moments = two_layer_gate_moment_values_cache_.data()
			+ static_cast<size_t>(ind) * cached_moment_count;
		for (int i = 0; i < cached_moment_count; ++i)
			cached_moments[i] =
				moment_vals[two_layer_gate_required_moment_indices_[i]];
		for (int q = 0; q < gate_count; ++q) {
			(void)TwoLayerGateScalarMomentIndex(q);
			cached_scalars[q] = sh_gate_scalar_values_[q];
		}
		double* cached_gate_values = two_layer_gate_values_.data()
			+ static_cast<size_t>(ind) * radial_func_count;
		if (body_linear_combo) {
			double* cached_body_values = two_layer_gate_body_values_cache_.data()
				+ static_cast<size_t>(ind) * TwoLayerGateBodyOrderCount();
			ComputeTwoLayerGateBodySignals(cached_scalars, cached_body_values);
			ComputeTwoLayerGateMuSignals(cached_body_values, cached_gate_values);
		} else if (TwoLayerGateUsesFullScalarWeights()) {
			(void)cached_gate_values;
		} else {
			ERROR("SUS2-SH two-layer gate model has an unknown mode: " + two_layer_gate_mode_);
		}
		if (edge_l1_active) {
			CalcTwoLayerGateEdgeL1ValuesOnly(
				neighborhoods[ind],
				two_layer_gate_edge_l1_value_buffer_,
				ind);
			double* edge_l1_values = two_layer_gate_edge_l1_values_.data()
				+ static_cast<size_t>(ind)
					* TwoLayerGateEdgeL1SourceCount() * 3;
			std::copy(two_layer_gate_edge_l1_value_buffer_.begin(),
			          two_layer_gate_edge_l1_value_buffer_.end(),
			          edge_l1_values);
		}
		}
		if (TwoLayerGateUsesFullScalarWeights())
			ComputeTwoLayerGateFullMuSignalsForAtoms(cfg.size());
		if (edge_l1_active)
			PrepareTwoLayerGateEdgeL1WeightedValues(
				cfg.size(), edge_l1_edge_use_count);
		else
			two_layer_gate_edge_l1_weighted_values_.clear();
		if (!edge_l1_active)
			two_layer_gate_edge_l1_weights_by_source_.clear();
			PrepareTwoLayerEdgeGateTypeScaleCache(neighborhoods);
			active_two_layer_gate_values_ = saved_gate_values;
			active_second_layer_gate_values_ = saved_second_gate_values;
		}

void MLMTPR::PrepareSecondLayerGateValues(Configuration& cfg, const Neighborhoods& neighborhoods)
{
	if (!multi_layer_gate_enabled_)
		return;
	if (static_cast<int>(second_layer_gate_weights_.size())
	    != SecondLayerGateWeightCount())
		ERROR("SUS2-SH second-layer gate metadata has inconsistent sizes");
	if (static_cast<int>(second_layer_gate_scalar_body_orders_.size())
	    != static_cast<int>(second_layer_gate_scalar_indices_.size())
	    || static_cast<int>(second_layer_gate_mu_body_orders_.size()) != radial_func_count)
		BuildSecondLayerGateBodyOrderBuckets();
	if (second_layer_gate_required_moments_.empty()
	    || second_layer_gate_required_moment_indices_.empty())
		BuildSecondLayerGateProductProgram();

	const bool body_linear_combo = SecondLayerGateUsesBodyLinearCombo();
	const int gate_count = SecondLayerGateScalarCount();
	const int cached_moment_count =
		static_cast<int>(second_layer_gate_required_moment_indices_.size());
	const size_t expected_scalar_size =
		static_cast<size_t>(cfg.size()) * gate_count;
	const size_t expected_body_size =
		body_linear_combo
			? static_cast<size_t>(cfg.size()) * SecondLayerGateBodyOrderCount()
			: 0;
	const size_t expected_moment_size =
		static_cast<size_t>(cfg.size()) * cached_moment_count;
	const size_t expected_gate_value_size =
		static_cast<size_t>(cfg.size()) * radial_func_count;
	second_layer_gate_values_.resize(expected_gate_value_size);
	second_layer_gate_scalar_values_cache_.resize(expected_scalar_size);
	if (body_linear_combo)
		second_layer_gate_body_values_cache_.resize(expected_body_size);
	else
		second_layer_gate_body_values_cache_.clear();
	second_layer_gate_moment_values_cache_.resize(expected_moment_size);

	for (int ind = 0; ind < cfg.size(); ++ind) {
		CalcSecondLayerGateScalarValuesOnly(neighborhoods[ind],
		                                    sh_gate_scalar_values_,
		                                    ind);
		double* cached_scalars = second_layer_gate_scalar_values_cache_.data()
			+ static_cast<size_t>(ind) * gate_count;
		double* cached_moments = second_layer_gate_moment_values_cache_.data()
			+ static_cast<size_t>(ind) * cached_moment_count;
		for (int i = 0; i < cached_moment_count; ++i)
			cached_moments[i] =
				moment_vals[second_layer_gate_required_moment_indices_[i]];
		for (int q = 0; q < gate_count; ++q)
			cached_scalars[q] = sh_gate_scalar_values_[q];
		double* cached_gate_values = second_layer_gate_values_.data()
			+ static_cast<size_t>(ind) * radial_func_count;
		if (body_linear_combo) {
			double* cached_body_values = second_layer_gate_body_values_cache_.data()
				+ static_cast<size_t>(ind) * SecondLayerGateBodyOrderCount();
			ComputeSecondLayerGateBodySignals(cached_scalars, cached_body_values);
			ComputeSecondLayerGateMuSignals(cached_body_values, cached_gate_values);
		} else if (SecondLayerGateUsesFullScalarWeights()) {
			(void)cached_gate_values;
		} else {
			ERROR("SUS2-SH second-layer gate model has an unknown mode: "
			      + second_layer_gate_mode_);
		}
	}
	if (SecondLayerGateUsesFullScalarWeights())
		ComputeSecondLayerGateFullMuSignalsForAtoms(cfg.size());
}

		void MLMTPR::PrepareTwoLayerGateEdgeL1WeightedValues(
			int atom_count,
			size_t edge_use_count)
	{
	if (!HasNonzeroTwoLayerGateEdgeL1Weights()) {
		two_layer_gate_edge_l1_weighted_values_.clear();
		two_layer_gate_edge_l1_weights_by_source_.clear();
		return;
	}
	const int source_count = TwoLayerGateEdgeL1SourceCount();
		if (atom_count <= 0 || source_count <= 0 || radial_func_count <= 0) {
			two_layer_gate_edge_l1_weighted_values_.clear();
			two_layer_gate_edge_l1_weights_by_source_.clear();
			return;
		}
		const double* edge_l1_weights = TwoLayerGateEdgeL1WeightData();
		const size_t expected_h_size =
			static_cast<size_t>(atom_count) * source_count * 3;
		if (two_layer_gate_edge_l1_values_.size() != expected_h_size)
			ERROR("SUS2-SH edge L1 gate value cache has inconsistent size");
		two_layer_gate_edge_l1_weights_by_source_.resize(
			static_cast<size_t>(source_count) * radial_func_count);
		for (int source = 0; source < source_count; ++source) {
			double* weight_col =
				two_layer_gate_edge_l1_weights_by_source_.data()
				+ static_cast<size_t>(source) * radial_func_count;
			for (int mu = 0; mu < radial_func_count; ++mu)
				weight_col[mu] =
					edge_l1_weights[static_cast<size_t>(mu) * source_count + source];
		}

		two_layer_gate_edge_l1_weighted_values_.assign(
			static_cast<size_t>(atom_count) * radial_func_count * 3, 0.0);
		for (int atom = 0; atom < atom_count; ++atom) {
			const double* h_atom = two_layer_gate_edge_l1_values_.data()
				+ static_cast<size_t>(atom) * source_count * 3;
				double* u_atom = two_layer_gate_edge_l1_weighted_values_.data()
					+ static_cast<size_t>(atom) * radial_func_count * 3;
				for (int mu = 0; mu < radial_func_count; ++mu) {
					const double* weight_row =
						edge_l1_weights + static_cast<size_t>(mu) * source_count;
					double u0 = 0.0;
					double u1 = 0.0;
					double u2 = 0.0;
					for (int source = 0; source < source_count; ++source) {
						const double w = weight_row[source];
						const double* h = h_atom + source * 3;
						u0 += w * h[0];
						u1 += w * h[1];
						u2 += w * h[2];
				}
				double* u = u_atom + mu * 3;
				u[0] = u0;
				u[1] = u1;
				u[2] = u2;
			}
		}

		if (EdgeL1CacheProfileEnabledOnRank0()) {
			std::cout << "[SUS2_SH_EDGE_L1_CACHE_PROFILE]"
			          << " weighted_cache_atoms=" << atom_count
			          << " weighted_cache_sources=" << source_count
			          << " weighted_cache_mu=" << radial_func_count
			          << " weighted_cache_edge_uses=" << edge_use_count
			          << std::endl;
		}
	}

const double* MLMTPR::TwoLayerGateNeighborSignals(const Neighborhood& nbh, int neighbor_index) const
{
	if (active_two_layer_gate_values_ == nullptr)
		return nullptr;
	if (neighbor_index < 0 || neighbor_index >= nbh.count)
		return nullptr;
	const int atom_index = nbh.inds[neighbor_index];
	return TwoLayerGateAtomSignals(atom_index);
}

const double* MLMTPR::PrepareTwoLayerGateEdgeL1NeighborSignals(
	const Neighborhood& nbh,
	int neighbor_index,
	const double* base_signal_by_mu,
	const double* edge_sh_values,
	int& neighbor_atom_index_for_tanh)
{
	if (!HasNonzeroTwoLayerGateEdgeL1Weights())
		return base_signal_by_mu;
	if (active_two_layer_gate_values_ == nullptr)
		return base_signal_by_mu;
	if (edge_sh_values == nullptr)
		return base_signal_by_mu;
	if (neighbor_index < 0 || neighbor_index >= nbh.count)
		return base_signal_by_mu;

	const int source_count = TwoLayerGateEdgeL1SourceCount();
	if (source_count <= 0)
		return base_signal_by_mu;
	const int atom_index = nbh.inds[neighbor_index];
	if (atom_index < 0)
		return base_signal_by_mu;
	if (radial_func_count <= 0
	    || active_two_layer_gate_values_->size() % radial_func_count != 0)
		ERROR("SUS2-SH two-layer gate mu signal cache has inconsistent size");
	const size_t expected_size =
		(active_two_layer_gate_values_->size() / radial_func_count)
		* static_cast<size_t>(source_count) * 3;
	if (two_layer_gate_edge_l1_values_.size() != expected_size)
		ERROR("SUS2-SH edge L1 gate value cache has inconsistent size");
	const int atom_count =
		static_cast<int>(active_two_layer_gate_values_->size() / radial_func_count);
	if (atom_index >= atom_count)
		ERROR("SUS2-SH edge L1 gate neighbor index is out of range");

		if (static_cast<int>(two_layer_gate_edge_l1_signal_buffer_.size())
		    != radial_func_count)
			two_layer_gate_edge_l1_signal_buffer_.resize(radial_func_count);

		for (int mu = 0; mu < radial_func_count; ++mu)
			two_layer_gate_edge_l1_signal_buffer_[mu] =
				base_signal_by_mu == nullptr ? 0.0 : base_signal_by_mu[mu];

			const double y1[3] = {
				edge_sh_values[1],
				edge_sh_values[2],
				edge_sh_values[3]
			};
			const double* edge_l1_weights = TwoLayerGateEdgeL1WeightData();
			const size_t expected_weighted_size =
				static_cast<size_t>(atom_count) * radial_func_count * 3;
			if (two_layer_gate_edge_l1_weighted_values_.size()
			    == expected_weighted_size) {
			const double* weighted_values =
				two_layer_gate_edge_l1_weighted_values_.data()
				+ static_cast<size_t>(atom_index) * radial_func_count * 3;
			for (int mu = 0; mu < radial_func_count; ++mu) {
				const double* u = weighted_values + mu * 3;
				two_layer_gate_edge_l1_signal_buffer_[mu] +=
					u[0] * y1[0] + u[1] * y1[1] + u[2] * y1[2];
			}
		} else {
			if (static_cast<int>(two_layer_gate_edge_l1_chi_buffer_.size())
			    != source_count)
				two_layer_gate_edge_l1_chi_buffer_.resize(source_count);
			const double* edge_l1_values =
				two_layer_gate_edge_l1_values_.data()
				+ static_cast<size_t>(atom_index) * source_count * 3;
			for (int source = 0; source < source_count; ++source) {
				const double* h = edge_l1_values + source * 3;
				two_layer_gate_edge_l1_chi_buffer_[source] =
					h[0] * y1[0] + h[1] * y1[1] + h[2] * y1[2];
				}
				for (int mu = 0; mu < radial_func_count; ++mu) {
					const double* weight_row =
						edge_l1_weights + static_cast<size_t>(mu) * source_count;
					double extra = 0.0;
					for (int source = 0; source < source_count; ++source)
						extra +=
							weight_row[source]
							* two_layer_gate_edge_l1_chi_buffer_[source];
					two_layer_gate_edge_l1_signal_buffer_[mu] += extra;
				}
			}
		neighbor_atom_index_for_tanh = -1;
		return two_layer_gate_edge_l1_signal_buffer_.data();
	}

void MLMTPR::AccumulateTwoLayerGateEdgeL1WeightGradForPair(
	const Neighborhood& nbh,
	int neighbor_index,
	const double* edge_sh_values,
	const double* gate_adjoint_by_mu,
	std::vector<double>& out_grad_accumulator)
{
	if (!TwoLayerGateEdgeL1Enabled())
		return;
	if (edge_sh_values == nullptr || gate_adjoint_by_mu == nullptr)
		return;
	if (neighbor_index < 0 || neighbor_index >= nbh.count)
		return;
	const int source_count = TwoLayerGateEdgeL1SourceCount();
	if (source_count <= 0)
		return;
	const int atom_index = nbh.inds[neighbor_index];
	if (atom_index < 0)
		return;
	const size_t expected_size =
		static_cast<size_t>(source_count) * 3
		* (two_layer_gate_values_.empty()
			? 0
			: two_layer_gate_values_.size() / radial_func_count);
	if (two_layer_gate_edge_l1_values_.size() != expected_size)
		ERROR("SUS2-SH edge L1 gate value cache has inconsistent size");
	const int atom_count =
		static_cast<int>(two_layer_gate_edge_l1_values_.size()
			/ (static_cast<size_t>(source_count) * 3));
	if (atom_index >= atom_count)
		ERROR("SUS2-SH edge L1 gate neighbor index is out of range");
		if (static_cast<int>(out_grad_accumulator.size()) < CoeffCount())
			out_grad_accumulator.resize(CoeffCount());

		const double* edge_l1_values = two_layer_gate_edge_l1_values_.data()
			+ static_cast<size_t>(atom_index) * source_count * 3;
		if (static_cast<int>(two_layer_gate_edge_l1_chi_buffer_.size())
		    != source_count)
			two_layer_gate_edge_l1_chi_buffer_.resize(source_count);
		const double y1[3] = {
			edge_sh_values[1],
			edge_sh_values[2],
			edge_sh_values[3]
		};
		for (int source = 0; source < source_count; ++source) {
			const double* h = edge_l1_values + source * 3;
			two_layer_gate_edge_l1_chi_buffer_[source] =
				h[0] * y1[0] + h[1] * y1[1] + h[2] * y1[2];
		}

		double* grad_edge_l1 =
			out_grad_accumulator.data() + TwoLayerGateEdgeL1WeightOffset();
		for (int mu = 0; mu < radial_func_count; ++mu) {
			const double adjoint = gate_adjoint_by_mu[mu];
			if (adjoint == 0.0)
				continue;
			double* grad_row = grad_edge_l1 + mu * source_count;
			for (int source = 0; source < source_count; ++source) {
				const double chi = two_layer_gate_edge_l1_chi_buffer_[source];
				if (chi == 0.0)
					continue;
				grad_row[source] += adjoint * chi;
			}
		}
	}

void MLMTPR::AccumulateTwoLayerGateEdgeL1SourceAdjointsForPair(
	const Neighborhood& nbh,
	int neighbor_index,
	const double* edge_sh_values,
	const double* gate_adjoint_by_mu,
	std::vector<double>& out_source_adjoints)
{
	if (!HasNonzeroTwoLayerGateEdgeL1Weights()
	    || active_two_layer_gate_adjoints_ == nullptr
	    || edge_sh_values == nullptr
	    || gate_adjoint_by_mu == nullptr
	    || out_source_adjoints.empty())
		return;
	if (neighbor_index < 0 || neighbor_index >= nbh.count)
		return;
	const int source_count = TwoLayerGateEdgeL1SourceCount();
	const int atom_index = nbh.inds[neighbor_index];
	if (source_count <= 0 || atom_index < 0)
		return;
	const size_t atom_stride = static_cast<size_t>(source_count) * 3;
	if (out_source_adjoints.size() % atom_stride != 0)
		ERROR("SUS2-SH edge L1 source adjoint cache has inconsistent size");
	const int atom_count =
		static_cast<int>(out_source_adjoints.size() / atom_stride);
	if (atom_index >= atom_count)
		ERROR("SUS2-SH edge L1 source adjoint atom index is out of range");
	const size_t expected_transpose_size =
		static_cast<size_t>(source_count) * radial_func_count;
	const double* weights_by_source =
		two_layer_gate_edge_l1_weights_by_source_.size()
			== expected_transpose_size
		? two_layer_gate_edge_l1_weights_by_source_.data()
		: nullptr;
	const double* weights = TwoLayerGateEdgeL1WeightData();
	double* atom_adjoints = out_source_adjoints.data()
		+ static_cast<size_t>(atom_index) * atom_stride;
	const int y1_indices[3] = {1, 2, 3};
	for (int source = 0; source < source_count; ++source) {
		double source_adjoint = 0.0;
		if (weights_by_source != nullptr) {
			const double* weight_col = weights_by_source
				+ static_cast<size_t>(source) * radial_func_count;
			for (int mu = 0; mu < radial_func_count; ++mu)
				source_adjoint += gate_adjoint_by_mu[mu] * weight_col[mu];
		} else {
			for (int mu = 0; mu < radial_func_count; ++mu)
				source_adjoint += gate_adjoint_by_mu[mu]
					* weights[static_cast<size_t>(mu) * source_count + source];
		}
		if (source_adjoint == 0.0)
			continue;
		double* h_adjoints = atom_adjoints + source * 3;
		for (int m = 0; m < 3; ++m)
			h_adjoints[m] += source_adjoint * edge_sh_values[y1_indices[m]];
	}
}

void MLMTPR::AccumulateTwoLayerGateEdgeL1SourceCoordAdjointsForPair(
	const Neighborhood& nbh,
	int neighbor_index,
	const double* edge_sh_ders,
	const double* energy_gate_adjoint_by_mu,
	const Vector3* edge_der_weight,
	std::vector<double>& out_source_adjoints)
{
	if (!HasNonzeroTwoLayerGateEdgeL1Weights()
	    || active_two_layer_gate_adjoints_ == nullptr
	    || edge_sh_ders == nullptr
	    || energy_gate_adjoint_by_mu == nullptr
	    || edge_der_weight == nullptr
	    || out_source_adjoints.empty())
		return;
	if (neighbor_index < 0 || neighbor_index >= nbh.count)
		return;
	const int source_count = TwoLayerGateEdgeL1SourceCount();
	const int atom_index = nbh.inds[neighbor_index];
	if (source_count <= 0 || atom_index < 0)
		return;
	const size_t atom_stride = static_cast<size_t>(source_count) * 3;
	if (out_source_adjoints.size() % atom_stride != 0)
		ERROR("SUS2-SH edge L1 source coordinate adjoint cache has inconsistent size");
	const int atom_count =
		static_cast<int>(out_source_adjoints.size() / atom_stride);
	if (atom_index >= atom_count)
		ERROR("SUS2-SH edge L1 source coordinate adjoint atom index is out of range");
	const size_t expected_transpose_size =
		static_cast<size_t>(source_count) * radial_func_count;
	const double* weights_by_source =
		two_layer_gate_edge_l1_weights_by_source_.size()
			== expected_transpose_size
		? two_layer_gate_edge_l1_weights_by_source_.data()
		: nullptr;
	const double* weights = TwoLayerGateEdgeL1WeightData();
	double* atom_adjoints = out_source_adjoints.data()
		+ static_cast<size_t>(atom_index) * atom_stride;
	const int y1_indices[3] = {1, 2, 3};
	for (int source = 0; source < source_count; ++source) {
		double source_adjoint = 0.0;
		if (weights_by_source != nullptr) {
			const double* weight_col = weights_by_source
				+ static_cast<size_t>(source) * radial_func_count;
			for (int mu = 0; mu < radial_func_count; ++mu)
				source_adjoint += energy_gate_adjoint_by_mu[mu] * weight_col[mu];
		} else {
			for (int mu = 0; mu < radial_func_count; ++mu)
				source_adjoint += energy_gate_adjoint_by_mu[mu]
					* weights[static_cast<size_t>(mu) * source_count + source];
		}
		if (source_adjoint == 0.0)
			continue;
		double* h_adjoints = atom_adjoints + source * 3;
		for (int m = 0; m < 3; ++m) {
			const int dy_index = 3 * y1_indices[m];
			const double directional_y =
				(*edge_der_weight)[0] * edge_sh_ders[dy_index]
				+ (*edge_der_weight)[1] * edge_sh_ders[dy_index + 1]
				+ (*edge_der_weight)[2] * edge_sh_ders[dy_index + 2];
			h_adjoints[m] += source_adjoint * directional_y;
		}
	}
}

void MLMTPR::AccumulateTwoLayerGateEdgeL1WeightCoordGradForPair(
	const Neighborhood& nbh,
	int neighbor_index,
	const double* edge_sh_values,
	const double* edge_sh_ders,
	const double* energy_gate_adjoint_by_mu,
	const Vector3* edge_der_weight,
	std::vector<double>& out_grad_accumulator)
{
	if (!TwoLayerGateEdgeL1Enabled())
		return;
	if (edge_sh_values == nullptr || energy_gate_adjoint_by_mu == nullptr)
		return;
	const int source_count = TwoLayerGateEdgeL1SourceCount();
	if (source_count <= 0)
		return;
	if (neighbor_index < 0 || neighbor_index >= nbh.count)
		return;

	ComputeTwoLayerGateEdgeL1PairCoordTangents(
		nbh,
		neighbor_index,
		edge_sh_values,
		edge_sh_ders,
		edge_der_weight,
		two_layer_gate_edge_l1_chi_adj_buffer_);

	bool has_tangent = false;
	for (double tangent : two_layer_gate_edge_l1_chi_adj_buffer_)
		if (tangent != 0.0) {
			has_tangent = true;
			break;
		}
	if (!has_tangent)
		return;
		if (static_cast<int>(out_grad_accumulator.size()) < CoeffCount())
			out_grad_accumulator.resize(CoeffCount());

		double* grad_edge_l1 =
			out_grad_accumulator.data() + TwoLayerGateEdgeL1WeightOffset();
		for (int mu = 0; mu < radial_func_count; ++mu) {
			const double adjoint = energy_gate_adjoint_by_mu[mu];
			if (adjoint == 0.0)
				continue;
			double* grad_row = grad_edge_l1 + mu * source_count;
			for (int source = 0; source < source_count; ++source) {
				const double tangent =
					two_layer_gate_edge_l1_chi_adj_buffer_[source];
				if (tangent == 0.0)
					continue;
				grad_row[source] += adjoint * tangent;
			}
		}
	}

const double* MLMTPR::TwoLayerGateAtomSignals(int atom_index) const
{
	if (active_two_layer_gate_values_ == nullptr)
		return nullptr;
	if (atom_index < 0)
		return nullptr;
	if (radial_func_count <= 0
	    || active_two_layer_gate_values_->size() % radial_func_count != 0)
		ERROR("SUS2-SH two-layer gate mu signal cache has inconsistent size");
	const int atom_count =
		static_cast<int>(active_two_layer_gate_values_->size() / radial_func_count);
	if (atom_index < 0 || atom_index >= atom_count)
		ERROR("SUS2-SH two-layer gate neighbor index is out of range");
	return active_two_layer_gate_values_->data()
		+ static_cast<size_t>(atom_index) * radial_func_count;
}

double MLMTPR::TwoLayerGateNeighborSignal(const Neighborhood& nbh, int neighbor_index, int mu) const
{
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH two-layer gate mu index is out of range");
	const double* signals = TwoLayerGateNeighborSignals(nbh, neighbor_index);
	if (signals == nullptr)
		return 0.0;
	return signals[mu];
}

const double* MLMTPR::SecondLayerGateAtomSignals(int atom_index) const
{
	if (active_second_layer_gate_values_ == nullptr)
		return nullptr;
	if (atom_index < 0)
		return nullptr;
	if (radial_func_count <= 0
	    || active_second_layer_gate_values_->size() % radial_func_count != 0)
		ERROR("SUS2-SH second-layer gate mu signal cache has inconsistent size");
	const int atom_count =
		static_cast<int>(active_second_layer_gate_values_->size() / radial_func_count);
	if (atom_index < 0 || atom_index >= atom_count)
		ERROR("SUS2-SH second-layer gate neighbor index is out of range");
	return active_second_layer_gate_values_->data()
		+ static_cast<size_t>(atom_index) * radial_func_count;
}

const double* MLMTPR::SecondLayerGateNeighborSignals(
	const Neighborhood& nbh,
	int neighbor_index) const
{
	if (active_second_layer_gate_values_ == nullptr)
		return nullptr;
	if (neighbor_index < 0 || neighbor_index >= nbh.count)
		return nullptr;
	const int atom_index = nbh.inds[neighbor_index];
	return SecondLayerGateAtomSignals(atom_index);
}

double MLMTPR::SecondLayerGateNeighborSignal(
	const Neighborhood& nbh,
	int neighbor_index,
	int mu) const
{
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH second-layer gate mu index is out of range");
	const double* signals = SecondLayerGateNeighborSignals(nbh, neighbor_index);
	if (signals == nullptr)
		return 0.0;
	return signals[mu];
}

double* MLMTPR::SecondLayerGateNeighborAdjoints(
	const Neighborhood& nbh,
	int neighbor_index)
{
	if (active_second_layer_gate_adjoints_ == nullptr)
		return nullptr;
	if (neighbor_index < 0 || neighbor_index >= nbh.count)
		return nullptr;
	const int atom_index = nbh.inds[neighbor_index];
	if (atom_index < 0)
		return nullptr;
	if (radial_func_count <= 0
	    || active_second_layer_gate_adjoints_->size() % radial_func_count != 0)
		ERROR("SUS2-SH second-layer gate adjoint cache has inconsistent size");
	const int atom_count =
		static_cast<int>(active_second_layer_gate_adjoints_->size() / radial_func_count);
	if (atom_index >= atom_count)
		ERROR("SUS2-SH second-layer gate adjoint neighbor index is out of range");
	return active_second_layer_gate_adjoints_->data()
		+ static_cast<size_t>(atom_index) * radial_func_count;
}

void MLMTPR::AddSecondLayerGateMuAdjoint(
	const Neighborhood& nbh,
	int neighbor_index,
	int mu,
	double adjoint)
{
	if (active_second_layer_gate_adjoints_ == nullptr || adjoint == 0.0)
		return;
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH second-layer gate adjoint mu index is out of range");
	if (neighbor_index < 0 || neighbor_index >= nbh.count)
		return;
	const int atom_index = nbh.inds[neighbor_index];
	if (atom_index < 0)
		return;
	if (radial_func_count <= 0
	    || active_second_layer_gate_adjoints_->size() % radial_func_count != 0)
		ERROR("SUS2-SH second-layer gate adjoint cache has inconsistent size");
	const int atom_count =
		static_cast<int>(active_second_layer_gate_adjoints_->size() / radial_func_count);
	if (atom_index >= atom_count)
		ERROR("SUS2-SH second-layer gate adjoint neighbor index is out of range");
	(*active_second_layer_gate_adjoints_)[
		static_cast<size_t>(atom_index) * radial_func_count + mu] += adjoint;
}

void MLMTPR::AddTwoLayerGateMuAdjoint(const Neighborhood& nbh, int neighbor_index, int mu, double adjoint)
{
	if (active_two_layer_gate_adjoints_ == nullptr || adjoint == 0.0)
		return;
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH two-layer gate adjoint mu index is out of range");
	if (neighbor_index < 0 || neighbor_index >= nbh.count)
		return;
	const int atom_index = nbh.inds[neighbor_index];
	AddTwoLayerGateAtomMuAdjoint(atom_index, mu, adjoint);
}

void MLMTPR::AddTwoLayerGateAtomMuAdjoint(int atom_index, int mu, double adjoint)
{
	if (active_two_layer_gate_adjoints_ == nullptr || adjoint == 0.0)
		return;
	if (mu < 0 || mu >= radial_func_count)
		ERROR("SUS2-SH two-layer gate adjoint mu index is out of range");
	if (atom_index < 0)
		return;
	if (radial_func_count <= 0
	    || active_two_layer_gate_adjoints_->size() % radial_func_count != 0)
		ERROR("SUS2-SH two-layer gate adjoint cache has inconsistent size");
	const int atom_count =
		static_cast<int>(active_two_layer_gate_adjoints_->size() / radial_func_count);
	if (atom_index < 0 || atom_index >= atom_count)
		ERROR("SUS2-SH two-layer gate adjoint neighbor index is out of range");
	(*active_two_layer_gate_adjoints_)[
		static_cast<size_t>(atom_index) * radial_func_count + mu] += adjoint;
}

void MLMTPR::AccumulateTwoLayerGateForceChain(Configuration& cfg, const Neighborhoods& neighborhoods)
{
	bool has_readout_seed = false;
	if (TwoLayerGateReadoutEnabled())
		for (int q = 0; q < TwoLayerGateScalarCount(); ++q)
			if (TwoLayerGateReadoutCoeff(q + InnerReadoutScalarOffset()) != 0.0) {
				has_readout_seed = true;
				break;
			}
	if (!HasNonzeroTwoLayerGateWeights() && !has_readout_seed)
		return;
	if (two_layer_gate_adjoints_.size()
	    != static_cast<size_t>(cfg.size()) * radial_func_count)
		ERROR("SUS2-SH two-layer gate adjoint cache has inconsistent size");

	const std::vector<double>* saved_gate_values = active_two_layer_gate_values_;
	std::vector<double>* saved_gate_adjoints = active_two_layer_gate_adjoints_;
	const std::vector<double>* saved_second_gate_values =
		active_second_layer_gate_values_;
	std::vector<double>* saved_second_gate_adjoints =
		active_second_layer_gate_adjoints_;
	active_two_layer_gate_values_ = nullptr;
	active_two_layer_gate_adjoints_ = nullptr;
	if (multi_layer_gate_enabled_) {
		if (second_layer_gate_values_.size()
		    != static_cast<size_t>(cfg.size()) * radial_func_count)
			PrepareSecondLayerGateValues(cfg, neighborhoods);
		second_layer_gate_adjoints_.assign(
			static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
		active_second_layer_gate_values_ = &second_layer_gate_values_;
		active_second_layer_gate_adjoints_ = &second_layer_gate_adjoints_;
	} else {
		active_second_layer_gate_values_ = nullptr;
		active_second_layer_gate_adjoints_ = nullptr;
	}

	std::vector<double> scalar_seeds(TwoLayerGateScalarCount(), 0.0);
	std::vector<double> body_seed_scratch;
	std::vector<double>& full_scalar_seed_cache =
		two_layer_full_scalar_seed_scratch_;
	std::vector<double>& body_combo_seed_cache =
		two_layer_body_combo_seed_scratch_;
	const int gate_count = TwoLayerGateScalarCount();
	const int body_count = TwoLayerGateBodyOrderCount();
	const bool full_seed_blas =
		TwoLayerGateUsesFullScalarWeights() && !EffectGateTanhProjection()
		&& gate_count > 0
		&& two_layer_gate_adjoints_.size()
			== static_cast<size_t>(cfg.size()) * radial_func_count;
	const bool body_combo_seed_blas =
		TwoLayerGateUsesBodyLinearCombo()
		&& gate_count > 0
		&& body_count > 0
		&& two_layer_gate_adjoints_.size()
			== static_cast<size_t>(cfg.size()) * radial_func_count;
	const double* body_combo_scalar_weights =
		body_combo_seed_blas ? TwoLayerGateScalarWeightData() : nullptr;
	if (full_seed_blas) {
		full_scalar_seed_cache.resize(
			static_cast<size_t>(cfg.size()) * gate_count);
		cblas_dgemm(CblasRowMajor,
		            CblasNoTrans,
		            CblasNoTrans,
		            cfg.size(),
		            gate_count,
		            radial_func_count,
		            1.0,
		            two_layer_gate_adjoints_.data(),
		            radial_func_count,
		            TwoLayerGateFullWeightMatrixData(),
		            gate_count,
		            0.0,
		            full_scalar_seed_cache.data(),
		            gate_count);
	}
	if (body_combo_seed_blas) {
		body_combo_seed_cache.resize(
			static_cast<size_t>(cfg.size()) * body_count);
		cblas_dgemm(CblasRowMajor,
		            CblasNoTrans,
		            CblasNoTrans,
		            cfg.size(),
		            body_count,
		            radial_func_count,
		            1.0,
		            two_layer_gate_adjoints_.data(),
		            radial_func_count,
		            TwoLayerGateBodyMixWeightMatrixData(),
		            body_count,
		            0.0,
		            body_combo_seed_cache.data(),
		            body_count);
	}
	for (int ind = 0; ind < cfg.size(); ++ind) {
		const double* gate_adjoints = two_layer_gate_adjoints_.data()
			+ static_cast<size_t>(ind) * radial_func_count;
		bool has_adjoint = false;
		for (int mu = 0; mu < radial_func_count; ++mu) {
			const double adjoint = gate_adjoints[mu];
			if (adjoint == 0.0)
				continue;
			has_adjoint = true;
		}
		if (!has_adjoint && !has_readout_seed)
			continue;
		double* scalar_seed_values = scalar_seeds.data();
		if (full_seed_blas) {
			scalar_seed_values = full_scalar_seed_cache.data()
				+ static_cast<size_t>(ind) * gate_count;
		} else if (body_combo_seed_blas) {
			const double* body_seeds = body_combo_seed_cache.data()
				+ static_cast<size_t>(ind) * body_count;
			for (int q = 0; q < gate_count; ++q) {
				const int body_index = two_layer_gate_scalar_body_orders_[q] - 2;
				scalar_seeds[q] =
					body_seeds[body_index] * body_combo_scalar_weights[q];
			}
		} else {
			AccumulateTwoLayerGateScalarSeedsFromMuAdjoints(
				gate_adjoints, scalar_seeds.data(), body_seed_scratch, ind);
		}
		if (has_readout_seed) {
			const double center_linear = linear_coeffs[neighborhoods[ind].my_type];
			for (int q = 0; q < gate_count; ++q)
				scalar_seed_values[q] +=
					center_linear * TwoLayerGateReadoutCoeff(q + InnerReadoutScalarOffset());
			has_adjoint = true;
		}
		if (!has_adjoint)
			continue;
		const Neighborhood& nbh = neighborhoods[ind];
		CalcTwoLayerGateWeightedScalarDersForScalarSeeds(
			nbh, sh_gate_component_ders_, ind, scalar_seed_values);
		for (int j = 0; j < nbh.count; ++j) {
			const Vector3& gate_der = sh_gate_component_ders_[j];
			cfg.force(ind) += gate_der;
			cfg.force(nbh.inds[j]) -= gate_der;
			for (int a = 0; a < 3; ++a)
				for (int b = 0; b < 3; ++b)
					cfg.stresses[a][b] -= gate_der[a] * nbh.vecs[j][b];
		}
	}

	active_two_layer_gate_values_ = saved_gate_values;
	active_two_layer_gate_adjoints_ = saved_gate_adjoints;
	active_second_layer_gate_values_ = saved_second_gate_values;
	active_second_layer_gate_adjoints_ = saved_second_gate_adjoints;
	if (multi_layer_gate_enabled_)
		AccumulateSecondLayerGateForceChain(cfg, neighborhoods);
}

void MLMTPR::AccumulateSecondLayerGateForceChain(
	Configuration& cfg,
	const Neighborhoods& neighborhoods)
{
	if (!multi_layer_gate_enabled_)
		return;
	if (second_layer_gate_adjoints_.size()
	    != static_cast<size_t>(cfg.size()) * radial_func_count)
		ERROR("SUS2-SH second-layer gate adjoint cache has inconsistent size");

	std::vector<double> scalar_seeds(SecondLayerGateScalarCount(), 0.0);
	std::vector<double> body_seed_scratch;
	std::vector<double>& full_scalar_seed_cache =
		second_layer_full_scalar_seed_scratch_;
	std::vector<double>& body_combo_seed_cache =
		second_layer_body_combo_seed_scratch_;
	const int gate_count = SecondLayerGateScalarCount();
	const int body_count = SecondLayerGateBodyOrderCount();
	const bool full_seed_blas =
		SecondLayerGateUsesFullScalarWeights()
		&& gate_count > 0
		&& second_layer_gate_adjoints_.size()
			== static_cast<size_t>(cfg.size()) * radial_func_count;
	const bool body_combo_seed_blas =
		SecondLayerGateUsesBodyLinearCombo()
		&& gate_count > 0
		&& body_count > 0
		&& second_layer_gate_adjoints_.size()
			== static_cast<size_t>(cfg.size()) * radial_func_count;
	const double* body_combo_scalar_weights =
		body_combo_seed_blas ? SecondLayerGateScalarWeightData() : nullptr;
	if (full_seed_blas) {
		full_scalar_seed_cache.resize(
			static_cast<size_t>(cfg.size()) * gate_count);
		cblas_dgemm(CblasRowMajor,
		            CblasNoTrans,
		            CblasNoTrans,
		            cfg.size(),
		            gate_count,
		            radial_func_count,
		            1.0,
		            second_layer_gate_adjoints_.data(),
		            radial_func_count,
		            SecondLayerGateFullWeightMatrixData(),
		            gate_count,
		            0.0,
		            full_scalar_seed_cache.data(),
		            gate_count);
	}
	if (body_combo_seed_blas) {
		body_combo_seed_cache.resize(
			static_cast<size_t>(cfg.size()) * body_count);
		cblas_dgemm(CblasRowMajor,
		            CblasNoTrans,
		            CblasNoTrans,
		            cfg.size(),
		            body_count,
		            radial_func_count,
		            1.0,
		            second_layer_gate_adjoints_.data(),
		            radial_func_count,
		            SecondLayerGateBodyMixWeightMatrixData(),
		            body_count,
		            0.0,
		            body_combo_seed_cache.data(),
		            body_count);
	}
	for (int ind = 0; ind < cfg.size(); ++ind) {
		const double* gate_adjoints = second_layer_gate_adjoints_.data()
			+ static_cast<size_t>(ind) * radial_func_count;
		bool has_adjoint = false;
		for (int mu = 0; mu < radial_func_count; ++mu)
			if (gate_adjoints[mu] != 0.0) {
				has_adjoint = true;
				break;
			}
		if (!has_adjoint)
			continue;
		const double* scalar_seed_values = scalar_seeds.data();
		if (full_seed_blas) {
			scalar_seed_values = full_scalar_seed_cache.data()
				+ static_cast<size_t>(ind) * gate_count;
		} else if (body_combo_seed_blas) {
			const double* body_seeds = body_combo_seed_cache.data()
				+ static_cast<size_t>(ind) * body_count;
			for (int q = 0; q < gate_count; ++q) {
				const int body_index = second_layer_gate_scalar_body_orders_[q] - 2;
				scalar_seeds[q] =
					body_seeds[body_index] * body_combo_scalar_weights[q];
			}
		} else {
			AccumulateSecondLayerGateScalarSeedsFromMuAdjoints(
				gate_adjoints, scalar_seeds.data(), body_seed_scratch);
		}
		const Neighborhood& nbh = neighborhoods[ind];
		CalcSecondLayerGateWeightedScalarDersForScalarSeeds(
			nbh, sh_gate_component_ders_, ind, scalar_seed_values);
		for (int j = 0; j < nbh.count; ++j) {
			const Vector3& gate_der = sh_gate_component_ders_[j];
			cfg.force(ind) += gate_der;
			cfg.force(nbh.inds[j]) -= gate_der;
			for (int a = 0; a < 3; ++a)
				for (int b = 0; b < 3; ++b)
					cfg.stresses[a][b] -= gate_der[a] * nbh.vecs[j][b];
		}
	}
}

void MLMTPR::CalcE(Configuration& cfg)
{
	if (!TwoLayerGateEnabled() && !OuterUsesAdaptiveRadialCoefficients()) {
		AnyLocalMLIP::CalcE(cfg);
		return;
	}
	// Gated site energies require the other centers' environments. Preserve
	// any force, stress and site labels on the caller's configuration.
	Configuration prediction(cfg);
	CalcEnergyAndSiteEnergies(prediction);
	cfg.energy = prediction.energy;
	cfg.has_energy(true);
}

void MLMTPR::CalcEFS(Configuration& cfg)
{
	Neighborhoods neighborhoods(cfg, CutOff());
	CalcEFS(cfg, neighborhoods);
}

void MLMTPR::CalcEFS(Configuration& cfg, const Neighborhoods& neighborhoods)
{
	if (NeedsOuterUpdate() || UseStreamedMix(false)) {
		DirectionalRequest request;
		request.forces = request.stress = true;
		EvaluateDirectionalGate(cfg, neighborhoods, request);
		if (HasZBL() && ZBLEvaluationEnabled()) ZBL().AddTo(cfg);
		return;
	}
	if (OuterUsesAdaptiveRadialCoefficients()) {
		CalcAdaptiveRadialEFS(cfg, neighborhoods, true);
		return;
	}
			if (!RequiresTwoLayerGateEvaluation()) {
				const bool build_static_full_cache = two_layer_full_edge_cache_for_next_calc_;
				two_layer_full_edge_cache_for_next_calc_ = false;
				two_layer_reuse_full_edge_cache_once_ = false;
				two_layer_forward_final_moment_cache_ready_ = false;
				active_two_layer_gate_values_ = nullptr;
				active_two_layer_gate_adjoints_ = nullptr;
				active_two_layer_edge_cache_atom_index_ = -1;

				ResetEFS(cfg);
				PrepareEvalCaches();
				if (is_sh_potential_ && CalcStaticSHEFSFast(cfg, neighborhoods, build_static_full_cache)) {
					if (HasZBL() && ZBLEvaluationEnabled()) {
						if (neighborhoods.cutoff + 1.0e-12 >= ZBL().MaxOuterCutoff())
							ZBL().AddTo(cfg, neighborhoods);
						else
							ZBL().AddTo(cfg);
					}
					return;
				}
				cfg.has_energy(true);
				cfg.has_forces(true);
				cfg.has_stresses(true);
				cfg.has_site_energies(true);
				cfg.cal_se.resize(cfg.size());
				cfg.cal_se0.resize(cfg.size());
				cfg.type_mean.resize(cfg.unique_elems.size());
				FillWithZero(cfg.type_mean);

				for (int ind = 0; ind < cfg.size(); ++ind) {
					const Neighborhood& nbh = neighborhoods[ind];
					buff_site_energy_0 = 0.0;
					buff_site_energy_ = 0.0;
					buff_site_energy_ders_.resize(nbh.count);
					MLMTPR::CalcSiteEnergyDers(nbh);
					cfg.cal_se[ind] = buff_site_energy_;
					cfg.cal_se0[ind] = buff_site_energy_0;
					cfg.energy += buff_site_energy_;

					for (int j = 0; j < nbh.count; ++j) {
						cfg.force(ind) += buff_site_energy_ders_[j];
						cfg.force(nbh.inds[j]) -= buff_site_energy_ders_[j];
					}
					for (int j = 0; j < nbh.count; ++j)
						for (int a = 0; a < 3; ++a)
							for (int b = 0; b < 3; ++b)
								cfg.stresses[a][b] -=
									buff_site_energy_ders_[j][a] * nbh.vecs[j][b];
				}
				if (HasZBL() && ZBLEvaluationEnabled()) {
					if (neighborhoods.cutoff + 1.0e-12 >= ZBL().MaxOuterCutoff())
						ZBL().AddTo(cfg, neighborhoods);
					else
						ZBL().AddTo(cfg);
				}
				return;
			}

	ResetEFS(cfg);
	PrepareEvalCaches();
		const bool build_full_edge_cache =
			two_layer_full_edge_cache_for_next_calc_;
		two_layer_full_edge_cache_for_next_calc_ = false;
		two_layer_reuse_full_edge_cache_once_ = false;
		two_layer_forward_final_moment_cache_ready_ = false;
			const bool profile_two_layer = TwoLayerProfileEnabledOnRank0();
			const double profile_start = profile_two_layer ? TwoLayerProfileNow() : 0.0;
			BuildTwoLayerEdgePrimitiveCache(neighborhoods, true, build_full_edge_cache, true);
			PrepareTwoLayerGateValues(cfg, neighborhoods);
			const bool has_nonzero_edge_l1_weights =
				HasNonzeroTwoLayerGateEdgeL1Weights();
		const double profile_after_prepare =
			profile_two_layer ? TwoLayerProfileNow() : 0.0;
				two_layer_gate_adjoints_.assign(
					static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
				if (has_nonzero_edge_l1_weights)
					two_layer_gate_edge_l1_adjoints_.assign(
						static_cast<size_t>(cfg.size())
						* TwoLayerGateEdgeL1SourceCount() * 3, 0.0);
			else
				two_layer_gate_edge_l1_adjoints_.clear();
			active_two_layer_gate_values_ = &two_layer_gate_values_;
			active_two_layer_gate_adjoints_ = &two_layer_gate_adjoints_;
		const bool cache_forward_final_moments =
			build_full_edge_cache && alpha_moments_count > 0;
		if (cache_forward_final_moments) {
			two_layer_final_moment_values_cache_.resize(
				static_cast<size_t>(cfg.size()) * alpha_moments_count);
			two_layer_final_moment_ders_cache_.resize(
				static_cast<size_t>(cfg.size()) * alpha_moments_count);
			two_layer_forward_energy_gate_adjoints_cache_.assign(
				static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
		}

	cfg.has_energy(true);
	cfg.has_forces(true);
	cfg.has_stresses(true);
	cfg.has_site_energies(true);
	cfg.cal_se.resize(cfg.size());
	cfg.cal_se0.resize(cfg.size());
	cfg.type_mean.resize(cfg.unique_elems.size());
	FillWithZero(cfg.type_mean);

	for (int ind = 0; ind < cfg.size(); ind++) {
		const Neighborhood& nbh = neighborhoods[ind];
		buff_site_energy_0 = 0;
		buff_site_energy_ = 0;
		buff_site_energy_ders_.resize(nbh.count);
			active_two_layer_edge_cache_atom_index_ = ind;
			CalcSiteEnergyDers(nbh);
			if (cache_forward_final_moments) {
				const size_t offset =
					static_cast<size_t>(ind) * alpha_moments_count;
				std::copy(moment_vals,
				          moment_vals + alpha_moments_count,
				          two_layer_final_moment_values_cache_.data() + offset);
				std::copy(site_energy_ders_wrt_moments_.begin(),
				          site_energy_ders_wrt_moments_.end(),
				          two_layer_final_moment_ders_cache_.data() + offset);
			}
			cfg.cal_se[ind] = buff_site_energy_;
			cfg.cal_se0[ind] = buff_site_energy_0;
			cfg.energy += buff_site_energy_;

		for (int j = 0; j < nbh.count; j++) {
			cfg.force(ind) += buff_site_energy_ders_[j];
			cfg.force(nbh.inds[j]) -= buff_site_energy_ders_[j];
		}

		for (int j = 0; j < nbh.count; j++)
			for (int a = 0; a < 3; a++)
				for (int b = 0; b < 3; b++)
					cfg.stresses[a][b] -= buff_site_energy_ders_[j][a] * nbh.vecs[j][b];
	}
		const double profile_after_main =
			profile_two_layer ? TwoLayerProfileNow() : 0.0;
		if (cache_forward_final_moments) {
			two_layer_forward_energy_gate_adjoints_cache_ =
				two_layer_gate_adjoints_;
			two_layer_forward_final_moment_cache_ready_ =
				cfg.size() > 0
				&& HasTwoLayerEdgePrimitiveCache(0, true, true)
				&& two_layer_final_moment_values_cache_.size()
					== static_cast<size_t>(cfg.size()) * alpha_moments_count
				&& two_layer_final_moment_ders_cache_.size()
					== static_cast<size_t>(cfg.size()) * alpha_moments_count
				&& two_layer_forward_energy_gate_adjoints_cache_.size()
					== static_cast<size_t>(cfg.size()) * radial_func_count;
		}
		active_two_layer_edge_cache_atom_index_ = -1;
		active_two_layer_gate_values_ = nullptr;
		active_two_layer_gate_adjoints_ = nullptr;
		AccumulateTwoLayerGateForceChain(cfg, neighborhoods);
		AccumulateTwoLayerGateEdgeL1ForceChain(cfg, neighborhoods);
		ReportPureWExecution();
	if (profile_two_layer) {
		const double profile_end = TwoLayerProfileNow();
		RecordTwoLayerForwardProfile(
			cfg.size(),
			profile_end - profile_start,
			profile_after_prepare - profile_start,
			profile_after_main - profile_after_prepare,
			profile_end - profile_after_main);
	}
		two_layer_reuse_full_edge_cache_once_ =
			build_full_edge_cache && cfg.size() > 0
			&& HasTwoLayerEdgePrimitiveCache(0, true, true);
		if (two_layer_reuse_full_edge_cache_once_) SaveEdgeCacheKey(neighborhoods);
		if (HasZBL() && ZBLEvaluationEnabled()) {
			if (neighborhoods.cutoff + 1.0e-12 >= ZBL().MaxOuterCutoff())
				ZBL().AddTo(cfg, neighborhoods);
			else
				ZBL().AddTo(cfg);
			}
		}

double MLMTPR::CalcSiteEnergyValue(const Neighborhood& nbh,
                                   double* out_site_energy0)
{
	if (OuterUsesAdaptiveRadialCoefficients())
		ERROR("SUS2-SH adaptive radial coefficients require full-configuration evaluation; neighborhood-only site energy is unsupported");
	if (nbh.my_type >= species_count)
		throw MlipException("Too few species count in the MTP potential!");

	if (is_sh_potential_ && TwoLayerResidualEnabled()) {
		if (static_cast<int>(two_layer_residual_e0_coeffs_.size()) != alpha_scalar_moments)
			two_layer_residual_e0_coeffs_.assign(alpha_scalar_moments, 0.0);

		const bool saved_residual = two_layer_residual_enabled_;
		const std::vector<double>* saved_gate_values = active_two_layer_gate_values_;
		std::vector<double>* saved_gate_adjoints = active_two_layer_gate_adjoints_;
		const std::vector<double> saved_linear_coeffs = linear_coeffs;
		std::vector<double> saved_e0_coeffs(alpha_scalar_moments, 0.0);
		for (int i = 0; i < alpha_scalar_moments; ++i)
			saved_e0_coeffs[i] = TwoLayerResidualE0Coeff(i);

		two_layer_residual_enabled_ = false;
		active_two_layer_gate_values_ = nullptr;
		active_two_layer_gate_adjoints_ = nullptr;
		for (int i = 0; i < alpha_scalar_moments; ++i)
			linear_coeffs[species_count + i] = saved_e0_coeffs[i];
		for (int i = 0; i < species_count; ++i)
			linear_coeffs[i] = 1.0;
		double e0_site_energy0 = 0.0;
		const double e0_energy =
			CalcSiteEnergyValue(nbh, &e0_site_energy0)
			+ saved_linear_coeffs[nbh.my_type] - 1.0;

		linear_coeffs = saved_linear_coeffs;
		for (int i = 0; i < species_count; ++i)
			linear_coeffs[i] = 1.0;
		active_two_layer_gate_values_ = saved_gate_values;
		active_two_layer_gate_adjoints_ = saved_gate_adjoints;
		double e1_site_energy0 = 0.0;
		const double e1_energy = CalcSiteEnergyValue(nbh, &e1_site_energy0);
		const double e1_one_body = regression_coeffs[nbh.my_type] + 1.0;

		two_layer_residual_enabled_ = saved_residual;
		active_two_layer_gate_values_ = saved_gate_values;
		active_two_layer_gate_adjoints_ = saved_gate_adjoints;
		linear_coeffs = saved_linear_coeffs;

		if (out_site_energy0 != nullptr)
			*out_site_energy0 = e1_site_energy0 + e0_site_energy0;
		return e1_energy + e0_energy - e1_one_body;
	}

	CalcBasisFuncs(nbh, basis_vals);
	double site_energy0 = 0.0;
	double site_energy = regression_coeffs[nbh.my_type] + linear_coeffs[nbh.my_type];
	const double center_linear = UsesSpeciesReadout() ? 1.0 : linear_coeffs[nbh.my_type];
	const int readout_base = (alpha_scalar_moments ? ScalarReadoutCoeffIndex(nbh.my_type, 0) : 0) - LinearCoeffOffset();
	for (int i = 0; i < alpha_scalar_moments; ++i) {
		const double scalar_value = basis_vals[1 + i];
		const double term = linear_coeffs[readout_base + i]
		                  * linear_mults[i]
		                  * scalar_value
		                  * center_linear;
		site_energy += term;
		site_energy0 += term;
		max_linear[i] = std::max(max_linear[i],
		                         std::abs(linear_coeffs[readout_base + i]
		                                  * scalar_value));
	}
	if (TwoLayerGateReadoutEnabled()) {
		const int gate_count = TwoLayerGateScalarCount();
		const int cache_atom_index = active_two_layer_edge_cache_atom_index_;
		const size_t cache_offset =
			cache_atom_index >= 0
				? static_cast<size_t>(cache_atom_index) * gate_count
				: 0;
		const double* gate_scalars = nullptr;
		if (cache_atom_index >= 0
		    && cache_offset + gate_count <= two_layer_gate_scalar_values_cache_.size()) {
			gate_scalars = two_layer_gate_scalar_values_cache_.data() + cache_offset;
		} else {
			CalcTwoLayerGateScalarValuesOnly(
				nbh, sh_gate_scalar_values_, cache_atom_index);
			gate_scalars = sh_gate_scalar_values_.data();
		}
		double readout_value = TwoLayerGateReadoutIncludesConstant() ? TwoLayerGateReadoutCoeff(0) : 0.0;
		for (int q = 0; q < gate_count; ++q)
			readout_value += TwoLayerGateReadoutCoeff(q + InnerReadoutScalarOffset()) * gate_scalars[q];
		const double term = center_linear * readout_value;
		site_energy += term;
		site_energy0 += term;
	}

	if (!is_sh_potential_
	    && p_RadialBasis->GetRBTypeString() == "RBChebyshev_repuls") {
		const double multiplier = 10000.0;
		for (int j = 0; j < nbh.count; ++j)
			if (nbh.dists[j] < p_RadialBasis->min_dist)
				site_energy += multiplier
					* (exp(-10 * (nbh.dists[j] - 1))
					   - exp(-10 * (p_RadialBasis->min_dist - 1)));
	}

	if (out_site_energy0 != nullptr)
		*out_site_energy0 = site_energy0;
	return site_energy;
}

void MLMTPR::CalcEnergyAndSiteEnergies(Configuration& cfg)
{
	Neighborhoods neighborhoods(cfg, CutOff());
	CalcEnergyAndSiteEnergies(cfg, neighborhoods);
}

void MLMTPR::CalcEnergyAndSiteEnergies(Configuration& cfg,
                                       const Neighborhoods& neighborhoods)
{
	CalcEnergyAndSiteEnergiesImpl(cfg, neighborhoods, nullptr);
}

void MLMTPR::CalcEnergyAndSiteEnergiesWithSHBodyOrderContributions(
	Configuration& cfg,
	const Neighborhoods& neighborhoods,
	std::vector<double>& out_energy_by_body_order)
{
	if (UsesSpeciesReadout())
		ERROR("body-order energy decomposition is not qualified for species readout");
	CalcEnergyAndSiteEnergiesImpl(
		cfg, neighborhoods, &out_energy_by_body_order);
}

void MLMTPR::CalcEnergyAndSiteEnergiesImpl(
	Configuration& cfg,
	const Neighborhoods& neighborhoods,
	std::vector<double>* out_energy_by_body_order)
{
	if (NeedsOuterUpdate() || (!out_energy_by_body_order && UseStreamedMix(false))) {
		if (out_energy_by_body_order) ERROR("Directional gates do not support body-order decomposition");
		EvaluateDirectionalGate(cfg, neighborhoods, DirectionalRequest());
		if (HasZBL() && ZBLEvaluationEnabled()) cfg.energy+=ZBL().ComputeEnergy(cfg);
		return;
	}
	if (OuterUsesAdaptiveRadialCoefficients()) {
		if (out_energy_by_body_order != nullptr)
			ERROR("SUS2-SH adaptive radial coefficients do not yet support body-order energy decomposition");
		CalcAdaptiveRadialEFS(cfg, neighborhoods, false);
		return;
	}
	cfg.energy = 0.0;
	memset(&cfg.stresses[0][0], 0, sizeof(Matrix3));
	cfg.has_energy(true);
	cfg.has_forces(false);
	cfg.has_stresses(false);
	cfg.has_site_energies(true);
	cfg.cal_se.resize(cfg.size());
	cfg.cal_se0.resize(cfg.size());
	cfg.type_mean.resize(cfg.unique_elems.size());
	FillWithZero(cfg.type_mean);

	PrepareEvalCaches();
	const bool collect_body_orders = out_energy_by_body_order != nullptr;
	if (collect_body_orders) {
		if (!HasSHBodyOrderBlocks())
			ERROR("guard-compression block monotonic loss requires a non-residual SUS2-SH model with sh_scalar_info metadata");
		out_energy_by_body_order->assign(sh_body_order_ + 1, 0.0);
	}
	const bool use_two_layer_gate = RequiresTwoLayerGateEvaluation();
	if (!use_two_layer_gate) {
		two_layer_full_edge_cache_for_next_calc_ = false;
		two_layer_reuse_full_edge_cache_once_ = false;
		two_layer_forward_final_moment_cache_ready_ = false;
		active_two_layer_gate_values_ = nullptr;
		active_two_layer_gate_adjoints_ = nullptr;
		active_two_layer_edge_cache_atom_index_ = -1;
	} else {
		two_layer_full_edge_cache_for_next_calc_ = false;
		two_layer_reuse_full_edge_cache_once_ = false;
		two_layer_forward_final_moment_cache_ready_ = false;
		BuildTwoLayerEdgePrimitiveCache(neighborhoods, false);
		PrepareTwoLayerGateValues(cfg, neighborhoods);
		active_two_layer_gate_values_ = &two_layer_gate_values_;
		active_two_layer_gate_adjoints_ = nullptr;
	}

	for (int ind = 0; ind < cfg.size(); ++ind) {
		if (use_two_layer_gate)
			active_two_layer_edge_cache_atom_index_ = ind;
		double site_energy0 = 0.0;
		const double site_energy =
			CalcSiteEnergyValue(neighborhoods[ind], &site_energy0);
		cfg.cal_se[ind] = site_energy;
		cfg.cal_se0[ind] = site_energy0;
		cfg.energy += site_energy;
		if (collect_body_orders) {
			const double center_linear = linear_coeffs[neighborhoods[ind].my_type];
			for (int i = 0; i < alpha_scalar_moments; ++i) {
				const int body_order = sh_scalar_info_[i].body_order;
				if (body_order < 2 || body_order > sh_body_order_)
					continue;
				(*out_energy_by_body_order)[body_order] +=
					center_linear
					* linear_coeffs[species_count + i]
					* linear_mults[i]
					* basis_vals[1 + i];
			}
		}
	}

	active_two_layer_edge_cache_atom_index_ = -1;
	if (use_two_layer_gate)
		active_two_layer_gate_values_ = nullptr;
	active_two_layer_gate_adjoints_ = nullptr;

	if (HasZBL() && ZBLEvaluationEnabled()) {
		if (neighborhoods.cutoff + 1.0e-12 >= ZBL().MaxOuterCutoff())
			cfg.energy += ZBL().ComputeEnergy(cfg, neighborhoods);
		else
			cfg.energy += ZBL().ComputeEnergy(cfg);
	}
}

void MLMTPR::AccumulateEFSCombinationGrad(Configuration& cfg,
	                                          std::vector<double>& ene_weight,
	                                          const std::vector<Vector3>& frc_weights,
                                          const Matrix3& str_weights,
                                          Array1D& out_grads_accumulator)
{
	Neighborhoods neighborhoods(cfg, CutOff());
	AccumulateEFSCombinationGrad(cfg, ene_weight, frc_weights, str_weights,
	                             out_grads_accumulator, neighborhoods);
}

void MLMTPR::AccumulateEFSCombinationGrad(Configuration& cfg,
                                          std::vector<double>& ene_weight,
                                          const std::vector<Vector3>& frc_weights,
                                          const Matrix3& str_weights,
                                          Array1D& out_grads_accumulator,
                                          const Neighborhoods& neighborhoods)
{
	if (NeedsOuterUpdate() || UseStreamedMix(true)) {
		DirectionalRequest request;
		request.gradient = &out_grads_accumulator;
		request.energy_weights = &ene_weight;
		request.force_weights = &frc_weights;
		request.stress_weights = &str_weights;
		EvaluateDirectionalGate(cfg, neighborhoods, request);
		return;
	}
	if (OuterUsesAdaptiveRadialCoefficients()) {
		AccumulateAdaptiveRadialCombinationGrad(
			cfg, neighborhoods, ene_weight, frc_weights, str_weights,
			out_grads_accumulator);
		return;
	}
	if (!is_sh_potential_ || !two_layer_gate_enabled_) {
		if (is_sh_potential_ && !two_layer_gate_enabled_
		    && AccumulateStaticSHEFSCombinationGradFast(cfg, ene_weight, frc_weights,
		                                                str_weights, out_grads_accumulator,
		                                                neighborhoods))
			return;
		AnyLocalMLIP::AccumulateEFSCombinationGrad(cfg, ene_weight, frc_weights,
		                                           str_weights, out_grads_accumulator,
		                                           neighborhoods);
		return;
	}

	out_grads_accumulator.resize(CoeffCount());
	PrepareEvalCaches();
	const bool profile_two_layer = TwoLayerProfileEnabledOnRank0();
	const double profile_start = profile_two_layer ? TwoLayerProfileNow() : 0.0;
	const bool reuse_full_edge_cache =
		two_layer_reuse_full_edge_cache_once_
		&& EdgeCacheMatches(neighborhoods)
		&& neighborhoods.size() == two_layer_edge_cache_atom_count_
		&& neighborhoods.size() > 0
		&& HasTwoLayerEdgePrimitiveCache(0, true, true);
	const bool track_edge_l1_source =
		HasNonzeroTwoLayerGateEdgeL1Weights();
	const int edge_l1_source_count =
		track_edge_l1_source ? TwoLayerGateEdgeL1SourceCount() : 0;
	const size_t edge_l1_source_adjoint_size =
		static_cast<size_t>(cfg.size()) * edge_l1_source_count * 3;
	std::vector<double> reused_energy_edge_l1_source_adjoints;
	if (reuse_full_edge_cache && track_edge_l1_source
	    && two_layer_gate_edge_l1_adjoints_.size()
	        == edge_l1_source_adjoint_size)
		reused_energy_edge_l1_source_adjoints =
			two_layer_gate_edge_l1_adjoints_;
	two_layer_reuse_full_edge_cache_once_ = false;
	if (!reuse_full_edge_cache) {
		two_layer_forward_final_moment_cache_ready_=false;
		BuildTwoLayerEdgePrimitiveCache(neighborhoods, true);
	}
	PrepareTwoLayerGateValues(cfg, neighborhoods);
	PrepareFastConfigEdgeWeightsAndWdy(cfg, neighborhoods, frc_weights, str_weights);
		const double profile_after_prepare =
			profile_two_layer ? TwoLayerProfileNow() : 0.0;
		two_layer_gate_adjoints_.assign(
			static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
		if (track_edge_l1_source)
			two_layer_gate_edge_l1_adjoints_.assign(
				edge_l1_source_adjoint_size, 0.0);
		else
			two_layer_gate_edge_l1_adjoints_.clear();
		if (multi_layer_gate_enabled_) {
			if (second_layer_gate_values_.size()
			    != static_cast<size_t>(cfg.size()) * radial_func_count)
				PrepareSecondLayerGateValues(cfg, neighborhoods);
			second_layer_gate_adjoints_.assign(
				static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
		}

		const std::vector<double>* saved_gate_values = active_two_layer_gate_values_;
		std::vector<double>* saved_gate_adjoints = active_two_layer_gate_adjoints_;
		const std::vector<double>* saved_second_gate_values =
			active_second_layer_gate_values_;
		std::vector<double>* saved_second_gate_adjoints =
			active_second_layer_gate_adjoints_;
		const std::vector<double>* saved_edge_l1_coord_loss =
			active_two_layer_gate_edge_l1_coord_loss_;
		active_two_layer_gate_values_ = &two_layer_gate_values_;
		active_two_layer_gate_adjoints_ = &two_layer_gate_adjoints_;
		if (multi_layer_gate_enabled_) {
			active_second_layer_gate_values_ = &second_layer_gate_values_;
			active_second_layer_gate_adjoints_ = &second_layer_gate_adjoints_;
		} else {
			active_second_layer_gate_values_ = nullptr;
			active_second_layer_gate_adjoints_ = nullptr;
		}

	bool need_gate_chain_force_weight_grad = false;
	for (int ind = 0; ind < cfg.size() && !need_gate_chain_force_weight_grad; ++ind) {
		if (frc_weights[ind].NormSq() != 0.0)
			need_gate_chain_force_weight_grad = true;
	}
	if (!need_gate_chain_force_weight_grad)
		for (int a = 0; a < 3 && !need_gate_chain_force_weight_grad; ++a)
			for (int b = 0; b < 3; ++b)
				if (str_weights[a][b] != 0.0) {
					need_gate_chain_force_weight_grad = true;
					break;
				}
	if (need_gate_chain_force_weight_grad && TwoLayerGateEdgeL1Enabled()) {
		ComputeTwoLayerGateEdgeL1CoordLoss(
			neighborhoods,
			frc_weights,
			str_weights,
			two_layer_gate_edge_l1_coord_loss_);
		active_two_layer_gate_edge_l1_coord_loss_ =
			&two_layer_gate_edge_l1_coord_loss_;
	} else {
		two_layer_gate_edge_l1_coord_loss_.clear();
		active_two_layer_gate_edge_l1_coord_loss_ = nullptr;
	}

	std::vector<Vector3> se_ders_weights;
	for (int ind = 0; ind < cfg.size(); ++ind) {
		const Neighborhood& nbh = neighborhoods[ind];
		se_ders_weights.resize(nbh.count);
		FillWithZero(se_ders_weights);
		for (int j = 0; j < nbh.count; ++j) {
			se_ders_weights[j] += frc_weights[ind];
			se_ders_weights[j] -= frc_weights[nbh.inds[j]];
		}
		for (int j = 0; j < nbh.count; ++j)
			for (int a = 0; a < 3; ++a)
				for (int b = 0; b < 3; ++b)
					se_ders_weights[j][a] += str_weights[a][b] * nbh.vecs[j][b];

		bool grad_zero = true;
		for (int j = 0; j < nbh.count && grad_zero; ++j)
			for (int a = 0; a < 3; ++a)
				if (se_ders_weights[j][a] != 0.0) {
					grad_zero = false;
					break;
				}

		active_two_layer_edge_cache_atom_index_ = ind;
		AccumulateSHCombinationGrad(
			nbh,
			out_grads_accumulator,
			ene_weight[ind],
			grad_zero ? nullptr : se_ders_weights.data());
		if (TwoLayerGateReadoutEnabled())
			AccumulateTwoLayerGateReadoutCombinationGrad(
				nbh,
				out_grads_accumulator,
				ene_weight[ind],
				nullptr);
	}
		const double profile_after_main_grad =
			profile_two_layer ? TwoLayerProfileNow() : 0.0;
		active_two_layer_edge_cache_atom_index_ = -1;

		active_two_layer_gate_values_ = nullptr;
		active_two_layer_gate_adjoints_ = nullptr;
		if (multi_layer_gate_enabled_) {
			active_second_layer_gate_values_ = &second_layer_gate_values_;
			active_second_layer_gate_adjoints_ = &second_layer_gate_adjoints_;
		}

		std::vector<double> energy_gate_adjoints;
		std::vector<double> energy_second_gate_adjoints;
		std::vector<double> energy_second_gate_param_scratch;
		std::vector<double> energy_edge_l1_source_adjoints;
		std::vector<double> total_edge_l1_source_adjoints;
		if (need_gate_chain_force_weight_grad && track_edge_l1_source)
			total_edge_l1_source_adjoints.swap(
				two_layer_gate_edge_l1_adjoints_);
			if (need_gate_chain_force_weight_grad
			    && (TwoLayerGateWeightCount() > 0 || track_edge_l1_source)) {
			const size_t final_moment_cache_size =
				static_cast<size_t>(cfg.size()) * alpha_moments_count;
			const bool reuse_forward_final_moment_cache =
				reuse_full_edge_cache
				&& two_layer_forward_final_moment_cache_ready_
				&& two_layer_final_moment_values_cache_.size()
					== final_moment_cache_size
				&& two_layer_final_moment_ders_cache_.size()
					== final_moment_cache_size
				&& two_layer_forward_energy_gate_adjoints_cache_.size()
					== static_cast<size_t>(cfg.size()) * radial_func_count
				&& (!track_edge_l1_source
				    || reused_energy_edge_l1_source_adjoints.size()
				        == edge_l1_source_adjoint_size);
			if (reuse_forward_final_moment_cache) {
				energy_gate_adjoints =
					two_layer_forward_energy_gate_adjoints_cache_;
				if (track_edge_l1_source)
					energy_edge_l1_source_adjoints =
						reused_energy_edge_l1_source_adjoints;
			} else {
				energy_gate_adjoints.assign(
					static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
				two_layer_final_moment_values_cache_.assign(
					final_moment_cache_size, 0.0);
				two_layer_final_moment_ders_cache_.assign(
					final_moment_cache_size, 0.0);
				active_two_layer_gate_values_ = &two_layer_gate_values_;
				active_two_layer_gate_adjoints_ = &energy_gate_adjoints;
				if (track_edge_l1_source)
					two_layer_gate_edge_l1_adjoints_.assign(
						edge_l1_source_adjoint_size, 0.0);
				for (int ind = 0; ind < cfg.size(); ++ind) {
					active_two_layer_edge_cache_atom_index_ = ind;
					CalcSHSiteEnergyDers(neighborhoods[ind]);
					const size_t offset =
						static_cast<size_t>(ind) * alpha_moments_count;
					std::copy(moment_vals,
					          moment_vals + alpha_moments_count,
					          two_layer_final_moment_values_cache_.data() + offset);
					std::copy(site_energy_ders_wrt_moments_.begin(),
					          site_energy_ders_wrt_moments_.end(),
					          two_layer_final_moment_ders_cache_.data() + offset);
				}
				active_two_layer_edge_cache_atom_index_ = -1;
				active_two_layer_gate_values_ = nullptr;
				active_two_layer_gate_adjoints_ = nullptr;
				if (track_edge_l1_source)
					energy_edge_l1_source_adjoints.swap(
						two_layer_gate_edge_l1_adjoints_);
			}
		} else {
			two_layer_final_moment_values_cache_.clear();
			two_layer_final_moment_ders_cache_.clear();
		}
		if (need_gate_chain_force_weight_grad && track_edge_l1_source)
			two_layer_gate_edge_l1_adjoints_.swap(
				total_edge_l1_source_adjoints);
		two_layer_forward_final_moment_cache_ready_ = false;
		const double profile_after_energy_adjoint =
			profile_two_layer ? TwoLayerProfileNow() : 0.0;

	double profile_directional_s = 0.0;
	double profile_tangent_grad_s = 0.0;
			if (multi_layer_gate_enabled_)
				energy_second_gate_adjoints.assign(
					static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
			std::vector<double> effect_curvature_seed_cache;
			if (EffectGateTanhProjection()) effect_curvature_seed_cache.assign(
				static_cast<size_t>(cfg.size()) * TwoLayerGateScalarCount(), 0.0);
			std::vector<double> gate_directional_moment_tangent_cache;
		std::vector<char> gate_directional_moment_tangent_valid;
		std::vector<double> second_gate_chain_directional_values;
		if (!energy_gate_adjoints.empty()) {
			std::vector<Vector3> gate_chain_weights;
			std::vector<double> gate_scalar_tangents;
				std::vector<double> gate_body_tangents(TwoLayerGateBodyOrderCount(), 0.0);
				std::vector<double> gate_body_adjoint(TwoLayerGateBodyOrderCount(), 0.0);
			std::vector<double> gate_moment_tangents;
			std::vector<double> gate_chain_directional_values(
				static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
			if (multi_layer_gate_enabled_) {
				second_gate_chain_directional_values.assign(
					static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
				std::vector<double> second_gate_scalar_tangents;
				std::vector<double> second_gate_body_tangents(
					SecondLayerGateBodyOrderCount(), 0.0);
				const int second_gate_count = SecondLayerGateScalarCount();
				const int second_body_count = SecondLayerGateBodyOrderCount();
				const double* second_scalar_weights =
					SecondLayerGateUsesBodyLinearCombo()
						? SecondLayerGateScalarWeightData()
						: nullptr;
				const double* second_body_mix_weights =
					SecondLayerGateUsesBodyLinearCombo()
						? SecondLayerGateBodyMixWeightMatrixData()
						: nullptr;
				for (int ind = 0; ind < cfg.size(); ++ind) {
					const Neighborhood& nbh = neighborhoods[ind];
					gate_chain_weights.resize(nbh.count);
					FillWithZero(gate_chain_weights);
					bool grad_zero = true;
					for (int j = 0; j < nbh.count; ++j) {
						gate_chain_weights[j] += frc_weights[ind];
						gate_chain_weights[j] -= frc_weights[nbh.inds[j]];
					}
					for (int j = 0; j < nbh.count; ++j)
						for (int a = 0; a < 3; ++a)
							for (int b = 0; b < 3; ++b)
								gate_chain_weights[j][a] +=
									str_weights[a][b] * nbh.vecs[j][b];
					for (int j = 0; j < nbh.count && grad_zero; ++j)
						if (gate_chain_weights[j].NormSq() != 0.0)
							grad_zero = false;
					if (grad_zero)
						continue;
					CalcSecondLayerGateScalarDirectionalDerivatives(
						nbh,
						gate_chain_weights,
						second_gate_scalar_tangents,
						nullptr);
					double* directional_by_mu =
						second_gate_chain_directional_values.data()
						+ static_cast<size_t>(ind) * radial_func_count;
					if (SecondLayerGateUsesBodyLinearCombo()) {
						std::fill(second_gate_body_tangents.begin(),
						          second_gate_body_tangents.end(),
						          0.0);
						for (int q = 0; q < second_gate_count; ++q) {
							const int body_index =
								second_layer_gate_scalar_body_orders_[q] - 2;
							second_gate_body_tangents[body_index] +=
								second_scalar_weights[q]
								* second_gate_scalar_tangents[q];
						}
						for (int mu = 0; mu < radial_func_count; ++mu) {
							const double* body_mix =
								second_body_mix_weights
								+ static_cast<size_t>(mu) * second_body_count;
							for (int b = 0; b < second_body_count; ++b)
								directional_by_mu[mu] +=
									body_mix[b] * second_gate_body_tangents[b];
						}
					} else if (SecondLayerGateUsesFullScalarWeights()) {
						cblas_dgemv(CblasRowMajor,
						            CblasNoTrans,
						            radial_func_count,
						            second_gate_count,
						            1.0,
						            SecondLayerGateFullWeightMatrixData(),
						            second_gate_count,
						            second_gate_scalar_tangents.data(),
						            1,
						            0.0,
						            directional_by_mu,
						            1);
					} else {
						ERROR("SUS2-SH second-layer gate model has an unknown mode: "
						      + second_layer_gate_mode_);
					}
				}
			}
				if (alpha_moments_count > 0) {
					gate_directional_moment_tangent_cache.assign(
						static_cast<size_t>(cfg.size()) * alpha_moments_count, 0.0);
				gate_directional_moment_tangent_valid.assign(cfg.size(), 0);
			}
		const double profile_directional_start =
			profile_two_layer ? TwoLayerProfileNow() : 0.0;
		const int directional_gate_count = TwoLayerGateScalarCount();
		const int directional_body_count = TwoLayerGateBodyOrderCount();
		const double* directional_scalar_weights =
			TwoLayerGateUsesBodyLinearCombo()
				? TwoLayerGateScalarWeightData()
				: nullptr;
		const double* directional_body_mix_weights =
			TwoLayerGateUsesBodyLinearCombo()
				? TwoLayerGateBodyMixWeightMatrixData()
				: nullptr;
		const int directional_gate_weight_offset = TwoLayerGateWeightOffset();
		const int directional_body_mix_weight_offset = TwoLayerGateBodyMixWeightOffset();
		for (int ind = 0; ind < cfg.size(); ++ind) {
			const double* energy_gate_adjoint_by_mu =
				energy_gate_adjoints.data()
				+ static_cast<size_t>(ind) * radial_func_count;
			bool has_energy_gate_adjoint = false;
			for (int mu = 0; mu < radial_func_count; ++mu) {
				const double adjoint = energy_gate_adjoint_by_mu[mu];
				if (adjoint == 0.0)
					continue;
				has_energy_gate_adjoint = true;
			}
			bool has_energy_edge_l1_source_adjoint = false;
			if (!energy_edge_l1_source_adjoints.empty()) {
				const double* source_adjoints =
					energy_edge_l1_source_adjoints.data()
					+ static_cast<size_t>(ind) * edge_l1_source_count * 3;
				for (int source_component = 0;
				     source_component < edge_l1_source_count * 3;
				     ++source_component)
					if (source_adjoints[source_component] != 0.0) {
						has_energy_edge_l1_source_adjoint = true;
						break;
					}
			}
			const Neighborhood& nbh = neighborhoods[ind];
			gate_chain_weights.resize(nbh.count);
			FillWithZero(gate_chain_weights);
			bool grad_zero = true;
			for (int j = 0; j < nbh.count; ++j) {
				gate_chain_weights[j] += frc_weights[ind];
				gate_chain_weights[j] -= frc_weights[nbh.inds[j]];
			}
			for (int j = 0; j < nbh.count; ++j)
				for (int a = 0; a < 3; ++a)
					for (int b = 0; b < 3; ++b)
						gate_chain_weights[j][a] += str_weights[a][b] * nbh.vecs[j][b];
			for (int j = 0; j < nbh.count && grad_zero; ++j) {
				for (int a = 0; a < 3; ++a) {
					if (gate_chain_weights[j][a] != 0.0) {
						grad_zero = false;
						break;
					}
				}
			}
			if (grad_zero)
				continue;

			std::vector<double>* gate_moment_tangents_ptr =
				((has_energy_gate_adjoint
				  || has_energy_edge_l1_source_adjoint
				  || TwoLayerGateReadoutEnabled())
				 && !gate_directional_moment_tangent_cache.empty())
					? &gate_moment_tangents
					: nullptr;
				CalcTwoLayerGateScalarDirectionalDerivatives(nbh,
				                                             gate_chain_weights,
				                                             gate_scalar_tangents,
				                                             gate_moment_tangents_ptr,
				                                             ind,
				                                             second_gate_chain_directional_values.empty()
				                                             ? nullptr
				                                             : &second_gate_chain_directional_values);
			if (TwoLayerGateReadoutEnabled()) {
				if (gate_moment_tangents_ptr == nullptr)
					ERROR("SUS2-SH gate readout directional moment cache is unavailable");
				AccumulateTwoLayerGateReadoutDirectionalGrad(
					nbh,
					out_grads_accumulator,
					gate_chain_weights.data(),
					gate_scalar_tangents.data(),
					gate_moment_tangents.data(),
					ind);
			}
			if (gate_moment_tangents_ptr != nullptr
			    && static_cast<int>(gate_moment_tangents.size())
			        == alpha_moments_count) {
				const size_t offset =
					static_cast<size_t>(ind) * alpha_moments_count;
				std::copy(gate_moment_tangents.begin(),
				          gate_moment_tangents.end(),
				          gate_directional_moment_tangent_cache.begin()
				              + offset);
				gate_directional_moment_tangent_valid[ind] = 1;
			}
			double* directional_by_mu = gate_chain_directional_values.data()
				+ static_cast<size_t>(ind) * radial_func_count;
				if (TwoLayerGateUsesBodyLinearCombo()) {
					std::fill(gate_body_tangents.begin(), gate_body_tangents.end(), 0.0);
					for (int q = 0; q < directional_gate_count; ++q) {
						const int body_index = two_layer_gate_scalar_body_orders_[q] - 2;
						gate_body_tangents[body_index] +=
							directional_scalar_weights[q] * gate_scalar_tangents[q];
					}
					std::fill(gate_body_adjoint.begin(), gate_body_adjoint.end(), 0.0);
					for (int mu = 0; mu < radial_func_count; ++mu) {
						double directional = 0.0;
						const double energy_adjoint = energy_gate_adjoint_by_mu[mu];
						const double* body_mix = directional_body_mix_weights
							+ static_cast<size_t>(mu) * directional_body_count;
						for (int b = 0; b < directional_body_count; ++b) {
							const double tangent = gate_body_tangents[b];
							const double mix = body_mix[b];
							directional += mix * tangent;
							if (energy_adjoint != 0.0) {
								out_grads_accumulator[
									directional_body_mix_weight_offset
									+ mu * directional_body_count + b] +=
									energy_adjoint * tangent;
								gate_body_adjoint[b] += energy_adjoint * mix;
							}
						}
						directional_by_mu[mu] = directional;
					}
					for (int q = 0; q < directional_gate_count; ++q) {
						const int body_index = two_layer_gate_scalar_body_orders_[q] - 2;
						const double tangent = gate_scalar_tangents[q];
						const double adjoint = gate_body_adjoint[body_index];
						if (adjoint != 0.0)
							out_grads_accumulator[directional_gate_weight_offset + q] +=
								adjoint * tangent;
					}
				} else if (EffectGateTanhProjection()) {
					AccumulateEffectGateProjectionGrad(
						two_layer_gate_scalar_values_cache_.data() + static_cast<size_t>(ind) * directional_gate_count,
						energy_gate_adjoint_by_mu,
						out_grads_accumulator.data() + TwoLayerGateWeightOffset(),
						gate_scalar_tangents.data(), directional_by_mu,
						effect_curvature_seed_cache.data() + static_cast<size_t>(ind) * directional_gate_count,
						effect_gate_hidden_values_cache_.data() + static_cast<size_t>(ind) * EffectGateHiddenCount());
				} else if (TwoLayerGateUsesFullScalarWeights()) {
					const int gate_count = TwoLayerGateScalarCount();
					cblas_dgemv(CblasRowMajor,
					            CblasNoTrans,
					            radial_func_count,
					            gate_count,
					            1.0,
					            TwoLayerGateFullWeightMatrixData(),
					            gate_count,
					            gate_scalar_tangents.data(),
					            1,
					            0.0,
					            directional_by_mu,
					            1);
					if (has_energy_gate_adjoint)
						cblas_dger(CblasRowMajor,
						           radial_func_count,
						           gate_count,
						           1.0,
						           energy_gate_adjoint_by_mu,
						           1,
						           gate_scalar_tangents.data(),
						           1,
						           out_grads_accumulator.data() + TwoLayerGateWeightOffset(),
						           gate_count);
				} else {
					ERROR("SUS2-SH two-layer gate model has an unknown mode: " + two_layer_gate_mode_);
				}
		}
		if (profile_two_layer) {
			const double profile_after_directional = TwoLayerProfileNow();
			profile_directional_s +=
				profile_after_directional - profile_directional_start;
		}
			active_two_layer_gate_values_ = &two_layer_gate_values_;
			active_two_layer_gate_adjoints_ = &two_layer_gate_adjoints_;
			std::vector<double> neighbor_gate_tangent;
			const bool has_nonzero_edge_l1_weights =
				HasNonzeroTwoLayerGateEdgeL1Weights();
			const int edge_l1_source_count =
				has_nonzero_edge_l1_weights
					? TwoLayerGateEdgeL1SourceCount()
					: 0;
			const double* edge_l1_weights =
				has_nonzero_edge_l1_weights
					? TwoLayerGateEdgeL1WeightData()
					: nullptr;
			const double profile_tangent_start =
				profile_two_layer ? TwoLayerProfileNow() : 0.0;
		for (int ind = 0; ind < cfg.size(); ++ind) {
			const Neighborhood& nbh = neighborhoods[ind];
			neighbor_gate_tangent.resize(
				static_cast<size_t>(nbh.count) * radial_func_count);
			bool has_tangent = false;
				for (int j = 0; j < nbh.count; ++j) {
					const int atom_index = nbh.inds[j];
					const double* tangent_by_mu =
						gate_chain_directional_values.data()
						+ static_cast<size_t>(atom_index) * radial_func_count;
				double* neighbor_tangent_by_mu =
					neighbor_gate_tangent.data()
					+ static_cast<size_t>(j) * radial_func_count;
				for (int mu = 0; mu < radial_func_count; ++mu) {
					const double tangent = tangent_by_mu[mu];
						neighbor_tangent_by_mu[mu] = tangent;
						if (tangent != 0.0)
							has_tangent = true;
					}
						if (has_nonzero_edge_l1_weights) {
							Vector3 edge_der_weight = frc_weights[ind];
							edge_der_weight -= frc_weights[atom_index];
						for (int a = 0; a < 3; ++a)
							for (int b = 0; b < 3; ++b)
								edge_der_weight[a] +=
									str_weights[a][b] * nbh.vecs[j][b];
						ComputeTwoLayerGateEdgeL1PairCoordTangents(
							nbh,
							j,
							nullptr,
							nullptr,
							&edge_der_weight,
							two_layer_gate_edge_l1_chi_adj_buffer_);
							for (int mu = 0; mu < radial_func_count; ++mu) {
								const double* weight_row =
									edge_l1_weights
									+ static_cast<size_t>(mu) * edge_l1_source_count;
								double edge_tangent = 0.0;
								for (int source = 0;
								     source < edge_l1_source_count;
								     ++source)
									edge_tangent +=
										weight_row[source]
										* two_layer_gate_edge_l1_chi_adj_buffer_[source];
							neighbor_tangent_by_mu[mu] += edge_tangent;
							if (edge_tangent != 0.0)
								has_tangent = true;
						}
					}
				}
			const double* center_gate_tangent = TwoLayerGateUsesCenterGate()
				? gate_chain_directional_values.data()
					+ static_cast<size_t>(ind) * radial_func_count
				: nullptr;
			if (!has_tangent && center_gate_tangent != nullptr)
				for (int mu = 0; mu < radial_func_count; ++mu)
					if (center_gate_tangent[mu] != 0.0) {
						has_tangent = true;
						break;
					}
			if (has_tangent) {
				AccumulateSHGateTangentGrad(nbh,
				                            out_grads_accumulator,
				                            neighbor_gate_tangent,
				                            center_gate_tangent,
				                            ind);
			}
		}
		if (profile_two_layer)
			profile_tangent_grad_s += TwoLayerProfileNow() - profile_tangent_start;
		active_two_layer_gate_values_ = nullptr;
		active_two_layer_gate_adjoints_ = nullptr;
	}

	const double profile_gate_weight_start =
		profile_two_layer ? TwoLayerProfileNow() : 0.0;
	std::vector<double> gate_body_values_scratch(TwoLayerGateBodyOrderCount(), 0.0);
	ApplyPendingFusedGateX2PenaltyIntoAdjoints(cfg, neighborhoods, out_grads_accumulator);
	std::vector<double> gate_body_adjoint_scratch(TwoLayerGateBodyOrderCount(), 0.0);
	const int gate_count_for_weights = TwoLayerGateScalarCount();
	const int body_count_for_weights = TwoLayerGateBodyOrderCount();
	const bool full_gate_weight_blas =
		TwoLayerGateUsesFullScalarWeights() && !EffectGateTanhProjection()
		&& gate_count_for_weights > 0
		&& two_layer_gate_adjoints_.size()
			== static_cast<size_t>(cfg.size()) * radial_func_count
		&& two_layer_gate_scalar_values_cache_.size()
			== static_cast<size_t>(cfg.size()) * gate_count_for_weights;
	const bool body_combo_gate_weight_blas =
		TwoLayerGateUsesBodyLinearCombo()
		&& gate_count_for_weights > 0
		&& body_count_for_weights > 0
		&& two_layer_gate_adjoints_.size()
			== static_cast<size_t>(cfg.size()) * radial_func_count
		&& two_layer_gate_scalar_values_cache_.size()
			== static_cast<size_t>(cfg.size()) * gate_count_for_weights
		&& two_layer_gate_body_values_cache_.size()
			== static_cast<size_t>(cfg.size()) * body_count_for_weights;
	if (full_gate_weight_blas) {
		cblas_dgemm(CblasRowMajor,
		            CblasTrans,
		            CblasNoTrans,
		            radial_func_count,
		            gate_count_for_weights,
		            cfg.size(),
		            1.0,
		            two_layer_gate_adjoints_.data(),
		            radial_func_count,
		            two_layer_gate_scalar_values_cache_.data(),
		            gate_count_for_weights,
		            1.0,
		            out_grads_accumulator.data() + TwoLayerGateWeightOffset(),
		            gate_count_for_weights);
	} else if (body_combo_gate_weight_blas) {
		cblas_dgemm(CblasRowMajor,
		            CblasTrans,
		            CblasNoTrans,
		            radial_func_count,
		            body_count_for_weights,
		            cfg.size(),
		            1.0,
		            two_layer_gate_adjoints_.data(),
		            radial_func_count,
		            two_layer_gate_body_values_cache_.data(),
		            body_count_for_weights,
		            1.0,
		            out_grads_accumulator.data()
		                + TwoLayerGateBodyMixWeightOffset(),
		            body_count_for_weights);
		std::vector<double> body_adjoint_cache(
			static_cast<size_t>(cfg.size()) * body_count_for_weights, 0.0);
		cblas_dgemm(CblasRowMajor,
		            CblasNoTrans,
		            CblasNoTrans,
		            cfg.size(),
		            body_count_for_weights,
		            radial_func_count,
		            1.0,
		            two_layer_gate_adjoints_.data(),
		            radial_func_count,
		            TwoLayerGateBodyMixWeightMatrixData(),
		            body_count_for_weights,
		            0.0,
		            body_adjoint_cache.data(),
		            body_count_for_weights);
		double* scalar_weight_grads =
			out_grads_accumulator.data() + TwoLayerGateWeightOffset();
		for (int ind = 0; ind < cfg.size(); ++ind) {
			const double* scalar_values =
				two_layer_gate_scalar_values_cache_.data()
				+ static_cast<size_t>(ind) * gate_count_for_weights;
			const double* body_adjoint =
				body_adjoint_cache.data()
				+ static_cast<size_t>(ind) * body_count_for_weights;
			for (int q = 0; q < gate_count_for_weights; ++q) {
				const int body_index = two_layer_gate_scalar_body_orders_[q] - 2;
				scalar_weight_grads[q] +=
					body_adjoint[body_index] * scalar_values[q];
			}
		}
	} else {
		const double* body_mix_weights =
			TwoLayerGateUsesBodyLinearCombo()
				? TwoLayerGateBodyMixWeightMatrixData()
				: nullptr;
		const int gate_weight_offset = TwoLayerGateWeightOffset();
		const int body_mix_weight_offset = TwoLayerGateBodyMixWeightOffset();
		for (int ind = 0; ind < cfg.size(); ++ind) {
			const double* gate_adjoints_by_mu = two_layer_gate_adjoints_.data()
				+ static_cast<size_t>(ind) * radial_func_count;
			bool has_gate_adjoint = false;
			for (int mu = 0; mu < radial_func_count; ++mu) {
				const double adjoint = gate_adjoints_by_mu[mu];
				if (adjoint == 0.0)
					continue;
				has_gate_adjoint = true;
			}
			if (!has_gate_adjoint)
				continue;
			const int gate_count = TwoLayerGateScalarCount();
			const double* cached_scalars = nullptr;
			if (gate_count > 0 &&
				two_layer_gate_scalar_values_cache_.size() ==
					static_cast<size_t>(cfg.size()) * gate_count) {
				cached_scalars = two_layer_gate_scalar_values_cache_.data()
					+ static_cast<size_t>(ind) * gate_count;
			}
			if (cached_scalars == nullptr)
				CalcTwoLayerGateScalarValuesOnly(neighborhoods[ind],
				                                  sh_gate_scalar_values_,
				                                  ind);
			const double* scalar_values =
				(cached_scalars == nullptr) ? sh_gate_scalar_values_.data() : cached_scalars;
			if (TwoLayerGateUsesBodyLinearCombo()) {
				const double* cached_body_values = nullptr;
				if (two_layer_gate_body_values_cache_.size() ==
				    static_cast<size_t>(cfg.size()) * TwoLayerGateBodyOrderCount())
					cached_body_values = two_layer_gate_body_values_cache_.data()
						+ static_cast<size_t>(ind) * TwoLayerGateBodyOrderCount();
				const double* body_values = cached_body_values;
				if (body_values == nullptr) {
					ComputeTwoLayerGateBodySignals(scalar_values,
					                               gate_body_values_scratch.data());
					body_values = gate_body_values_scratch.data();
				}
				std::fill(gate_body_adjoint_scratch.begin(),
				          gate_body_adjoint_scratch.end(),
				          0.0);
				for (int mu = 0; mu < radial_func_count; ++mu) {
					const double gate_adjoint = gate_adjoints_by_mu[mu];
					if (gate_adjoint == 0.0)
						continue;
					const double* body_mix = body_mix_weights
						+ static_cast<size_t>(mu) * body_count_for_weights;
					for (int b = 0; b < body_count_for_weights; ++b) {
						const double body_value = body_values[b];
						out_grads_accumulator[
							body_mix_weight_offset
							+ mu * body_count_for_weights + b] +=
							gate_adjoint * body_value;
						gate_body_adjoint_scratch[b] +=
							gate_adjoint * body_mix[b];
					}
				}
				for (int q = 0; q < gate_count; ++q) {
					const int body_index = two_layer_gate_scalar_body_orders_[q] - 2;
					const double body_adjoint =
						gate_body_adjoint_scratch[body_index];
					if (body_adjoint != 0.0)
						out_grads_accumulator[gate_weight_offset + q] +=
							body_adjoint * scalar_values[q];
				}
			} else if (EffectGateTanhProjection()) {
				AccumulateEffectGateProjectionGrad(scalar_values, gate_adjoints_by_mu,
					out_grads_accumulator.data() + TwoLayerGateWeightOffset(), nullptr, nullptr, nullptr,
					effect_gate_hidden_values_cache_.data() + static_cast<size_t>(ind) * EffectGateHiddenCount());
			} else if (TwoLayerGateUsesFullScalarWeights()) {
				for (int mu = 0; mu < radial_func_count; ++mu) {
					const double gate_adjoint = gate_adjoints_by_mu[mu];
					if (gate_adjoint == 0.0)
						continue;
					for (int q = 0; q < gate_count; ++q)
						out_grads_accumulator[TwoLayerGateWeightIndex(mu, q)] +=
							gate_adjoint * scalar_values[q];
				}
			} else {
				ERROR("SUS2-SH two-layer gate model has an unknown mode: " + two_layer_gate_mode_);
			}
		}
	}
	const double profile_after_gate_weight =
		profile_two_layer ? TwoLayerProfileNow() : 0.0;

	const double profile_scalar_param_start =
		profile_two_layer ? TwoLayerProfileNow() : 0.0;
		if (HasNonzeroTwoLayerGateWeights()) {
			std::vector<Vector3> gate_der_weights;
				std::vector<double> scalar_gate_seeds(TwoLayerGateScalarCount(), 0.0);
				std::vector<double> scalar_energy_seeds(TwoLayerGateScalarCount(), 0.0);
				std::vector<double> scalar_seed_body_scratch;
				std::vector<double>& full_scalar_gate_seed_cache =
					two_layer_full_scalar_seed_scratch_;
				std::vector<double>& full_scalar_energy_seed_cache =
					two_layer_full_scalar_energy_seed_scratch_;
				std::vector<double>& body_combo_gate_seed_cache =
					two_layer_body_combo_seed_scratch_;
					std::vector<double>& body_combo_energy_seed_cache =
						two_layer_body_combo_energy_seed_scratch_;
					if (energy_gate_adjoints.empty()) {
						full_scalar_energy_seed_cache.clear();
						body_combo_energy_seed_cache.clear();
					}
				const int gate_count = TwoLayerGateScalarCount();
			const int body_count = TwoLayerGateBodyOrderCount();
			const bool full_seed_blas =
				TwoLayerGateUsesFullScalarWeights() && !EffectGateTanhProjection()
				&& gate_count > 0
				&& two_layer_gate_adjoints_.size()
					== static_cast<size_t>(cfg.size()) * radial_func_count;
			const bool body_combo_seed_blas =
				TwoLayerGateUsesBodyLinearCombo()
				&& gate_count > 0
				&& body_count > 0
				&& two_layer_gate_adjoints_.size()
					== static_cast<size_t>(cfg.size()) * radial_func_count;
			const double* body_combo_scalar_weights =
				body_combo_seed_blas ? TwoLayerGateScalarWeightData() : nullptr;
				if (full_seed_blas) {
					full_scalar_gate_seed_cache.resize(
						static_cast<size_t>(cfg.size()) * gate_count);
				cblas_dgemm(CblasRowMajor,
				            CblasNoTrans,
				            CblasNoTrans,
				            cfg.size(),
				            gate_count,
				            radial_func_count,
				            1.0,
				            two_layer_gate_adjoints_.data(),
				            radial_func_count,
				            TwoLayerGateFullWeightMatrixData(),
				            gate_count,
				            0.0,
				            full_scalar_gate_seed_cache.data(),
				            gate_count);
					if (!energy_gate_adjoints.empty()) {
						full_scalar_energy_seed_cache.resize(
							static_cast<size_t>(cfg.size()) * gate_count);
					cblas_dgemm(CblasRowMajor,
					            CblasNoTrans,
					            CblasNoTrans,
					            cfg.size(),
					            gate_count,
					            radial_func_count,
					            1.0,
					            energy_gate_adjoints.data(),
					            radial_func_count,
					            TwoLayerGateFullWeightMatrixData(),
					            gate_count,
					            0.0,
					            full_scalar_energy_seed_cache.data(),
					            gate_count);
				}
			}
				if (body_combo_seed_blas) {
					body_combo_gate_seed_cache.resize(
						static_cast<size_t>(cfg.size()) * body_count);
				cblas_dgemm(CblasRowMajor,
				            CblasNoTrans,
				            CblasNoTrans,
				            cfg.size(),
				            body_count,
				            radial_func_count,
				            1.0,
				            two_layer_gate_adjoints_.data(),
				            radial_func_count,
				            TwoLayerGateBodyMixWeightMatrixData(),
				            body_count,
				            0.0,
				            body_combo_gate_seed_cache.data(),
				            body_count);
					if (!energy_gate_adjoints.empty()) {
						body_combo_energy_seed_cache.resize(
							static_cast<size_t>(cfg.size()) * body_count);
					cblas_dgemm(CblasRowMajor,
					            CblasNoTrans,
					            CblasNoTrans,
					            cfg.size(),
					            body_count,
					            radial_func_count,
					            1.0,
					            energy_gate_adjoints.data(),
					            radial_func_count,
					            TwoLayerGateBodyMixWeightMatrixData(),
					            body_count,
					            0.0,
					            body_combo_energy_seed_cache.data(),
					            body_count);
				}
			}
			for (int ind = 0; ind < cfg.size(); ++ind) {
				const double* scalar_gate_seed_values = scalar_gate_seeds.data();
				const double* scalar_energy_seed_values = nullptr;
				if (full_seed_blas) {
					scalar_gate_seed_values =
						full_scalar_gate_seed_cache.data()
						+ static_cast<size_t>(ind) * gate_count;
					if (!full_scalar_energy_seed_cache.empty())
						scalar_energy_seed_values =
							full_scalar_energy_seed_cache.data()
							+ static_cast<size_t>(ind) * gate_count;
				} else if (body_combo_seed_blas) {
					const double* body_gate_seeds =
						body_combo_gate_seed_cache.data()
						+ static_cast<size_t>(ind) * body_count;
					for (int q = 0; q < gate_count; ++q) {
						const int body_index = two_layer_gate_scalar_body_orders_[q] - 2;
						scalar_gate_seeds[q] =
							body_gate_seeds[body_index]
							* body_combo_scalar_weights[q];
					}
					if (!body_combo_energy_seed_cache.empty()) {
						const double* body_energy_seeds =
							body_combo_energy_seed_cache.data()
							+ static_cast<size_t>(ind) * body_count;
						for (int q = 0; q < gate_count; ++q) {
							const int body_index =
								two_layer_gate_scalar_body_orders_[q] - 2;
							scalar_energy_seeds[q] =
								body_energy_seeds[body_index]
								* body_combo_scalar_weights[q];
						}
						scalar_energy_seed_values = scalar_energy_seeds.data();
					}
				} else {
					const double* gate_adjoints_by_mu = two_layer_gate_adjoints_.data()
						+ static_cast<size_t>(ind) * radial_func_count;
					AccumulateTwoLayerGateScalarSeedsFromMuAdjoints(
						gate_adjoints_by_mu,
						scalar_gate_seeds.data(),
						scalar_seed_body_scratch, ind);
					if (!energy_gate_adjoints.empty()) {
						const double* energy_gate_adjoints_by_mu =
							energy_gate_adjoints.data()
							+ static_cast<size_t>(ind) * radial_func_count;
						AccumulateTwoLayerGateScalarSeedsFromMuAdjoints(
							energy_gate_adjoints_by_mu,
							scalar_energy_seeds.data(),
							scalar_seed_body_scratch, ind);
						scalar_energy_seed_values = scalar_energy_seeds.data();
					} else {
						std::fill(scalar_energy_seeds.begin(),
						          scalar_energy_seeds.end(),
						          0.0);
					}
				}
				if (EffectGateTanhProjection() && !effect_curvature_seed_cache.empty()) {
					const double* curvature = effect_curvature_seed_cache.data() + static_cast<size_t>(ind) * gate_count;
					for (int q = 0; q < gate_count; ++q) scalar_gate_seeds[q] += curvature[q];
				}
				if (!full_seed_blas && !energy_gate_adjoints.empty()) {
					scalar_energy_seed_values = scalar_energy_seeds.data();
				}
				if (!full_seed_blas && energy_gate_adjoints.empty()) {
					scalar_energy_seed_values = nullptr;
				}
				const Neighborhood& nbh = neighborhoods[ind];
				const Vector3* gate_der_weights_ptr = nullptr;
				bool has_energy_gate_adjoint = false;
				if (scalar_energy_seed_values != nullptr)
					for (int q = 0; q < gate_count; ++q)
						if (scalar_energy_seed_values[q] != 0.0) {
							has_energy_gate_adjoint = true;
							break;
						}
				if (has_energy_gate_adjoint) {
					gate_der_weights.resize(nbh.count);
					FillWithZero(gate_der_weights);
				bool has_der_weight = false;
				for (int j = 0; j < nbh.count; ++j) {
					gate_der_weights[j] += frc_weights[ind];
					gate_der_weights[j] -= frc_weights[nbh.inds[j]];
				}
				for (int j = 0; j < nbh.count; ++j)
					for (int a = 0; a < 3; ++a)
						for (int b = 0; b < 3; ++b)
							gate_der_weights[j][a] +=
								str_weights[a][b] * nbh.vecs[j][b];
				for (int j = 0; j < nbh.count; ++j) {
					if (gate_der_weights[j].NormSq() != 0.0)
						has_der_weight = true;
				}
				if (has_der_weight)
					gate_der_weights_ptr = gate_der_weights.data();
			}
				const double* gate_moment_tangents_ptr = nullptr;
				if (gate_der_weights_ptr != nullptr
				    && ind < static_cast<int>(
				        gate_directional_moment_tangent_valid.size())
				    && gate_directional_moment_tangent_valid[ind]) {
					gate_moment_tangents_ptr =
						gate_directional_moment_tangent_cache.data()
						+ static_cast<size_t>(ind) * alpha_moments_count;
				}
				if (multi_layer_gate_enabled_
				    && scalar_energy_seed_values != nullptr
				    && !energy_second_gate_adjoints.empty()) {
					bool has_energy_seed = false;
					for (int q = 0; q < gate_count; ++q)
						if (scalar_energy_seed_values[q] != 0.0) {
							has_energy_seed = true;
							break;
						}
					if (has_energy_seed) {
						std::vector<double>* saved_second_adjoint_for_energy =
							active_second_layer_gate_adjoints_;
						active_second_layer_gate_adjoints_ =
							&energy_second_gate_adjoints;
						AccumulateTwoLayerGateScalarParamGradForScalarSeeds(
							nbh,
							energy_second_gate_param_scratch,
							scalar_energy_seed_values,
							nullptr,
							ind,
							nullptr,
							nullptr);
						active_second_layer_gate_adjoints_ =
							saved_second_adjoint_for_energy;
					}
				}
					AccumulateTwoLayerGateScalarParamGradForScalarSeeds(
						nbh,
						out_grads_accumulator,
						scalar_gate_seed_values,
							gate_der_weights_ptr,
							ind,
							gate_moment_tangents_ptr,
							scalar_energy_seed_values,
							second_gate_chain_directional_values.empty()
							? nullptr
							: &second_gate_chain_directional_values);
					}
				}
			if (track_edge_l1_source)
				AccumulateTwoLayerGateEdgeL1SourceParamGradFromAdjoints(
					cfg, neighborhoods, out_grads_accumulator);
			if (need_gate_chain_force_weight_grad
			    && track_edge_l1_source
			    && energy_edge_l1_source_adjoints.size()
			        == edge_l1_source_adjoint_size) {
				std::vector<Vector3> edge_l1_gate_der_weights;
				std::vector<double> zero_scalar_seeds(
					TwoLayerGateScalarCount(), 0.0);
				std::vector<double> raw_energy_moment_seeds(
					alpha_moments_count, 0.0);
				for (int ind = 0; ind < cfg.size(); ++ind) {
					const double* source_adjoints =
						energy_edge_l1_source_adjoints.data()
						+ static_cast<size_t>(ind) * edge_l1_source_count * 3;
					bool has_source_adjoint = false;
					for (int source_component = 0;
					     source_component < edge_l1_source_count * 3;
					     ++source_component)
						if (source_adjoints[source_component] != 0.0) {
							has_source_adjoint = true;
							break;
						}
					if (!has_source_adjoint)
						continue;

					const Neighborhood& nbh = neighborhoods[ind];
					edge_l1_gate_der_weights.resize(nbh.count);
					FillWithZero(edge_l1_gate_der_weights);
					bool has_der_weight = false;
					for (int j = 0; j < nbh.count; ++j) {
						edge_l1_gate_der_weights[j] += frc_weights[ind];
						edge_l1_gate_der_weights[j] -=
							frc_weights[nbh.inds[j]];
					}
					for (int j = 0; j < nbh.count; ++j)
						for (int a = 0; a < 3; ++a)
							for (int b = 0; b < 3; ++b)
								edge_l1_gate_der_weights[j][a] +=
									str_weights[a][b] * nbh.vecs[j][b];
					for (int j = 0; j < nbh.count; ++j)
						if (edge_l1_gate_der_weights[j].NormSq() != 0.0) {
							has_der_weight = true;
							break;
						}
					if (!has_der_weight)
						continue;
					if (ind >= static_cast<int>(
					        gate_directional_moment_tangent_valid.size())
					    || !gate_directional_moment_tangent_valid[ind])
						ERROR("SUS2-SH edge L1 source directional moment cache is unavailable");

					std::fill(raw_energy_moment_seeds.begin(),
					          raw_energy_moment_seeds.end(),
					          0.0);
					for (int source = 0; source < edge_l1_source_count; ++source) {
						const int base =
							TwoLayerGateEdgeL1SourceMomentIndex(source);
						if (base < 0 || base + 2 >= alpha_moments_count)
							ERROR("SUS2-SH edge L1 source energy moment index is out of range");
						for (int m = 0; m < 3; ++m)
							raw_energy_moment_seeds[base + m] +=
								source_adjoints[source * 3 + m];
					}
					const double* gate_moment_tangents =
						gate_directional_moment_tangent_cache.data()
						+ static_cast<size_t>(ind) * alpha_moments_count;
					AccumulateTwoLayerGateScalarParamGradForScalarSeeds(
						nbh,
						out_grads_accumulator,
						zero_scalar_seeds.data(),
						edge_l1_gate_der_weights.data(),
						ind,
						gate_moment_tangents,
						nullptr,
						second_gate_chain_directional_values.empty()
							? nullptr
							: &second_gate_chain_directional_values,
						raw_energy_moment_seeds.data());
				}
			}
				if (multi_layer_gate_enabled_)
					AccumulateSecondLayerGateValueParamGradFromAdjoints(
						cfg,
						neighborhoods,
						out_grads_accumulator,
						need_gate_chain_force_weight_grad ? &frc_weights : nullptr,
						need_gate_chain_force_weight_grad ? &str_weights : nullptr,
						energy_second_gate_adjoints.empty()
							? nullptr
							: &energy_second_gate_adjoints);
		const double profile_after_scalar_param =
			profile_two_layer ? TwoLayerProfileNow() : 0.0;

		fast_sh_.cfg_wdy_ready = false;
		active_two_layer_gate_values_ = saved_gate_values;
		active_two_layer_gate_adjoints_ = saved_gate_adjoints;
		active_second_layer_gate_values_ = saved_second_gate_values;
		active_second_layer_gate_adjoints_ = saved_second_gate_adjoints;
		active_two_layer_gate_edge_l1_coord_loss_ = saved_edge_l1_coord_loss;
	if (profile_two_layer) {
		const double profile_end = TwoLayerProfileNow();
		RecordTwoLayerGradProfile(
			cfg.size(),
			profile_end - profile_start,
			profile_after_prepare - profile_start,
			profile_after_main_grad - profile_after_prepare,
			profile_after_energy_adjoint - profile_after_main_grad,
			profile_directional_s,
			profile_tangent_grad_s,
			profile_after_gate_weight - profile_gate_weight_start,
			profile_after_scalar_param - profile_scalar_param_start);
		}
	}

void MLMTPR::AccumulateEnergyCombinationGrad(Configuration& cfg,
                                             std::vector<double>& ene_weight,
                                             Array1D& out_grads_accumulator)
{
	Neighborhoods neighborhoods(cfg, CutOff());
	AccumulateEnergyCombinationGrad(cfg, ene_weight, out_grads_accumulator,
	                                neighborhoods);
}

void MLMTPR::AccumulateEnergyCombinationGrad(Configuration& cfg,
                                             std::vector<double>& ene_weight,
                                             Array1D& out_grads_accumulator,
                                             const Neighborhoods& neighborhoods)
{
	if (NeedsOuterUpdate() || UseStreamedMix(true)) {
		DirectionalRequest request;
		request.gradient = &out_grads_accumulator;
		request.energy_weights = &ene_weight;
		EvaluateDirectionalGate(cfg, neighborhoods, request);
		return;
	}
	if (OuterUsesAdaptiveRadialCoefficients()) {
		static const std::vector<Vector3> frc_weights;
		static const Matrix3 str_weights(0.0, 0.0, 0.0,
		                                  0.0, 0.0, 0.0,
		                                  0.0, 0.0, 0.0);
		AccumulateAdaptiveRadialCombinationGrad(
			cfg, neighborhoods, ene_weight, frc_weights, str_weights,
			out_grads_accumulator);
		return;
	}
	if (!is_sh_potential_ || !two_layer_gate_enabled_) {
		AnyLocalMLIP::AccumulateEnergyCombinationGrad(cfg, ene_weight,
		                                              out_grads_accumulator,
		                                              neighborhoods);
		return;
	}

	out_grads_accumulator.resize(CoeffCount());
	PrepareEvalCaches();
	two_layer_full_edge_cache_for_next_calc_ = false;
	two_layer_reuse_full_edge_cache_once_ = false;
	two_layer_forward_final_moment_cache_ready_ = false;
	BuildTwoLayerEdgePrimitiveCache(neighborhoods, false);
		PrepareTwoLayerGateValues(cfg, neighborhoods);
		two_layer_gate_adjoints_.assign(
			static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
		const bool track_energy_edge_l1_source =
			HasNonzeroTwoLayerGateEdgeL1Weights();
		if (track_energy_edge_l1_source)
			two_layer_gate_edge_l1_adjoints_.assign(
				static_cast<size_t>(cfg.size())
					* TwoLayerGateEdgeL1SourceCount() * 3,
				0.0);
		else
			two_layer_gate_edge_l1_adjoints_.clear();
		if (multi_layer_gate_enabled_) {
			if (second_layer_gate_values_.size()
			    != static_cast<size_t>(cfg.size()) * radial_func_count)
				PrepareSecondLayerGateValues(cfg, neighborhoods);
			second_layer_gate_adjoints_.assign(
				static_cast<size_t>(cfg.size()) * radial_func_count, 0.0);
		}

		const std::vector<double>* saved_gate_values = active_two_layer_gate_values_;
		std::vector<double>* saved_gate_adjoints = active_two_layer_gate_adjoints_;
		const std::vector<double>* saved_second_gate_values =
			active_second_layer_gate_values_;
		std::vector<double>* saved_second_gate_adjoints =
			active_second_layer_gate_adjoints_;
		active_two_layer_gate_values_ = &two_layer_gate_values_;
		active_two_layer_gate_adjoints_ = &two_layer_gate_adjoints_;
		if (multi_layer_gate_enabled_) {
			active_second_layer_gate_values_ = &second_layer_gate_values_;
			active_second_layer_gate_adjoints_ = &second_layer_gate_adjoints_;
		} else {
			active_second_layer_gate_values_ = nullptr;
			active_second_layer_gate_adjoints_ = nullptr;
		}

	for (int ind = 0; ind < cfg.size(); ++ind) {
		active_two_layer_edge_cache_atom_index_ = ind;
		AccumulateCombinationGrad(neighborhoods[ind],
		                           out_grads_accumulator,
		                           ene_weight[ind],
		                           nullptr);
	}
	active_two_layer_edge_cache_atom_index_ = -1;

	const int energy_gate_count_for_weights = TwoLayerGateScalarCount();
	const int energy_body_count_for_weights = TwoLayerGateBodyOrderCount();
	const bool energy_full_gate_weight_blas =
		TwoLayerGateUsesFullScalarWeights() && !EffectGateTanhProjection()
		&& energy_gate_count_for_weights > 0
		&& two_layer_gate_adjoints_.size()
			== static_cast<size_t>(cfg.size()) * radial_func_count
		&& two_layer_gate_scalar_values_cache_.size()
			== static_cast<size_t>(cfg.size()) * energy_gate_count_for_weights;
	const bool energy_body_combo_gate_weight_blas =
		TwoLayerGateUsesBodyLinearCombo()
		&& energy_gate_count_for_weights > 0
		&& energy_body_count_for_weights > 0
		&& two_layer_gate_adjoints_.size()
			== static_cast<size_t>(cfg.size()) * radial_func_count
		&& two_layer_gate_scalar_values_cache_.size()
			== static_cast<size_t>(cfg.size()) * energy_gate_count_for_weights
		&& two_layer_gate_body_values_cache_.size()
			== static_cast<size_t>(cfg.size()) * energy_body_count_for_weights;
	if (energy_full_gate_weight_blas) {
		cblas_dgemm(CblasRowMajor,
		            CblasTrans,
		            CblasNoTrans,
		            radial_func_count,
		            energy_gate_count_for_weights,
		            cfg.size(),
		            1.0,
		            two_layer_gate_adjoints_.data(),
		            radial_func_count,
		            two_layer_gate_scalar_values_cache_.data(),
		            energy_gate_count_for_weights,
		            1.0,
		            out_grads_accumulator.data() + TwoLayerGateWeightOffset(),
		            energy_gate_count_for_weights);
	} else if (energy_body_combo_gate_weight_blas) {
		cblas_dgemm(CblasRowMajor,
		            CblasTrans,
		            CblasNoTrans,
		            radial_func_count,
		            energy_body_count_for_weights,
		            cfg.size(),
		            1.0,
		            two_layer_gate_adjoints_.data(),
		            radial_func_count,
		            two_layer_gate_body_values_cache_.data(),
		            energy_body_count_for_weights,
		            1.0,
		            out_grads_accumulator.data()
		                + TwoLayerGateBodyMixWeightOffset(),
		            energy_body_count_for_weights);
		std::vector<double> body_adjoint_cache(
			static_cast<size_t>(cfg.size()) * energy_body_count_for_weights, 0.0);
		cblas_dgemm(CblasRowMajor,
		            CblasNoTrans,
		            CblasNoTrans,
		            cfg.size(),
		            energy_body_count_for_weights,
		            radial_func_count,
		            1.0,
		            two_layer_gate_adjoints_.data(),
		            radial_func_count,
		            TwoLayerGateBodyMixWeightMatrixData(),
		            energy_body_count_for_weights,
		            0.0,
		            body_adjoint_cache.data(),
		            energy_body_count_for_weights);
		double* scalar_weight_grads =
			out_grads_accumulator.data() + TwoLayerGateWeightOffset();
		for (int ind = 0; ind < cfg.size(); ++ind) {
			const double* scalar_values =
				two_layer_gate_scalar_values_cache_.data()
				+ static_cast<size_t>(ind) * energy_gate_count_for_weights;
			const double* body_adjoint =
				body_adjoint_cache.data()
				+ static_cast<size_t>(ind) * energy_body_count_for_weights;
			for (int q = 0; q < energy_gate_count_for_weights; ++q) {
				const int body_index = two_layer_gate_scalar_body_orders_[q] - 2;
				scalar_weight_grads[q] +=
					body_adjoint[body_index] * scalar_values[q];
			}
		}
	} else {
		std::vector<double> energy_gate_body_values(
			TwoLayerGateBodyOrderCount(), 0.0);
		std::vector<double> energy_gate_body_adjoint(
			TwoLayerGateBodyOrderCount(), 0.0);
		const double* body_mix_weights =
			TwoLayerGateUsesBodyLinearCombo()
				? TwoLayerGateBodyMixWeightMatrixData()
				: nullptr;
		const int gate_weight_offset = TwoLayerGateWeightOffset();
		const int body_mix_weight_offset = TwoLayerGateBodyMixWeightOffset();
		for (int ind = 0; ind < cfg.size(); ++ind) {
			const double* gate_adjoints_by_mu = two_layer_gate_adjoints_.data()
				+ static_cast<size_t>(ind) * radial_func_count;
			bool has_gate_adjoint = false;
			for (int mu = 0; mu < radial_func_count; ++mu) {
				const double adjoint = gate_adjoints_by_mu[mu];
				if (adjoint == 0.0)
					continue;
				has_gate_adjoint = true;
			}
			if (!has_gate_adjoint)
				continue;
			const int gate_count = TwoLayerGateScalarCount();
			const double* cached_scalars = nullptr;
			if (gate_count > 0 &&
				two_layer_gate_scalar_values_cache_.size() ==
					static_cast<size_t>(cfg.size()) * gate_count) {
				cached_scalars = two_layer_gate_scalar_values_cache_.data()
					+ static_cast<size_t>(ind) * gate_count;
			}
			if (cached_scalars == nullptr)
				CalcTwoLayerGateScalarValuesOnly(neighborhoods[ind],
				                                  sh_gate_scalar_values_,
				                                  ind);
			const double* scalar_values =
				(cached_scalars == nullptr) ? sh_gate_scalar_values_.data() : cached_scalars;
			if (TwoLayerGateUsesBodyLinearCombo()) {
				const double* cached_body_values = nullptr;
				if (two_layer_gate_body_values_cache_.size() ==
				    static_cast<size_t>(cfg.size()) * TwoLayerGateBodyOrderCount())
					cached_body_values = two_layer_gate_body_values_cache_.data()
						+ static_cast<size_t>(ind) * TwoLayerGateBodyOrderCount();
				const double* body_values = cached_body_values;
				if (body_values == nullptr) {
					ComputeTwoLayerGateBodySignals(scalar_values,
					                               energy_gate_body_values.data());
					body_values = energy_gate_body_values.data();
				}
				std::fill(energy_gate_body_adjoint.begin(),
				          energy_gate_body_adjoint.end(),
				          0.0);
				for (int mu = 0; mu < radial_func_count; ++mu) {
					const double gate_adjoint = gate_adjoints_by_mu[mu];
					if (gate_adjoint == 0.0)
						continue;
					const double* body_mix = body_mix_weights
						+ static_cast<size_t>(mu) * energy_body_count_for_weights;
					for (int b = 0; b < energy_body_count_for_weights; ++b) {
						out_grads_accumulator[
							body_mix_weight_offset
							+ mu * energy_body_count_for_weights + b] +=
							gate_adjoint * body_values[b];
						energy_gate_body_adjoint[b] +=
							gate_adjoint * body_mix[b];
					}
				}
				for (int q = 0; q < gate_count; ++q) {
					const int body_index = two_layer_gate_scalar_body_orders_[q] - 2;
					const double body_adjoint =
						energy_gate_body_adjoint[body_index];
					if (body_adjoint != 0.0)
						out_grads_accumulator[gate_weight_offset + q] +=
							body_adjoint * scalar_values[q];
				}
			} else if (EffectGateTanhProjection()) {
				AccumulateEffectGateProjectionGrad(scalar_values, gate_adjoints_by_mu,
					out_grads_accumulator.data() + TwoLayerGateWeightOffset(), nullptr, nullptr, nullptr,
					effect_gate_hidden_values_cache_.data() + static_cast<size_t>(ind) * EffectGateHiddenCount());
			} else if (TwoLayerGateUsesFullScalarWeights()) {
				for (int mu = 0; mu < radial_func_count; ++mu) {
					const double gate_adjoint = gate_adjoints_by_mu[mu];
					if (gate_adjoint == 0.0)
						continue;
					for (int q = 0; q < gate_count; ++q)
						out_grads_accumulator[TwoLayerGateWeightIndex(mu, q)] +=
							gate_adjoint * scalar_values[q];
				}
			} else {
				ERROR("SUS2-SH two-layer gate model has an unknown mode: " + two_layer_gate_mode_);
			}
		}
	}

		if (HasNonzeroTwoLayerGateWeights()) {
				std::vector<double> scalar_gate_seeds(TwoLayerGateScalarCount(), 0.0);
				std::vector<double> scalar_seed_body_scratch;
				std::vector<double>& full_scalar_gate_seed_cache =
					two_layer_full_scalar_seed_scratch_;
				std::vector<double>& body_combo_gate_seed_cache =
					two_layer_body_combo_seed_scratch_;
			const int gate_count = TwoLayerGateScalarCount();
			const int body_count = TwoLayerGateBodyOrderCount();
			const bool full_seed_blas =
				TwoLayerGateUsesFullScalarWeights() && !EffectGateTanhProjection()
				&& gate_count > 0
				&& two_layer_gate_adjoints_.size()
					== static_cast<size_t>(cfg.size()) * radial_func_count;
			const bool body_combo_seed_blas =
				TwoLayerGateUsesBodyLinearCombo()
				&& gate_count > 0
				&& body_count > 0
				&& two_layer_gate_adjoints_.size()
					== static_cast<size_t>(cfg.size()) * radial_func_count;
			const double* body_combo_scalar_weights =
				body_combo_seed_blas ? TwoLayerGateScalarWeightData() : nullptr;
				if (full_seed_blas) {
					full_scalar_gate_seed_cache.resize(
						static_cast<size_t>(cfg.size()) * gate_count);
				cblas_dgemm(CblasRowMajor,
				            CblasNoTrans,
				            CblasNoTrans,
				            cfg.size(),
				            gate_count,
				            radial_func_count,
				            1.0,
				            two_layer_gate_adjoints_.data(),
				            radial_func_count,
				            TwoLayerGateFullWeightMatrixData(),
				            gate_count,
				            0.0,
				            full_scalar_gate_seed_cache.data(),
				            gate_count);
			}
				if (body_combo_seed_blas) {
					body_combo_gate_seed_cache.resize(
						static_cast<size_t>(cfg.size()) * body_count);
				cblas_dgemm(CblasRowMajor,
				            CblasNoTrans,
				            CblasNoTrans,
				            cfg.size(),
				            body_count,
				            radial_func_count,
				            1.0,
				            two_layer_gate_adjoints_.data(),
				            radial_func_count,
				            TwoLayerGateBodyMixWeightMatrixData(),
				            body_count,
				            0.0,
				            body_combo_gate_seed_cache.data(),
				            body_count);
			}
			for (int ind = 0; ind < cfg.size(); ++ind) {
				const double* scalar_gate_seed_values = scalar_gate_seeds.data();
				if (full_seed_blas) {
					scalar_gate_seed_values =
						full_scalar_gate_seed_cache.data()
						+ static_cast<size_t>(ind) * gate_count;
				} else if (body_combo_seed_blas) {
					const double* body_gate_seeds =
						body_combo_gate_seed_cache.data()
						+ static_cast<size_t>(ind) * body_count;
					for (int q = 0; q < gate_count; ++q) {
						const int body_index = two_layer_gate_scalar_body_orders_[q] - 2;
						scalar_gate_seeds[q] =
							body_gate_seeds[body_index]
							* body_combo_scalar_weights[q];
					}
				} else {
					const double* gate_adjoints_by_mu = two_layer_gate_adjoints_.data()
						+ static_cast<size_t>(ind) * radial_func_count;
					AccumulateTwoLayerGateScalarSeedsFromMuAdjoints(
						gate_adjoints_by_mu,
						scalar_gate_seeds.data(),
						scalar_seed_body_scratch, ind);
				}
					AccumulateTwoLayerGateScalarParamGradForScalarSeeds(
					neighborhoods[ind],
					out_grads_accumulator,
					scalar_gate_seed_values,
					nullptr,
					ind,
					nullptr,
					nullptr);
			}
			}
			if (track_energy_edge_l1_source)
				AccumulateTwoLayerGateEdgeL1SourceParamGradFromAdjoints(
					cfg, neighborhoods, out_grads_accumulator);
			if (multi_layer_gate_enabled_)
			AccumulateSecondLayerGateValueParamGradFromAdjoints(
				cfg, neighborhoods, out_grads_accumulator);

		active_two_layer_gate_values_ = saved_gate_values;
		active_two_layer_gate_adjoints_ = saved_gate_adjoints;
		active_second_layer_gate_values_ = saved_second_gate_values;
		active_second_layer_gate_adjoints_ = saved_second_gate_adjoints;
	}

int MLMTPR::SHBodyOrderMax() const
{
	return sh_body_order_;
}

bool MLMTPR::HasSHBodyOrderBlocks() const
{
	return !NeedsOuterUpdate() && is_sh_potential_ && has_sh_scalar_info_
		&& static_cast<int>(sh_scalar_info_.size()) == alpha_scalar_moments
		&& sh_body_order_ >= 2
		&& !UsesSpeciesReadout()
		&& !TwoLayerResidualEnabled()
		&& !TwoLayerGateReadoutEnabled();
}

void MLMTPR::CalcSHBodyOrderEnergyContributions(
	Configuration& cfg,
	const Neighborhoods& neighborhoods,
	std::vector<double>& out_energy_by_body_order)
{
	if (NeedsOuterUpdate()) ERROR("This model requires configuration-level E/F/S or descriptors for CalcSHBodyOrderEnergyContributions");
	if (UsesSpeciesReadout())
		ERROR("body-order energy decomposition is not qualified for species readout");
	if (!HasSHBodyOrderBlocks())
		ERROR("guard-compression block monotonic loss requires a non-residual SUS2-SH model with sh_scalar_info metadata");
	if (neighborhoods.size() != cfg.size())
		ERROR("CalcSHBodyOrderEnergyContributions: neighborhood count mismatch");

	PrepareEvalCaches();
	out_energy_by_body_order.assign(sh_body_order_ + 1, 0.0);

	const bool use_two_layer_gate = RequiresTwoLayerGateEvaluation();
	const std::vector<double>* saved_gate_values = active_two_layer_gate_values_;
	std::vector<double>* saved_gate_adjoints = active_two_layer_gate_adjoints_;
	const int saved_edge_atom_index = active_two_layer_edge_cache_atom_index_;
	if (use_two_layer_gate) {
		BuildTwoLayerEdgePrimitiveCache(neighborhoods, false);
		PrepareTwoLayerGateValues(cfg, neighborhoods);
		active_two_layer_gate_values_ = &two_layer_gate_values_;
		active_two_layer_gate_adjoints_ = nullptr;
	} else {
		active_two_layer_gate_values_ = nullptr;
		active_two_layer_gate_adjoints_ = nullptr;
		active_two_layer_edge_cache_atom_index_ = -1;
	}

	for (int ind = 0; ind < cfg.size(); ++ind) {
		const Neighborhood& nbh = neighborhoods[ind];
		if (use_two_layer_gate)
			active_two_layer_edge_cache_atom_index_ = ind;
		CalcBasisFuncs(nbh, basis_vals);
		const double center_linear = linear_coeffs[nbh.my_type];
		for (int i = 0; i < alpha_scalar_moments; ++i) {
			const int body_order = sh_scalar_info_[i].body_order;
			if (body_order < 2 || body_order > sh_body_order_)
				continue;
			out_energy_by_body_order[body_order] +=
				center_linear
				* linear_coeffs[species_count + i]
				* linear_mults[i]
				* basis_vals[1 + i];
		}
	}

	active_two_layer_edge_cache_atom_index_ = saved_edge_atom_index;
	active_two_layer_gate_values_ = saved_gate_values;
	active_two_layer_gate_adjoints_ = saved_gate_adjoints;
}

void MLMTPR::AccumulateSHBodyOrderEnergyGrad(
	Configuration& cfg,
	const Neighborhoods& neighborhoods,
	const std::vector<double>& body_order_weights,
	Array1D& out_grads_accumulator)
{
	if (UsesSpeciesReadout())
		ERROR("body-order energy decomposition gradients are not qualified for species readout");
	if (!HasSHBodyOrderBlocks())
		ERROR("guard-compression block monotonic loss requires a non-residual SUS2-SH model with sh_scalar_info metadata");
	if (neighborhoods.size() != cfg.size())
		ERROR("AccumulateSHBodyOrderEnergyGrad: neighborhood count mismatch");
	if (static_cast<int>(body_order_weights.size()) <= sh_body_order_)
		ERROR("AccumulateSHBodyOrderEnergyGrad: body-order weight array is too small");

	out_grads_accumulator.resize(CoeffCount());
	const int linear_offset = LinearCoeffOffset();
	bool has_weight = false;
	for (int body_order = 2; body_order <= sh_body_order_; ++body_order)
		if (body_order_weights[body_order] != 0.0) {
			has_weight = true;
			break;
		}
	if (!has_weight)
		return;

	std::vector<int> type_counts(species_count, 0);
	for (int ind = 0; ind < cfg.size(); ++ind) {
		const int type = cfg.type(ind);
		if (type >= 0 && type < species_count)
			type_counts[type]++;
	}

	const std::vector<double> saved_regression_coeffs = regression_coeffs;
	std::vector<double> scalar_grad_before(alpha_scalar_moments, 0.0);
	for (int i = 0; i < alpha_scalar_moments; ++i) {
		const int body_order = sh_scalar_info_[i].body_order;
		const double weight =
			(body_order >= 2 && body_order <= sh_body_order_)
				? body_order_weights[body_order]
				: 0.0;
		regression_coeffs[linear_offset + species_count + i] =
			saved_regression_coeffs[linear_offset + species_count + i] * weight;
		scalar_grad_before[i] =
			out_grads_accumulator[linear_offset + species_count + i];
	}

	std::vector<double> energy_weights(cfg.size(), 1.0);
	AccumulateEnergyCombinationGrad(cfg,
	                                energy_weights,
	                                out_grads_accumulator,
	                                neighborhoods);

	for (int type = 0; type < species_count; ++type) {
		const double one_body_grad = static_cast<double>(type_counts[type]);
		out_grads_accumulator[linear_offset + type] -= one_body_grad;
		if (shift_)
			out_grads_accumulator[type] -= one_body_grad;
	}
	for (int i = 0; i < alpha_scalar_moments; ++i) {
		const int body_order = sh_scalar_info_[i].body_order;
		const double weight =
			(body_order >= 2 && body_order <= sh_body_order_)
				? body_order_weights[body_order]
				: 0.0;
		const int coeff_index = linear_offset + species_count + i;
		const double delta =
			out_grads_accumulator[coeff_index] - scalar_grad_before[i];
		out_grads_accumulator[coeff_index] =
			scalar_grad_before[i] + weight * delta;
	}

	regression_coeffs = saved_regression_coeffs;
	LinCoeff();
}

void MLMTPR::ApplySHGateLinearComponentChain(
	Configuration& cfg,
	const Neighborhoods& neighborhoods,
	bool need_forces,
	bool need_stress)
{
	if (!RequiresTwoLayerGateEvaluation() || ScalarReadoutCoeffCount() == 0)
		return;
	const size_t expected_adjoint_count =
		static_cast<size_t>(cfg.size()) * ScalarReadoutCoeffCount() * radial_func_count;
	if (sh_gate_linear_adjoints_.size() != expected_adjoint_count)
		ERROR("SUS2-SH gate linear component adjoint buffer has inconsistent size");

	const int gate_scalar_count = TwoLayerGateScalarCount();
	const bool has_edge_l1 = HasNonzeroTwoLayerGateEdgeL1Weights();
	const int edge_l1_source_count =
		has_edge_l1 ? TwoLayerGateEdgeL1SourceCount() : 0;
	const size_t edge_l1_projection_stride =
		static_cast<size_t>(ScalarReadoutCoeffCount()) * radial_func_count;
	if (has_edge_l1) {
		const size_t expected_projection_adjoint_count =
			static_cast<size_t>(cfg.size()) * 3 * edge_l1_projection_stride;
		if (edge_l1_source_count <= 0
		    || sh_gate_edge_l1_projection_linear_adjoints_.size()
		        != expected_projection_adjoint_count)
			ERROR("SUS2-SH edge L1 linear projection adjoint buffer has inconsistent size");
	}
	if (gate_scalar_count == 0 && !has_edge_l1)
		return;
	const std::vector<double>* saved_gate_values = active_two_layer_gate_values_;
	const std::vector<double>* saved_second_gate_values =
		active_second_layer_gate_values_;
	std::vector<double>* saved_second_gate_adjoints =
		active_second_layer_gate_adjoints_;
	active_two_layer_gate_values_ = nullptr;

	auto apply_component_ders = [&](int center,
	                                int column,
	                                const Neighborhood& nbh) {
		for (int j = 0; j < nbh.count; ++j) {
			const Vector3& component_der = sh_gate_component_ders_[j];
			if (need_forces) {
				forces_cmpnts(center, column, 0) += component_der[0];
				forces_cmpnts(center, column, 1) += component_der[1];
				forces_cmpnts(center, column, 2) += component_der[2];
				forces_cmpnts(nbh.inds[j], column, 0) -= component_der[0];
				forces_cmpnts(nbh.inds[j], column, 1) -= component_der[1];
				forces_cmpnts(nbh.inds[j], column, 2) -= component_der[2];
			}
			if (need_stress)
				for (int a = 0; a < 3; ++a)
					for (int b = 0; b < 3; ++b)
						stress_cmpnts[column][a][b] -=
							component_der[a] * nbh.vecs[j][b];
		}
	};

	if (multi_layer_gate_enabled_) {
		const size_t expected_second_gate_count =
			static_cast<size_t>(cfg.size()) * radial_func_count;
		if (second_layer_gate_values_.size() != expected_second_gate_count)
			ERROR("SUS2-SH second-layer gate value cache has inconsistent size");
		const int second_scalar_count = SecondLayerGateScalarCount();
		if (second_scalar_count == 0)
			ERROR("SUS2-SH multi-layer gate has no second-layer scalar basis");

		active_second_layer_gate_values_ = &second_layer_gate_values_;
		active_second_layer_gate_adjoints_ = &second_layer_gate_adjoints_;
		std::vector<double> first_scalar_seeds(gate_scalar_count, 0.0);
		std::vector<double> second_scalar_seeds(second_scalar_count, 0.0);
		std::vector<double> body_seed_scratch;

		// Keep one adjoint field per linear column so the G1 -> G2 chain is exact.
		for (int i = 0; i < ScalarReadoutCoeffCount(); ++i) {
			second_layer_gate_adjoints_.assign(expected_second_gate_count, 0.0);
			const int column = species_count + i;
			for (int ind = 0; ind < cfg.size(); ++ind) {
				const double* gate_adjoints = sh_gate_linear_adjoints_.data()
					+ (static_cast<size_t>(ind) * ScalarReadoutCoeffCount() + i)
						* radial_func_count;
				bool has_gate_adjoint = false;
				for (int mu = 0; mu < radial_func_count; ++mu)
					if (gate_adjoints[mu] != 0.0) {
						has_gate_adjoint = true;
						break;
					}
				if (!has_gate_adjoint)
					continue;

				AccumulateTwoLayerGateScalarSeedsFromMuAdjoints(
					gate_adjoints,
					first_scalar_seeds.data(),
					body_seed_scratch, ind);
				const Neighborhood& nbh = neighborhoods[ind];
				CalcTwoLayerGateWeightedScalarDersForScalarSeeds(
					nbh,
					sh_gate_component_ders_,
					ind,
					first_scalar_seeds.data());
				apply_component_ders(ind, column, nbh);
			}

			for (int ind = 0; ind < cfg.size(); ++ind) {
				const double* second_gate_adjoints =
					second_layer_gate_adjoints_.data()
					+ static_cast<size_t>(ind) * radial_func_count;
				bool has_second_gate_adjoint = false;
				for (int mu = 0; mu < radial_func_count; ++mu)
					if (second_gate_adjoints[mu] != 0.0) {
						has_second_gate_adjoint = true;
						break;
					}
				if (!has_second_gate_adjoint)
					continue;

				AccumulateSecondLayerGateScalarSeedsFromMuAdjoints(
					second_gate_adjoints,
					second_scalar_seeds.data(),
					body_seed_scratch);
				const Neighborhood& nbh = neighborhoods[ind];
				CalcSecondLayerGateWeightedScalarDersForScalarSeeds(
					nbh,
					sh_gate_component_ders_,
					ind,
					second_scalar_seeds.data());
				apply_component_ders(ind, column, nbh);
			}
		}

		active_two_layer_gate_values_ = saved_gate_values;
		active_second_layer_gate_values_ = saved_second_gate_values;
		active_second_layer_gate_adjoints_ = saved_second_gate_adjoints;
		return;
	}
	active_second_layer_gate_values_ = nullptr;
	if (!has_edge_l1 && ApplySHGateLinearComponentChainFast(cfg, neighborhoods, need_forces, need_stress)) {
		active_two_layer_gate_values_ = saved_gate_values;
		active_second_layer_gate_values_ = saved_second_gate_values;
		active_second_layer_gate_adjoints_ = saved_second_gate_adjoints;
		return;
	}

	// Evaluate A * W * D as A * (W * D). This avoids materializing the much
	// wider ScalarReadoutCoeffCount() x gate_scalar_count intermediate.
	if (!EffectGateTanhProjection())
		sh_gate_linear_weight_matrix_.resize(
			static_cast<size_t>(radial_func_count) * gate_scalar_count);
	bool has_gate_weight = EffectGateTanhProjection();
	for (int mu = 0; !EffectGateTanhProjection() && mu < radial_func_count; ++mu)
		for (int q = 0; q < gate_scalar_count; ++q) {
			const double weight = TwoLayerGateWeight(mu, q);
			sh_gate_linear_weight_matrix_[
				static_cast<size_t>(mu) * gate_scalar_count + q] = weight;
			has_gate_weight = has_gate_weight || weight != 0.0;
		}
	if (!has_gate_weight && !has_edge_l1) {
		active_two_layer_gate_values_ = saved_gate_values;
		active_second_layer_gate_values_ = saved_second_gate_values;
		active_second_layer_gate_adjoints_ = saved_second_gate_adjoints;
		return;
	}

	for (int ind = 0; ind < cfg.size(); ++ind) {
		const double* gate_adjoints = sh_gate_linear_adjoints_.data()
			+ static_cast<size_t>(ind) * ScalarReadoutCoeffCount() * radial_func_count;
		bool has_gate_adjoint = false;
		for (int i = 0; i < ScalarReadoutCoeffCount() * radial_func_count; ++i)
			if (gate_adjoints[i] != 0.0) {
				has_gate_adjoint = true;
				break;
			}
		const double* edge_l1_projection_adjoints = nullptr;
		bool has_edge_l1_projection_adjoint = false;
		if (has_edge_l1) {
			edge_l1_projection_adjoints =
				sh_gate_edge_l1_projection_linear_adjoints_.data()
				+ static_cast<size_t>(ind) * 3 * edge_l1_projection_stride;
			for (size_t i = 0; i < 3 * edge_l1_projection_stride; ++i)
				if (edge_l1_projection_adjoints[i] != 0.0) {
					has_edge_l1_projection_adjoint = true;
					break;
				}
		}
		if ((!has_gate_adjoint || !has_gate_weight)
		    && !has_edge_l1_projection_adjoint)
			continue;

		const Neighborhood& nbh = neighborhoods[ind];
		const int coord_count = nbh.count * 3;
		if (coord_count == 0)
			continue;
		CalcTwoLayerGateScalarDers(nbh, sh_gate_scalar_ders_, ind);
		if (has_gate_adjoint && has_gate_weight) {
			const size_t expected_der_count =
				static_cast<size_t>(gate_scalar_count) * coord_count;
			if (sh_gate_scalar_ders_.size() != expected_der_count)
				ERROR("SUS2-SH gate scalar derivative buffer has inconsistent size");

			sh_gate_linear_mu_coord_ders_.resize(
				static_cast<size_t>(radial_func_count) * coord_count);
			if (EffectGateTanhProjection()) {
				const int K = EffectGateHiddenCount();
				const double* weights = TwoLayerGateFullWeightMatrixData();
				const double* hidden = effect_gate_hidden_values_cache_.data() + static_cast<size_t>(ind) * K;
				sh_gate_linear_weight_matrix_.resize(static_cast<size_t>(K) * coord_count);
				// JVP: Wup * diag(tanh'(z)) * (Wdown * dS/dx).
				cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
					K, coord_count, gate_scalar_count, 1.0, weights, gate_scalar_count,
					sh_gate_scalar_ders_.data(), coord_count, 0.0,
					sh_gate_linear_weight_matrix_.data(), coord_count);
				for (int k = 0; k < K; ++k)
					for (int c = 0; c < coord_count; ++c)
						sh_gate_linear_weight_matrix_[static_cast<size_t>(k) * coord_count + c]
							*= 1.0 - hidden[k] * hidden[k];
				cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
					radial_func_count, coord_count, K, 1.0, weights + K * gate_scalar_count, K,
					sh_gate_linear_weight_matrix_.data(), coord_count, 0.0,
					sh_gate_linear_mu_coord_ders_.data(), coord_count);
			} else {
				cblas_dgemm(CblasRowMajor,
				            CblasNoTrans,
				            CblasNoTrans,
				            radial_func_count,
				            coord_count,
				            gate_scalar_count,
				            1.0,
				            sh_gate_linear_weight_matrix_.data(),
				            gate_scalar_count,
				            sh_gate_scalar_ders_.data(),
				            coord_count,
				            0.0,
				            sh_gate_linear_mu_coord_ders_.data(),
				            coord_count);

			}

			sh_gate_linear_component_ders_.resize(
				static_cast<size_t>(ScalarReadoutCoeffCount()) * coord_count);
			cblas_dgemm(CblasRowMajor,
			            CblasNoTrans,
			            CblasNoTrans,
			            ScalarReadoutCoeffCount(),
			            coord_count,
			            radial_func_count,
			            1.0,
			            gate_adjoints,
			            radial_func_count,
			            sh_gate_linear_mu_coord_ders_.data(),
			            coord_count,
			            0.0,
			            sh_gate_linear_component_ders_.data(),
			            coord_count);

			for (int i = 0; i < ScalarReadoutCoeffCount(); ++i) {
				const int column = species_count + i;
				const double* component_ders = sh_gate_linear_component_ders_.data()
					+ static_cast<size_t>(i) * coord_count;
				for (int j = 0; j < nbh.count; ++j) {
					for (int a = 0; a < 3; ++a) {
						const double component_der = component_ders[3 * j + a];
						if (component_der == 0.0)
							continue;
						if (need_forces) {
							forces_cmpnts(ind, column, a) += component_der;
							forces_cmpnts(nbh.inds[j], column, a) -= component_der;
						}
						if (need_stress)
							for (int b = 0; b < 3; ++b)
								stress_cmpnts[column][a][b] -=
									component_der * nbh.vecs[j][b];
					}
				}
			}
		}

		if (has_edge_l1_projection_adjoint) {
			const int moment_stride = alpha_moments_count;
			const int moment_coord_stride = 3 * moment_stride;
			const size_t expected_moment_der_count =
				static_cast<size_t>(nbh.count) * moment_coord_stride;
			if (sh_gate_moment_ders_.size() != expected_moment_der_count)
				ERROR("SUS2-SH edge L1 source moment derivative buffer has inconsistent size");

			sh_gate_edge_l1_source_coord_ders_.resize(
				static_cast<size_t>(edge_l1_source_count) * coord_count);
			sh_gate_edge_l1_weighted_source_coord_ders_.resize(
				static_cast<size_t>(radial_func_count) * coord_count);
			sh_gate_edge_l1_source_component_ders_.resize(
				static_cast<size_t>(ScalarReadoutCoeffCount()) * coord_count);
			const double* edge_l1_weights = TwoLayerGateEdgeL1WeightData();

			for (int m = 0; m < 3; ++m) {
				for (int source = 0; source < edge_l1_source_count; ++source) {
					const int source_moment =
						TwoLayerGateEdgeL1SourceMomentIndex(source) + m;
					double* source_coord_ders =
						sh_gate_edge_l1_source_coord_ders_.data()
						+ static_cast<size_t>(source) * coord_count;
					for (int j = 0; j < nbh.count; ++j) {
						const double* moment_ders = sh_gate_moment_ders_.data()
							+ static_cast<size_t>(j) * moment_coord_stride;
						for (int a = 0; a < 3; ++a)
							source_coord_ders[3 * j + a] =
								moment_ders[a * moment_stride + source_moment];
					}
				}

				cblas_dgemm(CblasRowMajor,
				            CblasNoTrans,
				            CblasNoTrans,
				            radial_func_count,
				            coord_count,
				            edge_l1_source_count,
				            1.0,
				            edge_l1_weights,
				            edge_l1_source_count,
				            sh_gate_edge_l1_source_coord_ders_.data(),
				            coord_count,
				            0.0,
				            sh_gate_edge_l1_weighted_source_coord_ders_.data(),
				            coord_count);

				const double* projection_adjoints =
					edge_l1_projection_adjoints
					+ static_cast<size_t>(m) * edge_l1_projection_stride;
				cblas_dgemm(CblasRowMajor,
				            CblasNoTrans,
				            CblasNoTrans,
				            ScalarReadoutCoeffCount(),
				            coord_count,
				            radial_func_count,
				            1.0,
				            projection_adjoints,
				            radial_func_count,
				            sh_gate_edge_l1_weighted_source_coord_ders_.data(),
				            coord_count,
				            m == 0 ? 0.0 : 1.0,
				            sh_gate_edge_l1_source_component_ders_.data(),
				            coord_count);
			}

			for (int i = 0; i < ScalarReadoutCoeffCount(); ++i) {
				const int column = species_count + i;
				const double* component_ders =
					sh_gate_edge_l1_source_component_ders_.data()
					+ static_cast<size_t>(i) * coord_count;
				for (int j = 0; j < nbh.count; ++j) {
					for (int a = 0; a < 3; ++a) {
						const double component_der = component_ders[3 * j + a];
						if (component_der == 0.0)
							continue;
						if (need_forces) {
							forces_cmpnts(ind, column, a) += component_der;
							forces_cmpnts(nbh.inds[j], column, a) -= component_der;
						}
						if (need_stress)
							for (int b = 0; b < 3; ++b)
								stress_cmpnts[column][a][b] -=
									component_der * nbh.vecs[j][b];
					}
				}
			}
		}
	}

	active_two_layer_gate_values_ = saved_gate_values;
	active_second_layer_gate_values_ = saved_second_gate_values;
	active_second_layer_gate_adjoints_ = saved_second_gate_adjoints;
}

void MLMTPR::CalcEFSComponents(Configuration& cfg)
{
	Neighborhoods neighborhoods(cfg, p_RadialBasis->max_dist);
	CalcEFSComponents(cfg, neighborhoods);
}

void MLMTPR::CalcScalarHeadSiteComponents(
	const Configuration& cfg,
	const Neighborhoods& neighborhoods,
	std::vector<double>& out)
{
	if (neighborhoods.size() != cfg.size())
		ERROR("CalcScalarHeadSiteComponents: neighborhood count mismatch");
	if (TwoLayerResidualEnabled())
		ERROR("CalcScalarHeadSiteComponents does not support residual two-layer heads");
	if (alpha_scalar_moments < 0)
		ERROR("CalcScalarHeadSiteComponents: invalid scalar-head count");
	if (static_cast<int>(linear_mults.size()) != alpha_scalar_moments)
		ERROR("CalcScalarHeadSiteComponents: linear multiplier count mismatch");

	const int readout_count = ScalarReadoutCoeffCount();
	out.assign(
		static_cast<size_t>(cfg.size()) * readout_count, 0.0);
	if (cfg.size() == 0 || readout_count == 0)
		return;

	if (NeedsOuterUpdate()) {
		Configuration copy(cfg);
		DirectionalRequest request;
		request.site_features = &out;
		EvaluateDirectionalGate(copy, neighborhoods, request);
		return;
	}
	if (OuterUsesAdaptiveRadialCoefficients()) {
		PrepareEvalCaches();
		PrepareAdaptiveRadial(neighborhoods, false, false);
		AdaptiveRadialExecution& ex = adaptive_radial_execution_;
		const bool species_readout = UsesSpeciesReadout();
		for (int ind = 0; ind < cfg.size(); ++ind) {
			const Neighborhood& nbh = neighborhoods[ind];
			if (nbh.my_type < 0 || nbh.my_type >= species_count)
				throw MlipException("Too few species count in the MTP potential!");
			ForwardAdaptiveRadialSite(nbh, ind, nullptr);
			const double center_linear = linear_coeffs[nbh.my_type];
			double* const atom_out =
				out.data() + static_cast<size_t>(ind) * readout_count;
			for (int q = 0; q < alpha_scalar_moments; ++q) {
				const int column =
					species_readout ? nbh.my_type * alpha_scalar_moments + q : q;
				atom_out[column] = (species_readout ? 1.0 : center_linear)
				            * linear_mults[q]
				            * ex.values[alpha_moment_mapping[q]];
			}
		}
		return;
	}
	if (UsesSpeciesReadout() && !is_sh_potential_)
		ERROR("CalcScalarHeadSiteComponents species readout currently supports only adaptive radial coefficients");

	// Gate preparation has a mutable legacy Configuration signature even though
	// it only needs configuration metadata here.  Keep the caller's E/F/S and
	// site-energy fields strictly read-only.
	Configuration work_cfg(cfg);
	PrepareEvalCaches();

	const bool use_two_layer_gate = RequiresTwoLayerGateEvaluation();
	const std::vector<double>* const saved_gate_values =
		active_two_layer_gate_values_;
	std::vector<double>* const saved_gate_adjoints =
		active_two_layer_gate_adjoints_;
	const std::vector<double>* const saved_second_gate_values =
		active_second_layer_gate_values_;
	std::vector<double>* const saved_second_gate_adjoints =
		active_second_layer_gate_adjoints_;
	const int saved_edge_atom_index = active_two_layer_edge_cache_atom_index_;

	const auto restore_active_context = [this,
	                                      saved_gate_values,
	                                      saved_gate_adjoints,
	                                      saved_second_gate_values,
	                                      saved_second_gate_adjoints,
	                                      saved_edge_atom_index]() {
		active_two_layer_gate_values_ = saved_gate_values;
		active_two_layer_gate_adjoints_ = saved_gate_adjoints;
		active_second_layer_gate_values_ = saved_second_gate_values;
		active_second_layer_gate_adjoints_ = saved_second_gate_adjoints;
		active_two_layer_edge_cache_atom_index_ = saved_edge_atom_index;
	};

	try {
		if (use_two_layer_gate) {
			BuildTwoLayerEdgePrimitiveCache(neighborhoods, false, false);
			PrepareTwoLayerGateValues(work_cfg, neighborhoods);
			active_two_layer_gate_values_ = &two_layer_gate_values_;
			active_two_layer_gate_adjoints_ = nullptr;
		} else {
			active_two_layer_gate_values_ = nullptr;
			active_two_layer_gate_adjoints_ = nullptr;
			active_two_layer_edge_cache_atom_index_ = -1;
		}

		for (int ind = 0; ind < cfg.size(); ++ind) {
			const Neighborhood& nbh = neighborhoods[ind];
			if (nbh.my_type < 0 || nbh.my_type >= species_count)
				throw MlipException("Too few species count in the MTP potential!");
			if (use_two_layer_gate)
				active_two_layer_edge_cache_atom_index_ = ind;
			CalcBasisFuncs(nbh, basis_vals);
			const double center_linear = linear_coeffs[nbh.my_type];
			double* const atom_out =
				out.data() + static_cast<size_t>(ind) * readout_count;
			for (int q = 0; q < alpha_scalar_moments; ++q)
				atom_out[UsesSpeciesReadout() ? nbh.my_type * alpha_scalar_moments + q : q] = (UsesSpeciesReadout() ? 1.0 : center_linear)
				            * linear_mults[q]
				            * basis_vals[1 + q];
		}
		restore_active_context();
	} catch (...) {
		restore_active_context();
		throw;
	}
}

void MLMTPR::CalcEFSComponents(Configuration& cfg, const Neighborhoods& neighborhoods)
{
	CalcEFSComponents(cfg, neighborhoods, true, true);
}

void MLMTPR::CalcEFSComponents(Configuration& cfg, bool need_forces, bool need_stress)
{
	Neighborhoods neighborhoods(cfg, p_RadialBasis->max_dist);
	CalcEFSComponents(cfg, neighborhoods, need_forces, need_stress);
}

void MLMTPR::CalcEFSComponents(Configuration& cfg,
                               const Neighborhoods& neighborhoods,
                               bool need_forces,
                               bool need_stress)
{
	CalcEFSComponents(
		cfg, neighborhoods, need_forces, need_stress, false);
}

void MLMTPR::CalcEFSComponents(Configuration& cfg,
	                           const Neighborhoods& neighborhoods,
	                           bool need_forces,
	                           bool need_stress,
	                           bool fixed_center_readout_columns)
{
	if (NeedsOuterUpdate() && NeedsDirectionalLinearComponents()) {
		DirectionalRequest request;
		request.components = true;
		request.fixed_center = fixed_center_readout_columns;
		request.forces = need_forces;
		request.stress = need_stress;
		EvaluateDirectionalGate(cfg, neighborhoods, request);
		return;
	}
	if (OuterUsesAdaptiveRadialCoefficients()) {
		CalcAdaptiveRadialComponents(cfg, neighborhoods, need_forces, need_stress,
		                            fixed_center_readout_columns);
		return;
	}
	int n = LinearEquationCount();

	if (!need_forces && !need_stress) {
		CalcEComponents(cfg, neighborhoods, fixed_center_readout_columns);
		return;
	}

	if (cfg.size() != forces_cmpnts.size1 || n != forces_cmpnts.size2)
		forces_cmpnts.resize(cfg.size(), n, 3);

	memset(energy_cmpnts, 0, n * sizeof(energy_cmpnts[0]));
	if (need_forces)
		forces_cmpnts.set(0);
	if (need_stress)
		memset(stress_cmpnts, 0, n * sizeof(stress_cmpnts[0]));

	PrepareEvalCaches();
	const bool use_two_layer_gate = RequiresTwoLayerGateEvaluation();
	if (!use_two_layer_gate) {
		active_two_layer_gate_values_ = nullptr;
		active_two_layer_gate_adjoints_ = nullptr;
		active_two_layer_edge_cache_atom_index_ = -1;
		if (is_sh_potential_)
			fast_sh_.active_geom_cache = EnsureStaticSHGeomCache(neighborhoods);
	}
	const bool profile_two_layer = TwoLayerProfileEnabledOnRank0();
	const double profile_start = profile_two_layer ? TwoLayerProfileNow() : 0.0;
	if (use_two_layer_gate) {
		BuildTwoLayerEdgePrimitiveCache(neighborhoods, true, false);
		PrepareTwoLayerGateValues(cfg, neighborhoods);
		active_two_layer_gate_values_ = &two_layer_gate_values_;
	}
	const double profile_after_prepare =
		profile_two_layer ? TwoLayerProfileNow() : 0.0;
	const bool need_gate_linear_chain =
		use_two_layer_gate && (need_forces || need_stress);
	if (need_gate_linear_chain) {
		sh_gate_linear_adjoints_.assign(
			static_cast<size_t>(cfg.size()) * ScalarReadoutCoeffCount()
				* radial_func_count,
			0.0);
		if (HasNonzeroTwoLayerGateEdgeL1Weights()) {
			sh_gate_edge_l1_projection_linear_adjoints_.assign(
				static_cast<size_t>(cfg.size()) * alpha_scalar_moments
					* radial_func_count * 3,
				0.0);
		} else {
			sh_gate_edge_l1_projection_linear_adjoints_.clear();
		}
	}

		if (TwoLayerResidualEnabled()) {
			const int e1_linear_count = LinearCoeffCount();
			const int e0_col_offset = e1_linear_count;
			double profile_gate_adjoints_s = 0.0;
			double profile_basis_calc_s = 0.0;
			double profile_component_fill_s = 0.0;
			for (int ind = 0; ind < cfg.size(); ind++) {
				const Neighborhood& nbh = neighborhoods[ind];
				if (nbh.my_type >= species_count)
					throw MlipException("Too few species count in the MTP potential!");

				// E1 columns: final direct-gated scalar basis, no one-body column.
				active_two_layer_gate_values_ = &two_layer_gate_values_;
				active_two_layer_edge_cache_atom_index_ = ind;
				const double profile_basis_start =
					profile_two_layer ? TwoLayerProfileNow() : 0.0;
				CalcBasisFuncsDers(nbh);
				const double profile_after_basis =
					profile_two_layer ? TwoLayerProfileNow() : 0.0;
				if (profile_two_layer)
					profile_basis_calc_s += profile_after_basis - profile_basis_start;
				for (int k = species_count; k < e1_linear_count; k++) {
					const int i = k - species_count + 1;
					energy_cmpnts[k] += ((fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0) * basis_vals[i];
					if (need_forces)
						for (int j = 0; j < nbh.count; j++)
							for (int a = 0; a < 3; a++) {
								forces_cmpnts(ind, k, a) += ((fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0) * basis_ders(i, j, a);
								forces_cmpnts(nbh.inds[j], k, a) -= ((fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0) * basis_ders(i, j, a);
							}
					if (need_stress)
						for (int j = 0; j < nbh.count; j++)
							for (int a = 0; a < 3; a++)
									for (int b = 0; b < 3; b++)
											stress_cmpnts[k][a][b] -= ((fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0) * basis_ders(i, j, a) * nbh.vecs[j][b];
						}
				if (profile_two_layer)
					profile_component_fill_s += TwoLayerProfileNow() - profile_after_basis;
				if (need_gate_linear_chain) {
					const double profile_gate_adjoints_start =
						profile_two_layer ? TwoLayerProfileNow() : 0.0;
					AccumulateSHBasisGateDers(
						nbh,
						ind,
						need_forces,
						need_stress,
						sh_gate_linear_adjoints_,
						sh_gate_edge_l1_projection_linear_adjoints_,
 (fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0);
					if (profile_two_layer)
						profile_gate_adjoints_s +=
							TwoLayerProfileNow() - profile_gate_adjoints_start;
				}

				// E0 columns: one-cutoff unmodulated scalar basis plus one-body.
				active_two_layer_gate_values_ = nullptr;
				const double profile_e0_basis_start =
					profile_two_layer ? TwoLayerProfileNow() : 0.0;
				CalcBasisFuncsDers(nbh);
				const double profile_after_e0_basis =
					profile_two_layer ? TwoLayerProfileNow() : 0.0;
				if (profile_two_layer)
					profile_basis_calc_s += profile_after_e0_basis - profile_e0_basis_start;
				energy_cmpnts[nbh.my_type] += basis_vals[0];
				for (int i = 0; i < alpha_scalar_moments; ++i) {
					const int col = e0_col_offset + i;
					energy_cmpnts[col] += basis_vals[1 + i];
					if (need_forces)
						for (int j = 0; j < nbh.count; j++)
							for (int a = 0; a < 3; a++) {
								forces_cmpnts(ind, col, a) += basis_ders(1 + i, j, a);
								forces_cmpnts(nbh.inds[j], col, a) -= basis_ders(1 + i, j, a);
							}
					if (need_stress)
						for (int j = 0; j < nbh.count; j++)
							for (int a = 0; a < 3; a++)
								for (int b = 0; b < 3; b++)
									stress_cmpnts[col][a][b] -= basis_ders(1 + i, j, a) * nbh.vecs[j][b];
				}
				if (profile_two_layer)
					profile_component_fill_s += TwoLayerProfileNow() - profile_after_e0_basis;
			}
			active_two_layer_edge_cache_atom_index_ = -1;

			if (need_gate_linear_chain)
				ApplySHGateLinearComponentChain(
					cfg, neighborhoods, need_forces, need_stress);
			if (use_two_layer_gate)
				active_two_layer_gate_values_ = nullptr;
			return;
		}

		double profile_gate_adjoints_s = 0.0;
		double profile_basis_calc_s = 0.0;
		double profile_component_fill_s = 0.0;
		for (int ind = 0; ind < cfg.size(); ind++) {
			const Neighborhood& nbh = neighborhoods[ind];
			if (use_two_layer_gate || is_sh_potential_)
				active_two_layer_edge_cache_atom_index_ = ind;
			const double profile_basis_start =
				profile_two_layer ? TwoLayerProfileNow() : 0.0;
			if (is_sh_potential_)
				CalcSHBasisFuncsDers(nbh);
			else
				CalcBasisFuncsDers(nbh);
			const double profile_after_basis =
				profile_two_layer ? TwoLayerProfileNow() : 0.0;
			if (profile_two_layer)
				profile_basis_calc_s += profile_after_basis - profile_basis_start;

			if (nbh.my_type>=species_count)
				throw MlipException("Too few species count in the MTP potential!");

			energy_cmpnts[nbh.my_type] += basis_vals[0];
			const int scalar_column_begin = species_count
				+ (UsesSpeciesReadout() ? nbh.my_type * alpha_scalar_moments : 0);
			for (int q = 0; q < alpha_scalar_moments; q++) {
				const int k = scalar_column_begin + q;
				const int i = q + 1;
				energy_cmpnts[k] += ((fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0) * basis_vals[i];
				if (need_forces)
					for (int j = 0; j < nbh.count; j++)
						for (int a = 0; a < 3; a++) {
							forces_cmpnts(ind, k, a) += ((fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0) * basis_ders(i, j, a);
							forces_cmpnts(nbh.inds[j], k, a) -= ((fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0) * basis_ders(i, j, a);
						}
				if (need_stress)
					for (int j = 0; j < nbh.count; j++)
						for (int a = 0; a < 3; a++)
							for (int b = 0; b < 3; b++)
								stress_cmpnts[k][a][b] -= ((fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0) * basis_ders(i, j, a) * nbh.vecs[j][b];
			}
			if (need_gate_linear_chain) {
				const double profile_gate_adjoints_start =
					profile_two_layer ? TwoLayerProfileNow() : 0.0;
				AccumulateSHBasisGateDers(
					nbh,
					ind,
					need_forces,
					need_stress,
					sh_gate_linear_adjoints_,
					sh_gate_edge_l1_projection_linear_adjoints_,
 (fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0);
				if (profile_two_layer)
					profile_gate_adjoints_s +=
						TwoLayerProfileNow() - profile_gate_adjoints_start;
			}
			if (TwoLayerGateReadoutEnabled()) {
				const int gate_count = TwoLayerGateScalarCount();
				const int column_offset = TwoLayerGateReadoutLinearColumnOffset();
				const double readout_column_scale =
					fixed_center_readout_columns
						? linear_coeffs[nbh.my_type]
						: 1.0;
				if (TwoLayerGateReadoutIncludesConstant()) energy_cmpnts[column_offset] += readout_column_scale;
				const size_t value_offset = static_cast<size_t>(ind) * gate_count;
				if (value_offset + gate_count
				    > two_layer_gate_scalar_values_cache_.size())
					ERROR("SUS2-SH gate readout scalar cache has inconsistent size");
				const double* gate_scalars =
					two_layer_gate_scalar_values_cache_.data() + value_offset;
				for (int q = 0; q < gate_count; ++q)
					energy_cmpnts[column_offset + InnerReadoutScalarOffset() + q] +=
						readout_column_scale * gate_scalars[q];
				if (need_forces || need_stress) {
					CalcTwoLayerGateScalarDers(nbh, sh_gate_scalar_ders_, ind);
					const int coord_count = nbh.count * 3;
					if (sh_gate_scalar_ders_.size()
					    != static_cast<size_t>(gate_count) * coord_count)
						ERROR("SUS2-SH gate readout derivative buffer has inconsistent size");
					for (int q = 0; q < gate_count; ++q) {
						const int col = column_offset + InnerReadoutScalarOffset() + q;
						const double* scalar_ders =
							sh_gate_scalar_ders_.data()
							+ static_cast<size_t>(q) * coord_count;
						for (int j = 0; j < nbh.count; ++j) {
							for (int a = 0; a < 3; ++a) {
								const double der =
									readout_column_scale * scalar_ders[3 * j + a];
								if (need_forces) {
									forces_cmpnts(ind, col, a) += der;
									forces_cmpnts(nbh.inds[j], col, a) -= der;
								}
								if (need_stress)
									for (int b = 0; b < 3; ++b)
										stress_cmpnts[col][a][b] -= der * nbh.vecs[j][b];
							}
						}
					}
				}
			}
			if (profile_two_layer)
				profile_component_fill_s += TwoLayerProfileNow() - profile_after_basis;
		}
	if (use_two_layer_gate || is_sh_potential_)
		active_two_layer_edge_cache_atom_index_ = -1;
	fast_sh_.basis_adj_valid = false;
	const double profile_after_main_components =
		profile_two_layer ? TwoLayerProfileNow() : 0.0;

	if (need_gate_linear_chain)
		ApplySHGateLinearComponentChain(
			cfg, neighborhoods, need_forces, need_stress);
	const double profile_after_chain_apply =
		profile_two_layer ? TwoLayerProfileNow() : 0.0;

	if (use_two_layer_gate)
		active_two_layer_gate_values_ = nullptr;
	if (profile_two_layer) {
		const double profile_end = TwoLayerProfileNow();
		RecordTwoLayerLinearProfile(
			cfg.size(),
			profile_end - profile_start,
			profile_after_prepare - profile_start,
			(profile_after_main_components - profile_after_prepare)
				- profile_gate_adjoints_s,
			profile_gate_adjoints_s,
			profile_after_chain_apply - profile_after_main_components,
			profile_basis_calc_s,
			profile_component_fill_s);
	}
}

void MLMTPR::CalcEComponents(Configuration& cfg)
{
	Neighborhoods neighborhoods(cfg,p_RadialBasis->max_dist); 
	CalcEComponents(cfg, neighborhoods);
}

void MLMTPR::CalcEComponents(Configuration& cfg, const Neighborhoods& neighborhoods)
{
	CalcEComponents(cfg, neighborhoods, false);
}

void MLMTPR::CalcEComponents(Configuration& cfg,
	                         const Neighborhoods& neighborhoods,
	                         bool fixed_center_readout_columns)
{
	if (NeedsOuterUpdate() && NeedsDirectionalLinearComponents()) {
		DirectionalRequest request;
		request.components = true;
		request.fixed_center = fixed_center_readout_columns;
		EvaluateDirectionalGate(cfg, neighborhoods, request);
		return;
	}
	if (OuterUsesAdaptiveRadialCoefficients()) {
		CalcAdaptiveRadialComponents(cfg, neighborhoods, false, false,
		                            fixed_center_readout_columns);
		return;
	}
	int n = LinearEquationCount();
	memset(energy_cmpnts, 0, n * sizeof(energy_cmpnts[0]));

	const bool use_two_layer_gate = RequiresTwoLayerGateEvaluation();
	if (!use_two_layer_gate) {
		active_two_layer_gate_values_ = nullptr;
		active_two_layer_gate_adjoints_ = nullptr;
		active_two_layer_edge_cache_atom_index_ = -1;
	}
	if (use_two_layer_gate) {
		BuildTwoLayerEdgePrimitiveCache(neighborhoods, false);
		PrepareTwoLayerGateValues(cfg, neighborhoods);
		active_two_layer_gate_values_ = &two_layer_gate_values_;
	}

	if (TwoLayerResidualEnabled()) {
		const int e1_linear_count = LinearCoeffCount();
		const int e0_col_offset = e1_linear_count;
		for (int ind = 0; ind < cfg.size(); ind++) {
			const Neighborhood& nbh = neighborhoods[ind];
			if (nbh.my_type >= species_count)
				throw MlipException("Too few species count in the MTP potential!");

			active_two_layer_gate_values_ = &two_layer_gate_values_;
			active_two_layer_edge_cache_atom_index_ = ind;
			CalcBasisFuncs(nbh, basis_vals);
			for (int k = species_count; k < e1_linear_count; k++) {
				const int i = k - species_count + 1;
				energy_cmpnts[k] += ((fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0) * basis_vals[i];
			}

			active_two_layer_gate_values_ = nullptr;
			CalcBasisFuncs(nbh, basis_vals);
			energy_cmpnts[nbh.my_type] += basis_vals[0];
			for (int i = 0; i < alpha_scalar_moments; ++i)
				energy_cmpnts[e0_col_offset + i] += basis_vals[1 + i];
		}
		active_two_layer_edge_cache_atom_index_ = -1;
		if (use_two_layer_gate)
			active_two_layer_gate_values_ = nullptr;
		return;
	}

	for (int ind = 0; ind < cfg.size(); ind++) {
		const Neighborhood& nbh = neighborhoods[ind];
		if (use_two_layer_gate)
			active_two_layer_edge_cache_atom_index_ = ind;
		if (is_sh_potential_)
			CalcSHBasisFuncs(nbh, basis_vals);
		else
			CalcBasisFuncs(nbh, basis_vals);

		if (nbh.my_type>=species_count)
			throw MlipException("Too few species count in the MTP potential!");

		energy_cmpnts[nbh.my_type] += basis_vals[0];

		for (int q = 0; q < alpha_scalar_moments; q++)
		{
			const int k = species_count + (UsesSpeciesReadout() ? nbh.my_type * alpha_scalar_moments : 0) + q;
			const int i = q + 1;
			energy_cmpnts[k] += ((fixed_center_readout_columns && !UsesSpeciesReadout()) ? linear_coeffs[nbh.my_type] : 1.0) * basis_vals[i];
		}
		if (TwoLayerGateReadoutEnabled()) {
			const int gate_count = TwoLayerGateScalarCount();
			const int column_offset = TwoLayerGateReadoutLinearColumnOffset();
			const double readout_column_scale =
				fixed_center_readout_columns
					? linear_coeffs[nbh.my_type]
					: 1.0;
			if (TwoLayerGateReadoutIncludesConstant()) energy_cmpnts[column_offset] += readout_column_scale;
			const size_t value_offset = static_cast<size_t>(ind) * gate_count;
			if (value_offset + gate_count
			    > two_layer_gate_scalar_values_cache_.size())
				ERROR("SUS2-SH gate readout scalar cache has inconsistent size");
			for (int q = 0; q < gate_count; ++q)
				energy_cmpnts[column_offset + InnerReadoutScalarOffset() + q] +=
					readout_column_scale
					* two_layer_gate_scalar_values_cache_[value_offset + q];
		}
	}

	if (use_two_layer_gate) {
		active_two_layer_edge_cache_atom_index_ = -1;
		active_two_layer_gate_values_ = nullptr;
	}
}

void MLMTPR::CalcBasisFuncs(const Neighborhood& Neighborhood, double* bf_vals)
{
	if (NeedsOuterUpdate()) ERROR("This model requires configuration-level E/F/S or descriptors for CalcBasisFuncs");
	if (is_sh_potential_) {
		CalcSHBasisFuncs(Neighborhood, bf_vals);
		return;
	}
	int C = species_count;						//number of different species in current potential
	int R = p_RadialBasis->rb_size;				//number of Chebyshev polynomials constituting one radial function

	memset(moment_vals, 0, alpha_moments_count * sizeof(moment_vals[0]));
	int type_central = Neighborhood.my_type;
	std::vector<double>& val_ = radial_vals_buffer_;

	if (type_central>=species_count)
				throw MlipException("Too few species count in the MTP potential!");

	for (int j = 0; j < Neighborhood.count; j++) {
		const Vector3& NeighbVect_j = Neighborhood.vecs[j];
                int type_outer = Neighborhood.types[j];
		
                
//		int type_outer = Neighborhood.types[j];/

			dist_powers_[0] = 1;
			//coords_powers_[0] = Vector3(1, 1, 1);
			coords_powers_x[0]=1;
			coords_powers_y[0]=1;
			coords_powers_z[0]=1;
			for (int k = 1; k < max_alpha_index_basic_; k++) {
				dist_powers_[k] = dist_powers_[k - 1] * Neighborhood.dists[j];
				coords_powers_x[k]=coords_powers_x[k-1]*NeighbVect_j[0];
				coords_powers_y[k]=coords_powers_y[k-1]*NeighbVect_j[1];
				coords_powers_z[k]=coords_powers_z[k-1]*NeighbVect_j[2];

			}
			for (int eval_block = 0; eval_block < static_cast<int>(radial_eval_to_scaling_block_.size()); ++eval_block)
			{
				const int scaling_block = radial_eval_to_scaling_block_[eval_block];
				const int basis_k = radial_eval_to_basis_k_[eval_block];
				p_RadialBasis->RB_CalcForCutoff(
					Neighborhood.dists[j],
					1.0 * regression_coeffs[C + 2 * scaling_block * C * C + C * type_central + type_outer],
					1.0 * regression_coeffs[C + 2 * scaling_block * C * C + C * C + C * type_central + type_outer],
					basis_k, RadialCutoffForEval(eval_block), 2);
				for (int xi = 0; xi < p_RadialBasis->rb_size; xi++)
					val_[eval_block * R + xi] = p_RadialBasis->rb_vals[xi] * scaling;
			}

		for (int i = 0; i < alpha_index_basic_count; i++) {
			double val = 0;
			int mu = alpha_index_basic_.comp0[i];
			const int radial_base = mu_to_radial_eval_block_[mu] * R;
			/* p_RadialBasis->RB_Calc(Neighborhood.dists[j], 1.0 * regression_coeffs[C +2* k_ *C*C+ C * type_central + type_outer], 1.0 * regression_coeffs[C + 2 * k_ * C * C + C * C + C * type_central + type_outer]);
			for (int xi = 0; xi < p_RadialBasis->rb_size; xi++)
				p_RadialBasis->rb_vals[xi] *= scaling;
			for (int xi = 0; xi < p_RadialBasis->rb_size * 5; xi++)
				p_RadialBasis->rb_ders[xi] *= scaling; */


			for (int xi = 0; xi < p_RadialBasis->rb_size; xi++)
				val += regression_coeffs[C+2*C*C*K_+ mu * (R+C) + xi] *regression_coeffs[C+2*C*C*K_+0 * (R+C)+ R + type_central] * regression_coeffs[C+2*C*C*K_+0 * (R+C)+ R + type_outer]* val_[radial_base + xi];
		
			int k = alpha_index_basic_.comp1[i] + alpha_index_basic_.comp2[i] + alpha_index_basic_.comp3[i];
			double powk = 1.0 / dist_powers_[k];
			val *= powk;		

			double pow0 = coords_powers_x[alpha_index_basic_.comp1[i]];
			double pow1 = coords_powers_y[alpha_index_basic_.comp2[i]];
			double pow2 = coords_powers_z[alpha_index_basic_.comp3[i]];

			double mult0 = pow0*pow1*pow2;

			moment_vals[i] += val * mult0;
		}
	}

	// Next: calculating non-elementary b_i
	for (int i = 0; i < alpha_index_times_count; i++) {
		double val0 = moment_vals[alpha_index_times_.comp0[i]];
		double val1 = moment_vals[alpha_index_times_.comp1[i]];
		int val2 = alpha_index_times_.comp2[i];
		moment_vals[alpha_index_times_.comp3[i]] += val2 * val0 * val1;
	}

	// Next: copying all b_i corresponding to scalars into separate arrays,
	// basis_vals and basis_ders
	bf_vals[0] = 1.0;  // setting the constant basis function

	for (int i = 0; i < alpha_scalar_moments; i++) 
		bf_vals[1 + i] = moment_vals[alpha_moment_mapping[i]];
	
}

void MLMTPR::CalcBasisFuncsDers(const Neighborhood& Neighborhood)
{
	if (NeedsOuterUpdate()) ERROR("This model requires configuration-level E/F/S or descriptors for CalcBasisFuncsDers");
	if (is_sh_potential_) {
		CalcSHBasisFuncsDers(Neighborhood);
		return;
	}
	int C = species_count;						//number of different species in current potential
	int R = p_RadialBasis->rb_size;				//number of Chebyshev polynomials constituting one radial function

	if (Neighborhood.count != moment_ders.size2)
		moment_ders.resize(alpha_moments_count, Neighborhood.count, 3);

	memset(moment_vals, 0, alpha_moments_count * sizeof(moment_vals[0]));
	moment_ders.set(0);
	int type_central = Neighborhood.my_type;
	std::vector<double>& val_ = radial_vals_buffer_;
	std::vector<double>& der_ = basis_radial_ders_buffer_;
	const auto checked_eval_base = [&](int eval_block, const char* stage) -> int {
		if (eval_block < 0 || eval_block >= static_cast<int>(radial_eval_to_scaling_block_.size()))
			ERROR(std::string("CalcBasisFuncsDers: eval_block out of range at ") + stage);
		const int radial_base = eval_block * R;
		if (radial_base < 0 || radial_base + R > static_cast<int>(val_.size())
			|| radial_base + R > static_cast<int>(der_.size()))
			ERROR(std::string("CalcBasisFuncsDers: radial buffer out of range at ") + stage);
		return radial_base;
	};

	if (type_central>=species_count)
				throw MlipException("Too few species count in the MTP potential!");


	for (int j = 0; j < Neighborhood.count; j++) {
		const Vector3& NeighbVect_j = Neighborhood.vecs[j];
               // int type_outer = Neighborhood.types[j];
		// calculates vals and ders for j-th atom in the neighborhood
	//	p_RadialBasis->RB_Calc(Neighborhood.dists[j]);
	        int type_outer = Neighborhood.types[j];
	        
                
	//	int type_outer = Neighborhood.types[j];

			dist_powers_[0] = 1;
			coords_powers_x[0]=1;
			coords_powers_y[0]=1;
			coords_powers_z[0]=1;
			for (int k = 1; k < max_alpha_index_basic_; k++) {
				dist_powers_[k] = dist_powers_[k - 1] * Neighborhood.dists[j];
				coords_powers_x[k]=coords_powers_x[k-1]*NeighbVect_j[0];
				coords_powers_y[k]=coords_powers_y[k-1]*NeighbVect_j[1];
				coords_powers_z[k]=coords_powers_z[k-1]*NeighbVect_j[2];
			}
			
			for (int eval_block = 0; eval_block < static_cast<int>(radial_eval_to_scaling_block_.size()); ++eval_block)
			{
				const int radial_base = checked_eval_base(eval_block, "buffer fill");
				const int scaling_block = radial_eval_to_scaling_block_[eval_block];
				const int basis_k = radial_eval_to_basis_k_[eval_block];
				p_RadialBasis->RB_CalcForCutoff(
					Neighborhood.dists[j],
					1.0 * regression_coeffs[C + 2 * scaling_block * C * C + C * type_central + type_outer],
					1.0 * regression_coeffs[C + 2 * scaling_block * C * C + C * C + C * type_central + type_outer],
					basis_k, RadialCutoffForEval(eval_block), 2);
				for (int xi = 0; xi < p_RadialBasis->rb_size; xi++) {
					val_[radial_base + xi] = p_RadialBasis->rb_vals[xi] * scaling;
					der_[radial_base + xi] = p_RadialBasis->rb_ders[xi] * scaling;
				}
			}
			for (int i = 0; i < alpha_index_basic_count; i++) {

				double val = 0;
				double der = 0;
				int mu = alpha_index_basic_.comp0[i];
				if (mu < 0 || mu >= static_cast<int>(mu_to_radial_eval_block_.size()))
					ERROR("CalcBasisFuncsDers: mu out of range");
				const int radial_base = checked_eval_base(mu_to_radial_eval_block_[mu], "basic accumulation");
				/* p_RadialBasis->RB_Calc(Neighborhood.dists[j], 1.0 * regression_coeffs[C + 2 * k_ * C * C + C * type_central + type_outer], 1.0 * regression_coeffs[C + 2 * k_ * C * C + C * C + C * type_central + type_outer]);
				for (int xi = 0; xi < p_RadialBasis->rb_size; xi++)
					p_RadialBasis->rb_vals[xi] *= scaling;
				for (int xi = 0; xi < p_RadialBasis->rb_size * 5; xi++)
					p_RadialBasis->rb_ders[xi] *= scaling; */

			for (int xi = 0; xi < p_RadialBasis->rb_size; xi++)
			{

				// here \phi_xi(r) is RadialBasis::vals[xi]
					val += regression_coeffs[C+2*C*C* K_ + mu * (R+C) + xi] *regression_coeffs[C+2*C*C* K_ +0 * (R+C)+ R + type_central] * regression_coeffs[C+2*C*C* K_ +0 * (R+C)+ R + type_outer] * val_[radial_base + xi];
					der += regression_coeffs[C+2*C*C* K_ + mu * (R+C) + xi] *regression_coeffs[C+2*C*C* K_ +0 * (R+C)+ R + type_central] * regression_coeffs[C+2*C*C* K_ +0 * (R+C)+ R + type_outer] * der_[radial_base + xi];


			}

			int k = alpha_index_basic_.comp1[i] + alpha_index_basic_.comp2[i] + alpha_index_basic_.comp3[i];
			double powk = 1.0 / dist_powers_[k];
			val *= powk;
			der = der * powk - k * val / Neighborhood.dists[j];

			double pow0 = coords_powers_x[alpha_index_basic_.comp1[i]];
			double pow1 = coords_powers_y[alpha_index_basic_.comp2[i]];
			double pow2 = coords_powers_z[alpha_index_basic_.comp3[i]];

			double mult0 = pow0*pow1*pow2;

			moment_vals[i] += val * mult0;

			mult0 *= der / Neighborhood.dists[j];
			moment_ders(i, j, 0) += mult0 * NeighbVect_j[0];
			moment_ders(i, j, 1) += mult0 * NeighbVect_j[1];
			moment_ders(i, j, 2) += mult0 * NeighbVect_j[2];



			if (alpha_index_basic_.comp1[i] != 0) {
				moment_ders(i, j, 0) += val * alpha_index_basic_.comp1[i]
					* coords_powers_x[alpha_index_basic_.comp1[i] - 1]
					* pow1
					* pow2;
			}
			if (alpha_index_basic_.comp2[i] != 0) {
				moment_ders(i, j, 1) += val * alpha_index_basic_.comp2[i]
					* pow0
					* coords_powers_y[alpha_index_basic_.comp2[i] - 1]
					* pow2;
			}
			if (alpha_index_basic_.comp3[i] != 0) {
				moment_ders(i, j, 2) += val * alpha_index_basic_.comp3[i]
					* pow0
					* pow1
					* coords_powers_z[alpha_index_basic_.comp3[i] - 1];
			}
		}
	}

	// Next: calculating non-elementary b_i
	for (int i = 0; i < alpha_index_times_count; i++) {
		double val0 = moment_vals[alpha_index_times_.comp0[i]];
		double val1 = moment_vals[alpha_index_times_.comp1[i]];
		int val2 = alpha_index_times_.comp2[i];
		moment_vals[alpha_index_times_.comp3[i]] += val2 * val0 * val1;

		for (int j = 0; j < Neighborhood.count; j++) {
			for (int a = 0; a < 3; a++) {
				moment_ders(alpha_index_times_.comp3[i], j, a) += val2 * (moment_ders(alpha_index_times_.comp0[i], j, a) * val1 + val0 * moment_ders(alpha_index_times_.comp1[i], j, a));
			}
		}
	}

	// Next: copying all b_i corresponding to scalars into separate arrays,
	// basis_vals and basis_ders
	basis_vals[0] = 1.0;  // setting the constant basis function

	if (basis_ders.size2 != Neighborhood.count) // TODO: remove this check?
		basis_ders.resize(alpha_count, Neighborhood.count, 3);
	memset(&basis_ders(0, 0, 0), 0, 3 * Neighborhood.count*sizeof(double));

	for (int i = 0; i < alpha_scalar_moments; i++) {
		basis_vals[1 + i] = moment_vals[alpha_moment_mapping[i]];
		memcpy(&basis_ders(1 + i, 0, 0), &moment_ders(alpha_moment_mapping[i], 0, 0), 3 * Neighborhood.count*sizeof(double));
	}
}

bool MLMTPR::UsesJacobiIndexedBasis() const
{
	return IsJacobiIndexedBasisType(p_RadialBasis);
}

int MLMTPR::JacobiIndexedBlockForMu(int mu) const
{
	if (!UsesJacobiIndexedBasis())
		return 0;
	if (L < 0)
		ERROR("RBJacobi indexed basis requires non-negative L");
	// Internal L stores the number of angular channels, i.e. (L_max + 1).
	const int block_span = L;
	if (block_span <= 0)
		ERROR("RBJacobi indexed basis requires positive Jacobi block span");
	if (radial_func_count % block_span != 0)
		ERROR("RBJacobi indexed basis requires radial_funcs_count to be divisible by internal L-channel count");
	const int jacobi_block = mu / block_span;
	if (jacobi_block > 5)
		ERROR("RBJacobi indexed basis supports at most 6 Jacobi blocks: k=0..5");
	return jacobi_block;
}

int MLMTPR::RadialBasisKForMu(int mu) const
{
	if (mu < 0 || mu >= radial_func_count)
		ERROR("Radial-basis mu index is out of range");
    if (dynamic_cast<const RadialBasis_Chebyshev_sss_asym*>(p_RadialBasis))
        return mu_to_sigma.at(mu);
    // The other split-cutoff bases share their raw recurrence across k.
    if (p_RadialBasis->angular_max_dist != p_RadialBasis->max_dist)
        return 0;
	if (UsesJacobiIndexedBasis())
		return JacobiIndexedBlockForMu(mu);
	if (mu >= static_cast<int>(mu_to_sigma.size()))
		ERROR("Radial-basis mu-to-k mapping is incomplete");
	// scaling_map selects the shared scal/s parameter block only.  The radial
	// basis channel still belongs to the full mu=(k,l) channel.
	return mu_to_sigma[mu];
}

void MLMTPR::MemAlloc()
{
	ResizeLinearComponentStorage();

	moment_vals = new double[alpha_moments_count];
	basis_vals = new double[alpha_count];
	site_energy_ders_wrt_moments_.resize(alpha_moments_count);
	grad_mom_vals_.resize(alpha_moments_count);
	grad_dloss_dsenders_.resize(alpha_moments_count);
	grad_dloss_dmom_.resize(alpha_moments_count);
	sh_adj_vals_.resize(alpha_moments_count);

	max_alpha_index_basic_ = 0;
	if (is_sh_potential_)
		max_alpha_index_basic_ = std::max(1, sh_l_max_ + 1);
	else {
		for (int i = 0; i < alpha_index_basic_count; i++)
			max_alpha_index_basic_ = max(max_alpha_index_basic_,
				alpha_index_basic_.comp1[i] + alpha_index_basic_.comp2[i] + alpha_index_basic_.comp3[i]);
		max_alpha_index_basic_++;
	}
	dist_powers_.resize(max_alpha_index_basic_);
	coords_powers_.resize(max_alpha_index_basic_);
	coords_powers_x.resize(max_alpha_index_basic_);
	coords_powers_y.resize(max_alpha_index_basic_);
	coords_powers_z.resize(max_alpha_index_basic_);
	grad_dist_powers_.resize(max_alpha_index_basic_);
	grad_coords_powers_x_.resize(max_alpha_index_basic_);
	grad_coords_powers_y_.resize(max_alpha_index_basic_);
	grad_coords_powers_z_.resize(max_alpha_index_basic_);
	grad_mu_contract_vals_.resize(radial_func_count);
	grad_mu_contract_ders_.resize(radial_func_count);
	grad_mu_contract_ders_s_.resize(radial_func_count);
	grad_mu_contract_ders_ss_.resize(radial_func_count);
	grad_mu_contract_coord_ders_s_.resize(radial_func_count);
	grad_mu_contract_coord_ders_ss_.resize(radial_func_count);
	lmp_radial_vals_buffer_.resize(radial_func_count);
	lmp_radial_ders_buffer_.resize(radial_func_count);
	mu_to_radial_eval_block_.resize(radial_func_count);
	radial_eval_to_scaling_block_.clear();
	radial_eval_to_basis_k_.clear();
	radial_eval_positive_l_.clear();
	std::map<std::pair<int, int>, int> radial_eval_lookup;
	for (int mu = 0; mu < radial_func_count; ++mu) {
		const int scaling_block = mu_to_K[mu];
		const int basis_k = RadialBasisKForMu(mu);
		const int positive_l = p_RadialBasis->angular_max_dist != p_RadialBasis->max_dist && mu % (sh_l_max_+1) != 0;
		const std::pair<int, int> eval_key(scaling_block, 2*basis_k+positive_l);
		auto insert_result = radial_eval_lookup.emplace(eval_key, static_cast<int>(radial_eval_lookup.size()));
		const int eval_block = insert_result.first->second;
		mu_to_radial_eval_block_[mu] = eval_block;
		if (insert_result.second) {
			radial_eval_to_scaling_block_.push_back(scaling_block);
			radial_eval_to_basis_k_.push_back(basis_k);
			radial_eval_positive_l_.push_back(positive_l);
		}
	}
	const int radial_eval_block_count = static_cast<int>(radial_eval_to_scaling_block_.size());
	radial_vals_buffer_.resize(radial_eval_block_count * p_RadialBasis->rb_size);
	radial_ders_buffer_.resize(radial_eval_block_count * p_RadialBasis->rb_size * 5);
	basis_radial_ders_buffer_.resize(radial_eval_block_count * p_RadialBasis->rb_size);
	basic_total_degree_cache_.resize(alpha_index_basic_count);
	basic_scaling_block_cache_.resize(alpha_index_basic_count);
	basic_radial_eval_block_cache_.resize(alpha_index_basic_count);
	basic_radial_base_cache_.resize(alpha_index_basic_count);
	basic_radial_deriv_base_cache_.resize(alpha_index_basic_count);
	basic_radial_offset_cache_.resize(alpha_index_basic_count);
	basic_mu_cache_.resize(alpha_index_basic_count);
	basic_sh_index_cache_.resize(alpha_index_basic_count);
	basic_sh_der_index_cache_.resize(alpha_index_basic_count);
	basic_indices_by_mu_.assign(alpha_index_basic_count, 0);
	basic_mu_offsets_.assign(radial_func_count + 1, 0);
	const int radial_coeff_base = species_count + 2 * species_count * species_count * K_;
	const int radial_stride = p_RadialBasis->rb_size + species_count;
	for (int i = 0; i < alpha_index_basic_count; i++) {
		const int mu = alpha_index_basic_.comp0[i];
		const int l = alpha_index_basic_.comp1[i];
		const int m = alpha_index_basic_.comp2[i];
		basic_total_degree_cache_[i] =
			alpha_index_basic_.comp1[i] + alpha_index_basic_.comp2[i] + alpha_index_basic_.comp3[i];
		basic_scaling_block_cache_[i] = mu_to_K[mu];
		basic_radial_eval_block_cache_[i] = mu_to_radial_eval_block_[mu];
		basic_radial_base_cache_[i] = basic_radial_eval_block_cache_[i] * p_RadialBasis->rb_size;
		basic_radial_deriv_base_cache_[i] = 5 * basic_radial_base_cache_[i];
		basic_radial_offset_cache_[i] = radial_coeff_base + mu * radial_stride;
		basic_mu_cache_[i] = mu;
		basic_sh_index_cache_[i] = l * l + m + l;
		basic_sh_der_index_cache_[i] = 3 * basic_sh_index_cache_[i];
		if (mu < 0 || mu >= radial_func_count)
			ERROR("SUS2-SH basic mu index is out of range");
		++basic_mu_offsets_[mu + 1];
	}
	for (int mu = 0; mu < radial_func_count; ++mu)
		basic_mu_offsets_[mu + 1] += basic_mu_offsets_[mu];
	std::vector<int> basic_mu_cursors = basic_mu_offsets_;
	for (int i = 0; i < alpha_index_basic_count; ++i) {
		const int mu = basic_mu_cache_[i];
		basic_indices_by_mu_[basic_mu_cursors[mu]++] = i;
	}

	outer_k_rank1_raw_basic_indices_.clear();
	if (OuterKRankEnabled()) {
		const int expected_outer_basic_count =
			OuterGraphChannels() * (sh_l_max_ + 1) * (sh_l_max_ + 1);
		if (outer_k_rank1_basic_count_ != expected_outer_basic_count)
			ERROR("SUS2-SH outer K-rank primitive count is inconsistent");
		const int angular_basic_count =
			(sh_l_max_ + 1) * (sh_l_max_ + 1);
		outer_k_rank1_raw_basic_indices_.assign(
			static_cast<size_t>(angular_basic_count) * sh_k_max_, -1);
		for (int i = 0; i < alpha_index_basic_count; ++i) {
			const int mu = basic_mu_cache_[i];
			const int l = alpha_index_basic_.comp1[i];
			const int m = alpha_index_basic_.comp2[i];
			if (l < 0 || l > sh_l_max_ || std::abs(m) > l)
				ERROR("SUS2-SH outer K-rank found an invalid raw primitive");
			if ((mu - l) % (sh_l_max_ + 1) != 0)
				ERROR("SUS2-SH outer K-rank raw primitive mu/l layout is inconsistent");
			const int k = (mu - l) / (sh_l_max_ + 1);
			if (k < 0 || k >= sh_k_max_)
				ERROR("SUS2-SH outer K-rank raw primitive k is out of range");
			const int outer_local =
				(sh_l_max_ + 1) * (sh_l_max_ + 1)
				- (l + 1) * (l + 1) + (m + l);
			const size_t map_index =
				static_cast<size_t>(outer_local) * sh_k_max_ + k;
			if (outer_k_rank1_raw_basic_indices_[map_index] >= 0)
				ERROR("SUS2-SH outer K-rank raw primitive mapping is duplicated");
			outer_k_rank1_raw_basic_indices_[map_index] = i;
		}
		for (int raw_basic : outer_k_rank1_raw_basic_indices_)
			if (raw_basic < 0)
				ERROR("SUS2-SH outer K-rank is missing a raw primitive");
	}

	two_layer_gate_k_rank_raw_basic_indices_.clear();
	if (TwoLayerGateKRankEnabled()) {
		const int expected_gate_basic_count =
			two_layer_gate_k_rank_ * (sh_l_max_ + 1) * (sh_l_max_ + 1);
		if (two_layer_gate_k_rank_basic_count_ != expected_gate_basic_count)
			ERROR("SUS2-SH gate K-rank primitive count is inconsistent");
		const int angular_basic_count =
			(sh_l_max_ + 1) * (sh_l_max_ + 1);
		two_layer_gate_k_rank_raw_basic_indices_.assign(
			static_cast<size_t>(angular_basic_count) * sh_k_max_, -1);
		for (int i = 0; i < alpha_index_basic_count; ++i) {
			const int mu = basic_mu_cache_[i];
			const int l = alpha_index_basic_.comp1[i];
			const int m = alpha_index_basic_.comp2[i];
			if (l < 0 || l > sh_l_max_ || std::abs(m) > l
			    || (mu - l) % (sh_l_max_ + 1) != 0)
				ERROR("SUS2-SH gate K-rank raw primitive layout is inconsistent");
			const int k = (mu - l) / (sh_l_max_ + 1);
			if (k < 0 || k >= sh_k_max_)
				ERROR("SUS2-SH gate K-rank raw primitive k is out of range");
			const int angular_local =
				(sh_l_max_ + 1) * (sh_l_max_ + 1)
				- (l + 1) * (l + 1) + (m + l);
			const size_t map_index =
				static_cast<size_t>(angular_local) * sh_k_max_ + k;
			if (two_layer_gate_k_rank_raw_basic_indices_[map_index] >= 0)
				ERROR("SUS2-SH gate K-rank raw primitive mapping is duplicated");
			two_layer_gate_k_rank_raw_basic_indices_[map_index] = i;
		}
		for (int raw_basic : two_layer_gate_k_rank_raw_basic_indices_)
			if (raw_basic < 0)
				ERROR("SUS2-SH gate K-rank is missing a raw primitive");
	}

	if (two_layer_gate_enabled_)
		BuildTwoLayerGateProductProgram();
	if (multi_layer_gate_enabled_)
		BuildSecondLayerGateProductProgram();
	}


void MLMTPR::ReadSHProductGraph(std::ifstream& ifs, std::string& next_token)
{
	ifs.ignore(2);
	int product_count = 0;
	ifs >> product_count;
	if (product_count < 0)
		ERROR("SUS2-SH sh_product_count is negative");
	ifs >> next_token;
	if (next_token != "sh_products")
		ERROR("SUS2-SH model is missing sh_products");
	ifs.ignore(4);
	sh_products_.resize(product_count);
	for (int i = 0; i < product_count; ++i) {
		char comma;
		ifs.ignore(1000, '{');
		ifs >> sh_products_[i].left >> comma
		    >> sh_products_[i].right >> comma
		    >> sh_products_[i].target >> comma
		    >> sh_products_[i].coeff;
		if (ifs.fail())
			ERROR("Error reading SUS2-SH product graph");
		if (sh_products_[i].left < 0 || sh_products_[i].left >= alpha_moments_count
		    || sh_products_[i].right < 0 || sh_products_[i].right >= alpha_moments_count
		    || sh_products_[i].target < 0 || sh_products_[i].target >= alpha_moments_count)
			ERROR("SUS2-SH product graph index out of range");
		if (sh_products_[i].target < alpha_index_basic_count)
			ERROR("SUS2-SH product graph overwrites a basic moment");
		if (sh_products_[i].left >= sh_products_[i].target || sh_products_[i].right >= sh_products_[i].target)
			ERROR("SUS2-SH product graph is not in topological order");
		if (!std::isfinite(sh_products_[i].coeff))
			ERROR("SUS2-SH product graph contains a non-finite coefficient");
	}
	ifs.ignore(1000, '\n');
	ifs >> next_token;
}

void MLMTPR::ValidateSHProductGraphDefinitions() const
{
	std::vector<int> last_definition(alpha_moments_count, -1);
	for (int i = 0; i < static_cast<int>(sh_products_.size()); ++i)
		last_definition[sh_products_[i].target] = i;

	auto is_primitive = [&](int moment) {
		if (moment >= 0 && moment < alpha_index_basic_count)
			return true;
		if (TwoLayerGateKRankEnabled()
		    && moment >= two_layer_gate_k_rank_basic_begin_
		    && moment < two_layer_gate_k_rank_basic_begin_
		                  + two_layer_gate_k_rank_basic_count_)
			return true;
		return OuterKRankEnabled()
		    && moment >= outer_k_rank1_basic_begin_
		    && moment < outer_k_rank1_basic_begin_ + outer_k_rank1_basic_count_;
	};

	for (int i = 0; i < static_cast<int>(sh_products_.size()); ++i) {
		const SHProduct& product = sh_products_[i];
		for (int source : {product.left, product.right}) {
			if (!is_primitive(source) && last_definition[source] < 0)
				ERROR("SUS2-SH product graph uses an undefined tensor");
			if (!is_primitive(source) && last_definition[source] >= i)
				ERROR("SUS2-SH product graph execution order uses an unfinished tensor");
		}
		if (OuterKRankEnabled()) {
			const int outer_basic_end =
				outer_k_rank1_basic_begin_ + outer_k_rank1_basic_count_;
			if (product.target >= outer_k_rank1_basic_begin_
			    && product.target < outer_basic_end)
				ERROR("SUS2-SH product graph overwrites an outer K-rank1 contracted primitive");
			if (TwoLayerGateKRankEnabled()
			    && i >= two_layer_gate_k_rank_product_begin_
			    && i < two_layer_gate_k_rank_product_end_) {
				if (product.left < two_layer_gate_k_rank_basic_begin_
				    || product.right < two_layer_gate_k_rank_basic_begin_
				    || product.left >= outer_k_rank1_basic_begin_
				    || product.right >= outer_k_rank1_basic_begin_
				    || product.target < two_layer_gate_k_rank_basic_begin_
				       + two_layer_gate_k_rank_basic_count_
				    || product.target >= outer_k_rank1_basic_begin_)
					ERROR("SUS2-SH gate K-rank product graph crosses a stage boundary");
			} else if (i < outer_k_rank1_product_begin_) {
				if (product.left >= outer_k_rank1_basic_begin_
				    || product.right >= outer_k_rank1_basic_begin_
				    || product.target >= outer_k_rank1_basic_begin_)
					ERROR("SUS2-SH pre-outer product graph crosses into the outer K-rank node range");
			} else if (product.left < outer_k_rank1_basic_begin_
			           || product.right < outer_k_rank1_basic_begin_
			           || product.target < outer_basic_end) {
				ERROR("SUS2-SH outer K-rank1 product graph crosses into the gate node range");
			}
		}
	}
	for (int scalar = 0; scalar < alpha_scalar_moments; ++scalar) {
		const int moment = alpha_moment_mapping[scalar];
		if (!is_primitive(moment) && last_definition[moment] < 0)
			ERROR("SUS2-SH alpha_moment_mapping references an undefined tensor");
		if (OuterKRankEnabled() && moment < outer_k_rank1_basic_begin_)
			ERROR("SUS2-SH outer K-rank alpha_moment_mapping references the gate graph");
	}
	if (OuterUsesSameChannelGraph() && !WBNCross()) {
		// Bind each outer primitive to its physical output channel, then
		// propagate that label through the actual DAG. Metadata alone must not
		// silently permit a cross-channel product in a channelwise model.
		std::vector<int> channel_by_moment(alpha_moments_count, -1);
		for (int channel = 0; channel < outer_k_rank_; ++channel)
			for (int l = 0; l <= sh_l_max_; ++l)
				for (int m = -l; m <= l; ++m) {
					const int node = OuterKRank1OuterBasicIndex(channel, l, m);
					if (node < 0 || node >= alpha_moments_count)
						ERROR("SUS2-SH channelwise outer primitive index is out of range");
					channel_by_moment[node] = channel;
				}
		for (int p = outer_k_rank1_product_begin_; p < static_cast<int>(sh_products_.size()); ++p) {
			const SHProduct& product = sh_products_[p];
			const int channel = channel_by_moment[product.left];
			if (channel < 0 || channel_by_moment[product.right] != channel
			    || (channel_by_moment[product.target] >= 0
			        && channel_by_moment[product.target] != channel))
				ERROR("SUS2-SH same-channel outer graph contains a cross-channel product");
			channel_by_moment[product.target] = channel;
		}
		std::vector<int> scalar_counts(outer_k_rank_, 0);
		for (int scalar = 0; scalar < alpha_scalar_moments; ++scalar) {
			const int channel = channel_by_moment[alpha_moment_mapping[scalar]];
			if (channel < 0)
				ERROR("SUS2-SH same-channel outer scalar has no output-channel label");
			++scalar_counts[channel];
		}
		for (int count : scalar_counts)
			if (count <= 0 || count != scalar_counts.front())
				ERROR("SUS2-SH same-channel outer requires the same scalar count in every channel");
	}
}

void MLMTPR::ResizeLinearComponentStorage()
{
	const int n = LinearEquationCount();
	if (n <= 0)
		ERROR("MTPR linear component storage requires at least one column");
	delete[] energy_cmpnts;
	energy_cmpnts = new double[n];
	if (stress_cmpnts != nullptr)
		free(stress_cmpnts);
	stress_cmpnts = (double(*)[3][3])malloc(n * sizeof(stress_cmpnts[0]));
	if (stress_cmpnts == nullptr)
		ERROR("MTPR failed to allocate stress component storage");
	forces_cmpnts.resize(0, 0, 0);
	forces_cmpnts.reserve(n * 3);
}

void MLMTPR::BuildSHProductProgram()
{
	sh_product_rows_.clear();
	sh_product_row_terms_.clear();
	sh_scalar_index_by_moment_.assign(alpha_moments_count, -1);
	sh_scalar_terminal_product_.assign(alpha_scalar_moments, 0);
	sh_product_rows_trace_printed_ = false;
	sh_site_der_cache_trace_printed_ = false;

	if (!is_sh_potential_ || sh_products_.empty())
		return;

	for (int scalar = 0; scalar < alpha_scalar_moments; ++scalar) {
		const int moment = alpha_moment_mapping[scalar];
		if (moment >= 0 && moment < alpha_moments_count)
			sh_scalar_index_by_moment_[moment] = scalar;
	}

	std::vector<int> source_count(alpha_moments_count, 0);
	std::vector<int> row_term_count(alpha_moments_count, 0);
	std::vector<int> row_last_product(alpha_moments_count, -1);
	std::vector<std::vector<int>> product_indices_by_target(alpha_moments_count);
	for (int p = 0; p < static_cast<int>(sh_products_.size()); ++p) {
		const SHProduct& product = sh_products_[p];
		++source_count[product.left];
		++source_count[product.right];
		++row_term_count[product.target];
		row_last_product[product.target] = p;
		product_indices_by_target[product.target].push_back(p);
	}

	std::vector<int> row_targets;
	row_targets.reserve(sh_products_.size());
	for (int target = 0; target < alpha_moments_count; ++target) {
		if (row_term_count[target] > 0)
			row_targets.push_back(target);
	}
	std::sort(row_targets.begin(), row_targets.end(),
	          [&](int left, int right) {
		          return row_last_product[left] < row_last_product[right];
	          });

	sh_product_row_terms_.reserve(sh_products_.size());
	sh_product_rows_.reserve(row_targets.size());
	for (int target : row_targets) {
		SHProductRow row;
		row.target = target;
		row.term_begin = static_cast<int>(sh_product_row_terms_.size());
		row.term_count = 0;
		row.scalar_index = sh_scalar_index_by_moment_[target];
		row.terminal_scalar = row.scalar_index >= 0 && source_count[target] == 0;
		for (int product_index : product_indices_by_target[target]) {
			const SHProduct& product = sh_products_[product_index];
			SHProductRowTerm term;
			term.left = product.left;
			term.right = product.right;
			term.coeff = product.coeff;
			sh_product_row_terms_.push_back(term);
			++row.term_count;
		}
		if (row.terminal_scalar)
			sh_scalar_terminal_product_[row.scalar_index] = 1;
		sh_product_rows_.push_back(row);
	}
}

void MLMTPR::BuildTwoLayerGateProductProgram()
{
	two_layer_gate_required_moments_.clear();
	two_layer_gate_required_moment_indices_.clear();
	two_layer_gate_required_basic_indices_.clear();
	two_layer_gate_required_basic_dense_mu_indices_.clear();
	two_layer_gate_required_product_indices_.clear();
	two_layer_gate_required_mu_indices_.clear();
	two_layer_gate_mu_dense_index_.clear();
	two_layer_gate_required_radial_eval_blocks_.clear();
	if (!is_sh_potential_ || !two_layer_gate_enabled_)
		return;
	if (TwoLayerGateEdgeL1Enabled() && TwoLayerGateEdgeL1SourceCount() == 0)
		BuildTwoLayerGateEdgeL1Sources();
	if (two_layer_gate_scalar_indices_.empty()
	    && (!TwoLayerGateEdgeL1Enabled() || TwoLayerGateEdgeL1SourceCount() == 0))
		return;

	// Resolve and validate the gate scalar-to-moment map once when the product
	// program is built.  The evaluator visits this map in several q-hot loops;
	// keeping a complete cache for both legacy and K-rank layouts avoids
	// repeating rank/layout checks for every scalar of every atom.
	if (!OuterKRankEnabled() && !TwoLayerGateKRankEnabled()) {
		two_layer_gate_scalar_moment_indices_.resize(
			two_layer_gate_scalar_indices_.size());
		for (std::size_t q = 0; q < two_layer_gate_scalar_indices_.size(); ++q) {
			const int scalar_index = two_layer_gate_scalar_indices_[q];
			if (scalar_index < 0 || scalar_index >= alpha_scalar_moments)
				ERROR("SUS2-SH two-layer gate scalar index is out of range");
			const int moment = alpha_moment_mapping[scalar_index];
			if (moment < 0 || moment >= alpha_moments_count)
				ERROR("SUS2-SH two-layer gate scalar moment is out of range");
			two_layer_gate_scalar_moment_indices_[q] = moment;
		}
		} else if (two_layer_gate_scalar_moment_indices_.size()
		           != two_layer_gate_scalar_indices_.size()) {
			ERROR("SUS2-SH separate gate graph moment metadata has inconsistent sizes");
		}
		if (TensorMessageEnabled() || JointReadoutEnabled()) {
			if (!TwoLayerGateKRankEnabled())
				ERROR("SUS2-SH tensor message requires gate K-rank moments");
			if (tensor_message_lmax_ > sh_l_max_)
				ERROR("SUS2-SH tensor_message_lmax cannot exceed sh_l_max");
			if (two_layer_gate_required_moments_.size()
			    != static_cast<size_t>(alpha_moments_count))
				two_layer_gate_required_moments_.assign(alpha_moments_count, 0);
			for (int g = 0; g < two_layer_gate_k_rank_; ++g)
				for (int l = 1; l <= (JointReadoutEnabled() ? sh_l_max_ : tensor_message_lmax_); ++l)
					for (int m = -l; m <= l; ++m) {
						const int moment = TwoLayerGateKRankBasicIndex(g, l, m);
						if (moment < 0 || moment >= alpha_moments_count)
							ERROR("SUS2-SH tensor message gate moment is out of range");
						two_layer_gate_required_moments_[moment] = 1;
					}
		}

		BuildGateLayerProductProgram(
			two_layer_gate_scalar_indices_,
		&two_layer_gate_scalar_moment_indices_,
		two_layer_gate_required_moments_,
		two_layer_gate_required_moment_indices_,
		two_layer_gate_required_basic_indices_,
		two_layer_gate_required_basic_dense_mu_indices_,
		two_layer_gate_required_product_indices_,
		two_layer_gate_required_mu_indices_,
		two_layer_gate_mu_dense_index_,
		two_layer_gate_required_radial_eval_blocks_);
	if (TwoLayerGateKRankEnabled()) {
		for (int product_index : two_layer_gate_required_product_indices_)
			if (product_index < two_layer_gate_k_rank_product_begin_
			    || product_index >= two_layer_gate_k_rank_product_end_)
				ERROR("SUS2-SH gate K-rank product escaped the gate graph");
	} else if (OuterKRankEnabled()) {
		for (int product_index : two_layer_gate_required_product_indices_)
			if (product_index < 0
			    || product_index >= outer_k_rank1_product_begin_)
				ERROR("SUS2-SH outer K-rank gate product escaped the preserved raw graph");
	}
		if (TwoLayerGateEdgeL1Enabled()) {
			for (int source = 0; source < TwoLayerGateEdgeL1SourceCount(); ++source) {
				const int base = TwoLayerGateEdgeL1SourceMomentIndex(source);
				for (int m = 0; m < 3; ++m)
					two_layer_gate_required_moments_[base + m] = 1;
		}
		BuildGateLayerProductProgram(
			std::vector<int>(),
			nullptr,
			two_layer_gate_required_moments_,
			two_layer_gate_required_moment_indices_,
			two_layer_gate_required_basic_indices_,
			two_layer_gate_required_basic_dense_mu_indices_,
			two_layer_gate_required_product_indices_,
				two_layer_gate_required_mu_indices_,
				two_layer_gate_mu_dense_index_,
				two_layer_gate_required_radial_eval_blocks_);
		}
		tensor_message_gate_moment_dense_indices_.clear();
		joint_readout_gate_dense_indices_.clear();
		if (JointReadoutEnabled()) {
			const int harmonics = (sh_l_max_ + 1) * (sh_l_max_ + 1);
			joint_readout_gate_dense_indices_.assign(two_layer_gate_k_rank_ * harmonics, -1);
			std::vector<int> dense_by_moment(alpha_moments_count, -1);
			for (size_t d = 0; d < two_layer_gate_required_moment_indices_.size(); ++d)
				dense_by_moment[two_layer_gate_required_moment_indices_[d]] = d;
			for (int g = 0; g < two_layer_gate_k_rank_; ++g)
				for (int l = 1; l <= sh_l_max_; ++l)
					for (int m = -l; m <= l; ++m) {
						const int dense = dense_by_moment[TwoLayerGateKRankBasicIndex(g,l,m)];
						if (dense < 0) ERROR("SUS2-SH joint readout post-rank gate moment was not cached");
						joint_readout_gate_dense_indices_[g * harmonics + l*l+l+m] = dense;
					}
		}
		if (TensorMessageEnabled()) {
			tensor_message_gate_moment_dense_indices_.assign(
				static_cast<size_t>(two_layer_gate_k_rank_)
				* static_cast<size_t>(tensor_message_lmax_)
				* static_cast<size_t>((tensor_message_lmax_ + 1) * 2 + 1),
				-1);
			for (int g = 0; g < two_layer_gate_k_rank_; ++g)
				for (int l = 1; l <= tensor_message_lmax_; ++l)
					for (int m = -l; m <= l; ++m) {
						const int moment = TwoLayerGateKRankBasicIndex(g, l, m);
						const std::vector<int>::const_iterator it =
							std::find(two_layer_gate_required_moment_indices_.begin(),
							          two_layer_gate_required_moment_indices_.end(),
							          moment);
						if (it == two_layer_gate_required_moment_indices_.end())
							ERROR("SUS2-SH tensor message moment was not cached");
						const size_t local =
							((static_cast<size_t>(g) * tensor_message_lmax_
							  + static_cast<size_t>(l - 1))
							 * static_cast<size_t>((tensor_message_lmax_ + 1) * 2 + 1))
							+ static_cast<size_t>(m + tensor_message_lmax_);
						tensor_message_gate_moment_dense_indices_[local] =
							static_cast<int>(it - two_layer_gate_required_moment_indices_.begin());
					}
		}
	}

void MLMTPR::BuildSecondLayerGateProductProgram()
{
	second_layer_gate_required_moments_.clear();
	second_layer_gate_required_moment_indices_.clear();
	second_layer_gate_required_basic_indices_.clear();
	second_layer_gate_required_basic_dense_mu_indices_.clear();
	second_layer_gate_required_product_indices_.clear();
	second_layer_gate_required_mu_indices_.clear();
	second_layer_gate_mu_dense_index_.clear();
	second_layer_gate_required_radial_eval_blocks_.clear();
	if (!is_sh_potential_ || !multi_layer_gate_enabled_)
		return;
	if (second_layer_gate_scalar_indices_.empty())
		return;
	BuildGateLayerProductProgram(
		second_layer_gate_scalar_indices_,
		nullptr,
		second_layer_gate_required_moments_,
		second_layer_gate_required_moment_indices_,
		second_layer_gate_required_basic_indices_,
		second_layer_gate_required_basic_dense_mu_indices_,
		second_layer_gate_required_product_indices_,
		second_layer_gate_required_mu_indices_,
		second_layer_gate_mu_dense_index_,
		second_layer_gate_required_radial_eval_blocks_);
}

void MLMTPR::BuildGateLayerProductProgram(
	const std::vector<int>& scalar_indices,
	const std::vector<int>* explicit_scalar_moment_indices,
	std::vector<char>& required_moments,
	std::vector<int>& required_moment_indices,
	std::vector<int>& required_basic_indices,
	std::vector<int>& required_basic_dense_mu_indices,
	std::vector<int>& required_product_indices,
	std::vector<int>& required_mu_indices,
	std::vector<int>& mu_dense_index,
	std::vector<int>& required_radial_eval_blocks) const
{
	std::vector<char> seed_required = required_moments;
	required_moments.assign(alpha_moments_count, 0);
	for (int i = 0; i < static_cast<int>(seed_required.size())
	     && i < alpha_moments_count; ++i)
		required_moments[i] = seed_required[i];
	if (explicit_scalar_moment_indices != nullptr
	    && explicit_scalar_moment_indices->size() != scalar_indices.size())
		ERROR("SUS2-SH gate scalar moment metadata has inconsistent sizes");
	for (int q = 0; q < static_cast<int>(scalar_indices.size()); ++q) {
		int moment = -1;
		if (explicit_scalar_moment_indices != nullptr) {
			moment = (*explicit_scalar_moment_indices)[q];
		} else {
			const int scalar_index = scalar_indices[q];
			if (scalar_index < 0 || scalar_index >= alpha_scalar_moments)
				ERROR("SUS2-SH gate scalar index is out of range");
			moment = alpha_moment_mapping[scalar_index];
		}
		if (moment < 0 || moment >= alpha_moments_count)
			ERROR("SUS2-SH gate scalar moment is out of range");
		required_moments[moment] = 1;
	}
	required_moment_indices.clear();
	required_basic_indices.clear();
	required_basic_dense_mu_indices.clear();
	required_product_indices.clear();
	required_mu_indices.clear();
	mu_dense_index.clear();
	required_radial_eval_blocks.clear();
	std::vector<char> required_products(sh_products_.size(), 0);
	for (int p = static_cast<int>(sh_products_.size()) - 1; p >= 0; --p) {
		const SHProduct& product = sh_products_[p];
		if (!required_moments[product.target])
			continue;
		required_products[p] = 1;
		required_moments[product.left] = 1;
		required_moments[product.right] = 1;
	}
	if (TwoLayerGateKRankEnabled() && !EffectUsesMixBasis()) {
		for (int channel = 0; channel < two_layer_gate_k_rank_; ++channel) {
			for (int l = sh_l_max_; l >= 0; --l) {
				for (int m = -l; m <= l; ++m) {
					const int contracted =
						TwoLayerGateKRankBasicIndex(channel, l, m);
					if (!required_moments[contracted])
						continue;
					for (int k = 0; k < sh_k_max_; ++k)
						required_moments[
							TwoLayerGateKRankRawBasicIndex(l, m, k)] = 1;
				}
			}
		}
	}

	const bool have_radial_caches =
		static_cast<int>(basic_mu_cache_.size()) == alpha_index_basic_count
		&& static_cast<int>(mu_to_radial_eval_block_.size()) == radial_func_count
		&& !radial_eval_to_scaling_block_.empty();
	std::vector<char> required_mu(have_radial_caches ? radial_func_count : 0, 0);
	std::vector<char> required_eval_blocks(
		have_radial_caches ? radial_eval_to_scaling_block_.size() : 0, 0);
	if (have_radial_caches)
		mu_dense_index.assign(radial_func_count, -1);
	for (int i = 0; i < alpha_index_basic_count; ++i) {
		if (required_moments[i]) {
			required_basic_indices.push_back(i);
			if (have_radial_caches) {
				const int mu = basic_mu_cache_[i];
				if (mu < 0 || mu >= radial_func_count)
					ERROR("SUS2-SH gate basic mu index is out of range");
				if (!required_mu[mu]) {
					required_mu[mu] = 1;
					mu_dense_index[mu] =
						static_cast<int>(required_mu_indices.size());
					required_mu_indices.push_back(mu);
				}
				required_basic_dense_mu_indices.push_back(mu_dense_index[mu]);
				const int eval_block = mu_to_radial_eval_block_[mu];
				if (eval_block < 0 || eval_block >= static_cast<int>(required_eval_blocks.size()))
					ERROR("SUS2-SH gate radial eval block is out of range");
				if (!required_eval_blocks[eval_block]) {
					required_eval_blocks[eval_block] = 1;
					required_radial_eval_blocks.push_back(eval_block);
				}
			}
		}
	}
	for (int p = 0; p < static_cast<int>(sh_products_.size()); ++p)
		if (required_products[p])
			required_product_indices.push_back(p);
	for (int i = 0; i < alpha_moments_count; ++i)
		if (required_moments[i])
			required_moment_indices.push_back(i);
}

void MLMTPR::WriteSHProductGraph(std::ofstream& ofs)
{
	ofs << "sh_product_count = " << sh_products_.size() << '\n';
	ofs << "sh_products = {";
	for (size_t i = 0; i < sh_products_.size(); ++i) {
		if (i != 0)
			ofs << ", ";
		ofs << '{' << sh_products_[i].left << ", "
		    << sh_products_[i].right << ", "
		    << sh_products_[i].target << ", "
		    << sh_products_[i].coeff << '}';
	}
	ofs << "}\n";
}

MLMTPR::~MLMTPR()
{
	if (moment_vals != NULL) delete[] moment_vals;
	if (basis_vals != NULL) delete[] basis_vals;

	if (alpha_moment_mapping != NULL) delete[] alpha_moment_mapping;
	if (alpha_index_times != NULL) delete[] alpha_index_times;
	if (alpha_index_basic != NULL) delete[] alpha_index_basic;

	moment_vals = NULL;
	basis_vals = NULL;
	alpha_moment_mapping = NULL;
	alpha_index_times = NULL;
	alpha_index_basic = NULL;

	if (energy_cmpnts != NULL) delete[] energy_cmpnts;
	if (stress_cmpnts != NULL) free(stress_cmpnts);

	if (p_RadialBasis!=NULL)
	delete p_RadialBasis;


}

void MLMTPR::RadialCoeffsInit(ifstream& ifs_rad)
{
	if (!ifs_rad.is_open())
		ERROR("Radial functions file is not open");

	string types, type1, type2;

	int pairs_count = 0;           //number of species pairs

	types = "";
	type1 = "";
	type2 = "";
	char foo = ' ';

	ifs_rad >> types;

	if (types == "radial_coeffs")
	{

		ifs_rad >> types;

		while (!ifs_rad.eof())
		{
			int i = 0;
			pairs_count++;
			regression_coeffs.resize(pairs_count*radial_func_count*(p_RadialBasis->rb_size));

			while (types.at(i) != '-')
				type1 += types.at(i++);

			while (i != types.length() - 1)
			{
				if (types.at(i + 1) != '+')
					type2 += types.at(++i);
				else
					i++;
			}


			double t;
			for (i = 0; i < radial_func_count; i++) 
			{
				ifs_rad >> foo;
				for (int j = 0; j <= p_RadialBasis->rb_size; j++)
				{
					ifs_rad >> t >> foo;
					regression_coeffs[(pairs_count - 1)*radial_func_count*(p_RadialBasis->rb_size) +
						i*(p_RadialBasis->rb_size) + j] = t;


				}


			}

			types = "";
			type1 = "";
			type2 = "";

			ifs_rad >> types;

		};

		if (species_count == 0)
			species_count = (int)sqrt(pairs_count);

		if (abs(species_count*species_count - pairs_count) > 1e-8)
			ERROR("WRONG NUMBER OF RADIAL FUNCTION BLOCKS, MUST BE species_count^2");
	}
	else
	{

		if (species_count == 0)
			species_count = 2;


		//cout << "Radial coeffs not found, initializing defaults" << endl;

		regression_coeffs.resize(species_count*species_count*radial_func_count*(p_RadialBasis->rb_size));


		for (pairs_count = 0; pairs_count < species_count*species_count; pairs_count++)//!!! pairs_count \xEF\xE5\xF0\xE5\xEE\xEF\xF0\xE5\xE4\xE5\xEB\xB8\xED
			for (int i = 0; i < radial_func_count; i++)
			{

				for (int j = 0; j < p_RadialBasis->rb_size; j++)
					regression_coeffs[pairs_count*radial_func_count*(p_RadialBasis->rb_size) +
					i*(p_RadialBasis->rb_size) + j] = 1e-6;

				regression_coeffs[pairs_count*radial_func_count*(p_RadialBasis->rb_size) +
					i*(p_RadialBasis->rb_size) + min(i, p_RadialBasis->rb_size-1)] = 1e-3;


			}

	}


}

void MLMTPR::CalcSiteEnergyDers(const Neighborhood& nbh)
{
	if (NeedsOuterUpdate()) ERROR("This model requires configuration-level E/F/S or descriptors for CalcSiteEnergyDers");
	if (UsesSpeciesReadout() && !is_sh_potential_)
		ERROR("CalcSiteEnergyDers does not support species readout; use CalcEFS for adaptive species-readout models");
	if (is_sh_potential_) {
		CalcSHSiteEnergyDers(nbh);
		return;
	}
	buff_site_energy_ = 0.0;
        buff_site_energy_0 = 0.0;
	buff_site_energy_ders_.resize(nbh.count);
	FillWithZero(buff_site_energy_ders_);
    //const auto& radial_list_ref = get_radial_list();
    //const auto& radial_der_list_ref = get_radial_der_list();
	int C = species_count;						//number of different species in current potential
	int K = radial_func_count;						//number of radial functions in current potential
	int R = p_RadialBasis->rb_size;  //number of Chebyshev polynomials constituting one radial function
    std::vector<double>& val_ = lmp_radial_vals_buffer_;
		std::vector<double>& der_ = lmp_radial_ders_buffer_;
	std::vector<double>& mu_contract_vals = grad_mu_contract_vals_;
	std::vector<double>& mu_contract_ders = grad_mu_contract_ders_;

	if (nbh.count != moment_jacobian_.size2)
		moment_jacobian_.resize(alpha_index_basic_count, nbh.count, 3);

	memset(moment_vals, 0, alpha_moments_count * sizeof(moment_vals[0]));
	moment_jacobian_.set(0);


	int type_central = nbh.my_type;

	if (type_central>=species_count)
			throw MlipException("Too few species count in the MTP potential!");


	for (int j = 0; j < nbh.count; j++) {
		const Vector3& NeighbVect_j = nbh.vecs[j];

		// calculates vals and ders for j-th atom in the neighborhood
//		p_RadialBasis->RB_Calc(nbh.dists[j]);
//		for (int xi = 0; xi < p_RadialBasis->rb_size; xi++)
//			p_RadialBasis->rb_vals[xi] *= scaling;
//		for (int xi = 0; xi < p_RadialBasis->rb_size; xi++)
//			p_RadialBasis->rb_ders[xi] *= scaling;
                int type_outer = nbh.types[j];
                
        const double r=nbh.dists[j];
		dist_powers_[0] = 1;
		coords_powers_x[0]=1;
		coords_powers_y[0]=1;
		coords_powers_z[0]=1;
		for (int k = 1; k < max_alpha_index_basic_; k++) {
			dist_powers_[k] = dist_powers_[k - 1] * r;
			coords_powers_x[k]=coords_powers_x[k-1]*NeighbVect_j[0];
			coords_powers_y[k]=coords_powers_y[k-1]*NeighbVect_j[1];
			coords_powers_z[k]=coords_powers_z[k-1]*NeighbVect_j[2];
		}
		if (UsesPrecomputedLmpTable(p_RadialBasis))
		{
		int r_list;
		r_list=std::floor(r*inv_dr);
		const int r_next=r_list+1;
		const int shift=C * type_central + type_outer;
		const double ddr=r*inv_dr-r_list;



		for (int m = 0; m < K; m++)
		{
		const double v1=radial_list(shift,r_list,m);
		const double v2=radial_list(shift,r_next,m);
		const double d1=radial_der_list(shift,r_list,m);
		const double d2=radial_der_list(shift,r_next,m);

		val_[m] =v1+ddr*(v2-v1);
		der_[m] = d1+ddr*(d2-d1);

		}
		for (int i = 0; i < alpha_index_basic_count; i++)
		{
		double val = 0, der = 0;
        const int comp1=alpha_index_basic_.comp1[i];
        const int comp2=alpha_index_basic_.comp2[i];
        const int comp3=alpha_index_basic_.comp3[i];
		const int mu = alpha_index_basic_.comp0[i];
        val=val_[mu];
        der=der_[mu];
		//val =radial_list(C * type_central + type_outer,r_list,mu);
		//der = radial_der_list(C * type_central + type_outer,r_list,mu);
        const int k = comp1+comp2+comp3;
        //int k = alpha_index_basic_.comp1[i] + alpha_index_basic_.comp2[i] + alpha_index_basic_.comp3[i];
			double powk = 1.0 / dist_powers_[k];
			val *= powk;
			der = der * powk - k * val / r;

			double pow0 = coords_powers_x[comp1];
			double pow1 = coords_powers_y[comp2];
			double pow2 = coords_powers_z[comp3];

			double mult0 = pow0*pow1*pow2;

			moment_vals[i] += val * mult0;
			mult0 *= der / r;
			moment_jacobian_(i, j, 0) += mult0 * NeighbVect_j[0];
			moment_jacobian_(i, j, 1) += mult0 * NeighbVect_j[1];
			moment_jacobian_(i, j, 2) += mult0 * NeighbVect_j[2];


            moment_jacobian_(i, j, 0) += (comp1 != 0) ?
            val * comp1 * coords_powers_x[comp1 - 1] * pow1 * pow2 : 0.0;

        moment_jacobian_(i, j, 1) += (comp2 != 0) ?
            val * comp2 * pow0 * coords_powers_y[alpha_index_basic_.comp2[i] - 1] * pow2 : 0.0;

        moment_jacobian_(i, j, 2) += (comp3 != 0) ?
            val * comp3 * pow0 * pow1 * coords_powers_z[comp3 - 1] : 0.0;



        }


		}
		else{
			std::vector<double>& val_ = radial_vals_buffer_;
			std::vector<double>& der_ = radial_ders_buffer_;
			FillWithZero(val_);
			FillWithZero(der_);
			for (int eval_block = 0; eval_block < static_cast<int>(radial_eval_to_scaling_block_.size()); ++eval_block)
			{
				const int scaling_block = radial_eval_to_scaling_block_[eval_block];
				const int basis_k = radial_eval_to_basis_k_[eval_block];
				p_RadialBasis->RB_CalcForCutoff(
					nbh.dists[j],
					1.0 * regression_coeffs[C + 2 * scaling_block * C * C + C * type_central + type_outer],
					1.0 * regression_coeffs[C + 2 * scaling_block * C * C + C * C + C * type_central + type_outer],
					basis_k, RadialCutoffForEval(eval_block), 2);
				for (int xi = 0; xi < p_RadialBasis->rb_size; xi++)
					val_[eval_block * R + xi] = p_RadialBasis->rb_vals[xi] * scaling;
				for (int xi = 0; xi < p_RadialBasis->rb_size * 5; xi++)
					der_[eval_block * R * 5 + xi] = p_RadialBasis->rb_ders[xi] * scaling;
			}
			for (int mu = 0; mu < K; mu++) {
				const int eval_block = mu_to_radial_eval_block_[mu];
				const int radial_offset = C + 2 * C * C * K_ + mu * (R + C);
				const int radial_base = eval_block * R;
				const int deriv_base = 5 * radial_base;
				double dot_val = 0.0;
				double dot_der = 0.0;

			for (int xi = 0; xi < R; xi++) {
				const double radial_coeff = regression_coeffs[radial_offset + xi];
				dot_val += radial_coeff * val_[radial_base + xi];
				dot_der += radial_coeff * der_[deriv_base + xi];
			}

			mu_contract_vals[mu] = dot_val;
			mu_contract_ders[mu] = dot_der;
		}

			for (int i = 0; i < alpha_index_basic_count; i++) {
				double val = 0, der = 0;
				int mu = alpha_index_basic_.comp0[i];
				const double type_scale =
					OuterTypeCoeff(type_central, mu) * OuterTypeCoeff(type_outer, mu);
				val = type_scale * mu_contract_vals[mu];
				der = type_scale * mu_contract_ders[mu];
			int k = alpha_index_basic_.comp1[i] + alpha_index_basic_.comp2[i] + alpha_index_basic_.comp3[i];
			double powk = 1.0 / dist_powers_[k];
			val *= powk;
			der = der * powk - k * val / nbh.dists[j];

			double pow0 = coords_powers_x[alpha_index_basic_.comp1[i]];
			double pow1 = coords_powers_y[alpha_index_basic_.comp2[i]];
			double pow2 = coords_powers_z[alpha_index_basic_.comp3[i]];

			double mult0 = pow0*pow1*pow2;

			moment_vals[i] += val * mult0;
			mult0 *= der / nbh.dists[j];
			moment_jacobian_(i, j, 0) += mult0 * NeighbVect_j[0];
			moment_jacobian_(i, j, 1) += mult0 * NeighbVect_j[1];
			moment_jacobian_(i, j, 2) += mult0 * NeighbVect_j[2];

			if (alpha_index_basic[i][1] != 0) {
				moment_jacobian_(i, j, 0) += val * alpha_index_basic_.comp1[i]
					* coords_powers_x[alpha_index_basic_.comp1[i] - 1]
					* pow1
					* pow2;
			}
			if (alpha_index_basic[i][2] != 0) {
				moment_jacobian_(i, j, 1) += val * alpha_index_basic_.comp2[i]
					* pow0
					* coords_powers_y[alpha_index_basic_.comp2[i] - 1]
					* pow2;
			}
			if (alpha_index_basic[i][3] != 0) {
				moment_jacobian_(i, j, 2) += val * alpha_index_basic_.comp3[i]
					* pow0
					* pow1
					* coords_powers_z[alpha_index_basic_.comp3[i] - 1];
			}
		}

		}

	
		//Repulsive term
		if (p_RadialBasis->GetRBTypeString() == "RBChebyshev_repuls")
		if (nbh.dists[j] < p_RadialBasis->min_dist)
		{
			double multiplier = 10000;
			buff_site_energy_ += multiplier*(exp(-10*(nbh.dists[j]-1)) - exp(-10*(p_RadialBasis->min_dist-1)));
			for (int a = 0; a < 3; a++)
				buff_site_energy_ders_[j][a] += -10 * multiplier*(exp(-10 * (nbh.dists[j] - 1))/ nbh.dists[j])*nbh.vecs[j][a];
		}
	}

	// Next: calculating non-elementary b_i
	for (int i = 0; i < alpha_index_times_count; i++) {
		double val0 = moment_vals[alpha_index_times_.comp0[i]];
		double val1 = moment_vals[alpha_index_times_.comp1[i]];
		int val2 = alpha_index_times_.comp2[i];
		moment_vals[alpha_index_times_.comp3[i]] += val2 * val0 * val1;
	}

	// renewing maximum absolute values
		for (int i = 0; i < alpha_scalar_moments; i++)
			max_linear[i] = max(max_linear[i],abs(linear_coeffs[species_count + i]*moment_vals[alpha_moment_mapping[i]]));


	// convolving with coefficients
	buff_site_energy_ +=  regression_coeffs[nbh.my_type]+ linear_coeffs[nbh.my_type];


	for (int i = 0; i < alpha_scalar_moments; i++)
	{	buff_site_energy_ +=  linear_coeffs[species_count + i]*linear_mults[i] * moment_vals[alpha_moment_mapping[i]]* linear_coeffs[nbh.my_type];
         buff_site_energy_0 +=  linear_coeffs[species_count + i]*linear_mults[i] * moment_vals[alpha_moment_mapping[i]]* linear_coeffs[nbh.my_type];
}

	//if (wgt_eqtn_forces != 0) //!!! CHECK IT!!!
	{
		// Backpropagation starts

		// Backpropagation step 1: site energy derivative is the corresponding linear combination
		memset(&site_energy_ders_wrt_moments_[0], 0, alpha_moments_count * sizeof(site_energy_ders_wrt_moments_[0]));

		for (int i = 0; i < alpha_scalar_moments; i++)
			site_energy_ders_wrt_moments_[alpha_moment_mapping[i]] = linear_coeffs[species_count + i]*linear_mults[i];

		// SAME BUT UNSAFE:
		// memcpy(&site_energy_ders_wrt_moments_[0], &basis_coeffs[1],
		//		alpha_scalar_moments * sizeof(site_energy_ders_wrt_moments_[0]));

		// Backpropagation step 2: expressing through basic moments:
		for (int i = alpha_index_times_count - 1; i >= 0; i--) {
			double val0 = moment_vals[alpha_index_times_.comp0[i]];
			double val1 = moment_vals[alpha_index_times_.comp1[i]];
			int val2 = alpha_index_times_.comp2[i];

			site_energy_ders_wrt_moments_[alpha_index_times_.comp1[i]] +=
				site_energy_ders_wrt_moments_[alpha_index_times_.comp3[i]]
				* val2 * val0;
			site_energy_ders_wrt_moments_[alpha_index_times_.comp0[i]] +=
				site_energy_ders_wrt_moments_[alpha_index_times_.comp3[i]]
				* val2 * val1;
		}

		// Backpropagation step 3: multiply by the Jacobian:
		for (int i = 0; i < alpha_index_basic_count; i++)
			for (int j = 0; j < nbh.count; j++)
				for (int a = 0; a < 3; a++)
					buff_site_energy_ders_[j][a] += site_energy_ders_wrt_moments_[i] * moment_jacobian_(i, j, a) * linear_coeffs[nbh.my_type];

	}
}

void MLMTPR::PrepareEvalCaches()
{
	LinCoeff();
	two_layer_gate_radial_mixing_active_eval_ =
		TwoLayerGateRadialMixingEnabled()
		&& (OuterUsesPureRadialMatrix() || HasNonzeroTwoLayerGateRadialMixingCoeffs());
	RefreshFastSHCaches();
}

void MLMTPR::AccumulateCombinationGrad(	const Neighborhood& nbh,
										std::vector<double>& out_grad_accumulator,
										const double se_weight,
										const Vector3* se_ders_weights) 
{
	if (NeedsOuterUpdate()) ERROR("This model requires configuration-level E/F/S or descriptors for AccumulateCombinationGrad");
	if (UsesSpeciesReadout() && !is_sh_potential_)
		ERROR("AccumulateCombinationGrad does not support species readout; use AccumulateEFSCombinationGrad for adaptive species-readout models");
	if (is_sh_potential_) {
		AccumulateSHCombinationGrad(nbh, out_grad_accumulator, se_weight, se_ders_weights);
		if (TwoLayerGateReadoutEnabled())
			AccumulateTwoLayerGateReadoutCombinationGrad(
				nbh, out_grad_accumulator, se_weight, se_ders_weights);
		return;
	}
	int C = species_count;						//number of different species in current potential
	int K = radial_func_count;						//number of radial functions in current potential
	int R = p_RadialBasis->rb_size;  //number of Chebyshev polynomials constituting one radial function

	int coeff_count = C+2*C*C * K_ +(R+C)*K;

	buff_site_energy_ders_.resize(nbh.count);
	out_grad_accumulator.resize(CoeffCount());
	double* grad_out = out_grad_accumulator.data();

	buff_site_energy_ = 0.0;
	FillWithZero(buff_site_energy_ders_);

	{
		site_energy_ders_wrt_moments_.resize(alpha_moments_count);
		std::vector<double>& mom_val = grad_mom_vals_;
		std::vector<double>& dloss_dsenders = grad_dloss_dsenders_;
		std::vector<double>& dloss_dmom = grad_dloss_dmom_;
		std::vector<double>& mu_contract_vals = grad_mu_contract_vals_;
		std::vector<double>& mu_contract_ders = grad_mu_contract_ders_;
			std::vector<double>& mu_contract_ders_s = grad_mu_contract_ders_s_;
			std::vector<double>& mu_contract_ders_ss = grad_mu_contract_ders_ss_;
			std::vector<double>& mu_contract_coord_ders_s = grad_mu_contract_coord_ders_s_;
			std::vector<double>& mu_contract_coord_ders_ss = grad_mu_contract_coord_ders_ss_;
			const double* linear_scalar_coeffs = linear_coeffs.data() + species_count;
			const double* linear_mults_data = linear_mults.data();
			FillWithZero(mom_val);
			FillWithZero(site_energy_ders_wrt_moments_);
			FillWithZero(dloss_dsenders);
		FillWithZero(dloss_dmom);
		int type_central = nbh.my_type;

		if (type_central>=species_count)
			throw MlipException("Too few species count in the MTP potential!");

			const int radial_coeff_base = C + 2 * C * C * K_;
			const double site_linear_coeff = linear_coeffs[nbh.my_type];
			const size_t neighbor_count = static_cast<size_t>(nbh.count);
			const size_t power_stride = static_cast<size_t>(max_alpha_index_basic_);
			const size_t radial_val_stride = static_cast<size_t>(K_) * R;
			const size_t radial_der_stride = radial_val_stride * 5;
			const size_t mu_stride = static_cast<size_t>(K);

			grad_neighbor_dist_powers_cache_.resize(neighbor_count * power_stride);
			grad_neighbor_coords_powers_x_cache_.resize(neighbor_count * power_stride);
			grad_neighbor_coords_powers_y_cache_.resize(neighbor_count * power_stride);
			grad_neighbor_coords_powers_z_cache_.resize(neighbor_count * power_stride);
			grad_neighbor_radial_vals_cache_.resize(neighbor_count * radial_val_stride);
			grad_neighbor_radial_ders_cache_.resize(neighbor_count * radial_der_stride);
			grad_neighbor_mu_contract_vals_cache_.resize(neighbor_count * mu_stride);
			grad_neighbor_mu_contract_ders_cache_.resize(neighbor_count * mu_stride);
			grad_neighbor_mu_contract_ders_s_cache_.resize(neighbor_count * mu_stride);
			grad_neighbor_mu_contract_ders_ss_cache_.resize(neighbor_count * mu_stride);
			grad_neighbor_mu_contract_coord_ders_s_cache_.resize(neighbor_count * mu_stride);
			grad_neighbor_mu_contract_coord_ders_ss_cache_.resize(neighbor_count * mu_stride);

			struct NeighborGradCache {
				double* dist_powers;
				double* coords_powers_x;
				double* coords_powers_y;
				double* coords_powers_z;
				double* radial_vals;
				double* radial_ders;
				double* mu_contract_vals;
				double* mu_contract_ders;
				double* mu_contract_ders_s;
				double* mu_contract_ders_ss;
				double* mu_contract_coord_ders_s;
				double* mu_contract_coord_ders_ss;
			};

			auto neighbor_cache = [&](int neighbor_index) {
				const size_t offset = static_cast<size_t>(neighbor_index);
				return NeighborGradCache{
					grad_neighbor_dist_powers_cache_.data() + offset * power_stride,
					grad_neighbor_coords_powers_x_cache_.data() + offset * power_stride,
					grad_neighbor_coords_powers_y_cache_.data() + offset * power_stride,
					grad_neighbor_coords_powers_z_cache_.data() + offset * power_stride,
					grad_neighbor_radial_vals_cache_.data() + offset * radial_val_stride,
					grad_neighbor_radial_ders_cache_.data() + offset * radial_der_stride,
					grad_neighbor_mu_contract_vals_cache_.data() + offset * mu_stride,
					grad_neighbor_mu_contract_ders_cache_.data() + offset * mu_stride,
					grad_neighbor_mu_contract_ders_s_cache_.data() + offset * mu_stride,
					grad_neighbor_mu_contract_ders_ss_cache_.data() + offset * mu_stride,
					grad_neighbor_mu_contract_coord_ders_s_cache_.data() + offset * mu_stride,
					grad_neighbor_mu_contract_coord_ders_ss_cache_.data() + offset * mu_stride
				};
			};

			auto fill_neighbor_buffers = [&](int type_outer, double r, const NeighborGradCache& cache) {
				for (int eval_block = 0; eval_block < static_cast<int>(radial_eval_to_scaling_block_.size()); ++eval_block) {
					const int scaling_block = radial_eval_to_scaling_block_[eval_block];
					const int basis_k = radial_eval_to_basis_k_[eval_block];
					p_RadialBasis->RB_CalcForCutoff(
						r,
						regression_coeffs[C + 2 * scaling_block * C * C + C * type_central + type_outer],
						regression_coeffs[C + 2 * scaling_block * C * C + C * C + C * type_central + type_outer],
						basis_k, RadialCutoffForEval(eval_block), 2);
					for (int xi = 0; xi < R; xi++)
						cache.radial_vals[eval_block * R + xi] = p_RadialBasis->rb_vals[xi] * scaling;
					for (int xi = 0; xi < R * 5; xi++)
						cache.radial_ders[eval_block * R * 5 + xi] = p_RadialBasis->rb_ders[xi] * scaling;
				}
			};

			auto prepare_neighbor_state = [&](const Vector3& neighb_vec, int type_outer, double r, const NeighborGradCache& cache) {
				cache.dist_powers[0] = 1.0;
				cache.coords_powers_x[0] = 1.0;
				cache.coords_powers_y[0] = 1.0;
				cache.coords_powers_z[0] = 1.0;
				for (int k = 1; k < max_alpha_index_basic_; k++) {
					cache.dist_powers[k] = cache.dist_powers[k - 1] * r;
					cache.coords_powers_x[k] = cache.coords_powers_x[k - 1] * neighb_vec[0];
					cache.coords_powers_y[k] = cache.coords_powers_y[k - 1] * neighb_vec[1];
					cache.coords_powers_z[k] = cache.coords_powers_z[k - 1] * neighb_vec[2];
				}

				fill_neighbor_buffers(type_outer, r, cache);

					for (int mu = 0; mu < K; mu++) {
						const int eval_block = mu_to_radial_eval_block_[mu];
						const int radial_offset = radial_coeff_base + mu * (R + C);
						const int radial_base = eval_block * R;
						const int deriv_base = 5 * radial_base;
				double dot_val = 0.0;
				double dot_der = 0.0;
				double dot_der_s = 0.0;
				double dot_der_ss = 0.0;
				double dot_coord_der_s = 0.0;
				double dot_coord_der_ss = 0.0;

					for (int xi = 0; xi < R; xi++) {
						const double radial_coeff = regression_coeffs[radial_offset + xi];
						dot_val += radial_coeff * cache.radial_vals[radial_base + xi];
						dot_der += radial_coeff * cache.radial_ders[deriv_base + xi];
						dot_der_s += radial_coeff * cache.radial_ders[deriv_base + xi + R];
						dot_coord_der_s += radial_coeff * cache.radial_ders[deriv_base + xi + 2 * R];
						dot_der_ss += radial_coeff * cache.radial_ders[deriv_base + xi + 3 * R];
						dot_coord_der_ss += radial_coeff * cache.radial_ders[deriv_base + xi + 4 * R];
					}

					cache.mu_contract_vals[mu] = dot_val;
					cache.mu_contract_ders[mu] = dot_der;
					cache.mu_contract_ders_s[mu] = dot_der_s;
					cache.mu_contract_ders_ss[mu] = dot_der_ss;
					cache.mu_contract_coord_ders_s[mu] = dot_coord_der_s;
					cache.mu_contract_coord_ders_ss[mu] = dot_coord_der_ss;
				}
			};

			for (int j = 0; j < nbh.count; j++) {
				const Vector3& neighb_vec = nbh.vecs[j];
				const int type_outer = nbh.types[j];
				const double r = nbh.dists[j];
				const NeighborGradCache cache = neighbor_cache(j);

				prepare_neighbor_state(neighb_vec, type_outer, r, cache);

					for (int i = 0; i < alpha_index_basic_count; i++) {
						const int mu = alpha_index_basic_.comp0[i];
						const double type_scale =
							OuterTypeCoeff(type_central, mu) * OuterTypeCoeff(type_outer, mu);
						const int k = basic_total_degree_cache_[i];
					const double powk = 1.0 / cache.dist_powers[k];
					const double pow0 = cache.coords_powers_x[alpha_index_basic_.comp1[i]];
					const double pow1 = cache.coords_powers_y[alpha_index_basic_.comp2[i]];
					const double pow2 = cache.coords_powers_z[alpha_index_basic_.comp3[i]];
					const double mult0 = pow0 * pow1 * pow2;
					const double val = type_scale * cache.mu_contract_vals[mu] * powk;
					const double der = type_scale * cache.mu_contract_ders[mu];

					mom_val[i] += val * mult0;

					if (se_ders_weights != nullptr) {
					double local_der = der * powk - k * val / r;
					double jac_x = mult0 * local_der * neighb_vec[0] / r;
					double jac_y = mult0 * local_der * neighb_vec[1] / r;
						double jac_z = mult0 * local_der * neighb_vec[2] / r;

						if (alpha_index_basic_.comp1[i] != 0)
							jac_x += val * alpha_index_basic_.comp1[i]
								* cache.coords_powers_x[alpha_index_basic_.comp1[i] - 1]
								* pow1 * pow2;
						if (alpha_index_basic_.comp2[i] != 0)
							jac_y += val * alpha_index_basic_.comp2[i]
								* pow0
								* cache.coords_powers_y[alpha_index_basic_.comp2[i] - 1]
								* pow2;
						if (alpha_index_basic_.comp3[i] != 0)
							jac_z += val * alpha_index_basic_.comp3[i]
								* pow0 * pow1
								* cache.coords_powers_z[alpha_index_basic_.comp3[i] - 1];

					dloss_dsenders[i] += se_ders_weights[j][0] * jac_x;
					dloss_dsenders[i] += se_ders_weights[j][1] * jac_y;
					dloss_dsenders[i] += se_ders_weights[j][2] * jac_z;
				}
			}

			if (p_RadialBasis->GetRBTypeString() == "RBChebyshev_repuls" && r < p_RadialBasis->min_dist) {
				const double multiplier = 10000.0;
				buff_site_energy_ += multiplier * (exp(-10 * (r - 1)) - exp(-10 * (p_RadialBasis->min_dist - 1)));
			}
		}

		// Next: calculating non-elementary b_i
		for (int i = 0; i < alpha_index_times_count; i++) {
			double val0 = mom_val[alpha_index_times_.comp0[i]];
			double val1 = mom_val[alpha_index_times_.comp1[i]];
			double val2 = alpha_index_times_.comp2[i];
			mom_val[alpha_index_times_.comp3[i]] += val2 * val0 * val1;
		}

			// renewing maximum absolute values
			for (int i = 0; i < alpha_scalar_moments; i++)
				max_linear[i] = max(max_linear[i],abs(linear_scalar_coeffs[i] * mom_val[alpha_moment_mapping[i]]));


			// convolving with coefficients
			buff_site_energy_ +=   regression_coeffs[nbh.my_type]+ linear_coeffs[nbh.my_type];
			for (int i = 0; i < alpha_scalar_moments; i++)
				buff_site_energy_ += linear_scalar_coeffs[i] * linear_mults_data[i] * mom_val[alpha_moment_mapping[i]] * linear_coeffs[nbh.my_type];

		// Backpropagation starts

			// Backpropagation step 1: site energy derivative is the corresponding linear combination
			for (int i = 0; i < alpha_scalar_moments; i++)
				site_energy_ders_wrt_moments_[alpha_moment_mapping[i]] = linear_scalar_coeffs[i] * linear_mults_data[i];


		// Backpropagation step 2: expressing through basic moments:
		for (int i = alpha_index_times_count - 1; i >= 0; i--) {
			double val0 = mom_val[alpha_index_times_.comp0[i]];
			double val1 = mom_val[alpha_index_times_.comp1[i]];
			double val2 = alpha_index_times_.comp2[i];

			site_energy_ders_wrt_moments_[alpha_index_times_.comp1[i]] +=
				site_energy_ders_wrt_moments_[alpha_index_times_.comp3[i]]
				* val2 * val0;
			site_energy_ders_wrt_moments_[alpha_index_times_.comp0[i]] +=
				site_energy_ders_wrt_moments_[alpha_index_times_.comp3[i]]
				* val2 * val1;
		}

			for (int i = 0; i < alpha_index_basic_count; i++)
				dloss_dmom[i] = se_weight * site_energy_ders_wrt_moments_[i];


			if (se_ders_weights)
			{

				for (int i = 0; i < alpha_index_times_count; i++) {
					const double val0 = mom_val[alpha_index_times_.comp0[i]];
				const double val1 = mom_val[alpha_index_times_.comp1[i]];
				const double val2 = alpha_index_times_.comp2[i];

				dloss_dsenders[alpha_index_times_.comp3[i]] += dloss_dsenders[alpha_index_times_.comp1[i]] * val2 * val0;
				dloss_dsenders[alpha_index_times_.comp3[i]] += dloss_dsenders[alpha_index_times_.comp0[i]] * val2 * val1;


				}

				for (int i = 0; i < alpha_index_times_count; i++) {
					const double val2 = alpha_index_times_.comp2[i];

					dloss_dmom[alpha_index_times_.comp1[i]] += dloss_dsenders[alpha_index_times_.comp0[i]] *
						site_energy_ders_wrt_moments_[alpha_index_times_.comp3[i]] * val2;

					dloss_dmom[alpha_index_times_.comp0[i]] += dloss_dsenders[alpha_index_times_.comp1[i]] *
						site_energy_ders_wrt_moments_[alpha_index_times_.comp3[i]] * val2;
				}

				for (int i = alpha_index_times_count - 1; i >= 0; i--) {
					double val0 = mom_val[alpha_index_times_.comp0[i]];
					double val1 = mom_val[alpha_index_times_.comp1[i]];
					const double val2 = alpha_index_times_.comp2[i];

					dloss_dmom[alpha_index_times_.comp0[i]] += dloss_dmom[alpha_index_times_.comp3[i]] * val2 * val1;
					dloss_dmom[alpha_index_times_.comp1[i]] += dloss_dmom[alpha_index_times_.comp3[i]] * val2 * val0;
				}

				}

			FillWithZero(buff_site_energy_ders_);
			if (se_ders_weights == nullptr) {
				for (int j = 0; j < nbh.count; j++) {
					const Vector3& neighb_vec = nbh.vecs[j];
					const int type_outer = nbh.types[j];
					const double r = nbh.dists[j];
					const NeighborGradCache cache = neighbor_cache(j);

						for (int i = 0; i < alpha_index_basic_count; i++) {
							const int mu = alpha_index_basic_.comp0[i];
							const double center_type_coeff =
								OuterTypeCoeff(type_central, mu);
							const double outer_type_coeff =
								OuterTypeCoeff(type_outer, mu);
							const double type_scale =
								center_type_coeff * outer_type_coeff;
							const int center_type_coeff_index =
								OuterTypeCoeffIndex(type_central, mu);
							const int outer_type_coeff_index =
								OuterTypeCoeffIndex(type_outer, mu);
							const int scaling_block = basic_scaling_block_cache_[i];
						const int radial_eval_block = basic_radial_eval_block_cache_[i];
						const int k = basic_total_degree_cache_[i];
						const int radial_offset = basic_radial_offset_cache_[i];
						const double powk = 1.0 / cache.dist_powers[k];
						const double pow0 = cache.coords_powers_x[alpha_index_basic_.comp1[i]];
						const double pow1 = cache.coords_powers_y[alpha_index_basic_.comp2[i]];
						const double pow2 = cache.coords_powers_z[alpha_index_basic_.comp3[i]];
						const double mult0 = pow0 * pow1 * pow2;
						const double dloss_weight = site_linear_coeff * dloss_dmom[i];
						const int radial_base = radial_eval_block * R;
						const double mu_dot_val = cache.mu_contract_vals[mu];
						const double mu_dot_der = cache.mu_contract_ders[mu];
						const double mu_dot_der_s = cache.mu_contract_ders_s[mu];
						const double mu_dot_der_ss = cache.mu_contract_ders_ss[mu];
						const double radial_basis_scale = powk * mult0;
						const double val = type_scale * mu_dot_val * powk;
						const double der = type_scale * mu_dot_der;
						const double center_grad = outer_type_coeff * mu_dot_val * radial_basis_scale;
						const double outer_grad = center_type_coeff * mu_dot_val * radial_basis_scale;
						const double sigma_grad = type_scale * mu_dot_der_s * radial_basis_scale;
						const double sigma_ss_grad = type_scale * mu_dot_der_ss * radial_basis_scale;

						for (int xi = 0; xi < R; xi++) {
							const double rb_val = cache.radial_vals[radial_base + xi];
							const double basic_grad = rb_val * radial_basis_scale;
							grad_out[radial_offset + xi] += dloss_weight * basic_grad * type_scale;
						}

						double local_der = der * powk - k * val / r;
						double jac_x = mult0 * local_der * neighb_vec[0] / r;
						double jac_y = mult0 * local_der * neighb_vec[1] / r;
						double jac_z = mult0 * local_der * neighb_vec[2] / r;

						if (alpha_index_basic_.comp1[i] != 0)
							jac_x += val * alpha_index_basic_.comp1[i]
								* cache.coords_powers_x[alpha_index_basic_.comp1[i] - 1]
								* pow1 * pow2;
						if (alpha_index_basic_.comp2[i] != 0)
							jac_y += val * alpha_index_basic_.comp2[i]
								* pow0
								* cache.coords_powers_y[alpha_index_basic_.comp2[i] - 1]
								* pow2;
						if (alpha_index_basic_.comp3[i] != 0)
							jac_z += val * alpha_index_basic_.comp3[i]
								* pow0 * pow1
								* cache.coords_powers_z[alpha_index_basic_.comp3[i] - 1];

						buff_site_energy_ders_[j][0] += site_linear_coeff * site_energy_ders_wrt_moments_[i] * jac_x;
						buff_site_energy_ders_[j][1] += site_linear_coeff * site_energy_ders_wrt_moments_[i] * jac_y;
						buff_site_energy_ders_[j][2] += site_linear_coeff * site_energy_ders_wrt_moments_[i] * jac_z;

						const int sigma_coeff_offset = C + 2 * C * C * scaling_block + type_central * C + type_outer;
						grad_out[center_type_coeff_index] += dloss_weight * center_grad;
						grad_out[outer_type_coeff_index] += dloss_weight * outer_grad;
						grad_out[sigma_coeff_offset] += dloss_weight * sigma_grad;
						grad_out[sigma_coeff_offset + C * C] += dloss_weight * sigma_ss_grad;
					}

					if (p_RadialBasis->GetRBTypeString() == "RBChebyshev_repuls" && r < p_RadialBasis->min_dist) {
						const double multiplier = 10000.0;
						for (int a = 0; a < 3; a++)
							buff_site_energy_ders_[j][a] += -10.0 * multiplier * (exp(-10.0 * (r - 1.0)) / r) * neighb_vec[a];
					}
				}

				if (shift_)
					grad_out[type_central] += se_weight;
				grad_out[coeff_count + type_central] += se_weight * ((buff_site_energy_ - regression_coeffs[nbh.my_type]) / linear_coeffs[nbh.my_type]);

				for (int i = 0; i < alpha_scalar_moments; i++) {
					const int moment_index = alpha_moment_mapping[i];
					grad_out[i + coeff_count + species_count] +=
						linear_coeffs[nbh.my_type] * se_weight * mom_val[moment_index] * linear_mults_data[i];
				}
			} else {
				for (int j = 0; j < nbh.count; j++) {
					const Vector3& neighb_vec = nbh.vecs[j];
					const Vector3& se_weight_vec = se_ders_weights[j];
					const int type_outer = nbh.types[j];
					const double r = nbh.dists[j];
					const double inv_r = 1.0 / r;
					const NeighborGradCache cache = neighbor_cache(j);

						for (int i = 0; i < alpha_index_basic_count; i++) {
							const int mu = alpha_index_basic_.comp0[i];
							const double center_type_coeff =
								OuterTypeCoeff(type_central, mu);
							const double outer_type_coeff =
								OuterTypeCoeff(type_outer, mu);
							const double type_scale =
								center_type_coeff * outer_type_coeff;
							const int center_type_coeff_index =
								OuterTypeCoeffIndex(type_central, mu);
							const int outer_type_coeff_index =
								OuterTypeCoeffIndex(type_outer, mu);
							const int scaling_block = basic_scaling_block_cache_[i];
						const int radial_eval_block = basic_radial_eval_block_cache_[i];
						const int k = basic_total_degree_cache_[i];
						const int radial_offset = basic_radial_offset_cache_[i];
						const double powk = 1.0 / cache.dist_powers[k];
						const double pow0 = cache.coords_powers_x[alpha_index_basic_.comp1[i]];
						const double pow1 = cache.coords_powers_y[alpha_index_basic_.comp2[i]];
						const double pow2 = cache.coords_powers_z[alpha_index_basic_.comp3[i]];
						const double mult0 = pow0 * pow1 * pow2;
						const double dloss_weight = site_linear_coeff * dloss_dmom[i];
						const double coord_weight = site_linear_coeff * site_energy_ders_wrt_moments_[i];
						const int radial_base = radial_eval_block * R;
						const int deriv_base = 5 * radial_base;
						const double mu_dot_val = cache.mu_contract_vals[mu];
						const double mu_dot_der = cache.mu_contract_ders[mu];
						const double mu_dot_der_s = cache.mu_contract_ders_s[mu];
						const double mu_dot_der_ss = cache.mu_contract_ders_ss[mu];
						const double mu_dot_coord_der_s = cache.mu_contract_coord_ders_s[mu];
						const double mu_dot_coord_der_ss = cache.mu_contract_coord_ders_ss[mu];
						const double radial_basis_scale = powk * mult0;
						const double val = type_scale * mu_dot_val * powk;
						const double der = type_scale * mu_dot_der;
						double center_grad = outer_type_coeff * mu_dot_val * radial_basis_scale;
						double outer_grad = center_type_coeff * mu_dot_val * radial_basis_scale;
						double sigma_grad = type_scale * mu_dot_der_s * radial_basis_scale;
						double sigma_ss_grad = type_scale * mu_dot_der_ss * radial_basis_scale;
						double coord_center_grad = 0.0;
						double coord_outer_grad = 0.0;
						double coord_sigma_grad = 0.0;
						double coord_sigma_ss_grad = 0.0;

						for (int xi = 0; xi < R; xi++) {
							const double rb_val = cache.radial_vals[radial_base + xi];
							const double rb_der = cache.radial_ders[deriv_base + xi];
							const double rb_der_s = cache.radial_ders[deriv_base + xi + R];
							const double rb_der_coord_s = cache.radial_ders[deriv_base + xi + 2 * R];
							const double rb_der_ss = cache.radial_ders[deriv_base + xi + 3 * R];
							const double rb_der_coord_ss = cache.radial_ders[deriv_base + xi + 4 * R];
							const double basic_grad = rb_val * radial_basis_scale;
							double radial_grad = dloss_weight * basic_grad;
							double derx = neighb_vec[0] * inv_r * (rb_der * radial_basis_scale - rb_val * k * radial_basis_scale * inv_r);
							double dery = neighb_vec[1] * inv_r * (rb_der * radial_basis_scale - rb_val * k * radial_basis_scale * inv_r);
							double derz = neighb_vec[2] * inv_r * (rb_der * radial_basis_scale - rb_val * k * radial_basis_scale * inv_r);
							double derx_s = neighb_vec[0] * inv_r * (rb_der_coord_s * radial_basis_scale - rb_der_s * k * radial_basis_scale * inv_r);
							double dery_s = neighb_vec[1] * inv_r * (rb_der_coord_s * radial_basis_scale - rb_der_s * k * radial_basis_scale * inv_r);
							double derz_s = neighb_vec[2] * inv_r * (rb_der_coord_s * radial_basis_scale - rb_der_s * k * radial_basis_scale * inv_r);
							double derx_ss = neighb_vec[0] * inv_r * (rb_der_coord_ss * radial_basis_scale - rb_der_ss * k * radial_basis_scale * inv_r);
							double dery_ss = neighb_vec[1] * inv_r * (rb_der_coord_ss * radial_basis_scale - rb_der_ss * k * radial_basis_scale * inv_r);
							double derz_ss = neighb_vec[2] * inv_r * (rb_der_coord_ss * radial_basis_scale - rb_der_ss * k * radial_basis_scale * inv_r);

							if (alpha_index_basic_.comp1[i] != 0) {
								const double coord_term = alpha_index_basic_.comp1[i]
									* cache.coords_powers_x[alpha_index_basic_.comp1[i] - 1]
									* pow1 * pow2;
								derx += rb_val * powk * coord_term;
								derx_s += rb_der_s * powk * coord_term;
								derx_ss += rb_der_ss * powk * coord_term;
							}
							if (alpha_index_basic_.comp2[i] != 0) {
								const double coord_term = alpha_index_basic_.comp2[i]
									* pow0
									* cache.coords_powers_y[alpha_index_basic_.comp2[i] - 1]
									* pow2;
								dery += rb_val * powk * coord_term;
								dery_s += rb_der_s * powk * coord_term;
								dery_ss += rb_der_ss * powk * coord_term;
							}
							if (alpha_index_basic_.comp3[i] != 0) {
								const double coord_term = alpha_index_basic_.comp3[i]
									* pow0 * pow1
									* cache.coords_powers_z[alpha_index_basic_.comp3[i] - 1];
								derz += rb_val * powk * coord_term;
								derz_s += rb_der_s * powk * coord_term;
								derz_ss += rb_der_ss * powk * coord_term;
							}

							const double coord_grad = se_weight_vec[0] * derx
								+ se_weight_vec[1] * dery
								+ se_weight_vec[2] * derz;
							const double coord_grad_s = se_weight_vec[0] * derx_s
								+ se_weight_vec[1] * dery_s
								+ se_weight_vec[2] * derz_s;
							const double coord_grad_ss = se_weight_vec[0] * derx_ss
								+ se_weight_vec[1] * dery_ss
								+ se_weight_vec[2] * derz_ss;

							radial_grad += coord_weight * coord_grad;
							grad_out[radial_offset + xi] += radial_grad * type_scale;
							coord_center_grad += outer_type_coeff * coord_grad;
							coord_outer_grad += center_type_coeff * coord_grad;
							coord_sigma_grad += type_scale * coord_grad_s;
							coord_sigma_ss_grad += type_scale * coord_grad_ss;
						}

						double local_der = der * powk - k * val / r;
						double jac_x = mult0 * local_der * neighb_vec[0] / r;
						double jac_y = mult0 * local_der * neighb_vec[1] / r;
						double jac_z = mult0 * local_der * neighb_vec[2] / r;

						if (alpha_index_basic_.comp1[i] != 0)
							jac_x += val * alpha_index_basic_.comp1[i]
								* cache.coords_powers_x[alpha_index_basic_.comp1[i] - 1]
								* pow1 * pow2;
						if (alpha_index_basic_.comp2[i] != 0)
							jac_y += val * alpha_index_basic_.comp2[i]
								* pow0
								* cache.coords_powers_y[alpha_index_basic_.comp2[i] - 1]
								* pow2;
						if (alpha_index_basic_.comp3[i] != 0)
							jac_z += val * alpha_index_basic_.comp3[i]
								* pow0 * pow1
								* cache.coords_powers_z[alpha_index_basic_.comp3[i] - 1];

						buff_site_energy_ders_[j][0] += site_linear_coeff * site_energy_ders_wrt_moments_[i] * jac_x;
						buff_site_energy_ders_[j][1] += site_linear_coeff * site_energy_ders_wrt_moments_[i] * jac_y;
						buff_site_energy_ders_[j][2] += site_linear_coeff * site_energy_ders_wrt_moments_[i] * jac_z;

						double derx = neighb_vec[0] * inv_r * (mu_dot_der * radial_basis_scale - mu_dot_val * k * radial_basis_scale * inv_r);
						double dery = neighb_vec[1] * inv_r * (mu_dot_der * radial_basis_scale - mu_dot_val * k * radial_basis_scale * inv_r);
						double derz = neighb_vec[2] * inv_r * (mu_dot_der * radial_basis_scale - mu_dot_val * k * radial_basis_scale * inv_r);
						double derx_s = neighb_vec[0] * inv_r * (mu_dot_coord_der_s * radial_basis_scale - mu_dot_der_s * k * radial_basis_scale * inv_r);
						double dery_s = neighb_vec[1] * inv_r * (mu_dot_coord_der_s * radial_basis_scale - mu_dot_der_s * k * radial_basis_scale * inv_r);
						double derz_s = neighb_vec[2] * inv_r * (mu_dot_coord_der_s * radial_basis_scale - mu_dot_der_s * k * radial_basis_scale * inv_r);
						double derx_ss = neighb_vec[0] * inv_r * (mu_dot_coord_der_ss * radial_basis_scale - mu_dot_der_ss * k * radial_basis_scale * inv_r);
						double dery_ss = neighb_vec[1] * inv_r * (mu_dot_coord_der_ss * radial_basis_scale - mu_dot_der_ss * k * radial_basis_scale * inv_r);
						double derz_ss = neighb_vec[2] * inv_r * (mu_dot_coord_der_ss * radial_basis_scale - mu_dot_der_ss * k * radial_basis_scale * inv_r);

						if (alpha_index_basic_.comp1[i] != 0) {
							const double coord_term = alpha_index_basic_.comp1[i]
								* cache.coords_powers_x[alpha_index_basic_.comp1[i] - 1]
								* pow1 * pow2;
							derx += mu_dot_val * powk * coord_term;
							derx_s += mu_dot_der_s * powk * coord_term;
							derx_ss += mu_dot_der_ss * powk * coord_term;
						}
						if (alpha_index_basic_.comp2[i] != 0) {
							const double coord_term = alpha_index_basic_.comp2[i]
								* pow0
								* cache.coords_powers_y[alpha_index_basic_.comp2[i] - 1]
								* pow2;
							dery += mu_dot_val * powk * coord_term;
							dery_s += mu_dot_der_s * powk * coord_term;
							dery_ss += mu_dot_der_ss * powk * coord_term;
						}
						if (alpha_index_basic_.comp3[i] != 0) {
							const double coord_term = alpha_index_basic_.comp3[i]
								* pow0 * pow1
								* cache.coords_powers_z[alpha_index_basic_.comp3[i] - 1];
							derz += mu_dot_val * powk * coord_term;
							derz_s += mu_dot_der_s * powk * coord_term;
							derz_ss += mu_dot_der_ss * powk * coord_term;
						}

						const double coord_grad = se_weight_vec[0] * derx
							+ se_weight_vec[1] * dery
							+ se_weight_vec[2] * derz;
						const double coord_grad_s = se_weight_vec[0] * derx_s
							+ se_weight_vec[1] * dery_s
							+ se_weight_vec[2] * derz_s;
						const double coord_grad_ss = se_weight_vec[0] * derx_ss
							+ se_weight_vec[1] * dery_ss
							+ se_weight_vec[2] * derz_ss;

						const int sigma_coeff_offset = C + 2 * C * C * scaling_block + type_central * C + type_outer;
						grad_out[center_type_coeff_index] += dloss_weight * center_grad + coord_weight * outer_type_coeff * coord_grad;
						grad_out[outer_type_coeff_index] += dloss_weight * outer_grad + coord_weight * center_type_coeff * coord_grad;
						grad_out[sigma_coeff_offset] += dloss_weight * sigma_grad + coord_weight * type_scale * coord_grad_s;
						grad_out[sigma_coeff_offset + C * C] += dloss_weight * sigma_ss_grad + coord_weight * type_scale * coord_grad_ss;
					}

					if (p_RadialBasis->GetRBTypeString() == "RBChebyshev_repuls" && r < p_RadialBasis->min_dist) {
						const double multiplier = 10000.0;
						for (int a = 0; a < 3; a++)
							buff_site_energy_ders_[j][a] += -10.0 * multiplier * (exp(-10.0 * (r - 1.0)) / r) * neighb_vec[a];
					}
				}

				if (shift_)
					grad_out[type_central] += se_weight;
				double center_linear_grad = se_weight * ((buff_site_energy_ - regression_coeffs[nbh.my_type]) / linear_coeffs[nbh.my_type]);
				for (int i = 0; i < alpha_scalar_moments; i++)
					center_linear_grad += dloss_dsenders[alpha_moment_mapping[i]] * linear_mults_data[i] * linear_scalar_coeffs[i];
				grad_out[coeff_count + type_central] += center_linear_grad;

				for (int i = 0; i < alpha_scalar_moments; i++) {
					const int moment_index = alpha_moment_mapping[i];
					const double scalar_grad = se_weight * mom_val[moment_index] + dloss_dsenders[moment_index];
					grad_out[i + coeff_count + species_count] +=
						linear_coeffs[nbh.my_type] * scalar_grad * linear_mults_data[i];
				}
			}

	}

}

void MLMTPR::AddRadialSmoothnessPenalty(const double coeff,
										const int grid_size,
										double& out_penalty_accumulator,
										Array1D* out_penalty_grad_accumulator)
{
	if (coeff == 0.0)
		return;
	if (coeff < 0.0)
		ERROR("Radial smoothness penalty coefficient should be >= 0");
	if (grid_size <= 0)
		ERROR("Radial smoothness grid size should be > 0");
	if (!is_sh_potential_)
		return;
	if (p_RadialBasis == nullptr || radial_func_count <= 0 || species_count <= 0)
		return;
	const std::string rb_type = p_RadialBasis->GetRBTypeString();
	if (rb_type.find("_lmp") != std::string::npos)
		ERROR("Radial smoothness penalty requires a training radial basis with scal/s derivatives; set --radial-smooth=0 for *_lmp radial bases");
	if (OuterUsesAdaptiveRadialCoefficients()) {
		AddAdaptiveRadialSmoothnessPenalty(
			coeff, grid_size, out_penalty_accumulator,
			out_penalty_grad_accumulator);
		return;
	}

	const int C = species_count;
	const int R = p_RadialBasis->rb_size;
	const int radial_begin = RadialCoeffOffset();
	const int block_size = RadialCoeffBlockSize();
	const int radial_end = radial_begin + radial_func_count * block_size;
	if (R <= 0 || block_size <= 0 || radial_begin < 0 ||
	    radial_end > static_cast<int>(regression_coeffs.size()))
		return;

	if (out_penalty_grad_accumulator != nullptr)
		out_penalty_grad_accumulator->resize(CoeffCount());

	const double cutoff = p_RadialBasis->max_dist;
	if (!(cutoff > 0.0))
		ERROR("Radial smoothness penalty requires a positive cutoff");
	if (OuterUsesPureRadialMatrix()) {
		if (EffectUsesMixBasis()
		    && static_cast<int>(mu_to_radial_eval_block_.size()) == sh_k_max_*(sh_l_max_+1)
		    && !radial_eval_to_scaling_block_.empty()) {
			const char* reuse = std::getenv("SUS2_SL_SMOOTH_REUSE");
			if (!reuse || std::string(reuse) != "0") {
				AddDirectionalMatrixSmoothness(coeff, grid_size, out_penalty_accumulator,
				                               out_penalty_grad_accumulator);
				return;
			}
		}
		// Integrate each matrix's physical squared radial derivative. Average
		// over its rows and ordered element pairs, keeping the weights
		// independent of inner/outer width. Prefactors stay outside W.
		const int matrix_count = EffectUsesMixBasis() ? 2 : 1;
		for (int matrix = 0; matrix < matrix_count; ++matrix) {
			const bool inner = matrix == 1;
			const int rows = (inner ? EffectInnerMixCoeffCount()
				: TwoLayerGateRadialMixingCoeffCount()) / R;
			const int channels = inner ? two_layer_gate_k_rank_ : outer_k_rank_;
			if (rows <= 0)
				ERROR("Distance-matrix smoothness requires nonempty W rows");
			const double norm = coeff / (static_cast<double>(grid_size) * rows * C * C);
			for (int center = 0; center < C; ++center) {
				for (int neighbor = 0; neighbor < C; ++neighbor) {
					for (int q = 0; q < grid_size; ++q) {
						for (int ell = 0; ell <= sh_l_max_; ++ell) {
							const double local_cutoff = RadialCutoffForMu(ell);
							const double r = local_cutoff * (q + 0.5) / grid_size;
							const double local_weight = norm * local_cutoff;
							for (int k = 0; k < sh_k_max_; ++k) {
								const int mu = k * (sh_l_max_ + 1) + ell;
								const int warp = mu_to_K[mu];
								const int slope = inner
									? TwoLayerGateScalingSlopeOffset(warp, center, neighbor)
									: ScalingSlopeOffset(warp, center, neighbor);
								const int shift = inner
									? TwoLayerGateScalingShiftOffset(warp, center, neighbor)
									: ScalingShiftOffset(warp, center, neighbor);
								p_RadialBasis->RB_CalcForCutoff(r,
									regression_coeffs[slope], regression_coeffs[shift],
									RadialBasisKForMu(mu), local_cutoff, 2);
								for (int channel = 0; channel < channels; ++channel) {
									const int row = inner
										? EffectInnerMixCoeffIndex(ell, channel, k, 0)
										: TwoLayerGateRadialMixingCoeffIndex(ell, channel, k, 0);
									double der = 0.0, der_slope = 0.0, der_shift = 0.0;
									for (int n = 0; n < R; ++n) {
										const double w = regression_coeffs[row + n] * scaling;
										der += w * p_RadialBasis->rb_ders[n];
										if (out_penalty_grad_accumulator != nullptr) {
											der_slope += w * p_RadialBasis->rb_ders[2*R + n];
											der_shift += w * p_RadialBasis->rb_ders[4*R + n];
										}
									}
									out_penalty_accumulator += local_weight * der * der;
									if (out_penalty_grad_accumulator == nullptr)
										continue;
									const double seed = 2.0 * local_weight * der;
									for (int n = 0; n < R; ++n)
										(*out_penalty_grad_accumulator)[row + n] +=
											seed * p_RadialBasis->rb_ders[n] * scaling;
									(*out_penalty_grad_accumulator)[slope] += seed * der_slope;
									(*out_penalty_grad_accumulator)[shift] += seed * der_shift;
								}
							}
						}
					}
				}
			}
		}
		return;
	}
	const double weight = coeff * cutoff
	                    / (static_cast<double>(grid_size)
	                       * static_cast<double>(radial_func_count)
	                       * static_cast<double>(C)
	                       * static_cast<double>(C));
	for (int type_central = 0; type_central < C; ++type_central) {
		for (int type_outer = 0; type_outer < C; ++type_outer) {
			for (int q = 0; q < grid_size; ++q) {
				const double r = cutoff * (static_cast<double>(q) + 0.5)
				               / static_cast<double>(grid_size);
				for (int mu = 0; mu < radial_func_count; ++mu) {
                    const double r = RadialCutoffForMu(mu)*(q+0.5)/grid_size;
                    const double local_weight = mu%(sh_l_max_+1)>0 && AngularCutoffActive()>0 ? weight*RadialCutoffForMu(mu)/cutoff : weight;
					const int scaling_block = mu_to_K[mu];
					const int basis_k = RadialBasisKForMu(mu);
					const int slope_offset = ScalingSlopeOffset(scaling_block, type_central, type_outer);
					const int shift_offset = ScalingShiftOffset(scaling_block, type_central, type_outer);
					const int radial_offset = radial_begin + mu * block_size;

					p_RadialBasis->RB_CalcForCutoff(r,
						regression_coeffs[slope_offset],
						regression_coeffs[shift_offset],
						basis_k, RadialCutoffForMu(mu), 2);

					double dot_der = 0.0;
					double dot_der_slope = 0.0;
					double dot_der_shift = 0.0;
						for (int xi = 0; xi < R; ++xi) {
							const double radial_coeff = regression_coeffs[radial_offset + xi];
							dot_der += radial_coeff * p_RadialBasis->rb_ders[xi] * scaling;
							dot_der_slope += radial_coeff * p_RadialBasis->rb_ders[2 * R + xi] * scaling;
							dot_der_shift += radial_coeff * p_RadialBasis->rb_ders[4 * R + xi] * scaling;
						}
						const double center_type_coeff =
							OuterTypeCoeff(type_central, mu);
						const double outer_type_coeff =
							OuterTypeCoeff(type_outer, mu);
						const double type_scale = center_type_coeff * outer_type_coeff;
						const double radial_der = type_scale * dot_der;

					out_penalty_accumulator += local_weight * radial_der * radial_der;
					if (out_penalty_grad_accumulator == nullptr)
						continue;

					const double common_grad = 2.0 * local_weight * radial_der;
					for (int xi = 0; xi < R; ++xi)
						(*out_penalty_grad_accumulator)[radial_offset + xi] +=
							common_grad * type_scale * p_RadialBasis->rb_ders[xi] * scaling;
						(*out_penalty_grad_accumulator)[OuterTypeCoeffIndex(type_central, mu)] +=
							common_grad * outer_type_coeff * dot_der;
						(*out_penalty_grad_accumulator)[OuterTypeCoeffIndex(type_outer, mu)] +=
							common_grad * center_type_coeff * dot_der;
					(*out_penalty_grad_accumulator)[slope_offset] +=
						common_grad * type_scale * dot_der_slope;
					(*out_penalty_grad_accumulator)[shift_offset] +=
						common_grad * type_scale * dot_der_shift;
				}
			}
		}
	}
}

void MLMTPR::AddFixedAtomicEnergyPenalty(const std::vector<double>& atomic_energies,
										const double coeff,
										double& out_penalty_accumulator,
										Array1D* out_penalty_grad_accumulator)
{
	if (atomic_energies.empty() || coeff == 0.0)
		return;
	if (coeff < 0.0)
		ERROR("Fixed atomic energy penalty coefficient should be >= 0");
	if (static_cast<int>(atomic_energies.size()) != species_count)
		ERROR("Fixed atomic energy count should match species_count");

	const int linear_begin = LinearCoeffOffset();
	if (linear_begin < 0 || linear_begin + species_count > CoeffCount())
		ERROR("Invalid MTPR linear coefficient layout for fixed atomic energy penalty");

	if (out_penalty_grad_accumulator != nullptr)
		out_penalty_grad_accumulator->resize(CoeffCount());

	const double weight = coeff / static_cast<double>(species_count);
	for (int type = 0; type < species_count; ++type) {
		const int species_coeff_idx = linear_begin + type;
		const double diff =
			regression_coeffs[type] + regression_coeffs[species_coeff_idx] - atomic_energies[type];
		out_penalty_accumulator += weight * diff * diff;
		if (out_penalty_grad_accumulator != nullptr) {
			const double grad = 2.0 * weight * diff;
			(*out_penalty_grad_accumulator)[type] += grad;
			(*out_penalty_grad_accumulator)[species_coeff_idx] += grad;
		}
	}
}

void MLMTPR::AddScalarWeightL2Penalty(const double head_coeff,
									  const double gate_scalar_coeff,
									  const double gate_mix_coeff,
									  const double gate_full_coeff,
									  double& out_penalty_accumulator,
									  Array1D* out_penalty_grad_accumulator)
{
	if (!std::isfinite(head_coeff) || head_coeff < 0.0)
		ERROR("Scalar head L2 penalty coefficient should be finite and >= 0");
	if (!std::isfinite(gate_scalar_coeff) || gate_scalar_coeff < 0.0)
		ERROR("Gate scalar L2 penalty coefficient should be finite and >= 0");
	if (!std::isfinite(gate_mix_coeff) || gate_mix_coeff < 0.0)
		ERROR("Gate mix L2 penalty coefficient should be finite and >= 0");
	if (!std::isfinite(gate_full_coeff) || gate_full_coeff < 0.0)
		ERROR("Gate full L2 penalty coefficient should be finite and >= 0");
	if (out_penalty_grad_accumulator != nullptr)
		out_penalty_grad_accumulator->resize(CoeffCount());

	if (head_coeff != 0.0 && alpha_scalar_moments > 0) {
		const int linear_begin = LinearCoeffOffset();
		const int scalar_begin = linear_begin + species_count;
		if (scalar_begin < 0
		    || scalar_begin + ScalarReadoutCoeffCount() > static_cast<int>(regression_coeffs.size()))
			ERROR("Invalid MTPR scalar head coefficient layout for L2 penalty");
		const int readout_count = ScalarReadoutCoeffCount();
		const double weight = head_coeff / static_cast<double>(readout_count);
		for (int local = 0; local < readout_count; ++local) {
			const int coeff_index = scalar_begin + local;
			const int q = UsesSpeciesReadout()
				? local % alpha_scalar_moments : local;
			const double mult = q < static_cast<int>(linear_mults.size())
				? linear_mults[q]
				: 1.0;
			const double value = regression_coeffs[coeff_index] * mult;
			out_penalty_accumulator += weight * value * value;
			if (out_penalty_grad_accumulator != nullptr)
				(*out_penalty_grad_accumulator)[coeff_index] +=
					2.0 * weight * value * mult;
		}
	}
	if (head_coeff != 0.0 && TwoLayerGateReadoutCoeffCount() > 0) {
		const int readout_begin = TwoLayerGateReadoutCoeffOffset();
		const int readout_count = TwoLayerGateReadoutCoeffCount();
		if (readout_begin < 0
		    || readout_begin + readout_count > static_cast<int>(regression_coeffs.size()))
			ERROR("Invalid SUS2-SH gate readout coefficient layout for L2 penalty");
		const double weight = head_coeff / static_cast<double>(readout_count);
		for (int q = 0; q < readout_count; ++q) {
			const int coeff_index = readout_begin + q;
			const double value = regression_coeffs[coeff_index];
			out_penalty_accumulator += weight * value * value;
			if (out_penalty_grad_accumulator != nullptr)
				(*out_penalty_grad_accumulator)[coeff_index] +=
					2.0 * weight * value;
		}
	}
	if (head_coeff != 0.0 && JointReadoutCoeffCount() > 0) {
		const double weight = head_coeff / JointReadoutCoeffCount();
		for (int q = 0; q < JointReadoutCoeffCount(); ++q) {
			const int index = JointReadoutCoeffOffset() + q;
			const double scale = JointReadoutOptimizerScale(q % JointReadoutScalarCount());
			// Only the auxiliary head uses the saved fixed optimizer chart:
			// C = S*q, R_joint = lambda*mean(q^2). The original head remains
			// physically regularized exactly as before this optional branch.
			const double value = regression_coeffs[index] / scale;
			out_penalty_accumulator += weight * value * value;
			if (out_penalty_grad_accumulator != nullptr)
				(*out_penalty_grad_accumulator)[index] += 2.0 * weight * value / scale;
		}
	}

	if (OuterUsesAdaptiveRadialCoefficients()) {
		const int row_count = AdaptiveRadialRowCount();
		const int scalar_count = TwoLayerGateScalarCount();
		const int amplitude_types = AdaptiveRadialSpeciesAmplitude() ? species_count : 1;
		const int amplitude_begin = AdaptiveRadialAmplitudeOffset();
		const int weight_begin = AdaptiveRadialWeightOffset();
		const int adaptive_weight_count = AdaptiveRadialWeightCount();
		if (amplitude_begin < 0 || weight_begin < 0
		    || amplitude_begin + AdaptiveRadialAmplitudeCount() > static_cast<int>(regression_coeffs.size())
		    || weight_begin + adaptive_weight_count > static_cast<int>(regression_coeffs.size()))
			ERROR("Invalid SUS2-SH adaptive radial coefficient layout for L2 penalty");
		if (gate_full_coeff != 0.0 && row_count > 0 && scalar_count > 0) {
			const double weight =
				gate_full_coeff
				/ static_cast<double>(
					static_cast<size_t>(row_count)
					* static_cast<size_t>(scalar_count) * amplitude_types);
			if (AdaptiveRadialSharedN() && AdaptiveRadialLatentCount() > 1) {
				const int T = AdaptiveRadialLatentCount(), R = p_RadialBasis->rb_size;
				std::vector<double> gram(T*T), metric(T*T), gb(T), inv2(scalar_count);
				for (int q=0;q<scalar_count;++q) {
					const double scale=AdaptiveRadialWeightOptimizerScale(q);
					inv2[q]=1.0/(scale*scale);
				}
				for (int block=0;block<row_count/R;++block) {
					const int u0=weight_begin+AdaptiveRadialProjectionRow(block*R)*scalar_count;
					std::fill(gram.begin(),gram.end(),0.0);
					std::fill(metric.begin(),metric.end(),0.0);
					for (int t=0;t<T;++t) for (int u=0;u<T;++u) for (int q=0;q<scalar_count;++q)
						gram[t*T+u]+=regression_coeffs[u0+t*scalar_count+q]*regression_coeffs[u0+u*scalar_count+q]*inv2[q];
					for (int type=0;type<amplitude_types;++type) for (int n=0;n<R;++n) {
						const int a0=amplitude_begin+(type*row_count+block*R+n)*T;
						for (int t=0;t<T;++t) {
							gb[t]=0.0;
							for (int u=0;u<T;++u) gb[t]+=gram[t*T+u]*regression_coeffs[a0+u];
							out_penalty_accumulator+=weight*regression_coeffs[a0+t]*gb[t];
							if (out_penalty_grad_accumulator) {
								(*out_penalty_grad_accumulator)[a0+t]+=2.0*weight*gb[t];
								for (int u=0;u<T;++u) metric[t*T+u]+=2.0*weight*regression_coeffs[a0+t]*regression_coeffs[a0+u];
							}
						}
					}
					if (out_penalty_grad_accumulator) for (int t=0;t<T;++t) for (int q=0;q<scalar_count;++q) {
						double value=0.0;
						for (int u=0;u<T;++u) value+=metric[t*T+u]*regression_coeffs[u0+u*scalar_count+q];
						(*out_penalty_grad_accumulator)[u0+t*scalar_count+q]+=value*inv2[q];
					}
				}
				return;
			}
			for (int type = 0; type < amplitude_types; ++type)
			for (int row = 0; row < row_count; ++row) {
				const int latent = AdaptiveRadialLatentCount();
				const int amplitude_index = amplitude_begin + (type * row_count + row) * latent;
				const int u0 = weight_begin + AdaptiveRadialProjectionRow(row) * scalar_count;
				for (int q = 0; q < scalar_count; ++q) {
					const double scale = AdaptiveRadialWeightOptimizerScale(q);
					// C=sum_t B_t U_t contains cross-t terms when squared.
					// With tanh this is its exact Jacobian at s=0, not a global fold.
					double folded = 0.0;
					for (int t = 0; t < latent; ++t)
						folded += regression_coeffs[amplitude_index+t] * regression_coeffs[u0+t*scalar_count+q];
					folded /= scale;
					out_penalty_accumulator += weight * folded * folded;
					if (out_penalty_grad_accumulator != nullptr) {
						const double grad_common = 2.0 * weight * folded / scale;
						for (int t = 0; t < latent; ++t) {
							(*out_penalty_grad_accumulator)[u0+t*scalar_count+q] += grad_common * regression_coeffs[amplitude_index+t];
							(*out_penalty_grad_accumulator)[amplitude_index+t] += grad_common * regression_coeffs[u0+t*scalar_count+q];
						}
					}
				}
			}
		}
		return;
	}

	if (TwoLayerGateUsesBodyLinearCombo()) {
		const int gate_weight_count = TwoLayerGateWeightCount();
		if (gate_scalar_coeff != 0.0 && gate_weight_count > 0) {
			const int gate_weight_offset = TwoLayerGateWeightOffset();
			if (gate_weight_offset < 0
			    || gate_weight_offset + gate_weight_count > static_cast<int>(regression_coeffs.size()))
				ERROR("Invalid SUS2-SH gate scalar weight layout for L2 penalty");
			const double weight = gate_scalar_coeff / static_cast<double>(gate_weight_count);
			for (int i = 0; i < gate_weight_count; ++i) {
				const int coeff_index = gate_weight_offset + i;
				const double value = regression_coeffs[coeff_index];
				out_penalty_accumulator += weight * value * value;
				if (out_penalty_grad_accumulator != nullptr)
					(*out_penalty_grad_accumulator)[coeff_index] +=
						2.0 * weight * value;
			}
		}

		const int gate_mix_count = TwoLayerGateBodyMixWeightCount();
		if (gate_mix_coeff != 0.0 && gate_mix_count > 0) {
			const int gate_mix_offset = TwoLayerGateBodyMixWeightOffset();
			if (gate_mix_offset < 0
			    || gate_mix_offset + gate_mix_count > static_cast<int>(regression_coeffs.size()))
				ERROR("Invalid SUS2-SH gate body-mix weight layout for L2 penalty");
			const double weight = gate_mix_coeff / static_cast<double>(gate_mix_count);
			for (int i = 0; i < gate_mix_count; ++i) {
				const int coeff_index = gate_mix_offset + i;
				const double diff = regression_coeffs[coeff_index] - 1.0;
				out_penalty_accumulator += weight * diff * diff;
				if (out_penalty_grad_accumulator != nullptr)
					(*out_penalty_grad_accumulator)[coeff_index] +=
						2.0 * weight * diff;
			}
		}
	} else if (TwoLayerGateUsesFullScalarWeights()) {
		const int gate_weight_count = TwoLayerGateWeightCount();
		if (gate_full_coeff != 0.0 && gate_weight_count > 0) {
			const int gate_weight_offset = TwoLayerGateWeightOffset();
			if (gate_weight_offset < 0
			    || gate_weight_offset + gate_weight_count > static_cast<int>(regression_coeffs.size()))
				ERROR("Invalid SUS2-SH full gate weight layout for L2 penalty");
			const double weight = gate_full_coeff / static_cast<double>(gate_weight_count);
			for (int i = 0; i < gate_weight_count; ++i) {
				const int coeff_index = gate_weight_offset + i;
				const double value = regression_coeffs[coeff_index];
				out_penalty_accumulator += weight * value * value;
				if (out_penalty_grad_accumulator != nullptr)
					(*out_penalty_grad_accumulator)[coeff_index] +=
						2.0 * weight * value;
			}
		}
	}
}

void MLMTPR::AddPenaltyGrad(const double coeff,													// Must calculate add penalty and optionally (if out_penalty_grad_accumulator != nullptr) its gradient w.r.t. coefficients multiplied by coeff to out_penalty
							double& out_penalty_accumulator,
							Array1D* out_penalty_grad_accumulator)
{
	if (OuterUsesPureRadialMatrix() || OuterUsesAdaptiveRadialCoefficients()) {
		if (coeff != 0.0)
			ERROR("SUS2-SH distance-matrix/adaptive radial outer does not support the legacy radial norm/orthogonality penalty; set its weight to zero and use physical radial smoothness");
		return;
	}
	const int C = species_count;
	const int K = radial_func_count;
	const int R = p_RadialBasis->rb_size;

	if (out_penalty_grad_accumulator != nullptr)
		out_penalty_grad_accumulator->resize(CoeffCount());

	for (int k = 0; k < K; k++)
	{
		double norm = 0;

		for (int i = 0; i < 1; i++)
			for (int j = 0; j < 1; j++)
				for (int l = 0; l < R; l++)
					norm += regression_coeffs[C+2*C*C * K_ +(i*C + j)*K*R + k*(R+C) + l] * regression_coeffs[C+2*C*C * K_ +(i*C + j)*K*R + k*(R+C) + l];


		out_penalty_accumulator += coeff * (norm - 1) * (norm - 1);

		if (out_penalty_grad_accumulator != nullptr)
			for (int i = 0; i < 1; i++)
				for (int j = 0; j < 1; j++)
					for (int l = 0; l < R; l++)
						(*out_penalty_grad_accumulator)[C+2*C*C * K_ +(i*C + j)*K*R + k*(R+C) + l] += coeff * 4 * (norm - 1) * regression_coeffs[C+2*C*C * K_ +(i*C + j)*K*R + k*(R+C) + l];
	}



	for (int k1 = 0; k1 < K; k1++)
		for (int k2 = k1 + 1; k2 < K; k2++)
		{
			double scal = 0;

			for (int i = 0; i < 1; i++)
				for (int j = 0; j < 1; j++)
					for (int l = 0; l < R; l++)
						scal += regression_coeffs[C+2*C*C * K_ +(i*C + j)*K*R + k1*(R+C) + l] * regression_coeffs[C+2*C*C * K_ +(i*C + j)*K*(R+C) + k2*(R+C) + l];

			out_penalty_accumulator += coeff * scal*scal;

			if (out_penalty_grad_accumulator != nullptr)
				for (int i = 0; i < 1; i++)
					for (int j = 0; j < 1; j++)
						for (int l = 0; l < R; l++)
						{
							(*out_penalty_grad_accumulator)[C+2*C*C * K_ +(i*C + j)*K*R + k1*(R+C) + l] += coeff * 2 * scal*regression_coeffs[C+2*C*C * K_ +(i*C + j)*K*R + k2*(R+C) + l];
							(*out_penalty_grad_accumulator)[C+2*C*C * K_ +(i*C + j)*K*R + k2*(R+C) + l] += coeff * 2 * scal*regression_coeffs[C+2*C*C * K_ +(i*C + j)*K*R + k1*(R+C) + l];
						}
		}
}

void MLMTPR::Orthogonalize()
{
	// This legacy operation changes only the obsolete factorized outer R
	// rows. Pure W and the independent gate radial block are physical values.
	if (OuterUsesPureRadialMatrix() || OuterUsesAdaptiveRadialCoefficients())
		return;
	const int C = species_count;
	const int K = radial_func_count;
	const int R = p_RadialBasis->rb_size;

	for (int k = 0; k < K; k++)
	{
//		for (int k2 = 0; k2 < k; k2++) {
//			double norm = 0;
//
//			for (int i = 0; i < 1; i++)
//				for (int j = 0; j < 1; j++)
//					for (int l = 0; l < R; l++)
//						norm += regression_coeffs[  k*(R+C) + l] * regression_coeffs[ k*(R+C) + l];
//
//			double scal = 0;
//			for (int i = 0; i < 1; i++)
//				for (int j = 0; j < 1; j++)
//					for (int l = 0; l < R; l++)
//						scal += regression_coeffs[ k*(R+C) + l] * regression_coeffs[ k2*(R+C) + l];
//			for (int i = 0; i < 1; i++)
//				for (int j = 0; j < 1; j++)
//					for (int l = 0; l < R; l++)
//						regression_coeffs[ k*(R+C) + l] -= regression_coeffs[ k2*(R+C) + l] * scal;
//		}


		{
			double norm = 0;

			for (int i = 0; i < 1; i++)
				for (int j = 0; j < 1; j++)
					for (int l = 0; l < R; l++)
						norm += regression_coeffs[ C+2*C*C * K_ +k*(R+C) + l] * regression_coeffs[ C+2*C*C * K_ +k*(R+C) + l]+1e-30;

			norm = sqrt(norm);
			for (int i = 0; i < 1; i++)
				for (int j = 0; j < 1; j++)
					for (int l = 0; l < R; l++)
						regression_coeffs[C+2*C*C * K_ + k*(R+C) + l] /= norm;
		}
	}
}

void MLMTPR::Perform_scaling()
{
	//#ifdef MLIP_MPI
	//#else
	//#endif

	int C = species_count;
	int K = radial_func_count;
	int R = p_RadialBasis->rb_size;

	std::vector<double> total_max(alpha_scalar_moments);
	total_max.clear();

	for (int j = 0; j < alpha_scalar_moments; j++)
	{

#ifdef MLIP_MPI
		MPI_Reduce(&max_linear[j], &total_max[j], 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
		MPI_Bcast(&total_max[j], 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
		max_linear[j] = total_max[j];
#endif
		regression_coeffs[(R+C)*K + j + species_count] *= linear_mults[j];

		if (max_linear[j] > 0)
			linear_mults[j] = 1e10 / max_linear[j];
		else
			linear_mults[j] = 1e10;

		linear_mults[j] = max(linear_mults[j], 1e-14);
		linear_mults[j] = min(linear_mults[j], 1e14);

		//cout << "mult=" << linear_mults[j] << endl;

		regression_coeffs[R*K + j + species_count] /= linear_mults[j];
		max_linear[j] = 1e-10;
	}
}

#include "mtpr_directional.inc"
