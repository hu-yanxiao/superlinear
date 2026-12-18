#include "zbl.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>

#include "common/utils.h"

namespace {

const double kZBLCovalentRadius[94] = {
	0.426667, 0.613333, 1.6,     1.25333, 1.02667, 1.0,     0.946667, 0.84,    0.853333,
	0.893333, 1.86667,  1.66667, 1.50667, 1.38667, 1.46667, 1.36,     1.32,    1.28,
	2.34667,  2.05333,  1.77333, 1.62667, 1.61333, 1.46667, 1.42667,  1.38667, 1.33333,
	1.32,     1.34667,  1.45333, 1.49333, 1.45333, 1.53333, 1.46667,  1.52,    1.56,
	2.52,     2.22667,  1.96,    1.85333, 1.76,    1.65333, 1.53333,  1.50667, 1.50667,
	1.44,     1.53333,  1.64,    1.70667, 1.68,    1.68,    1.64,     1.76,    1.74667,
	2.78667,  2.34667,  2.16,    1.96,    2.10667, 2.09333, 2.08,     2.06667, 2.01333,
	2.02667,  2.01333,  2.0,     1.98667, 1.98667, 1.97333, 2.04,     1.94667, 1.82667,
	1.74667,  1.64,     1.57333, 1.54667, 1.48,    1.49333, 1.50667,  1.76,    1.73333,
	1.73333,  1.81333,  1.74667, 1.84,    1.89333, 2.68,    2.41333,  2.22667, 2.10667,
		2.02667,  2.04,     2.05333, 2.06667};

// Frozen effective radii in 1e-4 angstrom. See docs/zbl-radii-v1.md.
// SHA-256 of the comma-separated ticks: efc7e4f2fb90982d4a00fcbd45b0939b9f48f19e389f3bee58927c9c0808349b
constexpr int kV1Ticks[] = {
    2560, 3680, 10640, 7970, 6748, 5832, 5323, 4939, 5120, 5360,
    12400, 11120, 10080, 9280, 8880, 8240, 7920, 7680, 15680, 13680,
    11840, 10880, 10720, 9760, 9520, 9280, 8880, 8800, 8960, 9440,
    9920, 9680, 9680, 9280, 9120, 9360, 16800, 14800, 13040, 12320,
    11760, 11040, 10240, 10000, 10000, 9600, 10240, 10880, 11360, 11200,
    11200, 10880, 10640, 10480, 18560, 15680, 14400, 13040, 14080, 13920,
    13840, 13760, 13440, 13520, 13440, 13360, 13280, 13200, 13120, 13600,
    12960, 12160, 11680, 10960, 10480, 10320, 9760, 9840, 9920, 10640,
    11520, 11520, 12080, 11600, 11760, 11360, 17840, 16080, 14880, 14000,
    13520, 13600, 13680, 13760, 13280, 13280, 13440, 13440, 13200, 13360,
    13840, 14080, 12880, 12560, 11920, 11440, 11280, 10720, 10320, 10240,
    9680, 9760, 10880, 11440, 12960, 14000, 13200, 12560,
};
static_assert(sizeof(kV1Ticks) / sizeof(*kV1Ticks) == 118, "incomplete ZBL table");
constexpr const char* kV1Name = "sl-zbl-radii-v1";

const char* const kZBLElementSymbols[118] = {
	"H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne",
	"Na", "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca",
	"Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
	"Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr",
	"Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
	"Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
	"Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
	"Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg",
	"Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
	"Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};

bool UseTypewiseZBLCutoff(double typewise_cutoff_factor)
{
	return typewise_cutoff_factor > 0.0;
}

std::string Trim(const std::string& value)
{
	std::size_t begin = 0;
	while (begin < value.size() &&
	       std::isspace(static_cast<unsigned char>(value[begin])))
		++begin;
	std::size_t end = value.size();
	while (end > begin &&
	       std::isspace(static_cast<unsigned char>(value[end - 1])))
		--end;
	return value.substr(begin, end - begin);
}

} // namespace

double DefaultZBLInnerCutoff()
{
	return 0.7;
}

double DefaultZBLOuterCutoff()
{
	return 1.4;
}

ZBLRadiusTable ParseZBLRadiusTable(const std::string& name)
{
	if (name == kV1Name) return ZBLRadiusTable::V1;
	if (name == "legacy") return ZBLRadiusTable::Legacy;
	ERROR("Unknown ZBL radius table: " + name);
	return ZBLRadiusTable::Legacy;
}

double DefaultZBLTypewiseCutoffFactor(ZBLRadiusTable table)
{
	return table == ZBLRadiusTable::V1 ? 1.0 : 0.7;
}

double ZBLRadius(int atomic_number, ZBLRadiusTable table)
{
	if (table == ZBLRadiusTable::Legacy) return ZBLCovalentRadius(atomic_number);
	if (table != ZBLRadiusTable::V1 || atomic_number < 1 || atomic_number > 118)
		ERROR("sl-zbl-radii-v1 requires atomic numbers in [1, 118].");
	return kV1Ticks[atomic_number - 1] / 10000.0;
}

void WriteZBLElements(std::ostream& out, const std::vector<int>& numbers, ZBLRadiusTable table)
{
	const bool v1 = table == ZBLRadiusTable::V1;
	if (v1) out << "zbl_radius_table = " << kV1Name << '\n';
	out << (v1 ? "zbl_atomic_numbers_v2 = {" : "zbl_atomic_numbers = {");
	for (size_t i = 0; i < numbers.size(); ++i)
		out << (i ? ", " : "") << numbers[i];
	out << "}\n";
	if (v1) {
		std::ostringstream line;
		line << "zbl_effective_radii = {" << std::scientific << std::setprecision(15);
		for (size_t i = 0; i < numbers.size(); ++i)
			line << (i ? ", " : "") << ZBLRadius(numbers[i], table);
		out << line.str() << "}\n";
	}
}

int ZBLAtomicNumberFromSymbol(const std::string& symbol)
{
	const std::string token = Trim(symbol);
	if (token.empty())
		ERROR("ZBL element list contains an empty token.");
	bool digits = true;
	for (char ch : token)
		digits = digits && std::isdigit(static_cast<unsigned char>(ch));
	if (digits) {
		const int atomic_number = std::stoi(token);
		if (atomic_number < 1 || atomic_number > 118)
			ERROR("ZBL atomic numbers should be in [1, 118].");
		return atomic_number;
	}
	for (int i = 0; i < 118; ++i)
		if (token == kZBLElementSymbols[i])
			return i + 1;
	ERROR("Unknown ZBL element symbol: " + token);
	return 0;
}

std::vector<int> ParseZBLAtomicNumbers(const std::string& value)
{
	std::vector<int> atomic_numbers;
	std::stringstream ss(value);
	std::string token;
	while (std::getline(ss, token, ','))
		atomic_numbers.push_back(ZBLAtomicNumberFromSymbol(token));
	if (atomic_numbers.empty())
		ERROR("ZBL requires at least one element.");
	return atomic_numbers;
}

double ZBLCovalentRadius(int atomic_number)
{
	if (atomic_number <= 0 || atomic_number > 94)
		ERROR("ZBL typewise cutoff requires atomic numbers in [1, 94].");
	return kZBLCovalentRadius[atomic_number - 1];
}

double ZBLTypewiseOuterCutoff(int atomic_number_i,
                              int atomic_number_j,
                              double global_outer_cutoff,
                              double typewise_cutoff_factor,
                              ZBLRadiusTable table)
{
	if (!std::isfinite(global_outer_cutoff) || global_outer_cutoff <= 0.0)
		ERROR("ZBL outer cutoff should be positive.");
	if (!std::isfinite(typewise_cutoff_factor) || typewise_cutoff_factor < 0.5)
		ERROR("ZBL typewise cutoff factor should be at least 0.5.");
	const double pair_outer = typewise_cutoff_factor *
		(ZBLRadius(atomic_number_i, table) + ZBLRadius(atomic_number_j, table));
	return std::min(global_outer_cutoff, pair_outer);
}

void FillZBLPairCutoffTables(const std::vector<int>& atomic_numbers,
                             double global_inner_cutoff,
                             double global_outer_cutoff,
                             bool typewise_cutoff_enabled,
                             double typewise_cutoff_factor,
                             std::vector<double>& pair_inner_cutoffs,
                             std::vector<double>& pair_outer_cutoffs,
                             std::vector<double>& pair_outer_sq,
                             ZBLRadiusTable table)
{
	const int species_count = static_cast<int>(atomic_numbers.size());
	if (species_count <= 0)
		ERROR("ZBL requires one atomic number per model species.");
	if (!std::isfinite(global_inner_cutoff) || global_inner_cutoff < 0.0)
		ERROR("ZBL inner cutoff should be non-negative.");
	if (!std::isfinite(global_outer_cutoff) || global_outer_cutoff <= 0.0)
		ERROR("ZBL outer cutoff should be positive.");
	if (typewise_cutoff_enabled) {
		if (!std::isfinite(typewise_cutoff_factor) || typewise_cutoff_factor < 0.5)
			ERROR("ZBL typewise cutoff factor should be at least 0.5.");
	} else if (global_outer_cutoff <= global_inner_cutoff) {
		ERROR("ZBL cutoffs should satisfy 0 <= inner < outer.");
	}

	pair_inner_cutoffs.resize(static_cast<size_t>(species_count) * species_count);
	pair_outer_cutoffs.resize(static_cast<size_t>(species_count) * species_count);
	pair_outer_sq.resize(static_cast<size_t>(species_count) * species_count);
	for (int i = 0; i < species_count; ++i) {
		const int Zi = atomic_numbers[i];
		if (Zi <= 0)
			ERROR("ZBL atomic numbers should be positive.");
		if (typewise_cutoff_enabled)
			ZBLRadius(Zi, table);
		for (int j = 0; j < species_count; ++j) {
			const int Zj = atomic_numbers[j];
			if (Zj <= 0)
				ERROR("ZBL atomic numbers should be positive.");
			const double pair_inner =
				typewise_cutoff_enabled ? 0.0 : global_inner_cutoff;
			const double pair_outer = typewise_cutoff_enabled ?
				ZBLTypewiseOuterCutoff(Zi, Zj, global_outer_cutoff,
				                       typewise_cutoff_factor, table) :
				global_outer_cutoff;
			const size_t pair_index = static_cast<size_t>(i) * species_count + j;
			pair_inner_cutoffs[pair_index] = pair_inner;
			pair_outer_cutoffs[pair_index] = pair_outer;
			pair_outer_sq[pair_index] = pair_outer * pair_outer;
		}
	}
}

ZBLPairValue ComputeZBLPair(int atomic_number_i,
                            int atomic_number_j,
                            double distance,
                            double inner_cutoff,
                            double outer_cutoff)
{
	return ComputeZBLPair(atomic_number_i, atomic_number_j, distance,
	                      inner_cutoff, outer_cutoff, 0.0);
}

ZBLPairConstants MakeZBLPairConstants(int atomic_number_i, int atomic_number_j)
{
	if (atomic_number_i <= 0 || atomic_number_j <= 0)
		ERROR("ZBL atomic numbers should be positive.");
	const double ev_angstrom_per_e2 = 14.3996454784255;
	const double screening_inv =
		2.134563 * (std::pow(static_cast<double>(atomic_number_i), 0.23) +
		            std::pow(static_cast<double>(atomic_number_j), 0.23));
	const double prefactor = ev_angstrom_per_e2 *
		static_cast<double>(atomic_number_i) *
		static_cast<double>(atomic_number_j);
	return ZBLPairConstants{screening_inv, prefactor};
}

ZBLPairValue ComputeZBLPairCached(const ZBLPairConstants& constants,
                                  double distance,
                                  double inner_cutoff,
                                  double outer_cutoff)
{
	if (inner_cutoff < 0.0)
		ERROR("ZBL inner cutoff should be non-negative.");
	if (outer_cutoff <= 0.0)
		ERROR("ZBL outer cutoff should be positive.");
	if (distance <= 0.0)
		ERROR("ZBL pair distance should be positive.");
	if (outer_cutoff <= inner_cutoff)
		ERROR("ZBL cutoffs should satisfy 0 <= inner < outer.");

	if (distance >= outer_cutoff)
		return ZBLPairValue{0.0, 0.0};

	const double coefficients[4] = {0.18175, 0.50986, 0.28022, 0.02817};
	const double exponents[4] = {3.1998, 0.94229, 0.4029, 0.20162};
	const double x = constants.screening_inv * distance;

	double phi = 0.0;
	double dphi_dr = 0.0;
	for (int i = 0; i < 4; ++i) {
		const double exp_value = std::exp(-exponents[i] * x);
		phi += coefficients[i] * exp_value;
		dphi_dr -= coefficients[i] * exponents[i] *
			constants.screening_inv * exp_value;
	}

	const double base_energy = constants.prefactor * phi / distance;
	const double base_dEdr = constants.prefactor *
		(dphi_dr / distance - phi / (distance * distance));

	double switch_value = 1.0;
	double switch_derivative = 0.0;
	if (distance > inner_cutoff) {
		const double pi_factor = std::acos(-1.0) / (outer_cutoff - inner_cutoff);
		switch_value = 0.5 * std::cos(pi_factor * (distance - inner_cutoff)) + 0.5;
		switch_derivative = -0.5 * pi_factor *
			std::sin(pi_factor * (distance - inner_cutoff));
	}

	ZBLPairValue value;
	value.energy = switch_value * base_energy;
	value.dEdr = switch_value * base_dEdr + switch_derivative * base_energy;
	return value;
}

double ComputeZBLPairEnergyCached(const ZBLPairConstants& constants,
                                  double distance,
                                  double inner_cutoff,
                                  double outer_cutoff)
{
	if (inner_cutoff < 0.0)
		ERROR("ZBL inner cutoff should be non-negative.");
	if (outer_cutoff <= 0.0)
		ERROR("ZBL outer cutoff should be positive.");
	if (distance <= 0.0)
		ERROR("ZBL pair distance should be positive.");
	if (outer_cutoff <= inner_cutoff)
		ERROR("ZBL cutoffs should satisfy 0 <= inner < outer.");

	if (distance >= outer_cutoff)
		return 0.0;

	const double coefficients[4] = {0.18175, 0.50986, 0.28022, 0.02817};
	const double exponents[4] = {3.1998, 0.94229, 0.4029, 0.20162};
	const double x = constants.screening_inv * distance;

	double phi = 0.0;
	for (int i = 0; i < 4; ++i)
		phi += coefficients[i] * std::exp(-exponents[i] * x);

	const double base_energy = constants.prefactor * phi / distance;
	double switch_value = 1.0;
	if (distance > inner_cutoff) {
		const double pi_factor = std::acos(-1.0) / (outer_cutoff - inner_cutoff);
		switch_value = 0.5 * std::cos(pi_factor * (distance - inner_cutoff)) + 0.5;
	}
	return switch_value * base_energy;
}

ZBLPairValue ComputeZBLPair(int atomic_number_i,
                            int atomic_number_j,
                            double distance,
                            double inner_cutoff,
                            double outer_cutoff,
                            double typewise_cutoff_factor,
                            ZBLRadiusTable table)
{
	if (atomic_number_i <= 0 || atomic_number_j <= 0)
		ERROR("ZBL atomic numbers should be positive.");
	if (inner_cutoff < 0.0)
		ERROR("ZBL inner cutoff should be non-negative.");
	if (outer_cutoff <= 0.0)
		ERROR("ZBL outer cutoff should be positive.");
	if (distance <= 0.0)
		ERROR("ZBL pair distance should be positive.");

	if (UseTypewiseZBLCutoff(typewise_cutoff_factor)) {
		inner_cutoff = 0.0;
		outer_cutoff = ZBLTypewiseOuterCutoff(atomic_number_i, atomic_number_j,
		                                      outer_cutoff, typewise_cutoff_factor, table);
	} else if (outer_cutoff <= inner_cutoff) {
		ERROR("ZBL cutoffs should satisfy 0 <= inner < outer.");
	}

	if (distance >= outer_cutoff)
		return ZBLPairValue{0.0, 0.0};

	return ComputeZBLPairCached(MakeZBLPairConstants(atomic_number_i, atomic_number_j),
	                            distance, inner_cutoff, outer_cutoff);
}
