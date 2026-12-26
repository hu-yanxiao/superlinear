/*   ZBL short-range repulsion support for SUS2 potentials. */

#ifndef MLIP_ZBL_H
#define MLIP_ZBL_H

#include <iosfwd>
#include <string>
#include <vector>

#include "configuration.h"
#include "neighborhoods.h"

struct ZBLPairValue {
	double energy;
	double dEdr;
};

struct ZBLPairConstants {
	double screening_inv;
	double prefactor;
};

struct ZBLEFS {
	double energy;
	std::vector<Vector3> forces;
	Matrix3 stresses;

	ZBLEFS();
	explicit ZBLEFS(int atom_count);
	void Resize(int atom_count);
};

double DefaultZBLInnerCutoff();
double DefaultZBLOuterCutoff();
enum class ZBLRadiusTable { Legacy, V1 };
ZBLRadiusTable ParseZBLRadiusTable(const std::string& name);
double DefaultZBLTypewiseCutoffFactor(ZBLRadiusTable table = ZBLRadiusTable::V1);
double ZBLRadius(int atomic_number, ZBLRadiusTable table);
void WriteZBLElements(std::ostream& out, const std::vector<int>& atomic_numbers,
                      ZBLRadiusTable table);
int ZBLAtomicNumberFromSymbol(const std::string& symbol);
std::vector<int> ParseZBLAtomicNumbers(const std::string& value);
double ZBLCovalentRadius(int atomic_number);
double ZBLTypewiseOuterCutoff(int atomic_number_i,
                              int atomic_number_j,
                              double global_outer_cutoff,
                              double typewise_cutoff_factor,
                              ZBLRadiusTable table = ZBLRadiusTable::V1);
void FillZBLPairCutoffTables(const std::vector<int>& atomic_numbers,
                             double global_inner_cutoff,
                             double global_outer_cutoff,
                             bool typewise_cutoff_enabled,
                             double typewise_cutoff_factor,
                             std::vector<double>& pair_inner_cutoffs,
                             std::vector<double>& pair_outer_cutoffs,
                             std::vector<double>& pair_outer_sq,
                             ZBLRadiusTable table = ZBLRadiusTable::V1);
ZBLPairValue ComputeZBLPair(int atomic_number_i,
                            int atomic_number_j,
                            double distance,
                            double inner_cutoff,
                            double outer_cutoff);
ZBLPairConstants MakeZBLPairConstants(int atomic_number_i, int atomic_number_j);
ZBLPairValue ComputeZBLPairCached(const ZBLPairConstants& constants,
                                  double distance,
                                  double inner_cutoff,
                                  double outer_cutoff);
double ComputeZBLPairEnergyCached(const ZBLPairConstants& constants,
                                  double distance,
                                  double inner_cutoff,
                                  double outer_cutoff);
ZBLPairValue ComputeZBLPair(int atomic_number_i,
                            int atomic_number_j,
                            double distance,
                            double inner_cutoff,
                            double outer_cutoff,
                            double typewise_cutoff_factor,
                            ZBLRadiusTable table = ZBLRadiusTable::V1);

class ZBLPotential {
private:
	bool enabled_;
	double inner_cutoff_;
	double outer_cutoff_;
	double max_outer_cutoff_;
	bool typewise_cutoff_enabled_;
	double typewise_cutoff_factor_;
	ZBLRadiusTable radius_table_ = ZBLRadiusTable::Legacy;
	std::vector<int> atomic_numbers_;
	std::vector<double> pair_inner_cutoffs_;
	std::vector<double> pair_outer_cutoffs_;
	std::vector<double> pair_outer_sq_;
	std::vector<ZBLPairConstants> pair_constants_;

public:
	ZBLPotential();

	bool Enabled() const;
	double InnerCutoff() const;
	double OuterCutoff() const;
	double MaxOuterCutoff() const;
    // A complete physical bond, using the very same precomputed pair table as EFS.
    double PairEnergy(int i, int j, double distance) const;
	bool TypewiseCutoffEnabled() const;
	double TypewiseCutoffFactor() const;
	ZBLRadiusTable RadiusTable() const { return radius_table_; }
	const std::vector<int>& AtomicNumbers() const;

	void Clear();
	void Configure(const std::vector<int>& atomic_numbers,
	               double inner_cutoff = 0.7,
	               double outer_cutoff = 1.4,
	               bool typewise_cutoff_enabled = false,
	               double typewise_cutoff_factor = 1.0,
	               ZBLRadiusTable table = ZBLRadiusTable::V1);

		ZBLEFS Compute(const Configuration& cfg) const;
		ZBLEFS Compute(const Configuration& cfg, const Neighborhoods& neighborhoods) const;
		double ComputeEnergy(const Configuration& cfg) const;
		double ComputeEnergy(const Configuration& cfg, const Neighborhoods& neighborhoods) const;
		void AddTo(Configuration& cfg) const;
		void AddTo(Configuration& cfg, const Neighborhoods& neighborhoods) const;
	};

#endif // MLIP_ZBL_H
