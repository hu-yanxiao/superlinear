/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
 *
 *   This file contributors: Alexander Shapeev, Evgeny Podryabinkin
 */

#ifndef MLIP_NEIGHBORHOODS_H
#define MLIP_NEIGHBORHOODS_H

#include <atomic>
#include <cstdint>
#include "configuration.h"

//! Structure describing a neighborhood of an atom
struct Neighborhood
{
	int count;                      //  number of neighbors
	std::vector<int> inds;          //	array of indices of neighbor atoms
	std::vector<Vector3> vecs;     //	array of relative positions of the neighbor atoms
	std::vector<double> dists;      //	array of distances to the neighbor atoms
	std::vector<int> types;
	int my_type;
};

class Neighborhoods
{
  private:
	//!	Indices of original atoms corresponding to original and ghost atoms
	std::vector<int> orig_atom_inds;
	std::vector<Vector3> pos; //!< ghost atoms, temporary variable

	//!	Procedure adds new atoms to the configuration corresponding to periodical extention of the configuration. It doesn't change count-property. The number of atoms in extended configuration is available via pos.size().
	void InitNbhs_AddGhostAtoms(const Configuration& cfg, const double cutoff);
	//!	Calculates indicies of neighboring atoms. For atoms from periodical extensions indices of their atom-origins are used
	void InitNbhs_ConstructNbhs(const Configuration& cfg, const double cutoff);
	void InitNbhs_RemoveGhostAtoms();
	void InitNbhs(const Configuration& cfg, const double _cutoff);		//!< neighborhood initialization procedure

  protected:
	std::vector<Neighborhood> nbhs; //!< list of neighborhoods

  public:
	static inline std::atomic<size_t>& GlobalSHGeomCachedBytes()
	{
		static std::atomic<size_t> total_bytes{0};
		return total_bytes;
	}
	static inline uint64_t NextGeomUid()
	{
		static std::atomic<uint64_t> next_uid{1};
		return next_uid.fetch_add(1, std::memory_order_relaxed);
	}

	struct StaticSHGeomCache
	{
		bool valid = false;
		int sh_l_max = -1;
		int sh_count = 0;
		double cutoff_max_dist = -1.0;
		std::string cutoff_type;
		int cutoff_p = -1;
		size_t tracked_bytes = 0;
		std::vector<size_t> edge_offsets;
		std::vector<double> r_vals;
		std::vector<double> inv_r;
		std::vector<double> rx_hat;
		std::vector<double> ry_hat;
		std::vector<double> rz_hat;
		std::vector<double> cutoff_f;
		std::vector<double> cutoff_der;
		std::vector<double> sh_values;
		std::vector<double> sh_ders_x;
		std::vector<double> sh_ders_y;
		std::vector<double> sh_ders_z;

		StaticSHGeomCache() = default;
		// Copying a Neighborhoods drops the lazy cache instead of duplicating RAM or tracked_bytes.
		StaticSHGeomCache(const StaticSHGeomCache&) {}
		StaticSHGeomCache& operator=(const StaticSHGeomCache&) { Clear(); return *this; }
		StaticSHGeomCache(StaticSHGeomCache&& other) noexcept
			: valid(other.valid), sh_l_max(other.sh_l_max), sh_count(other.sh_count),
			  cutoff_max_dist(other.cutoff_max_dist), cutoff_type(std::move(other.cutoff_type)),
			  cutoff_p(other.cutoff_p), tracked_bytes(other.tracked_bytes),
			  edge_offsets(std::move(other.edge_offsets)), r_vals(std::move(other.r_vals)),
			  inv_r(std::move(other.inv_r)), rx_hat(std::move(other.rx_hat)),
			  ry_hat(std::move(other.ry_hat)), rz_hat(std::move(other.rz_hat)),
			  cutoff_f(std::move(other.cutoff_f)), cutoff_der(std::move(other.cutoff_der)),
			  sh_values(std::move(other.sh_values)), sh_ders_x(std::move(other.sh_ders_x)),
			  sh_ders_y(std::move(other.sh_ders_y)), sh_ders_z(std::move(other.sh_ders_z))
		{
			other.valid = false;
			other.tracked_bytes = 0;
		}
		StaticSHGeomCache& operator=(StaticSHGeomCache&& other) noexcept
		{
			if (this != &other) {
				Clear();
				valid = other.valid; sh_l_max = other.sh_l_max; sh_count = other.sh_count;
				cutoff_max_dist = other.cutoff_max_dist; cutoff_type = std::move(other.cutoff_type);
				cutoff_p = other.cutoff_p; tracked_bytes = other.tracked_bytes;
				edge_offsets = std::move(other.edge_offsets); r_vals = std::move(other.r_vals);
				inv_r = std::move(other.inv_r); rx_hat = std::move(other.rx_hat);
				ry_hat = std::move(other.ry_hat); rz_hat = std::move(other.rz_hat);
				cutoff_f = std::move(other.cutoff_f); cutoff_der = std::move(other.cutoff_der);
				sh_values = std::move(other.sh_values); sh_ders_x = std::move(other.sh_ders_x);
				sh_ders_y = std::move(other.sh_ders_y); sh_ders_z = std::move(other.sh_ders_z);
				other.valid = false;
				other.tracked_bytes = 0;
			}
			return *this;
		}
		~StaticSHGeomCache() { ReleaseTrackedBytes(); }

		void ReleaseTrackedBytes()
		{
			if (tracked_bytes > 0) {
				GlobalSHGeomCachedBytes().fetch_sub(tracked_bytes, std::memory_order_relaxed);
				tracked_bytes = 0;
			}
		}
		void Clear()
		{
			ReleaseTrackedBytes();
			valid = false;
			sh_l_max = -1;
			sh_count = 0;
			cutoff_max_dist = -1.0;
			cutoff_type.clear();
			cutoff_p = -1;
			// Do not keep unaccounted allocations after invalidation.
			std::vector<size_t>().swap(edge_offsets);
			for (auto* v : {&r_vals, &inv_r, &rx_hat, &ry_hat, &rz_hat, &cutoff_f, &cutoff_der,
			                &sh_values, &sh_ders_x, &sh_ders_y, &sh_ders_z})
				std::vector<double>().swap(*v);
		}
	};
	mutable StaticSHGeomCache sh_geom_cache_;
	uint64_t geom_uid_ = 0;

	// A caller can keep and later mutate an escaped reference. Do not reuse
	// geometry on that object until Replace() rebuilds the neighborhood.
	void ExposeMutableGeometry() {
		if (geom_uid_ || sh_geom_cache_.valid) {
			sh_geom_cache_.Clear();
			geom_uid_=0;
		}
	}
	inline Neighborhood& operator[](int i)							{ ExposeMutableGeometry(); return nbhs[i]; }				//!< returns nbhs[i], for a more readable code
	inline const Neighborhood& operator[](int i) const				{ return nbhs[i]; }				//!< returns nbhs[i], for a more readable code
	inline int size() const											{ return (int)nbhs.size(); }	//!< number of neighborhoods
	inline void resize(int new_size)								{ ExposeMutableGeometry(); nbhs.resize(new_size); }	//!< number of neighborhoods
	inline std::vector<Neighborhood>::iterator begin()				{ ExposeMutableGeometry(); return nbhs.begin(); }
	inline std::vector<Neighborhood>::const_iterator begin() const	{ return nbhs.begin(); }
	inline std::vector<Neighborhood>::iterator end()				{ ExposeMutableGeometry(); return nbhs.end(); }
	inline std::vector<Neighborhood>::const_iterator end() const	{ return nbhs.end(); }
	double cutoff;					//	Cutoff radius neighborhoods initialized by. If neighborhoods not inited then cutoff = 0
	Neighborhoods(const Configuration& cfg, const double _cutoff);
	Neighborhoods() { cutoff = 0.0; };
	~Neighborhoods();
	void Replace(const Configuration& cfg, const double _cutoff);
};

#endif // MLIP_NEIGHBORHOODS_H
