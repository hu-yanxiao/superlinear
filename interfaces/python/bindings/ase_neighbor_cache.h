#pragma once

#include "neighborhoods.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace ase_geometry {

class NeighborCache {
    struct Pair {
        int center;
        int neighbor;
        Vector3 reference_vector;
    };
    double cutoff_ = -1;
    static constexpr double skin_ = 0.5;
    Matrix3 reference_cell_, inverse_cell_;
    bool invertible_ = false;
    std::vector<Vector3> reference_positions_, offsets_;
    std::vector<Pair> pairs_;

public:
    template<class Visit>
    bool for_each(const Configuration& cfg, double cutoff, Visit visit) {
        Matrix3 deformation;
        bool reuse = cutoff == cutoff_ && reference_positions_.size() == static_cast<size_t>(cfg.size());
        bool fixed = reuse;
        if (reuse)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    fixed = fixed && cfg.lattice[i][j] == reference_cell_[i][j];
        // An unchanged cell includes molecules, slabs and wires. Never invert
        // a partial basis, or reuse images across periodicity changes.
        reuse = reuse && (fixed || (invertible_ && std::abs(cfg.lattice.det()) > 1e-10));
        if (reuse) {
            double strain_squared = 0;
            if (!fixed) {
                deformation = inverse_cell_ * cfg.lattice;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) {
                        double delta = deformation[i][j] - (i == j);
                        strain_squared += delta * delta;
                    }
            }
            double max_offset_squared = 0;
            for (int i = 0; i < cfg.size(); ++i) {
                offsets_[i] = cfg.pos(i) - (fixed ? reference_positions_[i]
                                                 : reference_positions_[i] * deformation);
                max_offset_squared = std::max(max_offset_squared, offsets_[i].NormSq());
            }
            // Every omitted reference vector was at least cutoff + skin long.
            // Its current length is bounded below even under shear and contraction.
            reuse = (1 - std::sqrt(strain_squared)) * (cutoff + skin_)
                    - 2 * std::sqrt(max_offset_squared) > cutoff + 1e-9;
        }
        const double cutoff_squared = cutoff * cutoff;
        if (reuse) {
            for (const Pair& pair : pairs_) {
                const Vector3 d = (fixed ? pair.reference_vector : pair.reference_vector * deformation)
                                + (offsets_[pair.neighbor] - offsets_[pair.center]);
                const double squared = d.NormSq();
                if (squared < cutoff_squared)
                    visit(pair.center, pair.neighbor, d, std::sqrt(squared));
            }
            return true;
        }
        cutoff_ = -1;
        const Neighborhoods list(cfg, cutoff + skin_);
        pairs_.clear();
        reference_cell_ = cfg.lattice;
        invertible_ = std::abs(cfg.lattice.det()) > 1e-10;
        if (invertible_) inverse_cell_ = cfg.lattice.inverse();
        reference_positions_.resize(cfg.size());
        offsets_.resize(cfg.size());
        for (int i = 0; i < list.size(); ++i) {
            reference_positions_[i] = cfg.pos(i);
            for (int k = 0; k < list[i].count; ++k) {
                pairs_.push_back({i, list[i].inds[k], list[i].vecs[k]});
                if (list[i].vecs[k].NormSq() < cutoff_squared)
                    visit(i, list[i].inds[k], list[i].vecs[k], list[i].dists[k]);
            }
        }
        cutoff_ = cutoff;
        return false;
    }
};
}
