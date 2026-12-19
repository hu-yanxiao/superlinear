#pragma once

#include "dev_src/mtpr.h"
#include <algorithm>
#include <climits>
#include <stdexcept>
#include <vector>

// Provide an in-memory sink for the same unweighted scalar graph values as
// MLMTPR::CalcDescriptors. Never expand a species head into C sparse blocks,
// divide out a (possibly zero) head, or serialize a temporary CFG.
class DescriptorModel final : public MLMTPR {
public:
    using MLMTPR::MLMTPR;

    const std::string& outer_channel_mode() const { return outer_channel_mode_; }
    int outer_block_size() const { return outer_channel_block_size_; }

    int descriptor_width() const {
        // The CLI appends joint scalars for Adaptive/directional models and
        // optional inner scalars for the remaining two-layer layouts.
        const int tail = DirectionalGateLMax() || OuterUsesAdaptiveRadialCoefficients()
            ? JointReadoutScalarCount()
            : (TwoLayerGateReadoutEnabled() ? TwoLayerGateScalarCount() : 0);
        if (alpha_scalar_moments < 0 || tail < 0 || alpha_scalar_moments > INT_MAX - tail)
            throw std::runtime_error("invalid descriptor width");
        return alpha_scalar_moments + tail;
    }

    void descriptors(Configuration& cfg, const Neighborhoods& neighbors,
                     double* out, std::size_t length) {
        const auto width = static_cast<std::size_t>(descriptor_width());
        if (neighbors.size() != cfg.size() || length != width * cfg.size())
            throw std::invalid_argument("inconsistent descriptor dimensions");
        if (!length) return;
        if (DirectionalGateLMax()) {
            std::vector<double> values;
            DirectionalRequest request;
            request.descriptors = &values;
            EvaluateDirectionalGate(cfg, neighbors, request);
            if (values.size() != length) throw std::runtime_error("invalid directional descriptor count");
            std::copy(values.begin(), values.end(), out);
            return;
        }
        PrepareEvalCaches();
        if (OuterUsesAdaptiveRadialCoefficients()) {
            PrepareAdaptiveRadial(neighbors, false, false);
            const auto& ex = adaptive_radial_execution_;
            for (int i = 0; i < cfg.size(); ++i) {
                ForwardAdaptiveRadialSite(neighbors[i], i, nullptr);
                for (int q = 0; q < alpha_scalar_moments; ++q)
                    *out++ = ex.values[alpha_moment_mapping[q]];
                for (int q = 0; q < JointReadoutScalarCount(); ++q)
                    *out++ = ex.joint_values[joint_readout_graph_.scalar_mapping[q]];
            }
            return;
        }
        // The persistent calculator may evaluate forces again immediately,
        // including after an exception in an individual descriptor row.
        struct Restore {
            DescriptorModel& model;
            ~Restore() {
                model.active_two_layer_edge_cache_atom_index_ = -1;
                model.active_two_layer_gate_values_ = nullptr;
                model.active_two_layer_gate_adjoints_ = nullptr;
            }
        } restore{*this};
        active_two_layer_edge_cache_atom_index_ = -1;
        active_two_layer_gate_values_ = nullptr;
        active_two_layer_gate_adjoints_ = nullptr;
        const bool gated = RequiresTwoLayerGateEvaluation();
        if (gated) {
            BuildTwoLayerEdgePrimitiveCache(neighbors, false, false);
            PrepareTwoLayerGateValues(cfg, neighbors);
            active_two_layer_gate_values_ = &two_layer_gate_values_;
        }
        const int inner = TwoLayerGateReadoutEnabled() ? TwoLayerGateScalarCount() : 0;
        for (int i = 0; i < cfg.size(); ++i) {
            if (gated) active_two_layer_edge_cache_atom_index_ = i;
            CalcBasisFuncs(neighbors[i], basis_vals);
            out = std::copy_n(basis_vals + 1, alpha_scalar_moments, out);
            if (inner) {
                const auto start = static_cast<std::size_t>(i) * inner;
                if (start + inner > two_layer_gate_scalar_values_cache_.size())
                    throw std::runtime_error("invalid inner descriptor count");
                out = std::copy_n(two_layer_gate_scalar_values_cache_.data() + start, inner, out);
            }
        }
    }
};
