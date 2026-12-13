#ifndef SUS2_SL_DIRECTIONAL_SUBSPACE_H
#define SUS2_SL_DIRECTIONAL_SUBSPACE_H

#include "../src/mlp/directional_options.h"
#include <cmath>
#include <limits>
#include <vector>

namespace sus2 {
namespace directional {

// Act only on the optimizer vector. x is always the physical, dense layout
// used by native, PyTorch and MD. A T-only block has map Q=(1,...,1)^T.
// An A-only block has J-1 orthonormal Helmert columns. All other retained
// columns use the existing one-to-one trainer coordinates.
class Subspace {
    struct Diagonal {
        int first;
        int size;
        bool tied;
        int width() const { return tied ? 1 : size - 1; }
        // Restore the exact constraint after a centered step or a random
        // perturbation. Small residuals matter when large entries cancel.
        void Complete(double* x, int stride) const {
            if (tied) {
                for (int m = 1; m < size; ++m) x[m * stride] = x[0];
            } else {
                double sum = 0.;
                for (int m = 0; m < size - 1; ++m) sum += x[m * stride];
                x[(size - 1) * stride] = -sum;
            }
        }
        double q(int m, int k) const {
            if (tied) return 1.;
            if (m > k + 1) return 0.;
            const double f = 1. / std::sqrt(double((k + 1) * (k + 2)));
            return m == k + 1 ? -(k + 1) * f : f;
        }
    };
    enum Mode : unsigned char { zero, kept, dependent };
    int start_ = 0, count_ = 0, g_ = 0, row_ = 0, width_ = 0;
    std::vector<Mode> mode_;
    std::vector<Diagonal> diagonals_;

    template <typename Action>
    void Visit(const Action& f) const {
        if (diagonals_.empty()) return;
        for (int row = start_; row < start_ + count_; row += row_)
            for (const auto& d : diagonals_)
                for (int g = 0; g < g_; ++g)
                    f(d, row + d.first * g_ + g);
    }

public:
    Subspace() = default;

    template <typename Model>
    Subspace(const Model& model, const std::string& terms) {
        if (terms.empty()) return;
        if (!model.EffectUsesMixBasis() || model.AdaptiveUsesMixBasis())
            throw std::invalid_argument("Directional selection requires Effect mix-basis");
        const int s = model.DirectionalGateLMax();
        CheckWidth(terms, s);
        const auto use = [&](char key) { return terms.find(key) != std::string::npos; };
        if ((use('T') && !model.DirectionalGateTransverse()) ||
            (use('A') && !model.DirectionalGateAzimuth()) ||
            (use('X') && !model.DirectionalGateCross()) ||
            (use('P') && !model.DirectionalGateJoint()))
            throw std::invalid_argument("Requested directional terms exceed the saved layout. Upgrade a copy before training");
        g_ = model.TwoLayerGateKRank();
        start_ = model.DirectionalGateWeightOffset();
        count_ = model.DirectionalGateWeightCount();
        mode_.assign(s, use('D') ? kept : zero);
        if (model.DirectionalGateTransverse()) {
            for (int j = 1; j <= s; ++j) {
                const int n = model.DirectionalGateAzimuth() ? j : 1;
                const int k = (use('T') ? 1 : 0) + (use('A') ? n - 1 : 0);
                if (k > 0 && k < n)
                    diagonals_.push_back({static_cast<int>(mode_.size()), n, use('T')});
                mode_.insert(mode_.end(), k, kept);
                mode_.insert(mode_.end(), n - k, k ? dependent : zero);
            }
        }
        if (model.DirectionalGateCross())
            mode_.insert(mode_.end(), s * (s * s - 1) / 6, use('X') ? kept : zero);
        if (model.DirectionalGateJoint())
            mode_.insert(mode_.end(), s * (s + 1) / 2, use('P') ? kept : zero);
        row_ = int(mode_.size()) * g_;
        width_ = int(std::count(mode_.begin(), mode_.end(), kept)) * g_;
        if (row_ <= 0 || width_ <= 0 || count_ <= 0 || count_ % row_ || start_ < 0)
            throw std::invalid_argument("Inconsistent directional gate layout");
    }

    int Width() const { return width_; }
    int Active() const { return row_ ? (count_ / row_) * width_ : 0; }
    int Removed() const { return count_ - Active(); }

    void Validate(const std::vector<double>& x) const {
        if (!count_) return;
        if (std::size_t(start_ + count_) > x.size())
            throw std::invalid_argument("Missing physical directional bank");
        for (int i = 0; i < count_; ++i) {
            const double v = x[start_ + i];
            if (!std::isfinite(v) || (mode_[(i % row_) / g_] == zero && v != 0.))
                throw std::invalid_argument("Selection would discard nonzero or invalid directional coefficients");
        }
        Visit([&](const Diagonal& d, int first) {
            double sum = 0., norm = 0.;
            for (int m = 0; m < d.size; ++m) {
                const double v = x[first + m * g_];
                if (d.tied && v != x[first])
                    throw std::invalid_argument("T without A requires tied coefficients at every J and g");
                sum += v;
                norm += std::abs(v);
            }
            if (!d.tied && std::abs(sum) > 16. * std::numeric_limits<double>::epsilon() * norm)
                throw std::invalid_argument("A without T requires zero-sum coefficients at every J and g");
        });
    }

    void Restrict(std::vector<int>& indices) const {
        if (!Removed()) return;
        const auto size = indices.size();
        indices.erase(std::remove_if(indices.begin(), indices.end(), [&](int i) {
            const int r = i - start_;
            return r >= 0 && r < count_ && mode_[(r % row_) / g_] != kept;
        }), indices.end());
        const auto present = std::count_if(indices.begin(), indices.end(), [&](int i) {
            return i >= start_ && i < start_ + count_;
        });
        if (size - indices.size() != static_cast<std::size_t>(Removed()) || present != Active())
            throw std::invalid_argument("The requested directional subspace is missing optimizer coordinates");
    }

    // Centered z = diag(scale) Q^+ (x - ref), with Q^+ the left inverse.
    void Pack(const double* x, const std::vector<int>& active, const std::vector<double>& ref,
              const std::vector<double>& scale, double* z) const {
        Visit([&](const Diagonal& d, int first) {
            for (int k = 0; k < d.width(); ++k) {
                const int h = first + k * g_;
                double v = 0.;
                for (int m = 0; m < d.size; ++m) {
                    const int i = first + m * g_;
                    v += d.q(m, k) * (x[i] - ref[i]);
                }
                z[active[h]] = scale[h] * (d.tied ? v / d.size : v);
            }
        });
    }

    void Unpack(const double* z, const std::vector<int>& active, const std::vector<double>& ref,
                const std::vector<double>& scale, double* x) const {
        Visit([&](const Diagonal& d, int first) {
            for (int m = 0; m < d.width(); ++m) {
                const int i = first + m * g_;
                double v = ref[i];
                for (int k = 0; k < d.width(); ++k) {
                    const int h = first + k * g_;
                    v += d.q(m, k) * (z[active[h]] / scale[h]);
                }
                x[i] = v;
            }
            d.Complete(x + first, g_);
        });
    }

    // Dual map Q^T. In particular a tied coefficient receives SUM, not mean.
    void Pullback(const double* grad, const std::vector<int>& active,
                  const std::vector<double>& scale, double* out) const {
        Visit([&](const Diagonal& d, int first) {
            for (int k = 0; k < d.width(); ++k) {
                const int h = first + k * g_;
                double v = 0.;
                for (int m = 0; m < d.size; ++m)
                    v += d.q(m, k) * grad[first + m * g_];
                out[active[h]] = v / scale[h];
            }
        });
    }

    // External physical-coordinate perturbations touch only active slots.
    // Project the affected diagonal, keeping every disabled block at zero.
    void ProjectPerturbation(double* x) const {
        Visit([&](const Diagonal& d, int first) {
            double mean = 0.;
            for (int m = 0; m < d.size; ++m) mean += x[first + m * g_] / d.size;
            for (int m = 0; m < d.width(); ++m) {
                double& v = x[first + m * g_];
                v = d.tied ? mean : v - mean;
            }
            d.Complete(x + first, g_);
        });
    }
};
} // namespace directional
} // namespace sus2
#endif
