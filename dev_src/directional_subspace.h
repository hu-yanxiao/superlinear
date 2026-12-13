#ifndef SUS2_SL_DIRECTIONAL_SUBSPACE_H
#define SUS2_SL_DIRECTIONAL_SUBSPACE_H

#include "../src/mlp/directional_options.h"
#include "sus2_sl_azimuth.h"
#include <cmath>
#include <limits>
#include <vector>

namespace sus2 {
namespace directional {

// One positive pair. Physical coefficients are ordered by unsigned m,
// with m=0 in the axial bank and m>0 in the original resolved bank.
// The short columns use lambda=h-j+2*k. Prepare once, never per edge.
struct CoupledBlock {
    int size, width, slot[5];
    double matrix[5][5];

    // Racah's sum for CG(j,m; h,-m | lambda,0). Group factorials
    // into binomials so the alternating sum (including zeros) is exact.
    static double coefficient(int j, int h, int l, int m) {
        const auto factorial = [](int n) {
            double v = 1.;
            for (int i = 2; i <= n; ++i) v *= i;
            return v;
        };
        const auto choose = [](int n, int k) {
            if (k < 0 || k > n) return 0;
            int v = 1;
            for (int i = 1; i <= k; ++i) v = v * (n+1-i) / i;
            return v;
        };
        const int a = j+h-l, b = j-h+l, c = h-j+l;
        int sum = 0;
        for (int k = 0; k <= a; ++k)
            sum += (k%2 ? -1 : 1) * choose(a,k) * choose(b,j-m-k) * choose(c,h-m-k);
        const double norm = (2*l+1) * factorial(j+m) * factorial(j-m)
            * factorial(h+m) * factorial(h-m) * factorial(l) * factorial(l)
            / (factorial(j+h+l+1) * factorial(a) * factorial(b) * factorial(c));
        return (m && (h+m)%2 ? -sum : sum) * std::sqrt(norm);
    }

    CoupledBlock(int s, int j, int h, int cap)
        : size(j+1), width(1 + (std::min(cap,j+h)-(h-j))/2), slot{}, matrix{} {
        slot[0] = sus2_azimuth::first_polar(s,j,h);
        const int first = j == h ? s + j*(j-1)/2 : sus2_azimuth::first_cross(s,j,h);
        for (int m = 1; m <= j; ++m) slot[m] = first + m-1;
        for (int m = 0; m <= j; ++m)
            for (int k = 0; k < width; ++k)
                matrix[m][k] = coefficient(j,h,h-j+2*k,m);
    }

    // Left inverse M^T diag(1,2,...). The optimizer's dual map instead
    // uses M^T without multiplicities. Each real m>0 slot already
    // accumulates the contributions from both real harmonics.
    void reduce(const double* physical, double* reduced, bool inverse) const {
        for (int k = 0; k < width; ++k) {
            double v = 0.;
            for (int m = 0; m < size; ++m)
                v += matrix[m][k] * physical[m] * (inverse && m ? 2. : 1.);
            reduced[k] = v;
        }
    }
    double expand(const double* reduced, int m) const {
        double v = 0.;
        for (int k = 0; k < width; ++k) v += matrix[m][k] * reduced[k];
        return v;
    }
};

// Act only on the optimizer vector. x is always the physical, dense layout
// used by native, PyTorch and MD. A T-only block has map Q=(1,...,1)^T.
// An A-only block has J-1 orthonormal Helmert columns. All other retained
// old columns use the existing one-to-one trainer coordinates.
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

    std::vector<CoupledBlock> pairs_;
    std::vector<int> ordered_; // optimizer slots, D then (j,h,lambda), g fastest

    void BuildLimits(const Limits& limits) {
        const int s = limits.order();
        mode_.assign(sus2_azimuth::blocks(s,true,true), zero);
        for (int h = 1; h <= limits.one_sided(); ++h) {
            mode_[h-1] = kept;
            ordered_.push_back(h-1);
        }
        for (int j = 1; j <= limits.smaller(); ++j)
            for (int h = j; h <= s && h-j <= limits.lambda; ++h) {
                pairs_.emplace_back(s,j,h,limits.lambda);
                const auto& d = pairs_.back();
                // Use the first width physical indices only as unique handles
                // into the optimizer vector. Every m receives the full map.
                for (int m = 0; m < d.size; ++m) {
                    mode_[d.slot[m]] = m < d.width ? kept : dependent;
                    if (m < d.width) ordered_.push_back(d.slot[m]);
                }
            }
    }

    template <typename Action>
    void VisitPairs(const Action& f) const {
        if (pairs_.empty()) return;
        for (int row = start_; row < start_ + count_; row += row_)
            for (const auto& d : pairs_) {
                int index[5];
                for (int m = 0; m < d.size; ++m) index[m] = row + d.slot[m]*g_;
                for (int g = 0; g < g_; ++g) {
                    f(d,index);
                    for (int m = 0; m < d.size; ++m) ++index[m];
                }
            }
    }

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
        if (model.DirectionalChannelsCross()) {
            if (terms != model.DirectionalGateLimits())
                throw std::invalid_argument("Cannot reinterpret the stored cross-channel coupling limits");
            // The physical and optimizer coordinates are identical in 1.24.
            row_ = width_ = model.DirectionalChannelWidth();
            if (row_ <= 0 || count_ <= 0 || count_ % row_ || start_ < 0)
                throw std::invalid_argument("Inconsistent cross-channel gate layout");
            mode_.assign(1,kept);
            g_ = row_;
            return;
        }
        if (UsesLimits(terms)) {
            if (!model.DirectionalGateJoint())
                throw std::invalid_argument("--directional-limits requires a joint Effect 1.22.0 model. Upgrade a copy before training");
            const auto limits = Limits::Parse(terms);
            limits.CheckModel(model.L-1); // native L counts channels including l=0
            BuildLimits(limits);
        } else {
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
        }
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
        VisitPairs([&](const CoupledBlock& d, const int* i) {
            if (d.width == d.size) return;
            // Relative tolerance per physical row, pair and g only. An
            // entirely omitted block must be exactly zero (checked above).
            double norm = 0., v[5], z[5];
            for (int m = 0; m < d.size; ++m) norm = std::max(norm, std::abs(x[i[m]]));
            if (norm == 0.) return;
            for (int m = 0; m < d.size; ++m) v[m] = x[i[m]] / norm;
            d.reduce(v,z,true);
            for (int m = 0; m < d.size; ++m)
                if (std::abs(d.expand(z,m) - v[m]) > 64.*std::numeric_limits<double>::epsilon())
                    throw std::invalid_argument("Saved directional coefficients exceed the requested lambda subspace");
        });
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
        if (!ordered_.empty()) {
            // The native physical bank is contiguous in BuildActiveCoeffIndices.
            auto begin = std::find(indices.begin(), indices.end(), start_);
            if (indices.end()-begin < count_)
                throw std::invalid_argument("Missing directional optimizer bank");
            for (int n = 0; n < count_; ++n)
                if (begin[n] != start_+n) throw std::invalid_argument("Incomplete directional optimizer bank");
            auto out = begin;
            for (int row = start_; row < start_+count_; row += row_)
                for (int block : ordered_)
                    for (int g = 0; g < g_; ++g)
                        *out++ = row + block*g_ + g;
            indices.erase(out, begin+count_);
            return;
        }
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
        VisitPairs([&](const CoupledBlock& d, const int* i) {
            double v[5], u[5];
            for (int m = 0; m < d.size; ++m) v[m] = x[i[m]] - ref[i[m]];
            d.reduce(v,u,true);
            for (int k = 0; k < d.width; ++k) z[active[i[k]]] = u[k] * scale[i[k]];
        });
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
        VisitPairs([&](const CoupledBlock& d, const int* i) {
            // Add the centered step before expansion. Near cancellation
            // in physical space can leave an out-of-subspace remainder.
            double v[5], u[5];
            for (int m = 0; m < d.size; ++m) v[m] = ref[i[m]];
            d.reduce(v,u,true);
            for (int k = 0; k < d.width; ++k) u[k] += z[active[i[k]]] / scale[i[k]];
            for (int m = 0; m < d.size; ++m) x[i[m]] = d.expand(u,m);
        });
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
        VisitPairs([&](const CoupledBlock& d, const int* i) {
            double v[5], u[5];
            for (int m = 0; m < d.size; ++m) v[m] = grad[i[m]];
            d.reduce(v,u,false);
            for (int k = 0; k < d.width; ++k) out[active[i[k]]] = u[k] / scale[i[k]];
        });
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
        VisitPairs([&](const CoupledBlock& d, const int* i) {
            if (d.width == d.size) return;
            double v[5], u[5];
            for (int m = 0; m < d.size; ++m) v[m] = x[i[m]];
            d.reduce(v,u,true);
            for (int m = 0; m < d.size; ++m) x[i[m]] = d.expand(u,m);
        });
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
