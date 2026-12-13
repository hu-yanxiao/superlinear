// Compile with c++ -std=c++11 native_tests/directional_subspace.cpp.
// The basis, the adjoint identity, and the constrained coordinate map do
// not require a trained potential or any MLIP numerical infrastructure.
#include "../dev_src/directional_subspace.h"

#include <cassert>
#include <iostream>
#include <numeric>
#include <random>

struct Layout {
    int s, g, rows;
    static const int L = 5; // native L includes l=0
    int TwoLayerGateKRank() const { return g; }
    bool DirectionalChannelsCross() const { return false; }
    int DirectionalChannelWidth() const { return 0; }
    std::string DirectionalGateLimits() const { return {}; }
    int DirectionalGateLMax() const { return s; }
    bool EffectUsesMixBasis() const { return true; }
    bool AdaptiveUsesMixBasis() const { return false; }
    bool DirectionalGateTransverse() const { return true; }
    bool DirectionalGateAzimuth() const { return true; }
    bool DirectionalGateCross() const { return true; }
    bool DirectionalGateJoint() const { return true; }
    int DirectionalGateWeightOffset() const {return 7;}
    int DirectionalGateWeightCount() const {
        // Sum symmetric positive frequency blocks plus the axial block.
        int n = s + s * (s + 1) / 2;
        for (int d = 1; d <= s; ++d) n += d * (d + 1) / 2;
        return n * g * rows;
    }
};

static int test(Layout model, const std::string& terms) {
    const int s = model.s;
    const int dims[] = {s, s, s * (s - 1) / 2, (s - 1) * s * (s + 1) / 6, s * (s + 1) / 2};
    int k = 0;
    std::vector<int> expected;
    if (sus2::directional::UsesLimits(terms)) {
        const auto limits = sus2::directional::Limits::Parse(terms);
        // Independent enumeration of ordered endpoints, except the constant.
        for (int h = 1; h <= limits.h && h <= limits.lambda; ++h)
            expected.push_back(h-1);
        for (int j = 1; j <= s; ++j) for (int h = j; h <= s; ++h) {
            if (!((j <= limits.j && h <= limits.h) || (h <= limits.j && j <= limits.h))) continue;
            const int first = j == h ? s+j*(j-1)/2 : sus2_azimuth::first_cross(s,j,h);
            for (int l = 0; l <= limits.lambda; ++l) {
                if ((j+h+l)%2 || l < h-j || l > h+j) continue;
                const int q = (l-h+j)/2;
                expected.push_back(q ? first+q-1 : sus2_azimuth::first_polar(s,j,h));
            }
        }
        k = int(expected.size());
    } else for (char c : terms) k += dims[std::string("DTAXP").find(c)];
    if (!k) {
        bool rejected = false;
        try { sus2::directional::Subspace plan(model, terms); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
        return 0;
    }
    const sus2::directional::Subspace plan(model, terms);
    assert(plan.Width() == k * model.g && plan.Active() == plan.Width() * model.rows);
    const int start = model.DirectionalGateWeightOffset(), end = start + model.DirectionalGateWeightCount();
    const int n = end + 5;
    std::vector<int> indices(n), active(n, -1);
    std::iota(indices.begin(), indices.end(), 0);
    plan.Restrict(indices);
    assert(indices.size() == std::size_t(n - plan.Removed()));
    const int d = int(indices.size());
    for (int i = 0; i < d; ++i) active[indices[i]] = i;
    if (!expected.empty()) {
        int q = start;
        const int row = sus2_azimuth::blocks(s,true,true) * model.g;
        for (int r = start; r < end; r += row) for (int slot : expected)
            for (int g = 0; g < model.g; ++g)
                assert(indices[q++] == r + slot*model.g + g);
        assert(indices[q] == end);
    }
    std::mt19937 random(100 * model.s + model.g);
    std::normal_distribution<double> normal;
    std::vector<double> z(d), dz(d), grad(n), scale(n), zero(n);
    for (int i = 0; i < n; ++i) {
        scale[i] = std::abs(normal(random)) + 1.;
        grad[i] = normal(random);
    }
    for (int i = 0; i < d; ++i) {
        z[i] = normal(random);
        dz[i] = normal(random);
    }
    auto unpack = [&](const std::vector<double>& a, const std::vector<double>& ref) {
        auto x = ref;
        for (int i : indices) x[i] += a[active[i]] / scale[i];
        plan.Unpack(a.data(), active, ref, scale, x.data());
        plan.Validate(x);
        return x;
    };
    const auto ref = unpack(z, zero);
    const auto x = unpack(dz, ref);
    std::vector<double> packed(d), dual(d);
    for (int i : indices) {
        packed[active[i]] = (x[i] - ref[i]) * scale[i];
        dual[active[i]] = grad[i] / scale[i];
    }
    plan.Pack(x.data(), active, ref, scale, packed.data());
    plan.Pullback(grad.data(), active, scale, dual.data());
    double left = 0., right = 0., norm = 0.;
    for (int i = 0; i < d; ++i) {
        assert(std::abs(packed[i] - dz[i]) < 1.e-13);
        left += dual[i] * dz[i];
    }
    for (int i = 0; i < n; ++i) {
        const double product = (x[i] - ref[i]) * grad[i];
        right += product;
        norm += std::abs(product);
    }
    assert(std::abs(left - right) < 1.e-13 * std::max(1., norm));
    auto shifted = x;
    for (int i : indices) shifted[i] += .2 * normal(random);
    plan.ProjectPerturbation(shifted.data());
    plan.Validate(shifted);
    return 1;
}

static void limits() {
    using namespace sus2::directional;
    for (int s = 2; s <= 4; ++s) {
        const int width[] = {0,0,64,152,302};
        const int count[] = {0,0,2560,6080,12080};
        const Limits common{s,s,s};
        assert(common.CrossWidth(4) == width[s]);
        assert(common.CrossWidth(4)*5*8 == count[s]);
    }
    int count = 0;
    for (int a = 0; a <= 4; ++a) for (int b = 1; b <= 4; ++b)
        for (int l = 0; l <= 4; ++l) {
            if (!a && !l) continue;
            const Limits limits{a,b,l};
            for (int g : {1,3,4,8})
                count += test({limits.order(),g,5}, Selection({{"directional-limits",limits.text()}}));
        }
    assert(count == 384);
    for (int j = 1; j <= 4; ++j) for (int h = j; h <= 4; ++h) {
        CoupledBlock full(4,j,h,j+h);
        for (int a = 0; a <= j; ++a) for (int b = 0; b <= j; ++b) {
            double q = 0.;
            for (int m = 0; m <= j; ++m)
                q += (m ? 2. : 1.) * full.matrix[m][a] * full.matrix[m][b];
            assert(std::abs(q - (a == b)) < 2.e-15);
        }
    }
    // Check signs, one discarded frequency, and block-local relative
    // validation even when a different pair is many orders larger.
    const CoupledBlock pair(3,1,2,3);
    assert(std::abs(pair.matrix[0][0]+std::sqrt(2./5)) < 1.e-15);
    assert(std::abs(pair.matrix[1][0]+std::sqrt(3./10)) < 1.e-15);
    assert(std::abs(pair.matrix[1][1]+std::sqrt(1./5)) < 1.e-15);
    const Layout layout{3,1,1};
    const Subspace plan(layout,"1,3,1");
    const int first = layout.DirectionalGateWeightOffset();
    std::vector<double> bank(first+layout.DirectionalGateWeightCount());
    bank[first] = 1.e20;
    auto rejected = [&]() {
        try { plan.Validate(bank); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    bank[first+1] = 1.e-250; // omitted D_2
    assert(rejected());
    bank[first+1] = 0.;
    for (int m = 0; m < 2; ++m) bank[first+pair.slot[m]] = 1.e-200 * pair.matrix[m][0];
    assert(!rejected());
    bank[first+pair.slot[1]] += 1.e-211;
    assert(rejected());
    std::cout << "coupled_subspaces=" << count << '\n';
}

int main() {
    limits();
    int tested = 0;
    for (int s = 1; s <= 4; ++s)
        for (int g : {1, 3, 4, 8})
            for (int mask = 1; mask < 32; ++mask) {
                std::string terms;
                for (int i = 0; i < 5; ++i)
                    if (mask & (1 << i)) terms += "DTAXP"[i];
                tested += test({s, g, 7}, terms);
            }
    std::cout << "active_subspaces=" << tested << " zero_width_rejected=" << 496 - tested << '\n';
}
