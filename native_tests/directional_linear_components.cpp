// Check the linear warmup without an optimizer. Use a small seeded model:
// the independent directional reference replays each readout column.
#include "../dev_src/mtpr.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

static std::vector<double> columns(MLMTPR& m, Configuration cfg,
                                   const Neighborhoods& nb, int mask, bool fixed)
{
    const bool force = mask & 1, stress = mask & 2;
    m.CalcEFSComponents(cfg, nb, force, stress, fixed);
    const int count = m.LinearEquationCount();
    std::vector<double> out(m.energy_cmpnts, m.energy_cmpnts + count);
    for (int c = 0; c < count; ++c) {
        if (force)
            for (int i = 0; i < cfg.size(); ++i)
                for (int a = 0; a < 3; ++a)
                    out.push_back(m.forces_cmpnts(i,c,a));
        if (stress)
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    out.push_back(m.stress_cmpnts[c][a][b]);
    }
    return out;
}

int main(int argc, char** argv)
{
    // --fresh checks the batched matrix gate on the zero-update limit of
    // ordinary, directional and WBN/WBN-Cross models, including J=0.
    const bool fresh = argc == 4 && std::string(argv[3]) == "--fresh";
    if (argc != 3 && !fresh) return 1;
    MLMTPR m(argv[1]);
    Configuration cfg;
    std::ifstream input(argv[2]);
    if (!cfg.Load(input) || (!fresh && !m.DirectionalGateLMax())) return 2;
    Neighborhoods nb(cfg, m.CutOff());
    unsetenv("SUS2_SL_DIRECTIONAL_REFERENCE");
    if (fresh) {
        if (m.DirectionalGateLMax())
            std::fill_n(m.Coeff()+m.DirectionalGateWeightOffset(), m.DirectionalGateWeightCount(), 0.);
        if (m.AttentionLayout().count())
            std::fill_n(m.Coeff()+m.AttentionWeightOffset(), m.AttentionLayout().count(), 0.);
        if (m.NeedsDirectionalLinearComponents()) return 10;
    } else {
        const int begin = m.DirectionalGateWeightOffset(), n = m.DirectionalGateWeightCount();
        if (!m.NeedsDirectionalLinearComponents() || n < 1) return 3;
        std::fill_n(m.Coeff() + begin, n, -0.0);
        if (m.NeedsDirectionalLinearComponents()) return 4;
        // Reuse the same model across optimizer writes. No tolerance or stale flag.
        for (int row : {0, n/2, n-1}) {
            m.Coeff()[begin+row] = std::numeric_limits<double>::denorm_min();
            if (!m.NeedsDirectionalLinearComponents()) return 5;
            m.Coeff()[begin+row] = 0.0;
        }
    }
    const auto coefficients = m.regression_coeffs;
    double worst = 0;
    for (int mask = 0; mask < 4; ++mask) for (bool fixed : {false,true}) {
        if (fresh) setenv("SUS2_SL_LINEAR_GATE_BATCH","0",1);
        else {
            setenv("SUS2_SL_DIRECTIONAL_REFERENCE","1",1);
            if (!m.NeedsDirectionalLinearComponents()) return 6;
        }
        const auto ref = columns(m,cfg,nb,mask,fixed);
        unsetenv("SUS2_SL_LINEAR_GATE_BATCH");
        unsetenv("SUS2_SL_DIRECTIONAL_REFERENCE");
        if (m.NeedsDirectionalLinearComponents()) return 7;
        const auto actual = columns(m,cfg,nb,mask,fixed);
        if (ref.size() != actual.size() || m.regression_coeffs != coefficients) return 8;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double error = std::abs(actual[i]-ref[i]) / (1 + std::abs(ref[i]));
            if (!std::isfinite(error) || error > 2e-10) {
                std::cerr << "mask=" << mask << " fixed=" << fixed << " index=" << i
                          << " expected=" << ref[i] << " actual=" << actual[i] << '\n';
                return 9;
            }
            worst = std::max(worst,error);
        }
    }
    std::cout << "linear components max_scaled=" << worst << '\n';
    return 0;
}
