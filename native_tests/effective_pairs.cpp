// Link against the same objects as mlp-sus2, omitting mlp.cpp.o.
// Pass a potential, a CFG with one or more frames and optionally repetitions.
#include "dev_src/mtpr.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
double max_error = 0.;
void check(double a, double b, const char* label) {
    const double e = std::abs(a-b);
    if (!(e < 5e-10*(1. + std::abs(b)))) {
        std::cerr << label << ' ' << std::setprecision(17) << a << ' ' << b << '\n';
        throw std::runtime_error("effective-pair mismatch");
    }
    max_error = std::max(max_error, e);
}

template<typename F> double milliseconds(int repeats, F f) {
    auto start = std::chrono::steady_clock::now();
    for (int i=0; i<repeats; ++i) f();
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now()-start).count()/repeats;
}

void verify(MLMTPR& model, Configuration& cfg, int repeats) {
    const Neighborhoods nb(cfg, model.CutOff());
    model.CalcEFS(cfg, nb);
    const double ref = cfg.energy;
    const auto initial = cfg.cal_se;
    std::vector<Vector3> forces;
    for (int i=0; i<cfg.size(); ++i) forces.push_back(cfg.force(i));
    const auto ep = model.CalcEffectivePairs(cfg);
    check(ep.energy, ref, "total vs EFS");
    check(cfg.energy, ref, "input energy");
    const auto learned = model.CalcEffectivePairs(cfg, nb, false);
    check(learned.zbl_energy, 0., "disabled ZBL");
    check(learned.energy + ep.zbl_energy, ref, "learned energy");
    auto sites = ep.one_body;
    std::set<std::array<int,5>> seen;
    double total = 0., z = 0.;
    for (double w:sites) total += w;
    for (const auto& p:ep.pairs) {
        const auto& s=p.shift;
        if (p.i>p.j || (p.i==p.j && s<=std::array<int,3>{{0,0,0}}) ||
            !seen.insert(std::array<int,5>{{p.i,p.j,s[0],s[1],s[2]}}).second)
            throw std::runtime_error("invalid or duplicate pair");
        Vector3 d=cfg.pos(p.j)-cfg.pos(p.i);
        for (int a=0; a<3; ++a) for (int b=0; b<3; ++b)
            d[b]+=s[a]*cfg.lattice[a][b];
        check((p.displacement-d).Norm(), 0., "translation");
        check(d.Norm(), p.distance, "distance");
        total+=p.total();
        z+=p.zbl;
        sites[p.i]+=p.from_i+.5*p.zbl;
        sites[p.j]+=p.from_j+.5*p.zbl;
    }
    check(z, ep.zbl_energy, "ZBL");
    check(total, ref, "reconstruction");
    for (int i=0; i<cfg.size(); ++i) {
        check(sites[i], ep.site_energies[i], "site");
        check(cfg.cal_se[i], initial[i], "input site");
        check((cfg.force(i)-forces[i]).Norm(), 0., "input force");
    }
    model.SetZBLEvaluationEnabled(false);
    model.CalcEnergyAndSiteEnergies(cfg,nb);
    check(cfg.energy, learned.energy, "energy-only");
    for (int i=0; i<cfg.size(); ++i)
        check(learned.site_energies[i], cfg.cal_se[i], "native site");
    model.SetZBLEvaluationEnabled(true);
    model.CalcEFS(cfg, nb);
    check(cfg.energy,ref,"EFS after analysis");
    for (int i=0; i<cfg.size(); ++i) for (int b=0; b<3; ++b)
        check(cfg.force(i)[b], forces[i][b], "force after analysis");
    std::cout << "atoms " << cfg.size() << " pairs " << ep.pairs.size()
              << " max_error " << max_error;
    if (repeats>0) {
        const double t=milliseconds(repeats,[&]{model.CalcEffectivePairs(cfg,nb,true);});
        const double e=milliseconds(repeats,[&]{model.CalcEnergyAndSiteEnergies(cfg,nb);});
        const double f=milliseconds(repeats,[&]{model.CalcEFS(cfg,nb);});
        std::cout << " pairs_ms " << t << " energy_ms " << e << " efs_ms " << f;
    }
    std::cout << '\n';
}
}

int main(int argc,char** argv) {
    if (argc<3 || argc>4) return 2;
    MLMTPR model(argv[1]);
    std::ifstream input(argv[2]);
    Configuration cfg;
    int count=0;
    while (cfg.Load(input)) {
        verify(model,cfg,argc==4 ? std::atoi(argv[3]) : 0);
        ++count;
    }
    return count ? 0 : 3;
}
