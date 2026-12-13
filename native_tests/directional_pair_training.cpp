// Link as for native_tests/directional_prediction.cpp. Supply an Effect
// 1.24 model and a configuration with at least one bond between two atoms.
#include "../dev_src/mtpr.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    MLMTPR model(argv[1]);
    Configuration cfg;
    std::ifstream in(argv[2]);
    if (!cfg.Load(in) || !model.DirectionalChannelsCross()) return 2;
    std::vector<double> energy(cfg.size());
    std::vector<Vector3> force(cfg.size());
    Matrix3 stress;
    for (int i=0; i<cfg.size(); ++i) {
        energy[i]=std::sin(i+.2);
        for (int a=0; a<3; ++a) force[i][a]=std::cos(3.*i+a+.3);
    }
    for (int a=0; a<3; ++a) for (int b=0; b<3; ++b)
        stress[a][b]=std::sin(.9*a+.2*b);
    double worst=0.;
    for (int variant=0; variant<5; ++variant) {
        Neighborhoods nb(cfg,model.CutOff());
        auto& t=nb[0];
        int e=0;
        while (e<t.count && t.inds[e]==0) ++e;
        if (e==t.count) return 3;
        // Incomplete neighbor lists, one-ulp mismatches and duplicated
        // images must never be deduplicated by the pair of atom indices.
        if (variant==1) --t.count;
        if (variant==2) t.vecs[e][0]=std::nextafter(t.vecs[e][0],100.);
        if (variant==3) {
            auto copy=t;
            ++t.count;
            t.inds.push_back(copy.inds[e]);
            t.dists.push_back(copy.dists[e]);
            t.types.push_back(copy.types[e]);
            t.vecs.push_back(copy.vecs[e]);
        }
        if (variant==4) t.dists[e]=std::nextafter(t.dists[e],100.);
        for (bool mixed : {false,true}) {
            std::vector<double> ref(model.CoeffCount());
            for (auto mode : {"off","dense","pair","both","default"}) {
                if (std::string(mode)=="default") unsetenv("SUS2_SL_CROSS_TRAIN");
                else setenv("SUS2_SL_CROSS_TRAIN",mode,1);
                Array1D grad(model.CoeffCount());
                std::fill(&grad[0],&grad[0]+model.CoeffCount(),.002);
                if (mixed) model.AccumulateEFSCombinationGrad(cfg,energy,force,stress,grad,nb);
                else model.AccumulateEnergyCombinationGrad(cfg,energy,grad,nb);
                for (int i=0; i<model.CoeffCount(); ++i) {
                    if (std::string(mode)=="off") ref[i]=grad[i];
                    const double err=std::abs(ref[i]-grad[i])/(1.+std::abs(ref[i]));
                    if (!std::isfinite(err) || err>1.e-10) return 4;
                    worst=std::max(worst,err);
                }
            }
        }
    }
    std::cout << "paired E/F/V gradient max_scaled=" << worst << std::endl;
}
