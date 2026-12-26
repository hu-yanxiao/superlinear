// Link as for native_tests/directional_prediction.cpp. Supply a directional
// Effect or Adaptive model and a configuration with at least one bond between two atoms.
#include "../dev_src/mtpr.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static void configure(const std::string& mode) {
    for (auto flag: {"SUS2_SL_CROSS_TRAIN", "SUS2_SL_STEP_RADIAL_CACHE",
                    "SUS2_SL_CROSS_BATCH", "SUS2_SL_DIRECTIONAL_REFERENCE", "SUS2_SL_DIRECTIONAL_DENSE",
                    "SUS2_SL_CROSS_PAIR_CACHE_MB", "SUS2_SL_STEP_RADIAL_CACHE_MB"})
        unsetenv(flag);
    if (mode=="off") setenv("SUS2_SL_DIRECTIONAL_DENSE","0",1);
    if (mode=="unpaired") setenv("SUS2_SL_CROSS_PAIR_CACHE_MB","0",1);
    else if (mode=="stream") setenv("SUS2_SL_CROSS_BATCH","0",1);
    else if (mode=="replay") setenv("SUS2_SL_STEP_RADIAL_CACHE","0",1);
    else if (mode=="partial") setenv("SUS2_SL_STEP_RADIAL_CACHE_MB","1",1);
    else if (mode!="default") setenv("SUS2_SL_CROSS_TRAIN",mode.c_str(),1);
}

static std::vector<double> predict(MLMTPR& model,Configuration c,const Neighborhoods& nb) {
    model.CalcEFS(c,nb);
    std::vector<double> values{c.energy};
    values.insert(values.end(),c.cal_se.begin(),c.cal_se.end());
    values.insert(values.end(),c.cal_se0.begin(),c.cal_se0.end());
    for (int i=0;i<c.size();++i) for (int a=0;a<3;++a) values.push_back(c.force(i,a));
    for (int a=0;a<3;++a) for (int b=0;b<3;++b) values.push_back(c.stresses[a][b]);
    return values;
}

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    MLMTPR model(argv[1]);
    Configuration cfg;
    std::ifstream in(argv[2]);
    const bool cross=model.DirectionalChannelsCross();
    if (!cfg.Load(in) || (!cross && !model.DirectionalGateLMax())) return 2;
    std::vector<double> energy(cfg.size());
    std::vector<Vector3> force(cfg.size());
    Matrix3 stress;
    for (int i=0; i<cfg.size(); ++i) {
        energy[i]=std::sin(i+.2);
        for (int a=0; a<3; ++a) force[i][a]=std::cos(3.*i+a+.3);
    }
    for (int a=0; a<3; ++a) for (int b=0; b<3; ++b)
        stress[a][b]=std::sin(.9*a+.2*b);
    double worst=0.,prediction_error=0.;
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
        configure("default");
        setenv("SUS2_SL_DIRECTIONAL_REFERENCE","1",1);
        const auto result=predict(model,cfg,nb);
        for (auto mode : {"default","unpaired","stream","replay","partial"}) {
            if (!cross && std::string(mode)!="default") continue;
            configure(mode);
            const auto v=predict(model,cfg,nb);
            if (result.size()!=v.size()) return 5;
            for (size_t i=0;i<v.size();++i) {
                const double err=std::abs(v[i]-result[i])/(1.+std::abs(result[i]));
                if (!std::isfinite(err) || err>1.e-10) {
                    std::cerr<<"prediction "<<mode<<" case "<<variant<<" component "<<i<<" err "<<err<<'\n';
                    return 6;
                }
                prediction_error=std::max(prediction_error,err);
            }
        }
        for (bool mixed : {false,true}) {
            std::vector<double> ref(model.CoeffCount());
            for (auto mode : {"off","dense","pair","both","analytic","unpaired","stream","replay","partial","default"}) {
                if (!cross && std::string(mode)!="off" && std::string(mode)!="default") continue;
                configure(mode);
                Array1D grad(model.CoeffCount());
                std::fill(&grad[0],&grad[0]+model.CoeffCount(),.002);
                if (mixed) model.AccumulateEFSCombinationGrad(cfg,energy,force,stress,grad,nb);
                else model.AccumulateEnergyCombinationGrad(cfg,energy,grad,nb);
                for (int i=0; i<model.CoeffCount(); ++i) {
                    if (std::string(mode)=="off") ref[i]=grad[i];
                    const double err=std::abs(ref[i]-grad[i])/(1.+std::abs(ref[i]));
                    if (!std::isfinite(err) || err>1.e-10) {
                        std::cerr<<"gradient "<<mode<<" case "<<variant<<" mixed "<<mixed<<" parameter "<<i<<" err "<<err<<'\n';
                        return 4;
                    }
                    worst=std::max(worst,err);
                }
            }
        }
    }
    std::cout << "paired E/F/V gradient max_scaled=" << worst
              << " prediction_max_scaled=" << prediction_error << std::endl;
}
