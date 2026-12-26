// Build against the same developer objects as directional_pair_training.cpp.
// Pass a scalar Effect stream (including plain WBN) or a directional cross model.
// Compare the fused gate penalty with the standalone oracle, then exercise
// the line-search prediction cache and the full regularized objective.
#include "../dev_src/mtpr_trainer.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
struct Probe : MTPR_trainer {
    Probe(MLMTPR& m, bool mixed) : MTPR_trainer(&m,1.,mixed?.5:0.,mixed?.4:0.,0.,0.) {
        std_scaling=stdd_scaling=0.;
        scalar_head_l2_regularization=gate_scalar_l2_regularization=
            gate_mix_l2_regularization=gate_full_l2_regularization=0.;
        gate_x_l2_regularization=.37;
        radial_smooth_regularization=.071;
        radial_smooth_grid=7;
    }
    using NonLinearRegression::loss_;
    using NonLinearRegression::loss_grad_;
};

struct Error {
    double worst=0.;
    void compare(double actual, double expected) {
        const double err=std::abs(actual-expected)/(1.+std::abs(expected));
        if (!std::isfinite(err) || err>1.e-10) {
            std::cerr<<"Mismatch "<<actual<<" vs "<<expected<<" scaled "<<err<<'\n';
            std::exit(20);
        }
        worst=std::max(worst,err);
    }
    void compare(const Array1D& actual, const Array1D& expected) {
        if (actual.size()!=expected.size()) std::exit(21);
        for (size_t i=0;i<expected.size();++i) compare(actual[i],expected[i]);
    }
};
void select(bool fast) {
    setenv("SUS2_SL_GATE_X_FUSION",fast?"1":"0",1);
    setenv("SUS2_SL_SMOOTH_REUSE",fast?"1":"0",1);
}
}

int main(int argc, char** argv) {
    if (argc!=3) return 1;
    for (auto key: {"SUS2_SL_DIRECTIONAL_REFERENCE","SUS2_SL_CROSS_TRAIN",
                    "SUS2_SL_STEP_RADIAL_CACHE","SUS2_SL_CROSS_BATCH","SUS2_SL_CROSS_PAIR_CACHE_MB"})
        unsetenv(key);
    MLMTPR m(argv[1]);
    Configuration cfg;
    std::ifstream in(argv[2]);
    if (!cfg.Load(in) || (m.DirectionalGateLMax() && !m.DirectionalChannelsCross()) || cfg.size()<2) return 2;
    const int n=m.CoeffCount();
    Error gate,smooth,fit;
    std::vector<double> zero(cfg.size(),0.);
    for (int variant=0;variant<5;++variant) {
        Neighborhoods nb(cfg,m.CutOff());
        if (variant==1 && nb[0].count) --nb[0].count;
        if (variant==2) {
            setenv("SUS2_SL_CROSS_BATCH","0",1);
            setenv("SUS2_SL_CROSS_PAIR_CACHE_MB","0",1);
        }
        if (variant==3) for (int i=0;i<nb.size();++i) nb[i].count=0;
        if (variant==4) {
            // Unequal incoming/outgoing multiplicities with periodic images.
            for (int i=1;i<nb.size();++i) nb[i].count/=2;
            unsetenv("SUS2_SL_CROSS_BATCH");
            unsetenv("SUS2_SL_CROSS_PAIR_CACHE_MB");
        }
        Array1D reference(n,.017);
        double expected=.211;
        m.AddTwoLayerGateX2Penalty(cfg,nb,.37,expected,&reference);
        select(true);
        for (int op=0;op<3;++op) {
            double loss=.211;
            Array1D dx(n,.017);
            Configuration pred=cfg;
            if (!m.TryDirectionalGateFit(pred,&nb,op==1,.37,loss,
                    op==2?&dx:nullptr,op==2?&zero:nullptr)) return 3;
            gate.compare(loss,expected);
            if (op==2) gate.compare(dx,reference);
        }
    }
    unsetenv("SUS2_SL_CROSS_BATCH");
    unsetenv("SUS2_SL_CROSS_PAIR_CACHE_MB");
    for (int count:{1,7,32}) for (bool grad: {false,true}) {
        // Include zero starts so that the rounding of a large initial
        // accumulator cannot hide small changes in the added terms.
        const double start=count==1?.27:0.;
        double ref=start,value=start;
        Array1D a(n,start),b(n,start);
        select(false);
        m.AddRadialSmoothnessPenalty(.7,count,ref,grad?&a:nullptr);
        select(true);
        m.AddRadialSmoothnessPenalty(.7,count,value,grad?&b:nullptr);
        if (!(ref>start)) return 4;
        if (grad && std::all_of(a.begin(),a.end(),[&](double x){return x==start;})) return 5;
        smooth.compare(value,ref);
        smooth.compare(b,a);
    }
    std::vector<Configuration> data(2,cfg);
    data[1].pos(0)[1]+=.002;
    std::vector<Neighborhoods> env;
    env.reserve(data.size());
    for (auto& c:data) env.emplace_back(c,m.CutOff());
    for (bool mixed:{false,true}) {
        Probe t(m,mixed);
        select(false);
        t.CalcObjectiveFunctionGrad(data,&env);
        const auto ref=t.loss_grad_;
        const double loss=t.loss_;
        fit.compare(t.ObjectiveFunction(data,nullptr),loss);
        select(true);
        fit.compare(t.ObjectiveFunctionAndCachePredictions(data,&env),loss);
        t.CalcObjectiveFunctionGradFromCachedPredictions(data,&env);
        fit.compare(t.loss_,loss);
        fit.compare(t.loss_grad_,ref);
        t.CalcObjectiveFunctionGrad(data,nullptr);
        fit.compare(t.loss_,loss);
        fit.compare(t.loss_grad_,ref);
        fit.compare(t.ObjectiveFunction(data,nullptr),loss);
    }
    std::cout<<"gate_max_scaled="<<gate.worst<<" smooth_max_scaled="<<smooth.worst
             <<" fit_max_scaled="<<fit.worst<<'\n';
}
