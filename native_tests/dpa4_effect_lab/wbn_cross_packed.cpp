// Usage: wbn_cross_packed fitted.sus2 labeled.cfg frame_limit passes
// Compare both settings in one process on prebuilt neighborhoods. No output models.
#include "dev_src/mtpr_trainer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

struct PackedObjective : MTPR_trainer {
    explicit PackedObjective(MLMTPR& m) : MTPR_trainer(&m,1.,.1,.01,0.,0.) {
        std_scaling=stdd_scaling=0.;
    }
    using NonLinearRegression::loss_;
    using NonLinearRegression::loss_grad_;
};

struct Difference {
    double absolute=0., relative=0.;
    void compare(double a,double b) {
        const double d=std::abs(a-b);
        if(!std::isfinite(d))throw std::runtime_error("Nonfinite packed result");
        absolute=std::max(absolute,d);
        relative=std::max(relative,d/(1.+std::abs(a)+std::abs(b)));
    }
};

int main(int argc,char** argv) {
    if(argc!=5)return 2;
    MLMTPR model(argv[1]);
    const int limit=std::stoi(argv[3]),passes=std::stoi(argv[4]);
    if(!model.WBNCross() || limit<1 || passes<2 || passes%2)return 3;
    const int start=model.AttentionWeightOffset(), width=model.AttentionLayout().count();
    int nz=0;
    for(int i=0;i<width;++i)nz+=model.Coeff()[start+i]!=0.;
    if(!nz)return 4;
    std::ifstream in(argv[2]);
    std::vector<Configuration> frames;
    frames.reserve(limit);
    long atoms=0;
    for(int i=0;i<limit;++i) {
        Configuration c;
        if(!c.Load(in))break;
        frames.push_back(c);
        atoms+=c.size();
    }
    if(!atoms)return 5;
    // Preserve labels for a force/virial objective on up to two frames.
    std::vector<Configuration> training(frames.begin(),frames.begin()+std::min<size_t>(2,frames.size()));
    std::vector<std::unique_ptr<Neighborhoods>> lists;
    for(auto& f:frames)lists.emplace_back(new Neighborhoods(f,model.CutOff()));
    std::cout<<std::setprecision(17);
    Difference energy,site,force,virial,grad;
    std::vector<Configuration> base;
    for(int pass=-2;pass<passes;++pass)for(int order=0;order<2;++order) {
        const int packed=(pass+2+order)%2;
        if(setenv("SUS2_SL_WBNCROSS_PACK",packed?"1":"0",1))return 6;
        const auto t=std::chrono::steady_clock::now();
        for(size_t i=0;i<frames.size();++i)model.CalcEFS(frames[i],*lists[i]);
        const double dt=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
        if(base.empty())base=frames;
        for(size_t i=0;i<frames.size();++i) {
            auto& a=base[i]; auto& b=frames[i];
            energy.compare(a.energy,b.energy);
            if(a.cal_se.size()!=size_t(a.size()) || a.cal_se.size()!=b.cal_se.size())return 7;
            for(int j=0;j<a.size();++j) {
                site.compare(a.cal_se[j],b.cal_se[j]);
                for(int k=0;k<3;++k)force.compare(a.force(j,k),b.force(j,k));
            }
            for(int j=0;j<3;++j)for(int k=0;k<3;++k)virial.compare(a.stresses[j][k],b.stresses[j][k]);
        }
        if(pass>=0)std::cout<<"PACK_TIME "<<pass<<" "<<order<<" "<<packed<<" "<<frames.size()
            <<" "<<atoms<<" "<<dt<<" "<<width<<" "<<nz<<" "<<model.alpha_scalar_moments<<'\n';
    }
    std::vector<double> expected;
    for(int packed=0;packed<2;++packed) {
        if(setenv("SUS2_SL_WBNCROSS_PACK",packed?"1":"0",1))return 8;
        PackedObjective t(model);
        t.CalcObjectiveFunctionGrad(training,nullptr);
        if(t.loss_grad_.size()!=size_t(model.CoeffCount()))return 9;
        auto g=t.loss_grad_;
        g.push_back(t.loss_);
        if(!packed)expected=g;
        for(size_t j=0;j<g.size();++j)grad.compare(expected[j],g[j]);
    }
    std::cout<<"PACK_DIFF";
    double worst=0.;
    for(auto d:{energy,site,force,virial,grad}) {
        std::cout<<" "<<d.absolute<<" "<<d.relative;
        worst=std::max(worst,d.relative);
    }
    std::cout<<std::endl;
    return worst<=5e-9 ? 0 : 10;
}
