// Prebuilt-neighborhood native E/F/W throughput. Reverse the mode order
// on alternate passes to measure both at comparable sustained CPU clocks.
#include "dev_src/mtpr.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    if (argc!=6) return 2; // wbn.sus2 wbncross.sus2 frames.cfg max_frames passes
    MLMTPR base(argv[1]), cross(argv[2]);
    if(base.AttentionLayout().mode!="wbn" || !cross.WBNCross() ||
       base.CutOff()!=cross.CutOff() || base.AttentionLayout().count()!=cross.AttentionLayout().count() ||
       base.DirectionalGateWeightCount()!=cross.DirectionalGateWeightCount() ||
       base.OuterKRank()!=cross.OuterKRank()) return 3;
    const int limit=std::stoi(argv[4]), passes=std::stoi(argv[5]);
    if(limit<=0 || passes<=0) return 4;
    std::ifstream in(argv[3]);
    std::vector<Configuration> frames;
    frames.reserve(limit);
    long atoms=0;
    for(int i=0;i<limit;++i) {
        Configuration c;
        if(!c.Load(in))break;
        atoms+=c.size();
        frames.push_back(c);
    }
    if(!atoms) return 5;
    std::vector<std::unique_ptr<Neighborhoods>> neighbors;
    for(auto& c:frames) neighbors.emplace_back(new Neighborhoods(c,base.CutOff()));
    std::cout<<std::setprecision(16);
    for(int pass=-2;pass<passes;++pass) for(int order=0;order<2;++order) {
        MLMTPR& model=((pass+2+order)%2)?cross:base;
        const auto layout=model.AttentionLayout();
        const double* weights=model.Coeff()+model.AttentionWeightOffset();
        int nz=0;
        for(int k=0;k<layout.count();++k) nz+=weights[k]!=0.;
        if(!nz)throw std::runtime_error("Benchmark requires trained or seeded nonzero weights");
        const auto start=std::chrono::steady_clock::now();
        for(size_t i=0;i<frames.size();++i)model.CalcEFS(frames[i],*neighbors[i]);
        const double dt=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        double sum=0.;
        for(auto& c:frames) {
            sum+=c.energy;
            for(int i=0;i<c.size();++i)for(int a=0;a<3;++a)sum+=std::abs(c.force(i,a));
            for(int i=0;i<3;++i)for(int j=0;j<3;++j)sum+=std::abs(c.stresses[i][j]);
        }
        if(!std::isfinite(sum) || !(dt>0.))return 6;
        if(pass>=0)std::cout<<"BENCH "<<layout.mode<<" "<<pass<<" "<<order<<" "<<frames.size()
           <<" "<<atoms<<" "<<dt<<" "<<atoms/dt<<" "<<model.CoeffCount()<<" "<<model.alpha_scalar_moments
           <<" "<<layout.count()<<" "<<nz<<" "<<sum<<"\n";
    }
}
