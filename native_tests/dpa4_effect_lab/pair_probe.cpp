// One process and one thread. Identical cached neighborhoods for all potentials.
// Emit complete E, Cartesian F and all 9 virial entries in compare mode.
// Timing mode changes the order between rounds to balance drift.
#include "dev_src/mtpr.h"
#include <algorithm>
#include <chrono>
#include <memory>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <cmath>
#include <vector>
#include <stdexcept>
using Clock = std::chrono::steady_clock;
int main(int argc,char**argv) {
    if(argc<5)return 2;
    int frames=std::stoi(argv[2]), rounds=std::stoi(argv[3]), M=argc-4;
    if(frames<=0||rounds<0)return 2;
    std::vector<std::unique_ptr<MLMTPR>> pots;
    for(int v=0;v<M;v++) {
        pots.emplace_back(new MLMTPR(argv[4+v]));
        if(pots.front()->CutOff()!=pots.back()->CutOff())throw std::runtime_error("cutoff mismatch");
    }
    std::ifstream fd(argv[1]);
    std::vector<Configuration> frames_in(frames);
    std::vector<std::unique_ptr<Neighborhoods>> nbs;
    int n=0;
    for(auto& c:frames_in) {
        if(!c.Load(fd))throw std::runtime_error("dataset shorter than requested");
        n+=c.size();
        nbs.emplace_back(new Neighborhoods(c,pots.front()->CutOff()));
    }
    std::cout<<std::setprecision(17);
    for(int r=0;r<=rounds;++r)for(int p=0;p<M;++p) {
        const int v=(r+p)%M;
        double elapsed=0.,check=0.;
        for(int i=0;i<frames;++i) {
            Configuration a=frames_in[i];
            const auto t0=Clock::now();
            pots[v]->CalcEFS(a,*nbs[i]);
            const auto t1=Clock::now();
            elapsed+=std::chrono::duration<double,std::micro>(t1-t0).count();
            if(!rounds)std::cout<<"EFS "<<v<<" "<<i<<" "<<a.energy;
            check+=a.energy;
            for(int k=0;k<a.size();k++)for(int b=0;b<3;b++) {
                double x=a.force(k,b);check+=std::abs(x);
                if(!rounds)std::cout<<" "<<x;
            }
            for(int j=0;j<3;++j)for(int k=0;k<3;++k) {
                double x=a.stresses[j][k];check+=std::abs(x);
                if(!rounds)std::cout<<" "<<x;
            }
            if(!rounds)std::cout<<"\n";
        }
        if(!std::isfinite(check)||!(elapsed>0.))throw std::runtime_error("invalid measurement");
        if(r)std::cout<<"USEC "<<r<<" "<<v<<" "<<n<<" "<<elapsed/n<<" "<<check<<"\n";
    }
    return 0;
}
