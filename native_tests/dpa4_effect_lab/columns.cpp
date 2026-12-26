// Check every column against the per-column adjoint and independent scalar program. Usage: columns potential cfg [fixed_center] [forces] [virial]
#include "dev_src/mtpr.h"
#include <iostream>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <stdexcept>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){
    if(argc!=6)return 2;
    MLMTPR model(argv[1]);
    Configuration c;
    std::ifstream fp(argv[2]);
    if(!c.Load(fp))return 3;
    const int n=c.size(),m=model.LinearEquationCount();
    const bool fixed=std::stoi(argv[3]),forces=std::stoi(argv[4]),stress=std::stoi(argv[5]);
    if(!forces&&!stress)return 4;
    if(!model.NeedsOuterUpdate())return 5;
    int types=1;
    for(int i=0;i<n;i++)types=std::max(types,c.type(i)+1);
    for(int i=0;i<types;i++)model.Coeff()[model.LinearCoeffOffset()+i]=i%2?-0.61:1.41;
    std::vector<double> coeff(model.Coeff(),model.Coeff()+model.CoeffCount());
    Neighborhoods nb(c,model.CutOff());
    std::vector<double> e,f,w;
    double max_abs[3]={},max_rel[3]={},scale[3]={},elapsed[3]={};
    for(int phase=0;phase<=2;phase++){
        size_t count[3]={};
        setenv("SUS2_SL_HEAD_JVP",phase==1?"0":"1",1);
        setenv("SUS2_SL_DIRECTIONAL_REFERENCE",phase==2?"1":"0",1);
        auto probe=c;
        auto start=Clock::now();
        model.CalcEFSComponents(probe,nb,forces,stress,fixed);
        elapsed[phase]=std::chrono::duration<double>(Clock::now()-start).count();
        if(!std::equal(coeff.begin(),coeff.end(),model.Coeff()))throw std::runtime_error("component mutated parameters");
        auto check=[&](std::vector<double>& v,int k,double b){
            if(!std::isfinite(b))throw std::runtime_error("invalid component");
            scale[k]=std::max(scale[k],std::abs(b));
            if(!phase){v.push_back(b);return;}
            const double a=v.at(count[k]++);
            max_abs[k]=std::max(max_abs[k],std::abs(a-b));
            max_rel[k]=std::max(max_rel[k],std::abs(a-b)/(1+std::abs(a)+std::abs(b)));
        };
        for(int col=0;col<m;col++){
            check(e,0,model.energy_cmpnts[col]);
            for(int a=0;a<3;a++){
                if(forces)for(int i=0;i<n;i++)check(f,1,model.forces_cmpnts(i,col,a));
                if(stress)for(int b=0;b<3;b++)check(w,2,model.stress_cmpnts[col][a][b]);
            }
        }
    }
    std::cout<<std::setprecision(14)<<"CHECK "<<m<<" "<<n<<" "<<fixed<<" "<<forces<<" "<<stress;
    for(double x:max_rel)std::cout<<" "<<x;
    for(double x:max_abs)std::cout<<" "<<x;
    for(double x:scale)std::cout<<" "<<x;
    std::cout<<" "<<elapsed[0]<<" "<<elapsed[2]<<" "<<elapsed[1]<<std::endl;
    return std::max({max_rel[0],max_rel[1],max_rel[2]})>1e-9 ||
        (forces&&scale[1]<1e-10) || (stress&&scale[2]<1e-10) ? 6 : 0;
}
