"""Extract the actual compiled algebra and check it against an independent
cartesian differential. No model input is needed. Run on a compute node."""
from pathlib import Path
import sys, subprocess, os
path=Path(sys.argv[1]).absolute()/'dev_src'
a=(path/'mtpr.cpp').read_text()
b=(path/'effect_attention_turn.inc').read_text()
src=r'''
#include "rd_m0_angular.h"
#include <algorithm>
#include <string>
#include <iostream>
#include <fstream>
#include <complex>
#include <iomanip>
#include <array>
#include <vector>
#include <random>
#include <stdexcept>
#define ERROR(x) throw std::runtime_error(x)
'''
src+=a[a.index('double GateUpgradeFact('):a.index('std::string GateUpgradeTensorKey(')]
src+=b[:b.index('template<class T> class Transport')]
src+=r'''
int main(){
 std::mt19937 rng(71934);std::normal_distribution<double> norm;
 const int c[3]={1,2,0};std::cout<<std::setprecision(17);
 for(int l=1;l<=6;++l) {
    const auto& A=Transverse::get(l+1)->map;
    double err=0.,plus=0.,minus=0.,cross=0.;
    for(int n=0;n<111;++n) {
      double v[3]={norm(rng),norm(rng),norm(rng)};
      if(n<6)for(int a=0;a<3;++a)v[a]=(n%3==a ? (n<3?1.:-1.) : 0.);
      double r=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
      for(auto& a:v)a/=r;
      double y[49],dy[147],g[49][3]={};
      RDM0Angular::Eval(v,1.,l,y,dy);
      for(auto& e:A)g[e.h][e.lane]+=e.c*y[e.k];
      for(int a=0;a<3;++a) {
        double inner=0.;
        for(int h=l*l;h<(l+1)*(l+1);++h) {
            inner+=y[h]*g[h][a];
            int j=(c[a]+1)%3,k=(c[a]+2)%3;
            const double q=std::sqrt(2./(l*(l+1)))*
                            (v[j]*dy[3*h+k]-v[k]*dy[3*h+j]);
            plus=std::max(plus,std::abs(q-g[h][a]));
            minus=std::max(minus,std::abs(q+g[h][a]));
        }
        cross=std::max(cross,std::abs(inner));
        for(int b=0;b<3;++b) {
          double s=v[c[a]]*v[c[b]]-(a==b ? 1. : 0.);
          for(int h=l*l;h<(l+1)*(l+1);++h)s+=g[h][a]*g[h][b];
          err=std::max(err,std::abs(s));
        }
      }
    }
    std::cout<<l<<" "<<err<<" "<<cross<<" "<<plus<<" "<<minus<<std::endl;
    if(std::max({err,cross,std::min(plus,minus)})>1.e-12) return 4;
 }
}
'''
Path("gauge.cpp").write_text(src)
subprocess.run([os.getenv("CXX_GAUGE","g++"),"-std=c++11","-I"+str(path),"-O2","gauge.cpp","-o","gauge"],check=True)
subprocess.run(["./gauge"],check=True)
