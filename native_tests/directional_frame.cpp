// Standalone comparison of both resolved response paths on arbitrary
// endpoint tensors, including the roll-selection seam. Build with
// c++ -O3 -std=c++11 -I. native_tests/directional_frame.cpp -o check-frame
#include "dev_src/rd_m0_angular.h"
#include "dev_src/sus2_sl_azimuth.h"
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Row=std::vector<double>;
using Vec=std::array<double,3>;
struct Result {
    Row f,signal,di,dj;
    Vec gradient;
    double dr;
};
std::mt19937 gen(9137);
double sample() {
    static std::uniform_real_distribution<double> uniform(-1.,1.);
    return uniform(gen);
}
Row values(int n) {
    Row v(n);
    for (double& x:v) x=sample();
    return v;
}
double worst[6]={};
void compare(double a,double b,int p) {
    const double d=std::abs(a-b);
    if (!(d<1.e-10*(1.+std::abs(a)))) throw std::runtime_error("frame mismatch");
    worst[p]=std::max(worst[p],d);
}
void check(int s,int G,bool cross,bool joint,Vec d) {
    const int width=G*sus2_azimuth::blocks(s,cross,joint),rows=6+G;
    const int endpoints=G*((s+1)*(s+1)-1);
    Row weights=values(width*rows),seed=values(rows);
    Row zi=values(endpoints),zj=values(endpoints),self=values(s*G),polar=values(3*s*G);
    Row forward=values(s*G),deriv=values(s*G);
    const double r=std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
    Row y((s+1)*(s+1)),dy(3*y.size());
    RDM0Angular::Eval(d.data(),r,s,y.data(),dy.data());
    for (int j=0;j<=s;++j) for (int m=j*j;m<(j+1)*(j+1);++m) {
        const double factor=RDM0Angular::PoleValue(j);
        y[m]*=factor;
        for (int q=0;q<3;++q) dy[3*m+q]*=factor;
    }
    auto run = [&](bool enable) {
        Result a{Row(width),Row(rows),Row(endpoints),Row(endpoints),{},0.};
        sus2_azimuth::Response model{s,G,true,true,cross,joint,size_t(rows),size_t(width),
                                     weights.data(),nullptr,enable};
        Row scratch(width),pair=polar;
        model.forward(zi.data(),zj.data(),self.data(),y.data(),a.f.data(),a.signal.data(),
                      forward.data(),pair.data());
        a.dr=model.reverse(zi.data(),zj.data(),deriv.data(),y.data(),dy.data(),seed.data(),scratch.data(),
                           a.di.data(),a.dj.data(),a.gradient,pair.data());
        return a;
    };
    const auto a=run(false),b=run(true);
    for (int q=0;q<width;++q) compare(a.f[q],b.f[q],0);
    for (int q=0;q<rows;++q) compare(a.signal[q],b.signal[q],1);
    for (int q=0;q<endpoints;++q) {
        compare(a.di[q],b.di[q],2);
        compare(a.dj[q],b.dj[q],3);
    }
    for (int q=0;q<3;++q) compare(a.gradient[q],b.gradient[q],4);
    compare(a.dr,b.dr,5);
}
}
int main() {
    int tests=0;
    for (int s=1;s<=4;++s) for (int G:{1,3,8,11}) for (int mode=0;mode<3;++mode) {
        std::vector<Vec> edges={{{1.,0.,0.}},{{0.,1.,0.}},{{0.,0.,-1.}},
                                {{1.,1.,0.}},{{1.,-1.,1.}},{{1.,1.+1.e-13,.3}},
                                {{1.,1.-1.e-13,.3}},{{-1.e-12,1.e-12,1.5}}};
        for (int i=0;i<60;++i) edges.push_back({{sample(),sample(),sample()}});
        for (auto d:edges) {
            check(s,G,mode>0,mode==2,d);
            ++tests;
        }
    }
    std::cout<<tests<<" cases, max |diff| for features, signal, center, source, axis, radial";
    for (double w:worst) std::cout<<" "<<w;
    std::cout<<"\n";
}
