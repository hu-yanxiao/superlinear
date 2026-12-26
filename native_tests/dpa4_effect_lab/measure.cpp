// Server-only measurement of native E/F/W, without prediction-file rounding.
#include "dev_src/mtpr.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <cmath>

int main(int argc,char** argv) {
    if (argc<4) return 2;
    MLMTPR m(argv[1]);
    std::ifstream f(argv[2]);
    std::ofstream out(argv[3]);
    if (!f || !out) return 3;
    int j=0;
    double dilation=argc==5 ? std::stod(argv[4]) : 1.;
    out<<std::setprecision(17);
    out<<"id n fmax e fsum fsq ferrmax wsum wsq fmaxpred de fdsum fdsq de0 fsum0 fsq0 usec\n";
    while (true) {
        Configuration c;
        if (!c.Load(f)) break;
        const int n=c.size();
        if (dilation!=1.) {
            for(int a=0;a<3;++a) {
                for (int b=0;b<3;++b) c.lattice[a][b]*=dilation;
                for (int i=0;i<n;++i) c.pos(i)[a]*=dilation;
            }
        }
        Neighborhoods nb(c,m.CutOff());
        Configuration p=c;
        const auto start=std::chrono::steady_clock::now();
        m.CalcEFS(p,nb);
        const auto stop=std::chrono::steady_clock::now();
        const double usec=std::chrono::duration<double,std::micro>(stop-start).count();
        Configuration p0=p;
        double fmax=0,fp=0,fs=0,f2=0,fe=0,ws=0,w2=0,fd=0,fd2=0,fs0=0,f20=0;
        for (int i=0;i<n;++i) {
            double fref=0,fpred=0,ferr=0;
            for (int a=0;a<3;++a) {
                double x=p.force(i,a), t=c.force(i,a), dx=x-t, dt=x-p0.force(i,a), x0=p0.force(i,a)-t;
                fs+=std::abs(dx); f2+=dx*dx;
                fd+=std::abs(dt); fd2+=dt*dt;
                fs0+=std::abs(x0); f20+=x0*x0;
                fref+=t*t; fpred+=x*x; ferr+=dx*dx;
            }
            fmax=std::max(fmax,std::sqrt(fref));
            fp=std::max(fp,std::sqrt(fpred));
            fe=std::max(fe,std::sqrt(ferr));
        }
        if (c.has_stresses()) for (int a=0;a<3;++a) for (int b=a;b<3;++b) {
            double x=(p.stresses[a][b]-c.stresses[a][b])*160.2176634/std::abs(c.lattice.det());
            ws+=std::abs(x); w2+=x*x;
        }
        if (!std::isfinite(f2+fs+fd2+w2+p.energy+p0.energy)) throw std::runtime_error("nonfinite result");
        out<<j++<<" "<<n<<" "<<fmax<<" "<<(p.energy-c.energy)/n<<" "<<fs<<" "<<f2<<" "<<fe
           <<" "<<ws<<" "<<w2<<" "<<fp<<" "<<(p.energy-p0.energy)/n<<" "<<fd<<" "<<fd2
           <<" "<<(p0.energy-c.energy)/n<<" "<<fs0<<" "<<f20<<" "<<usec<<"\n";
    }
    if (j==0 || !out) return 5;
    std::cout<<argv[3]<<" "<<j<<" frames\n";
}
