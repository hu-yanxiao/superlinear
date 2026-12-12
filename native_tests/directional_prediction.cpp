// Compare energy, force and all nine virial components to the original
// local AD path before and after mutating an already loaded model.
#include "dev_src/mtpr.h"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>

struct Probe : MLMTPR {
    using MLMTPR::MLMTPR;
    std::vector<double> predict(Configuration& c,int mode,bool reference) {
        if (setenv("SUS2_SL_DIRECTIONAL_REFERENCE",reference ? "1" : "0",1))
            throw std::runtime_error("setenv failed");
        std::fill(max_linear.begin(),max_linear.end(),0.);
        Neighborhoods nb(c,CutOff());
        if (!mode) CalcEnergyAndSiteEnergies(c,nb);
        else if (mode==3) CalcEFS(c,nb);
        else {
            DirectionalRequest req;
            req.forces=mode&1;
            req.stress=mode&2;
            EvaluateDirectionalGate(c,nb,req);
        }
        if (!c.has_energy() || !c.has_site_energies() || c.has_forces()!=bool(mode&1) ||
            c.has_stresses()!=bool(mode&2))
            throw std::runtime_error("incorrect E/F/S flags");
        std::vector<double> values(1,c.energy);
        values.insert(values.end(),c.cal_se.begin(),c.cal_se.end());
        values.insert(values.end(),c.cal_se0.begin(),c.cal_se0.end());
        values.insert(values.end(),max_linear.begin(),max_linear.end());
        if (mode&1) for (int i=0;i<c.size();++i) for (int a=0;a<3;++a)
            values.push_back(c.force(i,a));
        if (mode&2) for (int a=0;a<3;++a) for (int b=0;b<3;++b)
            values.push_back(c.stresses[a][b]);
        return values;
    }
};

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    Probe model(argv[1]);
    std::ifstream in(argv[2]);
    Configuration c;
    if (!model.DirectionalGateLMax() || !c.Load(in)) return 3;
    double max_err=0,initial=0;
    for (int pass=0;pass<2;++pass) {
        if (pass) for (int i=0;i<model.CoeffCount();++i)
            model.Coeff()[i]+=1.e-4*std::cos(double(i));
        for (int mode=0;mode<4;++mode) {
            auto fast=model.predict(c,mode,false);
            auto tape=model.predict(c,mode,true);
            if (fast.size()!=tape.size()) return 4;
            if (pass && fast[0]==initial) return 5;
            if (!pass && mode==0) initial=fast[0];
            for (size_t q=0;q<fast.size();++q) {
                double err=std::abs(fast[q]-tape[q]);
                if (!(err<2.e-10+1.e-12*std::abs(tape[q]))) {
                    std::cerr << pass << ' ' << mode << ' ' << q << ' '
                              << std::setprecision(17) << fast[q] << ' ' << tape[q] << '\n';
                    return 6;
                }
                max_err=std::max(max_err,err);
            }
        }
    }
    std::cout << argv[1] << " max_error " << max_err << '\n';
}
