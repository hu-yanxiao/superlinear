// Compile separately against each revision's native training objects (omit mlp.cpp).
// Writes the complete energy/forces/virial, objective, gradient and energy-only
// predictions in binary64. Use the same model and CFG for both executables.
#include "dev_src/mtpr_trainer.h"
#ifdef MLIP_MPI
#include <mpi.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
struct Probe : MTPR_trainer {
    explicit Probe(MLMTPR* m) : MTPR_trainer(m,1.,.5,.4,0.,0.) {
        std_scaling = stdd_scaling = 0.;
        radial_smooth_regularization = scalar_head_l2_regularization = gate_scalar_l2_regularization =
            gate_mix_l2_regularization = gate_full_l2_regularization = gate_x_l2_regularization = 0.;
    }
    using NonLinearRegression::CalcObjectiveFunctionGrad;
    using NonLinearRegression::loss_;
    using NonLinearRegression::loss_grad_;
};
// Optional probe for labelled slabs. All atoms participate in the graph.
// Average the squared energy residual per atom and the force residuals of
// the free components within each frame. The boolean mask affects only
// the force adjoint, not forces computed by MD or the energy derivative.
void masked_objective(MLMTPR& model, Probe& trainer,
                      const std::vector<Configuration>& data,
                      std::vector<Configuration>& predicted,
                      const std::vector<Neighborhoods>& nb,
                      const std::vector<int>& free) {
    trainer.loss_=0.;
    trainer.loss_grad_.resize(model.CoeffCount());
    std::fill(trainer.loss_grad_.begin(),trainer.loss_grad_.end(),0.);
    int offset=0;
    for(size_t f=0; f<data.size(); ++f) {
        Configuration& c=predicted[f];
        const int n=c.size();
        const double norm=1./data.size();
        model.RequestTwoLayerFullEdgeCacheForNextCalcEFS();
        model.CalcEFS(c,nb[f]);
        const double de=(c.energy-data[f].energy)/n;
        trainer.loss_+=.5*norm*de*de;
        std::vector<double> energy(n,norm*de/n);
        std::vector<Vector3> force(n);
        Matrix3 stress;
        for(int i=0;i<3;++i) for(int k=0;k<3;++k) stress[i][k]=0.;
        const int mobile=std::count(free.begin()+offset,free.begin()+offset+n,1);
        const double w=mobile ? norm/(3.*mobile) : 0.;
        for(int i=0;i<n;++i) for(int k=0;k<3;++k) {
            const double df=free[offset+i] ? c.force(i,k)-data[f].force(i,k) : 0.;
            force[i][k]=w*df;
            trainer.loss_+=.5*w*df*df;
        }
        model.AccumulateEFSCombinationGrad(c,energy,force,stress,trainer.loss_grad_,nb[f]);
        offset+=n;
    }
}
using Clock = std::chrono::steady_clock;
double median(std::vector<double>& t) {
    std::sort(t.begin(), t.end());
    return .5*(t[(t.size()-1)/2]+t[t.size()/2]);
}
void measure(int argc, char** argv) {
    if (argc < 5 || argc > 7)
        throw std::runtime_error("usage: compare MODEL CFG OUTPUT_PREFIX ROUNDS [FRAME_LIMIT [FREE_MASK]]");
    const int rounds = std::stoi(argv[4]), limit = argc>5 ? std::stoi(argv[5]) : 1;
    if (rounds <= 0 || limit <= 0) throw std::invalid_argument("nonpositive rounds or frame limit");
    MLMTPR model(argv[1]);
    std::ifstream file(argv[2]);
    std::vector<Configuration> data;
    int atoms=0;
    for (int i=0;i<limit;++i) {
        Configuration c;
        if (!c.Load(file)) break;
        if (argc==7 && (!c.has_energy() || !c.has_forces()))
            throw std::invalid_argument("masked comparison requires labelled energy and forces");
        // Exercise force and stress backprop even for unlabelled LAMMPS fixtures.
        if (!c.has_energy()) { c.has_energy(true); c.energy=-.128*c.size(); }
        if (!c.has_forces()) {
            c.has_forces(true);
            for(int j=0;j<c.size();++j) for(int k=0;k<3;++k)
                c.force(j,k)=.06*std::cos(.8*j+k);
        }
        if (!c.has_stresses()) {
            c.has_stresses(true);
            for(int j=0;j<3;++j) for(int k=0;k<3;++k) c.stresses[j][k]=.01*(1+j+k);
        }
        atoms+=c.size();
        data.push_back(c);
    }
    if (data.empty() || !atoms) throw std::runtime_error("empty CFG");
    std::vector<int> free;
    if (argc==7) {
        std::ifstream mask(argv[6]);
        int bit;
        while(mask>>bit) {
            if (bit!=0 && bit!=1) throw std::invalid_argument("unknown force mask flag");
            free.push_back(bit);
        }
        if(!mask.eof() || free.size()!=size_t(atoms))
            throw std::invalid_argument("expected one free mask flag per atom");
    }
    std::vector<Neighborhoods> nb;
    nb.reserve(data.size());
    for(const auto& c:data) nb.emplace_back(c,model.CutOff());
    auto predicted=data;
    Probe trainer(&model);
    const char* label[]={"EFS","train","E"};
    std::vector<double> ms[3];
    for(int it=0;it<=rounds;++it) for(int t=0;t<3;++t) {
        const int mode=(it+t)%3;
        auto a=Clock::now();
        if(mode==1) {
            if(!free.empty()) masked_objective(model,trainer,data,predicted,nb,free);
            else trainer.CalcObjectiveFunctionGrad(data,&nb);
        }
        else for(size_t i=0;i<data.size();++i) {
            if(!mode) model.CalcEFS(predicted[i],nb[i]);
            else model.CalcEnergyAndSiteEnergies(predicted[i],nb[i]);
        }
        auto b=Clock::now();
        if(it) ms[mode].push_back(std::chrono::duration<double,std::milli>(b-a).count()/data.size());
        if(it && it!=rounds) continue;
        std::vector<double> out;
        if(mode==1) {
            out.push_back(trainer.loss_);
            out.insert(out.end(),trainer.loss_grad_.begin(),trainer.loss_grad_.end());
            if (trainer.loss_grad_.empty()) throw std::runtime_error("missing gradient");
        } else for (auto& c:predicted) {
            out.push_back(c.energy);
            if (!mode) {
                for(int i=0;i<c.size();++i) for(int k=0;k<3;++k) out.push_back(c.force(i,k));
                for(int i=0;i<3;++i) for(int k=0;k<3;++k) out.push_back(c.stresses[i][k]);
            }
        }
        for(double x:out) if(!std::isfinite(x)) throw std::runtime_error("non-finite result");
        std::ofstream fp(std::string(argv[3])+"."+label[mode]+(it?".last":".first"),std::ios::binary);
        fp.write(reinterpret_cast<const char*>(out.data()),out.size()*sizeof(double));
        if (!fp) throw std::runtime_error("cannot write result");
    }
    std::cout<<std::setprecision(8)<<"TIMES frames="<<data.size()<<" atoms="<<atoms<<" params="<<model.CoeffCount();
    if(!free.empty()) std::cout<<" free="<<std::count(free.begin(),free.end(),1);
    for(int m=0;m<3;++m) std::cout<<" "<<label[m]<<"="<<median(ms[m]);
    std::cout<<std::endl;
}
} // namespace
int main(int argc,char** argv) {
#ifdef MLIP_MPI
    MPI_Init(&argc,&argv);
#endif
    int status=0;
    try { measure(argc,argv); }
    catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; status=1; }
#ifdef MLIP_MPI
    MPI_Finalize();
#endif
    return status;
}
