#include "dev_src/mtpr_trainer.h"
#include <functional>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <iomanip>
struct Objective : MTPR_trainer {
    Objective(MLMTPR& m): MTPR_trainer(&m,1.,.1,.01,0.,0.) {
        std_scaling=stdd_scaling=0.;
        scalar_head_l2_regularization=gate_scalar_l2_regularization=
            gate_mix_l2_regularization=gate_full_l2_regularization=0.;
        gate_x_l2_regularization=1.e-4;
        radial_smooth_regularization=1.e-6;
        radial_smooth_grid=17;
    }
    using NonLinearRegression::loss_;
    using NonLinearRegression::loss_grad_;
};
struct Check {
    double maxerr=0.;
    void add(double x,double y) {
        double e=std::abs(x-y)/(1.+std::abs(x)+std::abs(y));
        if(!std::isfinite(e) || e>2.e-5) {
            std::cerr<<"check failed "<<std::setprecision(15)<<x<<" vs "<<y<<" err "<<e<<std::endl;
            std::exit(34);
        }
        maxerr=std::max(maxerr,e);
    }
};
int main(int argc,char**argv) {
    if(argc!=3) return 2;
    MLMTPR m(argv[1]);
    Configuration c;
    std::ifstream f(argv[2]); if(!c.Load(f))return 3;
    auto efs=[&](Configuration p) { Neighborhoods nb(p,m.CutOff()); m.CalcEFS(p,nb); return p; };
    auto p=efs(c);
    Check force,stress,cov,params,oracle;
    auto ec=c;
    m.CalcE(ec);
    oracle.add(ec.energy,p.energy);
    auto es=c;
    m.CalcEnergyAndSiteEnergies(es);
    oracle.add(es.energy,p.energy);
    double local_sum=0.;
    for(int i=0;i<c.size();++i) {
        local_sum+=es.cal_se[i];
        oracle.add(es.cal_se[i],p.cal_se[i]);
    }
    oracle.add(local_sum,p.energy);
    auto match=[&](const Configuration& b){
        oracle.add(b.energy,p.energy);
        for(int i=0;i<c.size();++i)for(int j=0;j<3;++j)oracle.add(p.force(i,j),b.force(i,j));
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)oracle.add(p.stresses[i][j],b.stresses[i][j]);
    };
    setenv("SUS2_SL_DIRECTIONAL_REFERENCE","1",1);
    match(efs(c));
    unsetenv("SUS2_SL_DIRECTIONAL_REFERENCE");
    m.Save(std::string(argv[1])+".saved.sus2");
    MLMTPR copy(std::string(argv[1])+".saved.sus2");
    if(copy.CoeffCount()!=m.CoeffCount()) return 24;
    auto cloned=c; copy.CalcEFS(cloned);match(cloned);
    const auto layout=copy.AttentionLayout();
    if(layout.mode!=m.AttentionLayout().mode || layout.count()!=m.AttentionLayout().count())return 53;
    if(layout.trilinear)for(int k=0;k<layout.count();++k)
        oracle.add(copy.Coeff()[copy.AttentionWeightOffset()+k],m.Coeff()[m.AttentionWeightOffset()+k]);
    if(layout.hidden) {
        const int regular=copy.DirectionalGateWeightOffset();
        const int extras=copy.AttentionWeightOffset();
        const int maps=extras+layout.node_offset();
        const int span=layout.wbn_size/3;
        std::fill(copy.Coeff()+regular,copy.Coeff()+maps,0.);
        std::fill(copy.Coeff()+maps+2*span,copy.Coeff()+maps+3*span,0.);
        if(copy.NeedsDirectionalLinearComponents())return 51;
        Configuration b=c;copy.CalcEFS(b);
        for(int k:{regular,extras,maps+2*span,maps+3*span-1}) {
            if(k>=maps && k<maps+2*span)continue;
            copy.Coeff()[k]=1.e-60;
            if(!copy.NeedsDirectionalLinearComponents())return 52;
            copy.Coeff()[k]=0.;
        }
        std::fill(copy.Coeff()+maps,copy.Coeff()+maps+2*span,0.);
        Configuration d=c;copy.CalcEFS(d);
        oracle.add(b.energy,d.energy);
        for(int i=0;i<c.size();++i)for(int j=0;j<3;++j)oracle.add(b.force(i,j),d.force(i,j));
        for(int a=0;a<3;++a)for(int k=0;k<3;++k)oracle.add(b.stresses[a][k],d.stresses[a][k]);
    }
    const double eps=2.e-5;
    auto fd=[&](const std::function<double(double)>& fn) {
        return (8.*(fn(eps)-fn(-eps))-(fn(2*eps)-fn(-2*eps)))/(12*eps);
    };
    for(int a=0;a<3;++a){
        double sum=0;
        for(int i=0;i<c.size();++i) {
            force.add(-p.force(i,a),fd([&](double h) {
                auto q=c;q.pos(i)[a]+=h;return efs(q).energy;
            }));
            sum+=p.force(i,a);
        }
        cov.add(sum,0.);
        for(int b=0;b<3;++b) stress.add(-p.stresses[a][b],fd([&](double h) {
            auto q=c;
            for(int j=0;j<3;++j) q.lattice[j][a]+=h*c.lattice[j][b];
            for(int i=0;i<c.size();++i) q.pos(i)[a]+=h*c.pos(i)[b];
            return efs(q).energy;
        }));
    }
    for(int inv:{1,-1}) {
        double a=.873,b=-.415;
        Matrix3 R;
        R[0][0]=cos(a)*cos(b);R[0][1]=-sin(a);R[0][2]=cos(a)*sin(b);
        R[1][0]=sin(a)*cos(b);R[1][1]=cos(a);R[1][2]=sin(a)*sin(b);
        R[2][0]=-sin(b)*inv;R[2][1]=0.;R[2][2]=cos(b)*inv;
        auto q=c;q.Deform(R);
        if(inv<0) for(int j=0;j<3;++j)std::swap(q.lattice[0][j],q.lattice[1][j]);
        auto z=efs(q);cov.add(p.energy,z.energy);
        for(int i=0;i<c.size();++i)for(int j=0;j<3;++j)cov.add((p.force(i)*R)[j],z.force(i,j));
        for(int i=0;i<3;++i)for(int j=0;j<3;++j) {
            double t=0.;
            for(int a=0;a<3;++a) for(int b=0;b<3;++b)t+=R[a][i]*R[b][j]*p.stresses[a][b];
            cov.add(t,z.stresses[i][j]);
        }
    }
    Objective t(m);
    std::vector<Configuration>d{c,c};
    d[1].pos(2)[0]+=.023;
    t.CalcObjectiveFunctionGrad(d,nullptr);
    const auto g=t.loss_grad_;
    const double val=t.loss_;
    params.add(t.ObjectiveFunction(d,nullptr),val);
    int n=m.CoeffCount();
    setenv("SUS2_SL_CROSS_TRAIN","single",1);
    setenv("SUS2_SL_DIRECTIONAL_REFERENCE","1",1);
    Objective other(m);
    other.CalcObjectiveFunctionGrad(d,nullptr);
    oracle.add(val,other.loss_);
    for(int k=0;k<n;++k)oracle.add(g[k],other.loss_grad_[k]);
    unsetenv("SUS2_SL_DIRECTIONAL_REFERENCE");
    unsetenv("SUS2_SL_CROSS_TRAIN");
    if(oracle.maxerr>2e-8) return 39;
    std::mt19937_64 rand(817);
    std::normal_distribution<double> gauss;
    std::vector<double> x(m.Coeff(),m.Coeff()+n),u(n);
    const int beg=m.AttentionWeightOffset(), count=m.AttentionLayout().count();
    double norm=0.;
    for(int k=beg;k<beg+count;++k)norm+=g[k]*g[k];
    if(count>0 && !(norm>0.))return 30;
    for(int j=0;j<(layout.trilinear ? 29 : 24);++j) {
        double dot=0.;
        for(int k=0;k<n;++k) {
            u[k]=j<10 ? gauss(rand)/sqrt(n) : (k==n-1-(j-10)?1.:0.);
            if(j>=16 && count>0) u[k]=(j<20 ? int(k==beg+(count-1)*(j-16)/3) :
                     (k>=beg && k<beg+count ? gauss(rand)/sqrt(double(count)) : 0.));
            if(j>=24) {
                const int p0=beg+layout.pair_size, np=count-layout.pair_size;
                u[k]=j<27 ? double(k==p0+(np-1)*(j-24)/2) :
                     (k>=p0 && k<p0+np ? gauss(rand)/sqrt(double(np)) : 0.);
            }
            dot+=g[k]*u[k];
        }
        double slope=fd([&](double h) {
            for(int k=0;k<n;++k)m.Coeff()[k]=x[k]+h*u[k];
            return t.ObjectiveFunction(d,nullptr);
        });
        std::copy(x.begin(),x.end(),m.Coeff());
        params.add(slope,dot);
    }
    std::cout<<std::setprecision(10)<<"model "<<argv[1]<<" force "<<force.maxerr<<" virial "<<stress.maxerr<<" symmetry "<<cov.maxerr<<" params "<<params.maxerr<<" oracle "<<oracle.maxerr<<" att_norm "<<sqrt(norm)<<" n "<<n<<" val "<<val<<std::endl;
}
