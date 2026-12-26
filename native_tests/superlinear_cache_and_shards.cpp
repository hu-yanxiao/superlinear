// Link against the native training objects, omitting mlp.cpp.
// Usage: check MODEL CFG [MODEL CFG ...]. All arguments are read-only.
#include "dev_src/mtpr.h"
#ifdef MLIP_MPI
#include <mpi.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
struct Error {
    double worst=0.;
    void check(double a,double b,const char* what) {
        const double delta=std::abs(a-b)/(1.+std::abs(b));
        if (!(delta<1.e-9))
            throw std::runtime_error(std::string(what)+" scaled error "+std::to_string(delta));
        worst=std::max(worst,delta);
    }
    void check(const Array1D& a,const Array1D& b,const char* what) {
        if (a.size()!=b.size() || a.empty()) throw std::runtime_error("size mismatch");
        for (size_t i=0;i<a.size();++i) check(a[i],b[i],what);
    }
};
Array1D force_grad(MLMTPR& m,Configuration c,const Neighborhoods& nb) {
    Array1D e(c.size(),.17), g(m.CoeffCount(),.003);
    std::vector<Vector3> f(c.size());
    Matrix3 s;
    for (int i=0;i<c.size();++i) for (int j=0;j<3;++j) f[i][j]=.13*std::sin(i+.72*j);
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) s[i][j]=.1*(1+i+j);
    m.AccumulateEFSCombinationGrad(c,e,f,s,g,nb);
    return g;
}
Array1D predict(MLMTPR& m,Configuration c,const Neighborhoods& nb) {
    m.CalcEFS(c,nb);
    Array1D result{c.energy};
    for (int i=0;i<c.size();++i) for (int j=0;j<3;++j) result.push_back(c.force(i,j));
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) result.push_back(c.stresses[i][j]);
    return result;
}
void exercise(const char* path,const char* file) {
    MLMTPR m(path), fresh(path);
    Error smooth, cache;
    const int n=m.CoeffCount();
    std::ifstream in(file);
    Configuration c;
    if (!c.Load(in) || c.size()==0) throw std::runtime_error("missing frame");
    double elapsed[2]={};
    for (int grid:{1,7,32}) for (bool grad:{false,true}) {
        const double start=grid==1?.17:0.;
        double target=start;
        Array1D g0(n,start);
        setenv("SUS2_SL_SMOOTH_REUSE","0",1);
        setenv("SUS2_SL_SMOOTH_GRAM","0",1);
        auto t=std::chrono::steady_clock::now();
        m.AddRadialSmoothnessPenalty(.39,grid,target,grad?&g0:nullptr);
        elapsed[0]+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
        setenv("SUS2_SL_SMOOTH_REUSE","1",1);
        unsetenv("SUS2_SL_SMOOTH_GRAM");
        for(int ranks:{0,1,3,11}) {
            double loss=start;
            Array1D g(n,start);
            t=std::chrono::steady_clock::now();
            if (!ranks) m.AddRadialSmoothnessPenalty(.39,grid,loss,grad?&g:nullptr);
            else for (int rank=0;rank<ranks;++rank)
                m.AddRadialSmoothnessPenaltySharded(.39,grid,loss,grad?&g:nullptr,rank,ranks);
            if (!ranks) elapsed[1]+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
            smooth.check(loss,target,"penalty");
            smooth.check(g,g0,"penalty gradient");
        }
    }
    unsetenv("SUS2_SL_SMOOTH_REUSE");
    const auto bytes=Neighborhoods::GlobalSHGeomCachedBytes().load();
    {
        Neighborhoods nb(c,m.CutOff());
        // Include a frame larger than the 1 MiB budget in this test.
        // Compare capped, tiled and uncached paths on the same model as
        // the allowed size both shrinks and grows.
        setenv("SUS2_SL_TRAIN_CACHE_MB","0",1);
        setenv("SUS2_SL_WBN_BATCH","0",1);
        const auto oracle=force_grad(fresh,c,nb);
        unsetenv("SUS2_SL_WBN_BATCH");
        for (auto cap:{"1","128","0","8","320"}) {
            setenv("SUS2_SL_TRAIN_CACHE_MB",cap,1);
            cache.check(force_grad(m,c,nb),oracle,"budgeted mixed gradient");
        }
        unsetenv("SUS2_SL_TRAIN_CACHE_MB");
        m.RequestTwoLayerFullEdgeCacheForNextCalcEFS();
        predict(m,c,nb);
        Configuration d=c;
        d.pos(0)[0]+=.0001;
        nb.Replace(d,m.CutOff());
        Neighborhoods clean(d,m.CutOff());
        cache.check(force_grad(m,d,nb),force_grad(fresh,d,clean),"replaced geometry");
        m.RequestTwoLayerFullEdgeCacheForNextCalcEFS();
        predict(m,d,nb);
        // Same graph and address with a new coefficient vector.
        for (int i=0;i<n;++i) if (std::abs(m.Coeff()[i])>1.e-7) {
            m.Coeff()[i]*=1.00004;
            fresh.Coeff()[i]=m.Coeff()[i];
        }
        cache.check(force_grad(m,d,nb),force_grad(fresh,d,clean),"changed weights");
        auto& escaped=nb[0];
        if (!escaped.count) throw std::runtime_error("first atom needs a neighbor");
        m.RequestTwoLayerFullEdgeCacheForNextCalcEFS();
        predict(m,d,nb);
        escaped.vecs[0][0]+=.0003;
        const auto& x=escaped.vecs[0];
        escaped.dists[0]=std::sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);
        clean[0]=escaped;
        cache.check(force_grad(m,d,nb),force_grad(fresh,d,clean),"escaped reference");
        cache.check(predict(m,d,nb),predict(fresh,d,clean),"escaped prediction");
    }
    if (Neighborhoods::GlobalSHGeomCachedBytes().load()!=bytes)
        throw std::runtime_error("geometry cache budget not released");
    std::cout<<"PASS "<<path<<" smooth="<<smooth.worst<<" cache="<<cache.worst
             <<" smooth_ms="<<elapsed[0]<<"/"<<elapsed[1]<<std::endl;
}
}
int main(int argc,char** argv) {
#ifdef MLIP_MPI
    MPI_Init(&argc,&argv);
#endif
    int rc=0;
    if (argc<3 || argc%2==0) rc=2;
    for (int i=1;i+1<argc;i+=2) try { exercise(argv[i],argv[i+1]); }
    catch(const std::exception& e) {
        std::cerr<<"FAIL "<<argv[i]<<" "<<e.what()<<std::endl;
        rc=1;
    }
#ifdef MLIP_MPI
    MPI_Finalize();
#endif
    return rc;
}
