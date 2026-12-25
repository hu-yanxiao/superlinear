// CPU companion of sus2_sl_warp::evaluate. Group transcendental operations
// by stage so a vector math library can process eight independent distances.
// No change to the small-argument split, log(cosh) formula or its derivative.
#ifndef LMP_SUS2_SL_LANE_WARP_H
#define LMP_SUS2_SL_LANE_WARP_H
#include <cmath>
namespace LAMMPS_NS { namespace SUS2SL { namespace lane_warp {

template<bool Derivative>
inline void apply(double* __restrict x, double* __restrict dx, double eta) {
  alignas(64) double du[8];
  if(eta!=0.) {
    alignas(64) double a[8], near_s[8], far_e[8], arg[8], log_term[8];
    int small=0;
    for(int p=0;p<8;++p){
      a[p]=std::fabs(x[p]);
      small+=a[p]<.5;
    }
    // Do not evaluate sinh on large arguments even in mixed batches.
    if(small){
      #pragma omp simd
      for(int p=0;p<8;++p) near_s[p]=std::sinh(a[p]<.5?.5*x[p]:0.);
    }
    if(small<8){
      #pragma omp simd
      for(int p=0;p<8;++p)far_e[p]=std::exp(-2.*a[p]);
    }
    for(int p=0;p<8;++p)
      arg[p]=a[p]<.5?2.*near_s[p]*near_s[p]:far_e[p];
    #pragma omp simd
    for(int p=0;p<8;++p)log_term[p]=std::log1p(arg[p]);
    for(int p=0;p<8;++p){
      double u=log_term[p];
      if(a[p]<.5) {
        if(Derivative){
          const double s=near_s[p];
          du[p]=1.+eta*(2.*s*std::sqrt(1.+s*s)/(1.+arg[p]));
        }
      }else{
        u=a[p]+u-0.693147180559945309417232121458176568;
        if(Derivative)du[p]=1.+eta*std::copysign((1.-arg[p])/(1.+arg[p]),x[p]);
      }
      x[p]+=eta*u;
    }
  }
  #pragma omp simd
  for(int p=0;p<8;++p){
    const double t=std::tanh(x[p]);
    x[p]=t;
    if(Derivative)dx[p]*=(1.-t*t)*(eta!=0.?du[p]:1.);
  }
}

}}} // namespace LAMMPS_NS::SUS2SL::lane_warp
#endif
