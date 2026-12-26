#pragma once
#include "effect_attention.h"
#include "effect_attention_scalars.h"
#include "rd_m0_angular.h"
#include "sus2_sl_azimuth.h"
#include <array>
#include <climits>
#include <type_traits>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace effect_attention {
#include "effect_attention_so2_fast.inc"
}

namespace LAMMPS_NS { namespace SUS2SL {

// Adapter for the same packed SO(2) contraction as the trainer. The inner
// graph and the outer graph in Kernel store (l,channel) in descending order.
// Build their maps once, normalize the two endpoints once per atom and use
// the already projected edge amplitudes. m=0 is included in the rotation.
class FrameTransport {
  const int L,H,G,O;
  std::vector<int> in_,out_;
  std::vector<double> z_,dz_,inv_,damp_;
  static std::vector<int> map(int L,int rank) {
    std::vector<int> index;
    for(int l=0;l<L;++l)for(int k=0;k<rank;++k)
      index.push_back(rank*(L*L-(l+1)*(l+1))+(rank-1-k)*(2*l+1));
    return index;
  }
  effect_attention::LocalSpectralTransport<double> frame_;
 public:
  std::vector<double> amplitude;
  FrameTransport(const effect_attention::Layout& layout,int degrees,int gate,int outer,
                 const double* weights)
    : L(degrees),H(L*L),G(gate),O(outer),in_(map(L,G)),out_(map(L,O)),damp_(L*O),
      frame_(layout,L,G,out_.data(),weights,8u*1024u*1024u,true,true,true),
      amplitude(L*O) {}
  FrameTransport(const FrameTransport&)=delete;
  FrameTransport& operator=(const FrameTransport&)=delete;

  void endpoints(int n,const double* graph,int width) {
    const std::size_t count=std::size_t(n)*H*G;
    z_.resize(count);
    dz_.assign(count,0.);
    inv_.resize(std::size_t(n)*L);
    for(int i=0;i<n;++i)for(int l=1;l<L;++l){
      const int nm=2*l+1;
      const double factor=1./(nm*G);
      double sum=.1;
      double* z=z_.data()+(std::size_t(i)*H+l*l)*G;
      for(int g=0;g<G;++g){
        const double* a=graph+std::size_t(i)*width+in_[l*G+g];
        for(int m=0;m<nm;++m){
          z[g*nm+m]=a[m];
          sum+=factor*a[m]*a[m];
        }
      }
      const double inv=inv_[std::size_t(i)*L+l]=1./std::sqrt(sum);
      for(int q=0;q<nm*G;++q)z[q]*=inv;
    }
  }
  void pull_endpoints(int n,double* seed,int width) const {
    for(int i=0;i<n;++i)for(int l=1;l<L;++l){
      const int nm=2*l+1;
      const auto first=(std::size_t(i)*H+l*l)*G;
      const double* z=z_.data()+first;
      const double* dz=dz_.data()+first;
      double beta=0.;
      for(int k=0;k<nm*G;++k)beta+=dz[k]*z[k];
      beta/=nm*G;
      const double inv=inv_[std::size_t(i)*L+l];
      for(int g=0;g<G;++g){
        double* dst=seed+std::size_t(i)*width+in_[l*G+g];
        for(int m=0;m<nm;++m){
          const int q=g*nm+m;
          dst[m]+=inv*(dz[q]-beta*z[q]);
        }
      }
    }
  }

  // Slots are directed neighbor-list positions, never atom ids. For a
  // tile exceeding the byte budget the native kernel replays one slot.
  void begin(std::size_t edges) {frame_.begin(edges>INT_MAX ? 0 : static_cast<int>(edges));}
  void forward(int i,int j,std::size_t slot,const double* y,const double* a,double* row) {
    frame_.edge<false>(i,j,slot>INT_MAX?0:int(slot),y,a,row,nullptr,nullptr,nullptr,
                       z_.data(),nullptr,nullptr);
  }
  const double* reverse(int i,int j,std::size_t slot,const double* y,const double* dy,
                        const double* a,const double* seed,std::array<double,3>& grad) {
    double angle[25];
    frame_.edge<true>(i,j,slot>INT_MAX?0:int(slot),y,a,nullptr,seed,angle,nullptr,
                      z_.data(),dz_.data(),damp_.data());
    for(int m=1;m<=3;++m)for(int p=0;p<3;++p)grad[p]+=angle[m]*dy[3*m+p];
    return damp_.data();
  }
};
}}
