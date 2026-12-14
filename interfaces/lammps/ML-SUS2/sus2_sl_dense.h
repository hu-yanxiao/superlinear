// The official standalone Intel target already links sequential ILP64 MKL.
// Other builds can opt into an LP64 CBLAS or retain the scalar projector.
#ifndef LMP_SUS2_SL_DENSE_H
#define LMP_SUS2_SL_DENSE_H
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>
#if defined(SUS2_SL_MKL_ILP64)
# if !defined(MKL_ILP64)
#  define MKL_ILP64
# endif
# include <mkl_cblas.h>
#elif defined(SUS2_SL_CBLAS)
# include <cblas.h>
#endif

namespace LAMMPS_NS { namespace SUS2SL { namespace dense {
// X is [batch,features], W is [outputs,features] in serialization order.
// A tile of gathered features and projected adjoints is bounded by 1 MiB.
inline int tile(int n,int features,int outputs,std::vector<double>& scratch) {
#if defined(SUS2_SL_MKL_ILP64) || defined(SUS2_SL_CBLAS)
  if(n<8 || features<1 || outputs<1 || std::size_t(features)*outputs<512) return 0;
  for(const char* name:{"SUS2_SL_CPU_FAST","SUS2_SL_GATE_BATCH"}){
    const char* use=std::getenv(name);
    if(use && !std::strcmp(use,"0"))return 0;
  }
  const auto row=std::size_t(features)+outputs;
  const int count=std::min({128,n,int(1024u*1024u/sizeof(double)/row)});
  if(count<8)return 0;
  try {
    const auto need=std::size_t(count)*row;
    if(need>scratch.capacity())std::vector<double>(need).swap(scratch);
    else scratch.resize(need);
  }catch(const std::bad_alloc&){return 0;}
  return count;
#else
  (void)n; (void)features; (void)outputs; (void)scratch;
  return 0;
#endif
}
inline void apply(int count,int features,int outputs,const double* w,
                  double* x,double* y,bool reverse) {
#if defined(SUS2_SL_MKL_ILP64) || defined(SUS2_SL_CBLAS)
  if(reverse)
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,count,features,outputs,
                1.,y,outputs,w,features,0.,x,features);
  else
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,count,outputs,features,
                1.,x,features,w,features,0.,y,outputs);
#else
  (void)count; (void)features; (void)outputs; (void)w;
  (void)x; (void)y; (void)reverse;
#endif
}
} } }
#endif
