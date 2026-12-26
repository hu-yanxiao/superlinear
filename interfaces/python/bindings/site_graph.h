#pragma once
#include "sus2_sl_model.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace LAMMPS_NS { namespace SUS2SL {

// Combine identical, independent outer graphs into SIMD lanes. A WBN-Cross
// group owns two streams (Z,B); plain WBN has one. Never infer a repeated
// graph from the shape alone. Check every dependency, coefficient and
// readout in file order. Nonuniform, cross-channel and small graphs keep
// the ordinary scalar evaluator.
class SiteGraph {
  using Lane = std::array<double,4>;
  int groups_=0, primitive_=0, scalar_=0;
  std::vector<int> source_,index_,readout_;
  std::vector<Product> plan_;
  std::vector<Lane> value_,adjoint_;

 public:
  bool build(const Model& m,int begin,int product,int channels) {
    const char* opt=std::getenv("SUS2_SL_PYTHON_GRAPH");
    if((opt && std::strcmp(opt,"0")==0) || m.text("outer_channel_mode")!="same-channel" ||
       channels<4 || channels%4 || m.scalar_count%channels ||
       (m.moments-begin)%channels || (int(m.products.size())-product)/channels<64)return false;
    const int L=m.lmax+1,streams=m.wbn_cross()?2:1;
    const int count=L*L*streams, nodes=(m.moments-begin)/channels;
    if(count>=nodes || std::size_t(nodes)*sizeof(Lane)*2>(8u<<20))return false;
    groups_=channels;primitive_=count;scalar_=m.scalar_count/channels;
    std::vector<int> group(m.moments,-1),local(m.moments,-1),next(channels);
    for(int l=L-1;l>=0;--l)for(int q=channels*streams-1;q>=0;--q){
      const int first=begin+channels*streams*(L*L-(l+1)*(l+1))+(channels*streams-1-q)*(2*l+1);
      for(int a=0;a<=2*l;++a)group[first+a]=q/streams;
    }
    const int end=begin+channels*count;
    for(int t=product;t<int(m.products.size());++t){
      const auto& p=m.products[t];
      const int g=group[p.a];
      if(g<0 || g!=group[p.b] || p.out<end || (group[p.out]>=0 && g!=group[p.out]))return false;
      group[p.out]=g;
    }
    source_.resize(channels*count);
    for(int i=begin;i<m.moments;++i){
      const int g=group[i];
      if(g<0 || next[g]>=nodes)return false;
      local[i]=next[g]++;
      if(i<end)source_[local[i]*channels+g]=i;
    }
    for(int t=product;t<int(m.products.size());++t){
      const auto& p=m.products[t];
      if(!group[p.out])plan_.push_back({local[p.a],local[p.b],local[p.out],p.c});
    }
    std::fill(next.begin(),next.end(),0);
    for(int t=product;t<int(m.products.size());++t){
      const auto& p=m.products[t];
      const int j=next[group[p.out]]++;
      if(j>=int(plan_.size()))return false;
      const auto& u=plan_[j];
      if(local[p.a]!=u.a || local[p.b]!=u.b || local[p.out]!=u.out || p.c!=u.c)return false;
    }
    for(int n:next)if(n!=int(plan_.size()))return false;
    std::fill(next.begin(),next.end(),0);
    index_.assign(scalar_,-1);readout_.resize(m.scalar_count);
    for(int q=0;q<m.scalar_count;++q){
      const int i=m.scalar_mapping[q],g=group[i];
      if(g<0 || next[g]>=scalar_)return false;
      const int j=next[g]++;
      if(index_[j]>=0 && index_[j]!=local[i])return false;
      index_[j]=local[i];readout_[j*channels+g]=q;
    }
    value_.resize(nodes);adjoint_.resize(nodes);
    return true;
  }

  // Scalar columns are scattered in native order. Reverse overwrites just
  // the primitive seeds consumed by the on-site Jacobian, without clearing
  // a model-sized adjoint for every atom.
  void apply(double* row,double* seed,const int* mapping,double scale,const double* coeff,
             double* desc) {
    const int G=groups_;
    for(int g=0;g<G;g+=4){
      auto* v=value_.data();
      auto* a=adjoint_.data();
      std::fill(value_.begin()+primitive_,value_.end(),Lane{});
      for(int q=0;q<primitive_;++q)for(int k=0;k<4;++k)
        v[q][k]=row[source_[q*G+g+k]];
      for(const auto& p:plan_)
        for(int k=0;k<4;++k)v[p.out][k]+=p.c*v[p.a][k]*v[p.b][k];
      if(seed)std::fill(adjoint_.begin(),adjoint_.end(),Lane{});
      for(int j=0;j<scalar_;++j){
        const int node=index_[j];
        for(int k=0;k<4;++k){
          const int q=readout_[j*G+g+k];
          if(desc)desc[q]=v[node][k];
          if(seed){
            row[mapping[q]]=v[node][k];
            a[node][k]+=scale*coeff[q];
          }
        }
      }
      if(!seed)continue;
      for(auto it=plan_.rbegin();it!=plan_.rend();++it){
        const auto& p=*it;
        for(int k=0;k<4;++k){
          const double d=p.c*a[p.out][k];
          a[p.a][k]+=d*v[p.b][k];
          a[p.b][k]+=d*v[p.a][k];
        }
      }
      for(int q=0;q<primitive_;++q)for(int k=0;k<4;++k)
        seed[source_[q*G+g+k]]=a[q][k];
    }
  }
};
}}
