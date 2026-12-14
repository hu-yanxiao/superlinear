// Included in SUS2SL, after the scalar product-graph kernels.
// A row owns one destination over a warp of adjacent atoms. Split the
// ordered product list only if every source is complete before it is read.
namespace {
struct ProductTerm { int a,b; double weight; };
struct ProductRow { int dst,first,last; };
struct ProductLayer { int first,count; };

template<bool Reverse>
__global__ void k_product_rows(int start,int stop,std::size_t stride,
                               const ProductRow* __restrict__ rows,int nrows,
                               const ProductTerm* __restrict__ terms,
                               const double* values,double* target) {
  const int i=start+blockIdx.y*32+(threadIdx.x&31);
  const int id=blockIdx.x*4+(threadIdx.x>>5);
  if(i>=stop || id>=nrows) return;
  const auto row=rows[id];
  double z=target[std::size_t(row.dst)*stride+i];
  for(int pos=row.first;pos<row.last;++pos) {
    const auto p=terms[pos];
    const double a=(Reverse?target:values)[std::size_t(p.a)*stride+i];
    const double b=values[std::size_t(p.b)*stride+i];
    z+=p.weight*a*b;
  }
  target[std::size_t(row.dst)*stride+i]=z;
}

__global__ void k_product_clear(int start,int stop,std::size_t stride,
                                int first,int count,double* rows) {
  const int i=start+blockIdx.y*32+(threadIdx.x&31);
  const int m=blockIdx.x*4+(threadIdx.x>>5);
  if(i<stop && m<count) rows[std::size_t(first+m)*stride+i]=0.;
}

inline void product_clear(int start,int stop,std::size_t stride,int lo,int hi,
                          double* target,cudaStream_t st) {
  if (hi>=lo)
    k_product_clear<<<dim3((hi-lo+4)/4,(stop-start+31)/32),128,0,st>>>(
        start,stop,stride,lo,hi-lo+1,target);
}

struct ProductPlan {
  ProductTerm* terms=nullptr;
  ProductRow* rows=nullptr;
  std::vector<ProductLayer> forward,reverse;
  bool active() const {return !forward.empty();}

  // Compile once at model load. Reverse CSR groups by *input* instead of
  // output. Self-products contribute twice. An atom/destination has one
  // writer in each layer, including reverse, so no graph atomics are needed.
  bool build(const CudaProd* prod,int lo,int hi,int nodes,std::size_t& bytes,
             char* error,std::size_t cap) {
    const char* flag=std::getenv("SUS2_SL_CUDA_GRAPH_ROWS");
    if (hi<=lo || (flag && !std::strcmp(flag,"0")) ||
        (hi-lo<160 && (!flag || std::strcmp(flag,"1"))) || hi-lo>100000000) return true;
    std::vector<int> last(nodes,-1),depth(nodes);
    for(int q=lo;q<hi;++q) last[prod[q].out]=q;
    int levels=0;
    for(int q=lo;q<hi;++q) {
      const auto p=prod[q];
      if(last[p.a]>=q || last[p.b]>=q) return true;
      const int d=1+std::max(depth[p.a],depth[p.b]);
      levels=std::max(levels,d);
      if(levels>32) return true;
      depth[p.out]=std::max(depth[p.out],d);
    }
    std::vector<ProductRow> r;
    std::vector<ProductTerm> t;
    std::vector<std::vector<ProductTerm>> group(nodes);
    std::vector<int> destinations;
    auto append=[&](int dst,int a,int b,double w) {
      if(group[dst].empty()) destinations.push_back(dst);
      group[dst].push_back({a,b,w});
    };
    auto flush=[&](std::vector<ProductLayer>& layers) {
      layers.push_back({int(r.size()),int(destinations.size())});
      // Neighbouring warps perform comparable amounts of work.
      std::stable_sort(destinations.begin(),destinations.end(),[&](int a,int b) {
        return group[a].size()>group[b].size();
      });
      for(int dst:destinations) {
        const int first=int(t.size());
        t.insert(t.end(),group[dst].begin(),group[dst].end());
        group[dst].clear();
        r.push_back({dst,first,int(t.size())});
      }
      destinations.clear();
    };
    for(int d=1;d<=levels;++d) {
      for(int q=lo;q<hi;++q) {
        const auto p=prod[q];
        if(depth[p.out]==d) append(p.out,p.a,p.b,p.c);
      }
      flush(forward);
    }
    for(int d=levels;d>=1;--d) {
      for(int q=hi-1;q>=lo;--q) {
        const auto p=prod[q];
        if(depth[p.out]!=d) continue;
        if(p.a==p.b) append(p.a,p.out,p.a,2.*p.c);
        else {append(p.a,p.out,p.b,p.c); append(p.b,p.out,p.a,p.c);}
      }
      flush(reverse);
    }
    return cuda_alloc_copy(&terms,t.data(),t.size(),bytes,"product terms",error,cap) &&
           cuda_alloc_copy(&rows,r.data(),r.size(),bytes,"product rows",error,cap);
  }

  template<bool Reverse>
  void apply(int start,int stop,std::size_t stride,const double* values,double* target,
             cudaStream_t st) const {
    for (auto span : (Reverse?reverse:forward)) if (span.count)
      k_product_rows<Reverse><<<dim3((span.count+3)/4,(stop-start+31)/32),128,0,st>>>(
          start,stop,stride,rows+span.first,span.count,terms,values,target);
  }
};

// One independent readout per atom. A repeated head index is legal.
__global__ void k_product_readout(int start,std::size_t stride,const int* type,
                                  const double* values,const double* gate,
                                  double* adj,double* site,double* ev) {
  const int i=start+blockIdx.x,t=type[i],lane=threadIdx.x;
  const auto& m=c_dm;
  const double s=m.species_coeffs[t],a=m.species_readout?1.:s;
  const double* w=m.linear_coeffs+(m.species_readout?std::size_t(t)*m.S:0);
  double e=0.;
  for(int q=lane;q<m.S;q+=128) {
    const auto row=std::size_t(m.scalar_mapping[q])*stride+i;
    const double weight=a*w[q];
    e+=weight*values[row];
    atomicAdd(adj+row,weight);
  }
  if(m.gate_readout_enabled) for(int q=lane;q<m.Q;q+=128)
    e+=a*m.gate_readout[q]*gate[std::size_t(m.gate_nodes[q])*stride+i];
  __shared__ double sums[4];
  e=warp_sum(e);
  if(!(lane&31)) sums[lane>>5]=e;
  __syncthreads();
  if(!lane) {
    const double energy=s+m.shift_coeffs[t]+sums[0]+sums[1]+sums[2]+sums[3];
    site[i]=energy;
    atomicAdd(ev,energy);
  }
}
} // anonymous namespace
