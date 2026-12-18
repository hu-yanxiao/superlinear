// Eight independent cached edges, with the same layout as fused(). Only
// the temporary accumulators are transposed. Angular cutoffs are applied
// to the envelope, while K can reuse a warp across both shells.
bool enable_lanes(bool request) {
  if(!request || !eligible() || cross_packed() || model_.radial_size>64)return false;
  // Reserve only a bounded working area, independent of the number of atoms.
  const std::size_t need=16*std::size_t(L_)*(G_+std::size_t(O_)*outer_stride());
  if(need>256u*1024u/sizeof(double))return false;
  try { lane_work_.resize(need); }
  catch(const std::bad_alloc&){return false;}
  return true;
}
void lanes(const double* r,const int* ti,const int* tj,double* const* out,
           double* const* keep,Stage stage,bool scalar_shell=false,int count=8) {
  const int levels=scalar_shell?1:L_;
  if(stage==Inner)lane_block<true,false,false>(r,ti,tj,out,keep,levels,count);
  else if(stage==Outer){
    if(adaptive_)lane_block<false,true,true>(r,ti,tj,out,keep,levels,count);
    else lane_block<false,true,false>(r,ti,tj,out,keep,levels,count);
  }else {
    if(adaptive_)lane_block<true,true,true>(r,ti,tj,out,keep,levels,count);
    else lane_block<true,true,false>(r,ti,tj,out,keep,levels,count);
  }
}
// A reverse edge outside the current MPI domain or cache tile still
// needs an ordered, angular-only self subtraction. Its packed destination
// is [D',D], without the monopole or any unused high orders.
void opposite_lanes(const double* r,const int* ti,const int* tj,double* const* out,
                    int degree,int count) {
  lane_block<true,false,false,true>(r,ti,tj,out,nullptr,degree+1,count);
}
private:
std::vector<double> lane_work_;
template<bool Gate,bool External,bool Adaptive,bool Opposite=false>
void lane_block(const double* r,const int* ti,const int* tj,double* const* out,
                double* const* keep,int levels,int count=8) {
  const int B=model_.radial_size,C=model_.species_count,ng=L_*G_;
  const int nw=by_k_?K_:L_*K_,width=O_*outer_stride();
  const auto span=std::size_t(C)*C;
  const int lanes=shared_n_?lanes_:1;
  auto* const data=lane_work_.data();
  if(Gate)std::fill_n(data,16*G_*levels,0.);
  if(External && Adaptive)std::fill_n(data+16*ng,16*width*levels,0.);
  alignas(64) double rv[64][8],rd[64][8],x[8],dx[8];
  const auto contract=[&](const double* w,double* dst,double* slope,const double* factor){
    alignas(64) double v[8]{},d[8]{};
    for(int n=0;n<B;++n){
      const double a=w[4*n];
      #pragma omp simd
      for(int p=0;p<8;++p){v[p]+=a*rv[n][p];d[p]+=a*rd[n][p];}
    }
    if(factor){
      #pragma omp simd
      for(int p=0;p<8;++p){dst[p]+=factor[p]*v[p];slope[p]+=factor[p]*d[p];}
    }else {
      #pragma omp simd
      for(int p=0;p<8;++p){dst[p]=v[p];slope[p]=d[p];}
    }
  };
  constexpr int initial=Opposite?1:0;
  for(int k=0;k<K_;++k)for(int l=initial;l<levels;++l) {
    const int mu=k*L_+l,w=by_k_?k:mu;
    if(l==initial || !by_k_) {
      if(keep && !Gate){
        for(int p=0;p<8;++p){x[p]=keep[p][w];dx[p]=keep[p][w+nw];}
      }else{
        const auto* sc=scales_.data()+2*std::size_t(w)*span;
        const double eta=eta_[k];
        for(int p=0;p<8;++p) {
          const auto ij=std::size_t(ti[p])*C+tj[p];
          dx[p]=.5*sc[ij];x[p]=dx[p]*(r[p]-sc[span+ij]);
        }
        lane_warp::apply<true>(x,dx,asymmetric_?eta:0.);
        if(keep)for(int p=0;p<8;++p){keep[p][w]=x[p];keep[p][w+nw]=dx[p];}
      }
    }
    const double cutoff=l?model_.angular_max_dist:model_.max_dist;
    if(l==initial || !by_k_ || (l==1 && cutoff!=model_.max_dist)) {
      #pragma omp simd
      for(int p=0;p<8;++p){
        const double d=r[p]<cutoff?r[p]-cutoff:0.;
        rv[0][p]=model_.scaling*(d*d);rd[0][p]=model_.scaling*(2.*d);
        if(B>1){rv[1][p]=x[p]*rv[0][p];rd[1][p]=x[p]*rd[0][p]+dx[p]*rv[0][p];}
      }
      for(int n=2;n<B;++n) {
        #pragma omp simd
        for(int p=0;p<8;++p){
          rv[n][p]=2.*x[p]*rv[n-1][p]-rv[n-2][p];
          rd[n][p]=2.*(x[p]*rd[n-1][p]+dx[p]*rv[n-1][p])-rd[n-2][p];
        }
      }
    }
    const int head=l?l+1:0,rows=l?L_-1:1;
    const auto a=std::size_t(l*K_+k)*B;
    if(Gate) {
      double pair[8];
      for(int p=0;p<8;++p)pair[p]=gate_factor(ti[p],tj[p],mu);
      const auto* w=packed_inner()+a*((G_+3)/4)*4;
      for(int g=0;g<G_;++g) {
        auto* v=data+8*(head*G_+g);
        if(Opposite){
          auto* slope=data+8*((l-1)*G_+g);
          contract(w+4*B*(g/4)+g%4,slope+8*(levels-1)*G_,slope,pair);
        }else contract(w+4*B*(g/4)+g%4,v,v+8*rows*G_,pair);
      }
    }
    if(!External)continue;
    auto* v=data+16*ng+8*head*width;
    auto* d=v+8*rows*width;
    if(!Adaptive) {
      const auto* w=outer_.data()+a*((O_+3)/4)*4;
      for(int c=0;c<O_;++c)
        contract(w+4*B*(c/4)+c%4,v+8*(k*O_+c),d+8*(k*O_+c),nullptr);
    }else{
      double pair[8];
      const auto* types=model_.radial_coeffs.data()+mu*(B+C)+B;
      for(int p=0;p<8;++p)pair[p]=types[ti[p]]*types[tj[p]];
      const auto* wb=outer_by_o_.data()+a*O_;
      const auto* wa=amp_by_o_.data()+a*lanes*O_;
      const auto species_stride=std::size_t(K_)*L_*B*lanes*O_;
      // A shared amplitude or a homogeneous group needs one broadcast,
      // not a per-edge lookup of the same coefficient.
      bool homogeneous=true;
      if(source_species_) {
        for(int p=1;p<8;++p)homogeneous&=tj[p]==tj[0];
        if(homogeneous)wa+=species_stride*tj[0];
      }
      for(int n=0;n<B;++n) {
        alignas(64) double value[8],slope[8];
        for(int p=0;p<8;++p){value[p]=pair[p]*rv[n][p];slope[p]=pair[p]*rd[n][p];}
        for(int c=0;c<O_;++c) {
          const double coeff=wb[n*O_+c];
          #pragma omp simd
          for(int p=0;p<8;++p){v[8*c+p]+=coeff*value[p];d[8*c+p]+=coeff*slope[p];}
        }
        const int off=8*O_*(1+(shared_n_?0:n));
        const auto* a0=wa+n*O_*lanes;
        if(homogeneous) {
          for(int i=0;i<O_*lanes;++i) {
            const double coeff=a0[i];
            #pragma omp simd
            for(int p=0;p<8;++p) {
              v[off+8*i+p]+=coeff*value[p];
              d[off+8*i+p]+=coeff*slope[p];
            }
          }
        }else {
          for(int i=0;i<O_*lanes;++i) {
            #pragma omp simd
            for(int p=0;p<8;++p) {
              const double coeff=a0[i+species_stride*tj[p]];
              v[off+8*i+p]+=coeff*value[p];
              d[off+8*i+p]+=coeff*slope[p];
            }
          }
        }
      }
    }
  }
  if(Opposite) {
    fast_ops::transpose_Nx8_to_8xN(reinterpret_cast<const double (*)[8]>(data),
                                  count,2*(levels-1)*G_,out);
    return;
  }
  const auto store=[&](int first,int rows){
    const int end=first+2*levels*rows;
    double* dest[8];
    for(int p=0;p<count;++p)dest[p]=out[p]+first;
    fast_ops::transpose_Nx8_to_8xN(
        reinterpret_cast<const double (*)[8]>(data+8*first),count,end-first,dest);
    // A reused record may previously have held a short edge.
    if(levels<L_)for(int p=0;p<count;++p)std::fill_n(out[p]+end,2*(L_-levels)*rows,0.);
  };
  if(Gate)store(0,G_);
  if(External)store(2*ng,width);
}
public:
