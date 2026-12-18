// Contract all environment-independent radial factors before interpolating.
// Effect keeps one outer curve per k; Adaptive keeps a base curve and
// one response curve per source projection lane.
#ifndef LMP_SUS2_SL_MIX_RADIAL_H
#define LMP_SUS2_SL_MIX_RADIAL_H
#include "sus2_sl_radial.h"
#include "sus2_sl_model.h"
#include <algorithm>
#include <new>
#include <cmath>
#include "sus2_sl_fast_ops.h"
#include <limits>
#if __has_include("sus2_sl_warp.h")
#include "sus2_sl_warp.h"
#else
#include "../../../src/sus2_sl_warp.h"
#endif

namespace LAMMPS_NS { namespace SUS2SL {
class MixRadial {
 public:
  explicit MixRadial(const Model &m)
      : model_(m), basis_(m.text("radial_basis_type"),m.min_dist,m.max_dist,m.radial_size,
                          m.scaling,m.text("radial_cutoff_type","legacy"),
                          m.integer("radial_cutoff_p",5),m.angular_max_dist,m.kmax),
        L_(m.lmax+1), K_(m.kmax), G_(m.integer("two_layer_gate_k_rank")), O_(m.integer("outer_k_rank",1)),
        inner_(m.numbers("effect_inner_mix_coeffs")), outer_(m.numbers("two_layer_gate_radial_mixing_coeffs")),
        scales_(m.numbers("scal_coeffs")), separate_(m.numbers("two_layer_gate_scaling_coeffs")),
        type_(m.numbers("two_layer_gate_type_coeffs")), by_k_(m.text("scaling_map")=="K") {
    const int C=m.species_count, F=m.radial_funcs;
    asymmetric_=m.text("radial_basis_type")=="RBChebyshev_sss_asym";
    chebyshev_=(asymmetric_ || m.text("radial_basis_type")=="RBChebyshev_sss")
              && m.text("radial_cutoff_type","legacy")=="legacy";
    adaptive_=m.text("outer_radial_mode")=="adaptive-mix-basis";
    if(adaptive_) {
      const auto projection=m.text("adaptive_radial_projection","full");
      shared_n_=projection=="shared-n";
      source_species_=m.text("adaptive_radial_amplitude_mode","shared")=="species";
      lanes_=shared_n_?m.integer("adaptive_radial_shared_n_rank",1):m.radial_size;
      amplitude_=m.numbers("adaptive_radial_amplitudes");
    }
    if(type_.size()!=static_cast<std::size_t>(C)*F) {
      const auto old=type_;
      type_.resize(static_cast<std::size_t>(C)*F);
      for(int t=0;t<C;++t) for(int mu=0;mu<F;++mu)
        type_[t*F+mu]=old.empty()?m.radial_coeffs[mu*(m.radial_size+C)+m.radial_size+t]:old.at(t);
    }
    if(!adaptive_) {
      transpose(inner_,G_);
      transpose(outer_,O_);
    }
    shared_scale_=separate_.empty() || separate_==scales_;
    basis_.configure(RadialTableMode::Direct);
  }

  void configure(RadialTableMode mode,double spacing,std::size_t budget) {
    if(!std::isfinite(spacing)||spacing<=0) throw std::invalid_argument("Invalid radial table spacing");
    slots_.clear(); block_intervals_=0; mode_=mode; spacing_=spacing; budget_=budget; tables_.clear(); stats_=RadialTableStats();
  }

  void enable_blocks() {
    slots_.clear(); block_intervals_=32; tables_.clear(); stats_=RadialTableStats();
  }

  // Each shell is independent so interpolation never crosses a cutoff.
  // Within a shell inner rows are [l,g] and outer rows are [l,lane,o].
  bool shared_scale() const {return shared_scale_;}
  void raw_basis(double r,int ti,int tj,bool gate,int k,int l,bool deriv,std::vector<double>& rb,std::vector<double>& dr) {
    const int C=model_.species_count;
    const auto& scale=gate&&!separate_.empty()?separate_:scales_;
    const auto sc=2*static_cast<std::size_t>(by_k_?k:k*L_+l)*C*C+ti*C+tj;
    basis_.eval(r,scale[sc],scale[sc+static_cast<std::size_t>(C)*C],k,rb,dr,deriv,l>0);
  }
  double gate_factor(int ti,int tj,int mu) const {
    return type_[ti*model_.radial_funcs+mu]*type_[tj*model_.radial_funcs+mu];
  }
  double packed_weight(bool gate,int l,int k,int n,int a) const {
    const int rank=gate?G_:O_, blocks=(rank+3)/4;
    return (gate?inner_:outer_)[(((static_cast<std::size_t>(l)*K_+k)*blocks+a/4)*model_.radial_size+n)*4+a%4];
  }
  int outer_stride() const {return adaptive_?1+lanes_:K_;}
  int rows(bool gate,int shell) const {return (shell?L_-1:1)*(gate?G_:outer_stride()*O_);}
  double cutoff(int shell) const {return shell?model_.angular_max_dist:model_.max_dist;}
  const RadialTableStats& stats() const {return stats_;}

  struct Table {int state=0; std::size_t intervals=0; double step=0; std::vector<double> knots;};

  Table build_table(int ti,int tj,bool gate,int shell) {
    Table table;
    if(rows(gate,shell)) build(table,ti,tj,gate,shell);
    return table;
  }

 private:
  // Admission and interpolation must select the identical block, also at
  // exact knots and the upper endpoint. Do not charge a prefetch as a hit.
  Table* lookup(double r,int ti,int tj,bool gate,int shell,std::size_t& i,double& u) {
    const double span=cutoff(shell)-model_.min_dist;
    const double count=std::ceil(span/spacing_);
    if(!(count>=1 && count<static_cast<double>(std::numeric_limits<std::size_t>::max())))return nullptr;
    const auto intervals=static_cast<std::size_t>(count);
    const double step=span/count, x=(r-model_.min_dist)/step;
    const auto global_i=std::min(intervals-1,static_cast<std::size_t>(x));
    const auto first=block_intervals_ ? global_i/block_intervals_*block_intervals_ : 0;
    const auto pair=static_cast<std::size_t>(ti)*model_.species_count+tj;
    const auto key=4*pair+2*static_cast<int>(gate)+shell;
    Table* t=slots_.empty()?nullptr:slots_[key];
    if(!t){
      t=&tables_[{key,first}];
      if(!t->state) build(*t,ti,tj,gate,shell,first,block_intervals_);
      if(!slots_.empty())slots_[key]=t;
    }
    i=global_i-first;
    u=x-static_cast<double>(global_i);
    return t;
  }
 public:
  // The std::map owns every table and never erases a slot during a
  // run. A bounded index removes tree walks for complete shell tables.
  // Block tables keep their original (type pair, first knot) key.
  void index_tables(){
    const auto pairs=std::size_t(model_.species_count)*model_.species_count;
    if(!block_intervals_ && mode_!=RadialTableMode::Direct &&
       pairs<=512u*1024u/(4*sizeof(Table*))){
      try {slots_.assign(4*pairs,nullptr);}catch(const std::bad_alloc&){}
    }
  }
  // A projected directional batch reads all ordered reverse curves before
  // contracting any outer rows. Reserve tables in original edge order so
  // the same pairs are admitted even if the budget fits a partial set.
  void admit_outer(double r,int ti,int tj) {
    if(r<model_.min_dist || r>=model_.max_dist)return;
    std::size_t i;
    double u;
    const bool angular=L_>1 && r<model_.angular_max_dist;
    if(!slots_.empty()){
      const auto key=4*(std::size_t(ti)*model_.species_count+tj);
      const auto reverse=4*(std::size_t(tj)*model_.species_count+ti);
      if(slots_[key] && (!angular || (slots_[key+1] && slots_[reverse+3])))return;
    }
    if(angular && ti!=tj)lookup(r,tj,ti,true,1,i,u);
    lookup(r,ti,tj,false,0,i,u);
    if(angular)lookup(r,ti,tj,false,1,i,u);
  }
  void evaluate(double r,int ti,int tj,bool gate,int shell,bool deriv,double* v,double* d) {
    const int width=rows(gate,shell);
    if(!width)return;
    if(r>=cutoff(shell)) {
      std::fill(v,v+width,0.0); if(deriv) std::fill(d,d+width,0.0); return;
    }
    if(mode_!=RadialTableMode::Direct && r>=model_.min_dist) {
      std::size_t i;
      double u;
      const auto* slot=lookup(r,ti,tj,gate,shell,i,u);
      if(!slot){
        ++stats_.memory_fallbacks; ++stats_.direct_fallbacks;
        direct(r,ti,tj,gate,shell,deriv,v,d);
        return;
      }
      const auto& t=*slot;
      if(t.state==1) {
        const double w=1-u;
        const auto stride=2*static_cast<std::size_t>(width);
        const double *a=t.knots.data()+i*stride, *b=a+stride;
        const double av=(1+2*u)*w*w, ad=t.step*u*w*w, bv=u*u*(3-2*u), bd=-t.step*u*u*w;
        const double dv=6*u*w/t.step, da=w*(1-3*u), db=u*(3*u-2);
        #pragma omp simd
        for(int j=0;j<width;++j) {
          v[j]=av*a[j]+ad*a[static_cast<std::size_t>(width)+j]+bv*b[j]+bd*b[static_cast<std::size_t>(width)+j];
          if(deriv) d[j]=dv*(b[j]-a[j])+da*a[static_cast<std::size_t>(width)+j]+db*b[static_cast<std::size_t>(width)+j];
        }
        ++stats_.hits; return;
      }
      if(t.state==2) ++stats_.memory_fallbacks; else ++stats_.invalid_fallbacks;
    } else if(mode_!=RadialTableMode::Direct) ++stats_.domain_fallbacks;
    if(mode_!=RadialTableMode::Direct) ++stats_.direct_fallbacks;
    direct(r,ti,tj,gate,shell,deriv,v,d);
  }


  // Layout of an edge's two shell curves is [V0,D0,V+,D+] for
  // the inner layer followed by the same four ranges for the outer layer.
  // When their warps coincide we can form all eight ranges in one visit.
  bool can_fuse() const {
    return mode_==RadialTableMode::Direct && eligible();
  }
  bool eligible() const {
    return enabled_ && chebyshev_ && shared_scale_;
  }

  enum Stage { Both, Inner, Outer };
  int warp_width() const { return 2*(by_k_?K_:K_*L_); }
  void fused(double r,int ti,int tj,double* curves,Stage stage=Both,double* warp=nullptr) {
    if (cross_packed()) fused_impl<false,false,true>(r,ti,tj,curves,stage,warp);
    else if (!adaptive_) fused_impl<false,false>(r,ti,tj,curves,stage,warp);
    else if (shared_n_) fused_impl<true,true>(r,ti,tj,curves,stage,warp);
    else fused_impl<true,false>(r,ti,tj,curves,stage,warp);
  }

  // Probe immutable rejections only.  Do not build or reserve a table
  // here: its first request still occurs in the original edge order.
  unsigned char analytic_mask(double r,int ti,int tj,bool gate) const {
    const bool two=L_>1 && r<model_.angular_max_dist;
    if(r<model_.min_dist)return two?3:1;
    if(slots_.empty())return 0;
    const auto k=4*(std::size_t(ti)*model_.species_count+tj)+2*int(gate);
    return (slots_[k] && slots_[k]->state==2 ? 1:0) |
           (two && slots_[k+1] && slots_[k+1]->state==2 ? 2:0);
  }
  void charge_analytic(double r,unsigned char mask) {
    const int n=mask==3?2:1;
    if(r<model_.min_dist)stats_.domain_fallbacks+=n;
    else stats_.memory_fallbacks+=n;
    stats_.direct_fallbacks+=n;
  }

  // Contract analytical misses as a bank. The shell requests and the
  // choice of knots are identical to evaluate(). Partial hits still use
  // the ordinary per-shell path, including Hermite slope interpolation.
  bool fallback_bank(double r,int ti,int tj,bool gate,double* bank) {
    const bool angular=L_>1 && r<model_.angular_max_dist;
    const int count=angular?2:1;
    if(r<model_.min_dist)stats_.domain_fallbacks+=count;
    else {
      const auto key=4*(std::size_t(ti)*model_.species_count+tj)+2*int(gate);
      if(!slots_.empty() && slots_[key] && slots_[key]->state==1)return false;
      int memory=0;
      for(int shell=0;shell<count;++shell){
        std::size_t i;
        double u;
        auto* t=lookup(r,ti,tj,gate,shell,i,u);
        if(t && t->state==1)return false;
        if(!t || t->state==2)++memory;
      }
      stats_.memory_fallbacks+=memory;
      stats_.invalid_fallbacks+=count-memory;
    }
    stats_.direct_fallbacks+=count;
    fused(r,ti,tj,bank,gate?Inner:Outer);
    return true;
  }

  // When each k uses the same warp across l, a split cutoff needs just
  // two copies of the basis. LK retains independent values for each l.
  int cross_shell(int l) const {
    return by_k_ ? int(l && model_.max_dist!=model_.angular_max_dist) : l;
  }
  std::size_t cross_basis_width() const {
    return 2*std::size_t(K_)*model_.radial_size*(1+cross_shell(L_-1));
  }
  bool cross_packed() const { return can_fuse() && cross_tile_!=0; }
  int cross_tile() const { return cross_tile_; }
  double* cross_buffer() { return cross_buffer_.data(); }
  const double* cross_weights(int l) const {
    return outer_by_o_.data()+std::size_t(l)*O_*K_*model_.radial_size;
  }
  template<bool Adaptive,bool SharedN,bool Packed=false>
  void fused_impl(double r,int ti,int tj,double* curves,Stage stage,double* warp) {
    const int B=model_.radial_size,C=model_.species_count,F=K_*L_;
    const int nw=by_k_?K_:F;
    const int span=C*C,ij=ti*C+tj;
    const int ng=G_*L_,width=O_*(Adaptive ? 1+lanes_ : K_);
    const int nt=SharedN?lanes_:1;
    const auto ab=source_species_?std::size_t(tj)*F*B*nt*O_:0;
    const double* scales=scales_.data()+ij;
    double* x=warp?warp:warp_.data(),*dx=x+nw;
    // The inner and outer radii are identical in this layout. A tiled
    // outer pass can reuse both x and dx generated by the inner pass.
    if(!(warp && stage==Outer)) {
      for(int w=0;w<nw;++w) {
        const auto p=std::size_t(2)*w*span;
        dx[w]=.5*scales[p];
        x[w]=dx[w]*(r-scales[p+span]);
      }
      if(asymmetric_){
        for(int w=0;w<nw;++w) {
          auto a=sus2_sl_warp::evaluate<1>(x[w],eta_[by_k_?w:w/L_]);
          x[w]=a.x; dx[w]*=a.first;
        }
      }else{
        for(int w=0;w<nw;++w)x[w]=std::tanh(x[w]);
        for(int w=0;w<nw;++w)dx[w]*=1.-x[w]*x[w];
      }
    }
    if(stage!=Outer)std::fill_n(curves,2*ng,0.);
    if(!Packed && stage!=Inner)std::fill_n(curves+2*ng,2*width*L_,0.);
    for(int k=0;k<K_;++k)for(int l=0;l<L_;++l) {
      const int mu=k*L_+l,w=by_k_?k:mu;
      const double cutoff=l?model_.angular_max_dist:model_.max_dist;
      if(r>=cutoff)continue;
      if(!l || !by_k_ || (l==1 && cutoff!=model_.max_dist)) {
        const double dr=r-cutoff;
        rb_[0]=model_.scaling*(dr*dr);
        dr_[0]=model_.scaling*(2.*dr);
        if(B>1) {
          rb_[1]=x[w]*rb_[0]; dr_[1]=x[w]*dr_[0]+dx[w]*rb_[0];
        }
        for(int n=2;n<B;++n){
          rb_[n]=2.*x[w]*rb_[n-1]-rb_[n-2];
          dr_[n]=2.*(x[w]*dr_[n-1]+dx[w]*rb_[n-1])-dr_[n-2];
        }
      }
      const int head=l?l+1:0,rows=l?L_-1:1;
      const auto a=std::size_t(l*K_+k)*B;
      double* g=curves+head*G_;
      if(stage!=Outer)contract_effect<true>((Adaptive ? inner4_ : inner_).data()+a*((G_+3)/4)*4,G_,gate_factor(ti,tj,mu),true,g,g+rows*G_);
      if(stage==Inner)continue;
      if(Packed) {
        if(!l || cross_shell(l)!=cross_shell(l-1)) {
          auto* dest=curves+2*ng+2*std::size_t(B)*(cross_shell(l)*K_+k);
          std::copy_n(rb_.data(),B,dest);
          std::copy_n(dr_.data(),B,dest+B);
        }
        continue;
      }
      double* v=curves+2*ng+head*width;
      double* d=v+rows*width;
      if(!Adaptive){
        contract_effect<true>(outer_.data()+a*((O_+3)/4)*4,O_,1.,false,v+k*O_,d+k*O_);
        continue;
      }
      const auto* types=model_.radial_coeffs.data()+mu*(B+C)+B;
      const double fac=types[ti]*types[tj];
      contract_adaptive<true,SharedN>(v,d,outer_by_o_.data()+a*O_,
                                      amp_by_o_.data()+ab+a*nt*O_,fac,B);
    }
  }
  void enable_fusion(bool enabled,bool pack=false) {
    enabled_=enabled;
    cross_tile_=0;
    // The same packed matrices also accelerate direct evaluations past
    // the edge cache budget, with independent warps or other radial bases.
    if(enabled && adaptive_ && inner4_.empty())try {
      const int B=model_.radial_size;
      inner4_=inner_;
      transpose(inner4_,G_);
      // No O(C^2) precomputation. Reorder the immutable model once.
      auto reorder=[&](const std::vector<double>& src,std::vector<double>& dst,int features) {
        dst.resize(src.size());
        const auto stride=std::size_t(O_)*features;
        for(std::size_t base=0;base<src.size();base+=stride)
          for(int a=0;a<O_;++a)for(int f=0;f<features;++f)
            dst[base+f*O_+a]=src[base+a*features+f];
      };
      reorder(outer_,outer_by_o_,B*K_);
      reorder(amplitude_,amp_by_o_,B*K_*(shared_n_?lanes_:1));
    } catch(const std::bad_alloc&) {
      std::vector<double>().swap(inner4_);
      std::vector<double>().swap(outer_by_o_);
      std::vector<double>().swap(amp_by_o_);
      enabled_=false;
    }
    if(!eligible())return;
    const int B=model_.radial_size;
    warp_.resize(2*L_*K_); rb_.resize(B); dr_.resize(B); eta_.resize(K_);
    for(int k=0;k<K_;++k)eta_[k]=sus2_sl_warp::channel_eta(k,K_);
    // Repacking a direct Effect outer layer adds a gather and a scatter.
    // Reserve a tile only when at least eight rows fit in 1 MiB and the
    // packed edge record uses at most 3/8 of the former outer storage
    // (two arrays of L*K*O values). The ordinary path remains available.
    if(pack && !adaptive_ && can_fuse()) {
      const std::size_t w=std::size_t(B)*K_, row=w+O_+2*std::size_t(K_)*L_;
      const auto tile=std::min<std::size_t>(128,1024*1024/sizeof(double)/row);
      if(tile>=8 && 4*(cross_basis_width()+std::size_t(L_)*O_) <= 3*std::size_t(L_)*K_*O_) {
        try {
          cross_buffer_.resize(tile*row);
          if(outer_by_o_.empty()) {
            outer_by_o_.resize(std::size_t(L_)*O_*w);
            for(int l=0;l<L_;++l)for(int a=0;a<O_;++a)
              for(int k=0;k<K_;++k)for(int n=0;n<B;++n)
                outer_by_o_[(std::size_t(l)*O_+a)*w+k*B+n]=packed_weight(false,l,k,n,a);
          }
          cross_tile_=static_cast<int>(tile);
        } catch(const std::bad_alloc&) {
          std::vector<double>().swap(cross_buffer_);
        }
      }
    }
  }

  #include "sus2_sl_mix_lanes.inc"
  std::size_t fusion_bytes() const {
    return sizeof(*this)+sizeof(Table*)*slots_.capacity()+sizeof(double)*(inner_.capacity()+outer_.capacity()+
                          scales_.capacity()+separate_.capacity()+type_.capacity()+rb_.capacity()+dr_.capacity()+
                          lane_work_.capacity()+inner4_.capacity()+outer_by_o_.capacity()+amp_by_o_.capacity()+
                          warp_.capacity()+eta_.capacity()+cross_buffer_.capacity());
  }
 private:
  const Model &model_;
  bool enabled_=false,chebyshev_=false,asymmetric_=false;
  int cross_tile_=0;
  std::vector<double> inner4_,outer_by_o_,amp_by_o_,warp_,eta_,cross_buffer_;
  const double* packed_inner()const {return adaptive_?inner4_.data():inner_.data();}
  // Four adjacent output channels share each radial value and slope.
  // Accumulate the base in registers while streaming the n-dependent
  // responses. Shared-n instead reduces all n into each latent row.
  template<bool Deriv,bool SharedN>
  void contract_adaptive(double* __restrict v,double* __restrict d,
                         const double* __restrict base,const double* __restrict amp,
                         double factor,int B) const {
    const int O=O_;
    int a=0;
    for(;a+4<=O;a+=4){
      constexpr int count=4;
      double x[4],y[4];
      for(int j=0;j<count;++j){x[j]=v[a+j]; if(Deriv)y[j]=d[a+j];}
      for(int n=0;n<B;++n){
        const double f=rb_[n]*factor,df=Deriv?dr_[n]*factor:0.;
        for(int j=0;j<count;++j){
          const int q=n*O+a+j;
          x[j]+=base[q]*f;
          if(Deriv)y[j]+=base[q]*df;
          if(!SharedN){
            v[O+q]+=amp[q]*f;
            if(Deriv)d[O+q]+=amp[q]*df;
          }
        }
      }
      for(int j=0;j<count;++j){v[a+j]=x[j]; if(Deriv)d[a+j]=y[j];}
    }
    for(;a<O;++a)for(int n=0;n<B;++n){
      const int q=n*O+a;
      const double f=rb_[n]*factor,df=Deriv?dr_[n]*factor:0.;
      v[a]+=base[q]*f;
      if(Deriv)d[a]+=base[q]*df;
      if(!SharedN){
        v[O+q]+=amp[q]*f;
        if(Deriv)d[O+q]+=amp[q]*df;
      }
    }
    if(SharedN){
      const int width=lanes_*O;
      for(int n=0;n<B;++n){
        const double f=rb_[n]*factor,df=Deriv?dr_[n]*factor:0.;
        for(int j=0;j<width;++j){
          v[O+j]+=amp[n*width+j]*f;
          if(Deriv)d[O+j]+=amp[n*width+j]*df;
        }
      }
    }
  }
  Radial basis_;
  const int L_,K_,G_,O_;
  std::vector<double> inner_,outer_,scales_,separate_,type_,rb_,dr_;
  bool shared_scale_=false;
  bool by_k_, adaptive_=false, shared_n_=false, source_species_=false;
  int lanes_=0;
  std::vector<double> amplitude_;
  RadialTableMode mode_=RadialTableMode::Direct;
  double spacing_=0.001;
  std::size_t budget_=0;
  std::size_t block_intervals_=0;
  std::map<std::pair<std::size_t,std::size_t>,Table> tables_;
  std::vector<Table*> slots_;
  RadialTableStats stats_;

  // Pack output channels in tiles of four so each radial coefficient
  // contributes to independent lanes in the original radial summation order.
  void transpose(std::vector<double>& weights,int channels) {
    const int blocks=(channels+3)/4, B=model_.radial_size;
    std::vector<double> packed(static_cast<std::size_t>(L_)*K_*blocks*B*4);
    for(int l=0;l<L_;++l)for(int k=0;k<K_;++k)for(int c=0;c<channels;++c)
      for(int n=0;n<B;++n)
        packed[(((static_cast<std::size_t>(l)*K_+k)*blocks+c/4)*B+n)*4+c%4]=
            weights[((static_cast<std::size_t>(l)*channels+c)*K_+k)*B+n];
    packed.swap(weights);
  }

  template<bool Deriv>
  void contract_effect(const double* weights,int channels,double factor,bool gate,double* v,double* d) const {
    for(int c=0;c<channels;c+=4){
      double values[4]={},slopes[4]={};
      for(int n=0;n<model_.radial_size;++n,weights+=4){
        for(int i=0;i<4;++i){
          values[i]+=rb_[n]*weights[i];
          if(Deriv)slopes[i]+=dr_[n]*weights[i];
        }
      }
      for(int i=0;i<std::min(4,channels-c);++i){
        if(gate){v[c+i]+=factor*values[i];if(Deriv)d[c+i]+=factor*slopes[i];}
        else {v[c+i]=values[i];if(Deriv)d[c+i]=slopes[i];}
      }
    }
  }

  void direct(double r,int ti,int tj,bool gate,int shell,bool deriv,double* v,double* d,
              bool constructing=false) {
    const auto &m=model_;
    const int C=m.species_count, F=m.radial_funcs, B=m.radial_size, channels=gate?G_:O_;
    const auto &scale=gate && !separate_.empty()?separate_:scales_;
    const auto &weights=gate?inner_:outer_;
    const int first=shell?1:0, end=shell?L_:1;
    if(gate || adaptive_){std::fill(v,v+rows(gate,shell),0.);if(deriv)std::fill(d,d+rows(gate,shell),0.);}
    for(int k=0;k<K_;++k) for(int l=first;l<end;++l) {
      const int mu=k*L_+l;
      if(!by_k_ || l==first) {
        const int ix=2*(by_k_?k:mu)*C*C+ti*C+tj;
        basis_.eval(r,scale[ix],scale[ix+C*C],k,rb_,dr_,deriv,shell!=0);
      }
      const double factor=gate?type_[ti*F+mu]*type_[tj*F+mu]:1.;
      // Pack fallback evaluations too. Preserve the original operation order
      // for all knot and midpoint acceptance decisions.
      const bool packed=adaptive_ && enabled_ && !constructing;
      if(!adaptive_ || (packed && gate)){
        const auto *w=(adaptive_?inner4_:weights).data()+(static_cast<std::size_t>(l)*K_+k)*((channels+3)/4)*B*4;
        const int offset=gate?(l-first)*G_:((l-first)*K_+k)*O_;
        if(deriv)contract_effect<true>(w,channels,factor,gate,v+offset,d+offset);
        else contract_effect<false>(w,channels,factor,gate,v+offset,nullptr);
        continue;
      }
      if(packed){
        const auto a=std::size_t(l*K_+k)*B*O_;
        const auto ab=source_species_?std::size_t(tj)*F*B*O_:0;
        const auto* types=m.radial_coeffs.data()+mu*(B+C)+B;
        const double pair=types[ti]*types[tj];
        const auto* base=outer_by_o_.data()+a;
        const auto* amp=amp_by_o_.data()+(ab+a)*(shared_n_?lanes_:1);
        const int offset=(l-first)*outer_stride()*O_;
        if(shared_n_){
          if(deriv)contract_adaptive<true,true>(v+offset,d+offset,base,amp,pair,B);
          else contract_adaptive<false,true>(v+offset,nullptr,base,amp,pair,B);
        }else{
          if(deriv)contract_adaptive<true,false>(v+offset,d+offset,base,amp,pair,B);
          else contract_adaptive<false,false>(v+offset,nullptr,base,amp,pair,B);
        }
        continue;
      }
      for(int c=0;c<channels;++c){
        const std::size_t row=(static_cast<std::size_t>(l)*channels+c)*K_+k;
        const double *w=weights.data()+row*B;
        if(!gate && adaptive_) {
          const int base=((l-first)*outer_stride())*O_+c;
          const auto &types=m.radial_coeffs;
          const double pair=types[mu*(B+C)+B+ti]*types[mu*(B+C)+B+tj];
          const int latent=shared_n_?lanes_:1;
          const auto species_offset=source_species_?static_cast<std::size_t>(tj)*L_*O_*K_:0;
          const double *amp=amplitude_.data()+(species_offset+row)*B*latent;
          for(int n=0;n<B;++n){
            const double value=pair*rb_[n], slope=deriv?pair*dr_[n]:0.;
            v[base]+=w[n]*value;
            if(deriv)d[base]+=w[n]*slope;
            for(int t=0;t<latent;++t){
              const int response=base+(1+(shared_n_?t:n))*O_;
              const double gain=amp[n*latent+t];
              v[response]+=gain*value;
              if(deriv)d[response]+=gain*slope;
            }
          }
          continue;
        }
        double a=0,b=0;
        for(int n=0;n<B;++n){a+=w[n]*rb_[n];if(deriv)b+=w[n]*dr_[n];}
        if(gate){const int idx=(l-first)*G_+c;v[idx]+=factor*a;if(deriv)d[idx]+=factor*b;}
        else {const int idx=((l-first)*K_+k)*O_+c;v[idx]=a;if(deriv)d[idx]=b;}
      }
    }
  }

  void build(Table& t,int ti,int tj,bool gate,int shell,std::size_t first=0,std::size_t limit=0) {
    const int width=rows(gate,shell);
    const double lo=model_.min_dist, hi=cutoff(shell), span=hi-lo;
    if(!(span>0.)){t.state=3;return;}
    const double intervals=std::ceil(span/spacing_);
    const auto rowbytes=2*sizeof(double)*static_cast<std::size_t>(width);
    if(!(intervals>=1 && intervals<static_cast<double>(std::numeric_limits<std::size_t>::max()))){
      t.state=2;return;
    }
    const auto total=static_cast<std::size_t>(intervals);
    t.intervals=limit ? std::min(limit,total-first) : total;
    if(t.intervals>=(budget_-stats_.bytes)/rowbytes){t.state=2;return;}
    t.step=span/total;
    const auto stride=2*static_cast<std::size_t>(width);
    std::vector<double> knots, mid;
    if(t.intervals+1>knots.max_size()/stride){t.state=2;return;}
    try {
      knots.resize((t.intervals+1)*stride);
      mid.resize(stride);
    } catch(const std::bad_alloc&) { t.state=2; return; }
    for(std::size_t i=0;i<=t.intervals;++i){
      auto *b=knots.data()+i*stride;
      const auto global_i=first+i;
      direct(global_i==total?hi:lo+global_i*t.step,ti,tj,gate,shell,true,b,b+width,true);
      if(!i)continue;
      const auto *a=b-stride;
      direct(lo+(global_i-0.5)*t.step,ti,tj,gate,shell,true,mid.data(),mid.data()+width,true);
      for(int j=0;j<width;++j){
        const double v=.5*(a[j]+b[j])+t.step*.125*(a[static_cast<std::size_t>(width)+j]-b[static_cast<std::size_t>(width)+j]);
        const double d=1.5*(b[j]-a[j])/t.step-.25*(a[static_cast<std::size_t>(width)+j]+b[static_cast<std::size_t>(width)+j]);
        if(!(std::abs(v-mid[j])<=1e-7*(1+std::abs(mid[j])) &&
             std::abs(d-mid[static_cast<std::size_t>(width)+j])<=1e-4*(1+std::abs(mid[static_cast<std::size_t>(width)+j])))){
          t.state=3;return;
        }
      }
    }
    t.knots.swap(knots);t.state=1;++stats_.tables;stats_.bytes+=t.knots.size()*sizeof(double);
  }
};
}}
#endif
