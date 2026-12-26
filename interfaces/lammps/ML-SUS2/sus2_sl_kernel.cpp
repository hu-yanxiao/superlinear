#include <type_traits>
#if defined(__AVX__)
#include <immintrin.h>
#endif
#include "sus2_sl_dense.h"
#include "sus2_sl_kernel.h"
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef SUS2_SL_ENABLE_BATCH_BLAS
#ifdef MLIP_INTEL_MKL
#include <mkl_cblas.h>
#else
#include <cblas.h>
#endif
#endif
#include "sus2_sl_zbl.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <chrono>
#include <limits>
#include <stdexcept>
namespace LAMMPS_NS { namespace SUS2SL {
namespace {
// Bound only the two Adaptive SIMD scratch arrays, not the model size.
// This also covers L=4, K=16 without increasing the static kernel stack.
constexpr int kAdaptiveLaneF=128;
inline int sus2_omp_tid() {
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}
inline int sus2_omp_nt() {
#ifdef _OPENMP
  return omp_get_num_threads();
#else
  return 1;
#endif
}
int h(int l,int m) { return l*l+l+m; }
// Normalized real solid-harmonic recurrence, including Cartesian derivatives.
// It remains regular on the polar axis and uses the native Condon-Shortley convention.
template<bool Derivatives>
void harmonics(const std::array<double,3>& x,int L,std::vector<double>& v,std::vector<double>& d) {
 const int H=(L+1)*(L+1); double r2=0; for(double a:x) r2+=a*a;
 const double r=std::sqrt(r2);
 if(!(r>0)) throw std::runtime_error("distributed EFS neighborhood contains an invalid source or distance");
 typedef std::complex<double> C; C s[49]{},ds[147]{}; s[0]=1;
 C u(x[0],x[1]),du[3]={C(1),C(0,1),C(0)};
 for(int m=1;m<=L;++m) {int i=h(m,m),p=h(m-1,m-1); double c=-(2*m-1);
  s[i]=c*u*s[p]; if(Derivatives)for(int a=0;a<3;++a) ds[3*i+a]=c*(du[a]*s[p]+u*ds[3*p+a]); }
 for(int m=0;m<=L;++m) {
  if(m<L) {int i=h(m+1,m),p=h(m,m); double c=2*m+1; s[i]=c*x[2]*s[p];
   if(Derivatives)for(int a=0;a<3;++a) ds[3*i+a]=c*((a==2?s[p]:C(0))+x[2]*ds[3*p+a]); }
  for(int l=m+2;l<=L;++l) {int i=h(l,m),p=h(l-1,m),q=h(l-2,m); double A=2*l-1,B=l+m-1,D=l-m;
   s[i]=(A*x[2]*s[p]-B*r2*s[q])/D;
   if(Derivatives)for(int a=0;a<3;++a) ds[3*i+a]=(A*((a==2?s[p]:C(0))+x[2]*ds[3*p+a])-B*(2*x[a]*s[q]+r2*ds[3*q+a]))/D; }
 }
 // The final (l,m) loop writes every positive/negative harmonic component.
 v.resize(H); if(Derivatives)d.resize(3*H);
 static const std::array<double,49> norm=[](){std::array<double,49>n{};const double pi=std::acos(-1.0);for(int l=0;l<=6;++l)for(int m=0;m<=l;++m){double ratio=1;for(int a=l-m+1;a<=l+m;++a)ratio/=a;n[h(l,m)]=std::sqrt((2*l+1)*ratio/(4*pi));}return n;}();
 double invpow=1;
 for(int l=0;l<=L;++l,invpow/=r) for(int m=0;m<=l;++m) {
  double n=norm[h(l,m)]*invpow;
  int i=h(l,m); C y=n*s[i]; double f=m?std::sqrt(2.0)*(m%2?-1:1):1;
  v[i]=f*y.real(); if(m) v[h(l,-m)]=f*y.imag();
  if(Derivatives)for(int a=0;a<3;++a) {C z=n*(ds[3*i+a]-double(l)*s[i]*x[a]/r2);
   d[3*i+a]=f*z.real(); if(m) d[3*h(l,-m)+a]=f*z.imag(); }
 }
}
template<bool Derivatives>
void low_harmonics(const std::array<double,3>& edge,double r,int L,std::vector<double>& v,std::vector<double>& d) {
 const int count=(L+1)*(L+1); v.resize(count); if(Derivatives)d.resize(3*count);
 const double ir=1.0/r,x=edge[0]*ir,y=edge[1]*ir,z=edge[2]*ir;
 if(L>=4) {
   fast_ops::eval_real_sh_scalar<Derivatives>(x,y,z,ir,L,v.data(),d.data());
   return;
 }
 {
  v[0]=0.28209479177387814;
  if(Derivatives){
   d[0]=(0 - 0*v[0]*x)*ir;
   d[1]=(0 - 0*v[0]*y)*ir;
   d[2]=(0 - 0*v[0]*z)*ir;
  }
 }
 if(L==0)return;
 {
  v[1]=0.48860251190291992*y;
  if(Derivatives){
   d[3]=(0 - 1*v[1]*x)*ir;
   d[4]=(0.48860251190291992 - 1*v[1]*y)*ir;
   d[5]=(0 - 1*v[1]*z)*ir;
  }
  v[2]=0.48860251190291992*z;
  if(Derivatives){
   d[6]=(0 - 1*v[2]*x)*ir;
   d[7]=(0 - 1*v[2]*y)*ir;
   d[8]=(0.48860251190291992 - 1*v[2]*z)*ir;
  }
  v[3]=0.48860251190291992*x;
  if(Derivatives){
   d[9]=(0.48860251190291992 - 1*v[3]*x)*ir;
   d[10]=(0 - 1*v[3]*y)*ir;
   d[11]=(0 - 1*v[3]*z)*ir;
  }
 }
 if(L==1)return;
 {
  v[4]=1.0925484305920792*x*y;
  if(Derivatives){
   d[12]=(1.0925484305920792*y - 2*v[4]*x)*ir;
   d[13]=(1.0925484305920792*x - 2*v[4]*y)*ir;
   d[14]=(0 - 2*v[4]*z)*ir;
  }
  v[5]=1.0925484305920792*y*z;
  if(Derivatives){
   d[15]=(0 - 2*v[5]*x)*ir;
   d[16]=(1.0925484305920792*z - 2*v[5]*y)*ir;
   d[17]=(1.0925484305920792*y - 2*v[5]*z)*ir;
  }
  v[6]=-0.31539156525251999*(x*x) - 0.31539156525251999*(y*y) + 0.63078313050503998*(z*z);
  if(Derivatives){
   d[18]=(-0.63078313050503998*x - 2*v[6]*x)*ir;
   d[19]=(-0.63078313050503998*y - 2*v[6]*y)*ir;
   d[20]=(1.26156626101008*z - 2*v[6]*z)*ir;
  }
  v[7]=1.0925484305920792*x*z;
  if(Derivatives){
   d[21]=(1.0925484305920792*z - 2*v[7]*x)*ir;
   d[22]=(0 - 2*v[7]*y)*ir;
   d[23]=(1.0925484305920792*x - 2*v[7]*z)*ir;
  }
  v[8]=0.54627421529603959*(x*x) - 0.54627421529603959*(y*y);
  if(Derivatives){
   d[24]=(1.0925484305920792*x - 2*v[8]*x)*ir;
   d[25]=(-1.0925484305920792*y - 2*v[8]*y)*ir;
   d[26]=(0 - 2*v[8]*z)*ir;
  }
 }
 if(L==2)return;
 {
  v[9]=1.7701307697799304*(x*x)*y - 0.59004358992664352*(y*y*y);
  if(Derivatives){
   d[27]=(3.5402615395598609*x*y - 3*v[9]*x)*ir;
   d[28]=(1.7701307697799304*(x*x) - 1.7701307697799304*(y*y) - 3*v[9]*y)*ir;
   d[29]=(0 - 3*v[9]*z)*ir;
  }
  v[10]=2.8906114426405543*x*y*z;
  if(Derivatives){
   d[30]=(2.8906114426405543*y*z - 3*v[10]*x)*ir;
   d[31]=(2.8906114426405543*x*z - 3*v[10]*y)*ir;
   d[32]=(2.8906114426405543*x*y - 3*v[10]*z)*ir;
  }
  v[11]=-0.45704579946446572*(x*x)*y + y*(-0.45704579946446572*(y*y) + 1.8281831978578629*(z*z));
  if(Derivatives){
   d[33]=(-0.91409159892893144*x*y - 3*v[11]*x)*ir;
   d[34]=(-0.45704579946446572*(x*x) - 1.3711373983933972*(y*y) + 1.8281831978578629*(z*z) - 3*v[11]*y)*ir;
   d[35]=(3.6563663957157257*y*z - 3*v[11]*z)*ir;
  }
  v[12]=-1.1195289977703462*(x*x)*z - 1.1195289977703462*(y*y)*z + 0.7463526651802308*(z*z*z);
  if(Derivatives){
   d[36]=(-2.2390579955406924*x*z - 3*v[12]*x)*ir;
   d[37]=(-2.2390579955406924*y*z - 3*v[12]*y)*ir;
   d[38]=(-1.1195289977703462*(x*x) - 1.1195289977703462*(y*y) + 2.2390579955406924*(z*z) - 3*v[12]*z)*ir;
  }
  v[13]=x*(-0.45704579946446572*(x*x) - 0.45704579946446572*(y*y) + 1.8281831978578629*(z*z));
  if(Derivatives){
   d[39]=(-1.3711373983933972*(x*x) - 0.45704579946446572*(y*y) + 1.8281831978578629*(z*z) - 3*v[13]*x)*ir;
   d[40]=(-0.91409159892893144*x*y - 3*v[13]*y)*ir;
   d[41]=(3.6563663957157257*x*z - 3*v[13]*z)*ir;
  }
  v[14]=1.4453057213202771*(x*x)*z - 1.4453057213202771*(y*y)*z;
  if(Derivatives){
   d[42]=(2.8906114426405543*x*z - 3*v[14]*x)*ir;
   d[43]=(-2.8906114426405543*y*z - 3*v[14]*y)*ir;
   d[44]=(1.4453057213202771*(x*x) - 1.4453057213202771*(y*y) - 3*v[14]*z)*ir;
  }
  v[15]=x*(0.59004358992664352*(x*x) - 1.7701307697799304*(y*y));
  if(Derivatives){
   d[45]=(1.7701307697799304*(x*x) - 1.7701307697799304*(y*y) - 3*v[15]*x)*ir;
   d[46]=(-3.5402615395598609*x*y - 3*v[15]*y)*ir;
   d[47]=(0 - 3*v[15]*z)*ir;
  }
 }
}
double at(const std::vector<double>& v,int i,double fallback=0) { return i>=0&&i<int(v.size())?v[i]:fallback; }
}
static bool effect_option(const char* name){
  const char* value=std::getenv(name);
  if(value && std::string(value)!="0" && std::string(value)!="1")
   throw std::runtime_error(std::string(name)+" must be 0 or 1");
  return !value || std::string(value)=="1";
}

Kernel::Kernel(const Model& m):model_(m),radial_(m.text("radial_basis_type"),m.min_dist,m.max_dist,m.radial_size,m.scaling,m.text("radial_cutoff_type","legacy"),m.integer("radial_cutoff_p",5),m.angular_max_dist,m.kmax) {
 m.validate(); gated_=m.boolean("two_layer_gate_enabled");
 gate_rank_=m.integer("two_layer_gate_k_rank"); outer_rank_=m.boolean("outer_k_rank1_enabled")?m.integer("outer_k_rank",1):0;
 gate_begin_=m.integer("two_layer_gate_k_rank_basic_begin"); outer_begin_=m.integer("outer_k_rank1_basic_begin");
 outer_product_=outer_rank_?m.integer("outer_k_rank1_product_begin"):0;
 weights_=m.numbers("two_layer_gate_weights"); gate_nodes_=m.integers("two_layer_gate_scalar_moment_indices"); body_=m.integers("two_layer_gate_scalar_body_orders");
 if(gate_nodes_.empty()) for(int q:m.integers("two_layer_gate_scalar_indices")) gate_nodes_.push_back(m.scalar_mapping.at(q));
 linear_=m.numbers("moment_coeffs"); gate_type_=m.numbers("two_layer_gate_type_coeffs"); gate_add_=m.numbers("two_layer_gate_additive_coeffs"); gate_radial_=m.numbers("two_layer_gate_radial_coeffs");
 const bool adaptive_mix=m.text("outer_radial_mode")=="adaptive-mix-basis";
 if(adaptive_mix || m.text("outer_radial_mode")=="effect-mix-basis") mix_.reset(new MixRadial(model_));
 else {scal_=m.numbers("scal_coeffs"); gate_scal_=m.numbers("two_layer_gate_scaling_coeffs");}
 gate_rank_weights_=m.numbers("two_layer_gate_k_rank_weights");outer_rank_weights_=m.numbers("outer_k_rank1_weights");species_=m.numbers("species_coeffs");bias_=m.numbers("shift_coeffs");body_mix_=m.numbers("two_layer_gate_body_mix_weights");
 if(gate_type_.empty()){gate_type_.resize(m.species_count*m.radial_funcs);for(int t=0;t<m.species_count;++t)for(int mu=0;mu<m.radial_funcs;++mu)gate_type_[t*m.radial_funcs+mu]=at(m.radial_coeffs,mu*(m.radial_size+m.species_count)+m.radial_size+t);}
 mix_tanh_=m.has("effect_gate_projection");
 dir_lmax_=m.integer("directional_gate_l_max");
 dir_transverse_=m.directional_transverse();
 dir_azimuth_=m.directional_azimuth();
 dir_cross_=m.directional_cross();
 dir_joint_=m.directional_joint();
 pure_=mix_ || m.text("outer_radial_mode")=="pure-matrix";mixing_=m.text("two_layer_gate_radial_mixing","none")=="full";
 adaptive_mode_=adaptive_mix || m.text("outer_radial_mode")=="adaptive-coefficients";feature_width_=gated_?m.radial_funcs:0;
 mix_banks_allowed_=effect_option("SUS2_SL_MIX_BANKS");
 mix_lanes_allowed_=effect_option("SUS2_SL_MIX_LANES");
 mix_reduce_=effect_option("SUS2_SL_CPU_FAST") && effect_option("SUS2_SL_MIX_REDUCE") && m.lmax<=4;
 mix_warp_allowed_=effect_option("SUS2_SL_MIX_WARP_CACHE");
 mix_tiles_allowed_=effect_option("SUS2_SL_CPU_FAST") && effect_option("SUS2_SL_MIX_TILES");
 adaptive_fast_=adaptive_mode_ && !mix_ && effect_option("SUS2_SL_CPU_FAST");
 adaptive_asym_=m.text("radial_basis_type")=="RBChebyshev_sss_asym";
 adaptive_lanes_=adaptive_fast_ && m.lmax<=4 && m.radial_size>0 && m.radial_size<=fast_ops::kMaxFastR &&
    m.radial_funcs==m.kmax*(m.lmax+1) && m.radial_funcs<=kAdaptiveLaneF &&
    (adaptive_asym_ || m.text("radial_basis_type")=="RBChebyshev_sss") &&
    m.text("radial_cutoff_type","legacy")=="legacy" && effect_option("SUS2_SL_ADAPTIVE_LANES");
 adaptive_pull_lanes_=adaptive_fast_ && m.lmax<=4 && m.radial_funcs>0 &&
    m.radial_funcs<=kAdaptiveLaneF && gate_type_.size()==std::size_t(m.species_count)*m.radial_funcs &&
    effect_option("SUS2_SL_ADAPTIVE_PULL");
 adaptive_tiles_allowed_=adaptive_fast_ && !mixing_ && effect_option("SUS2_SL_ADAPTIVE_TILES");
 adaptive_misses_=adaptive_lanes_ && outer_rank_>0 && outer_rank_<=m.kmax &&
    effect_option("SUS2_SL_ADAPTIVE_MISSES");
 adaptive_same_scale_=adaptive_fast_ && outer_rank_>0 && outer_rank_<=m.kmax && (gate_scal_.empty() || gate_scal_==scal_);
 const bool effect=gated_ && !adaptive_mode_ && (!pure_ || mix_);
#ifdef SUS2_SL_ENABLE_BATCH_BLAS
 batch_requested_=effect && mix_ && !dir_lmax_ && effect_option("SUS2_SL_EFFECT_BATCH_BLAS");
#endif
 effect_source_cache_=effect_option("SUS2_SL_EFFECT_SOURCE_CACHE") && effect;
 effect_forward_stream_=effect_option("SUS2_SL_EFFECT_FORWARD_STREAM") && effect;
 if(effect_source_cache_){
  const int C=m.species_count,F=m.radial_funcs,R=m.radial_size;
  effect_outer_type_.resize(std::size_t(C)*F);
  effect_gate_type_.resize(std::size_t(C)*F);
  effect_gate_add_.resize(std::size_t(C)*F);
  for(int t=0;t<C;++t)for(int mu=0;mu<F;++mu){
   const std::size_t index=std::size_t(t)*F+mu;
   effect_outer_type_[index]=at(m.radial_coeffs,mu*(R+C)+R+t);
   effect_gate_type_[index]=at(gate_type_,t*F+mu,at(gate_type_,t,1));
   effect_gate_add_[index]=at(gate_add_,t*F+mu,at(gate_add_,t,1));
  }
 }
 if(adaptive_mode_){adaptive_.reset(new Adaptive(m));feature_width_=adaptive_->signal_width();feature_nodes_.resize(feature_width_);for(int q=0;q<feature_width_;++q)feature_nodes_[q]=adaptive_->feature_moment_index(q);}
 const char* projected_comm=std::getenv("SUS2_SL_ADAPTIVE_PROJECTED_COMM");
 if(projected_comm && std::string(projected_comm)!="0" && std::string(projected_comm)!="1")
  throw std::runtime_error("SUS2_SL_ADAPTIVE_PROJECTED_COMM must be 0 or 1");
 // Adaptive models can exchange either the source projection or the raw features.
 // A tensor message also needs the raw feature vector on each receiving rank.
 if (adaptive_ && adaptive_->projection_width()>0 &&
     (!mixing_ || adaptive_mix) && !adaptive_->has_tensor()) {
   adaptive_projected_comm_ = projected_comm ? std::string(projected_comm)=="1"
       : !adaptive_mix || adaptive_->projection_width()<=feature_width_;
 }

 if(dir_lmax_){
   const int L=m.lmax+1,A=dir_lmax_+1;
   dir_begin_=gate_begin_+gate_rank_*(L*L-A*A);
   dir_width_=gate_rank_*(A*A-1);
   const int prefix=adaptive_projected_comm_?adaptive_->projection_width():feature_width_;
   if(dir_width_>std::numeric_limits<int>::max()-prefix)
     throw std::runtime_error("SUS2 embedded: directional communication width exceeds index capacity");
   dir_weights_=m.numbers("directional_gate_weights");
   dir_self_.resize(mix_->rows(true,1));
   dir_self_dr_.resize(dir_self_.size());
   if(dir_joint_){
    dir_forward_.resize(dir_self_.size());
    dir_forward_dr_.resize(dir_self_.size());
    dir_polar_.resize(std::size_t(3)*dir_lmax_*gate_rank_);
   }
   const int blocks=dir_azimuth_?sus2_azimuth::blocks(dir_lmax_,dir_cross_,dir_joint_):dir_lmax_*(dir_transverse_?2:1);
   if(m.directional_channels_cross()){
    const auto limits=m.directional_limits();
    channel_response_.reset(new directional_gate::ChannelResponse(limits.text(),gate_rank_));
    dir_features_.resize(limits.CrossWidth(gate_rank_));
    pair_cross_=effect_option("SUS2_SL_CPU_FAST") && effect_option("SUS2_SL_PAIR_CROSS");
    project_cross_=effect_option("SUS2_SL_CROSS_PROJECTION");
    dir_opposite_.resize(channel_response_->plan.one);
   } else dir_features_.resize(blocks*gate_rank_);
   dir_signal_.resize(adaptive_mix?adaptive_->projection_width():m.radial_funcs);
   dir_seed_.resize(dir_signal_.size());
 }
 if(!mix_)mixer_=m.numbers("two_layer_gate_radial_mixing_coeffs");
 std::string sm=m.text("scaling_map","LK");scaling_mode_=sm=="pair"?0:(sm=="L"?1:(sm=="K"?2:3));
 species_readout_=m.text("readout_mode")=="species";body_combo_=m.text("two_layer_gate_mode")=="mu-body-linear-combo";
 gate_readout_=m.numbers("two_layer_gate_readout_coeffs");
 body_count_=m.integer("two_layer_gate_body_order_max")-1;gate_readout_enabled_=m.boolean("two_layer_gate_readout_enabled");
 gate_product_begin_=m.integer("two_layer_gate_k_rank_product_begin",0);gate_product_end_=gate_rank_?m.integer("two_layer_gate_k_rank_product_end",outer_product_):outer_product_;
 if(!outer_rank_&&!gate_rank_)gate_product_end_=m.products.size();
 if(m.boolean("joint_readout_enabled"))joint_.reset(new JointReadout(m));
 total_cutoff_=m.max_dist;
 zbl_=m.boolean("zbl_enabled");
 if(zbl_) {
   const auto md=m.zbl();
   m.zbl_cutoffs(md,zbl_inner_,zbl_outer_);
   zbl_constants_.resize(zbl_outer_.size());
   sus2_sl_zbl::FillPairConstants(m.species_count,md.z.data(),zbl_constants_.data());
   total_cutoff_=std::max(total_cutoff_,*std::max_element(zbl_outer_.begin(),zbl_outer_.end()));
 }
 if(m.text("outer_radial_mode","legacy-plus-mixer")!="legacy-plus-mixer"&&!pure_&&!adaptive_mode_) throw std::runtime_error("SUS2 embedded: unknown outer radial mode");
 if(m.boolean("multi_layer_gate_enabled")||m.boolean("two_layer_gate_edge_l1_enabled")||m.boolean("two_layer_residual_enabled")) throw std::runtime_error("SUS2 embedded: multilayer, tensor-edge and residual modes are not implemented yet");
 if(gated_&&m.text("two_layer_gate_site_mode","neighbor")!="neighbor") throw std::runtime_error("SUS2 embedded: center-gate mode is not implemented yet");
 if(linear_.size()!=std::size_t(m.scalar_count)*(m.text("readout_mode")=="species"?m.species_count:1)) throw std::runtime_error("SUS2 embedded: invalid readout coefficient count");
 for(const auto&b:m.basic){basic_all_.push_back(int(basic_mu_.size()));if(b[1]==0)basic_l0_.push_back(int(basic_mu_.size()));basic_mu_.push_back(b[0]*(m.lmax+1)+b[1]);basic_sh_.push_back(h(b[1],b[2]));}
 // Only enter the packed loops for layouts whose indexing they implement.
 // The blocked legacy path applies the two shell envelopes separately.
 // Adaptive and directional messages keep their own communication layouts.
 const auto mode=m.text("outer_radial_mode","legacy-plus-mixer");
 blocked_ = effect_option("SUS2_SL_CPU_FAST") && !adaptive_mode_ && !dir_lmax_
     && !joint_ && (total_cutoff_==m.max_dist) && !mix_tanh_ && !gate_readout_enabled_
     && (mode=="effect-mix-basis" || (mode=="legacy-plus-mixer" && !mixing_))
     && m.lmax<=4 && m.radial_funcs<=fast_ops::kMaxFastF
     && m.radial_size<=fast_ops::kMaxFastR
     && (m.text("radial_basis_type")=="RBChebyshev_sss" ||
         m.text("radial_basis_type")=="RBChebyshev_sss_asym")
     && m.text("radial_cutoff_type","legacy")=="legacy";
 if(m.wbn())site_.reset(new SiteBilinear(m));
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
 if(m.has_effect_update()){
   const auto layout=m.effect_layout();
   if(site_){
     auto graph=std::make_unique<SiteGraph>();
     if(graph->build(m,outer_begin_,outer_product_,outer_rank_))site_graph_=std::move(graph);
   }
   if(layout.sides){
     if(!mix_ || !dir_lmax_ || adaptive_mode_ || !gate_rank_ || !outer_rank_)
       throw std::runtime_error("SO(2) transport requires directional Effect mix-basis");
     transport_.reset(new FrameTransport(layout,m.lmax+1,gate_rank_,outer_rank_,
                                        m.numbers("sl_attention_weights").data()));
   }
 }
#endif
 if(blocked_) {
   initialize_blocks(m);
   // The packed fused readout has no insertion point for a local update.
   if(site_)can_fused_outer_graph_=false;
   blocked_ = fast_basic_ready_ || mix_ != nullptr;
   if(blocked_ && mix_) blocked_mix_.reset(new BlockedMixRadial(model_));
 }
 if(mix_)return; // Both primitive stages are populated directly by the radial matrices.
 for(int gate=0;gate<2;++gate){const int rank=gate?gate_rank_:outer_rank_,begin=gate?gate_begin_:outer_begin_,H=(m.lmax+1)*(m.lmax+1);const auto&w=gate?gate_rank_weights_:outer_rank_weights_;auto&out=gate?gate_contraction_:outer_contraction_;
  for(int a=0;a<rank;++a)for(std::size_t b=0;b<m.basic.size();++b){int k=m.basic[b][0],l=m.basic[b][1],mm=m.basic[b][2];out.push_back({int(b),begin+rank*(H-(l+1)*(l+1))+(rank-1-a)*(2*l+1)+mm+l,at(w,(l*rank+a)*m.kmax+k,1)});}}
}
void Kernel::configure_radial(RadialTableMode m,double s,std::size_t n){
 const char*reverse=std::getenv("SUS2_SL_REVERSE_STREAM");
 if(reverse&&std::string(reverse)!="0"&&std::string(reverse)!="1")
  throw std::runtime_error("SUS2_SL_REVERSE_STREAM must be 0 or 1");
 const char*setting=std::getenv("SUS2_SL_EDGE_METADATA");
 if(setting&&std::string(setting)!="0"&&std::string(setting)!="1")
  throw std::runtime_error("SUS2_SL_EDGE_METADATA must be 0 or 1");
 const char* step_cache=std::getenv("SUS2_SL_STEP_RADIAL_CACHE");
 if(step_cache && std::string(step_cache)!="0" && std::string(step_cache)!="1")
  throw std::runtime_error("SUS2_SL_STEP_RADIAL_CACHE must be 0 or 1");
 step_radial_cache_enabled_=!step_cache || std::string(step_cache)=="1";
 step_radial_cache_auto_=!step_cache;
 step_radial_budget_=128*1024*1024;
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
 if(radial_override_)step_radial_budget_=radial_bytes_;
 else
#endif
 if(const char* budget=std::getenv("SUS2_SL_STEP_RADIAL_CACHE_MB")){
  char* end=nullptr;
  const unsigned long long mb=std::strtoull(budget,&end,10);
  if(!*budget || *end || *budget=='-' || mb>std::numeric_limits<std::size_t>::max()/1024/1024)
   throw std::runtime_error("Invalid SUS2_SL_STEP_RADIAL_CACHE_MB");
  step_radial_budget_=std::size_t(mb)*1024*1024;
 }
 const bool enabled=setting&&std::string(setting)=="1";
 reverse_stream_=!reverse||std::string(reverse)=="1";
 std::vector<EdgeMetadata>().swap(edge_metadata_);
 radial_mode_=m;edge_metadata_requested_=enabled;
 radial_.configure(m,s,n);
 if(blocked_mix_)blocked_mix_->configure(m,s,n);
 if(mix_) {
   mix_->configure(m,s,n);
   mix_contiguous_=mix_reduce_ && outer_rank_>=4 && outer_rank_<=16 &&
     (!adaptive_ || (m!=RadialTableMode::Direct && !dir_lmax_ && !adaptive_->has_tensor() && mix_->outer_stride()<=65)) &&
     effect_option("SUS2_SL_MIX_CHANNEL_SIMD");
   const auto option=std::getenv("SUS2_SL_CPU_FAST");
   bool pack=false;
#if defined(SUS2_SL_MKL_ILP64) || defined(SUS2_SL_CBLAS)
   const char* use=std::getenv("SUS2_SL_CROSS_BATCH");
   if(use && std::strcmp(use,"0") && std::strcmp(use,"1"))
     throw std::runtime_error("SUS2_SL_CROSS_BATCH must be 0 or 1");
   pack=channel_response_ && step_radial_cache_enabled_ && step_radial_budget_ &&
        (!use || std::strcmp(use,"0"));
#endif
   mix_->enable_fusion(!blocked_ && (!option || std::string(option)=="1"),pack);
   fuse_mix_=m==RadialTableMode::Direct && mix_->can_fuse();
   mix_banks_=m!=RadialTableMode::Direct && mix_banks_allowed_ && mix_->eligible();
   if(mix_banks_)mix_->index_tables();
   const bool lanes=mix_->enable_lanes((fuse_mix_ || mix_banks_) && mix_lanes_allowed_ &&
                                       step_radial_cache_enabled_ && step_radial_budget_);
   mix_lanes_=fuse_mix_ && lanes;
   mix_misses_=mix_banks_ && lanes && effect_option("SUS2_SL_MIX_MISSES");
 }
 if(mix_){
   // Directional projections reuse the same ordered inner curves in the
   // forward and adjoint passes.  Table lookup changes how the curves are
   // filled, not their [V0,D0,V+,D+] layout.  Keep the bounded cache (and
   // thus image pairing and BLAS projection) available in all radial modes.
   mix_cache_enabled_=step_radial_cache_enabled_ &&
       (adaptive_mode_ || (gated_ && (dir_lmax_ || m==RadialTableMode::Direct)));
   if(!blocked_)step_radial_cache_enabled_=false;
   frozen_enabled_=false;
   return;
 }
 if(m!=RadialTableMode::Direct){
  if(species_configured_)radial_.freeze(model_,active_species_);
  else radial_.freeze(model_);
 }
 frozen_enabled_=radial_.frozen_available();
 // Static frozen tables already store contracted radial values. Caching them
 // again adds edge traffic; retain step caching for gated models and direct
 // fallback, while an explicit 0/1 setting always overrides this default.
 if(step_radial_cache_auto_)step_radial_cache_enabled_=gated_ || !frozen_enabled_;
 metadata_cache_enabled_=enabled&&frozen_enabled_&&(gated_||(!pure_&&!adaptive_mode_));
}
void Kernel::configure_species(std::vector<int> species){
 std::sort(species.begin(),species.end());
 species.erase(std::unique(species.begin(),species.end()),species.end());
 for(int t:species)if(t<0||t>=model_.species_count)
  throw std::out_of_range("Radial table selection has an invalid model species ID");
 if(species_configured_&&species==active_species_)return;
 active_species_=std::move(species);species_configured_=true;
 std::vector<EdgeMetadata>().swap(edge_metadata_);
 if(mix_)return; // Contracted tables are populated lazily only for encountered pairs.
 if(radial_mode_!=RadialTableMode::Direct)radial_.freeze(model_,active_species_);
 frozen_enabled_=radial_.frozen_available();
 if(step_radial_cache_auto_)step_radial_cache_enabled_=gated_ || !frozen_enabled_;
 metadata_cache_enabled_=edge_metadata_requested_&&frozen_enabled_&&(gated_||(!pure_&&!adaptive_mode_));
}
int Kernel::communication_width()const{return (adaptive_projected_comm_?adaptive_->projection_width():feature_width_)+dir_width_;}
Kernel::EdgeMetadata* Kernel::edge_metadata(const Edge&e){
 if(edge_metadata_.empty())return nullptr;
 // All callers traverse the owned edges_ copy, including begin's gate pass.
 const std::size_t index=static_cast<std::size_t>(&e-edges_.data());
 return index<edge_metadata_.size()?&edge_metadata_[index]:nullptr;
}
template<bool Frozen,bool Derivatives,bool Materialize>
double Kernel::edge_basis(const Edge& e,bool gate,std::vector<double>& v,std::vector<double>& d) {
 const Model&m=model_; const int C=m.species_count,R=m.radial_size,L=m.lmax+1;
 EdgeMetadata*metadata=Frozen?edge_metadata(e):nullptr;double r;
 if(metadata)r=metadata->distance;else {double r2=0;for(double x:e.d)r2+=x*x;r=std::sqrt(r2);}
 const int pair=metadata?metadata->pair:types_[e.i]*C+types_[e.j];
 auto&y=y_scratch_;auto&dy=dy_scratch_;const double *rb=nullptr,*dr=nullptr;
 if(Materialize){v.resize(m.basic.size());if(Derivatives)d.resize(3*m.basic.size());}
 active_basic_=r>=m.max_dist?&basic_none_:(r>=m.angular_max_dist?&basic_l0_:&basic_all_);
 if(r>=m.max_dist){
  // The ordinary path overwrites all outputs; only this early exit needs zeros.
  if(Materialize){std::fill(v.begin(),v.end(),0.);if(Derivatives)std::fill(d.begin(),d.end(),0.);}
  return r;
 }
 const int active_L=r>=m.angular_max_dist?1:L;
 if(adaptive_fast_ || sparse_table_){
  if(!(r>0.))throw std::runtime_error("distributed EFS neighborhood contains an invalid source or distance");
  low_harmonics<Derivatives>(e.d,r,active_L-1,y,dy);
 }
 else harmonics<Derivatives>(e.d,active_L-1,y,dy);
 if(Materialize&&active_L<L){std::fill(v.begin(),v.end(),0.);if(Derivatives)std::fill(d.begin(),d.end(),0.);}
 const auto&scale=(gate&&!gate_scal_.empty())?gate_scal_:scal_;
 const auto& coeff=(gate&&!gate_radial_.empty())?gate_radial_:m.radial_coeffs;
 auto&rv=rv_scratch_;auto&rd=rd_scratch_;rv.resize(m.radial_funcs);rd.resize(m.radial_funcs);
 const std::size_t edge_index=std::size_t(&e-edges_.data());
 const std::size_t cache_slot=2*edge_index+std::size_t(gate);
 const bool cache_admitted=cache_slot<step_fixed_ready_.size();
 const bool cached=cache_admitted && step_fixed_ready_[cache_slot];
 const bool radial_derivatives=Derivatives || cache_admitted;
 // A direct gate pass with identical warps already computes the ordered
 // adaptive basis and its slope. Preserve both in the existing edge slot.
 double* outer_basis=gate && !Frozen && cache_admitted && adaptive_same_scale_ &&
     radial_mode_==RadialTableMode::Direct ?
     (edge_index*step_adaptive_width_<step_adaptive_radial_.size()?
        step_adaptive_radial_.data()+edge_index*step_adaptive_width_:nullptr):nullptr;
 double* cached_values=cache_admitted?step_fixed_radial_.data()+(adaptive_mode_?edge_index:cache_slot)*2*std::size_t(m.radial_funcs):nullptr;
 if(cached){
  std::copy(cached_values,cached_values+m.radial_funcs,rv.begin());
  if(Derivatives)std::copy(cached_values+m.radial_funcs,cached_values+2*m.radial_funcs,rd.begin());
 }else{
 if(active_L<L){std::fill(rv.begin(),rv.end(),0.);std::fill(rd.begin(),rd.end(),0.);}
 if(!Frozen||!radial_.eval_frozen(r,pair,gate,rv,rd,metadata?&metadata->interpolation:nullptr,radial_derivatives))for(int k=0;k<m.kmax;++k)for(int l=0;l<active_L;++l) {
  const int mu=k*L+l;
  int sb=scaling_mode_==2?k:(scaling_mode_==1?l:(scaling_mode_==0?0:mu));
  int sc=2*sb*C*C+pair;
  double slope=at(scale,sc,1),shift=at(scale,sc+C*C,0);
  // K/pair maps share exactly the same warp and basis k across all l.
  if(l==0||(l==1&&m.angular_max_dist!=m.max_dist)||scaling_mode_==1||scaling_mode_==3){
   if(adaptive_fast_)radial_.eval_view(r,slope,shift,k,rb,dr,radial_derivatives,l>0);
   else{
    radial_.eval(r,slope,shift,k,rb_scratch_,dr_scratch_,radial_derivatives,l>0);
    rb=rb_scratch_.data();dr=dr_scratch_.data();
   }
  }
  if(outer_basis && k<outer_rank_){
   const int shell=scaling_mode_==2?int(l>0 && m.angular_max_dist!=m.max_dist):l;
   if(shell==l){
    auto* dest=outer_basis+std::size_t(2)*R*(shell*outer_rank_+k);
    std::copy_n(rb,R,dest);std::copy_n(dr,R,dest+R);
   }
  }
  int stride=(gate&&!gate_radial_.empty())?R:R+C;int off=mu*stride;
  // Native radial coefficients are shared across center species.
  double a=0,da=0;for(int q=0;q<R;++q){a+=at(coeff,off+q)*rb[q];if(radial_derivatives)da+=at(coeff,off+q)*dr[q];}
  rv[mu]=a;rd[mu]=da;
 }
 if(cache_admitted){
  std::copy(rv.begin(),rv.end(),cached_values);
  std::copy(rd.begin(),rd.end(),cached_values+m.radial_funcs);
  step_fixed_ready_[cache_slot]=1;
 }
 }
 if(Materialize)for(int b:*active_basic_){int mu=basic_mu_[b],sh=basic_sh_[b];v[b]=rv[mu]*y[sh];if(Derivatives)for(int q=0;q<3;++q)d[3*b+q]=rd[mu]*e.d[q]/r*y[sh]+rv[mu]*dy[3*sh+q];}
 return r;
}
void Kernel::contract(double* v,bool gate,bool reverse)const {
 if(!gate&&(pure_||adaptive_mode_))return;
 const auto& rows=gate?gate_contraction_:outer_contraction_;
 for(const auto&r:rows){if(reverse)v[r.src]+=r.coefficient*v[r.dst];else v[r.dst]+=r.coefficient*v[r.src];}
}
template<bool Frozen,bool Derivatives>
void Kernel::edge_mixer(const Edge&e,std::vector<double>&v,std::vector<double>&d,std::vector<double>&s){
 const Model&m=model_;int L=m.lmax+1,H=L*L,O=outer_rank_,F=m.radial_funcs,R=m.radial_size,C=m.species_count;
 v.assign(O*H,0);if(Derivatives){d.assign(3*O*H,0);s.assign(O*H*F,0);}auto&y=y_scratch_;auto&dy=dy_scratch_;auto&rb=rb_scratch_;auto&dr=dr_scratch_;
 EdgeMetadata*metadata=Frozen?edge_metadata(e):nullptr;double r;
 if(metadata)r=metadata->distance;else {double r2=0;for(double a:e.d)r2+=a*a;r=std::sqrt(r2);}
 if(r>=m.max_dist)return;
 const int active_L=r>=m.angular_max_dist?1:L;harmonics<Derivatives>(e.d,active_L-1,y,dy);
 for(int l=0;l<active_L;++l)for(int k=0;k<m.kmax;++k){int mu=k*L+l;
  int sb=scaling_mode_==2?k:(scaling_mode_==1?l:(scaling_mode_==0?0:mu));int sc=2*sb*C*C+types_[e.i]*C+types_[e.j];
  radial_.eval(r,at(scal_,sc,1),at(scal_,sc+C*C),k,rb,dr,Derivatives,l>0);
  double c=at(m.radial_coeffs,mu*(R+C)+R+types_[e.i]),z=at(m.radial_coeffs,mu*(R+C)+R+types_[e.j]);
  double a=at(gate_add_,types_[e.j]*F+mu,at(gate_add_,types_[e.j],1)),signal=c*(z+(gated_?a*gate_[e.j*F+mu]:0));
  for(int o=0;o<O;++o){double w=0,dw=0;int base=((l*O+o)*m.kmax+k)*R;for(int b=0;b<R;++b){double q=mixer_.at(base+b);w+=q*rb[b];if(Derivatives)dw+=q*dr[b];}
   for(int mm=-l;mm<=l;++mm){int sh=h(l,mm),dst=O*(H-(l+1)*(l+1))+(O-1-o)*(2*l+1)+mm+l;v[dst]+=signal*w*y[sh];if(Derivatives){s[dst*F+mu]+=c*a*w*y[sh];for(int q=0;q<3;++q)d[dst*3+q]+=signal*(dw*e.d[q]/r*y[sh]+w*dy[3*sh+q]);}}
  }
 }
}
template<bool Reverse>
void Kernel::project_mix_tanh(int atom,double* moments){
 const int K=model_.kmax,F=model_.radial_funcs,Q=static_cast<int>(gate_nodes_.size());
 const double *up=weights_.data()+static_cast<std::size_t>(K)*Q;
 double *hidden=mix_hidden_.data()+static_cast<std::size_t>(atom)*K;
 for(int k=0;k<K;++k){
  const double* down=weights_.data()+static_cast<std::size_t>(k)*Q;
  double a=0;
  if(Reverse){
   for(int mu=0;mu<F;++mu)a+=up[mu*K+k]*gate_adj_[atom*F+mu];
   a*=1-hidden[k]*hidden[k];
   for(int q=0;q<Q;++q)moments[gate_nodes_[q]]+=a*down[q];
  }else{
   for(int q=0;q<Q;++q)a+=down[q]*moments[gate_nodes_[q]];
   hidden[k]=std::tanh(a);
   for(int mu=0;mu<F;++mu)gate_[atom*F+mu]+=up[mu*K+k]*hidden[k];
  }
 }
}

#ifdef SUS2_SL_ENABLE_BATCH_BLAS
#include "sus2_sl_effect_batch.inc"
#endif
// Match the cached prefix without assuming a sorted list or one image per
// atom pair. An unmatched edge (including a ghost) stays a complete directed
// evaluation. Skip very dense searches after 128 candidates per edge.
void Kernel::pair_local_images(const Edge* edges,std::size_t count){
 dir_partner_.clear();
 // A shared symmetric adjoint has lost which endpoint supplied each
 // energy seed. Keep both orientations on site-virial steps only.
 if(tally_ || !pair_cross_ || !mix_cache_stride_)return;
 if(count>std::size_t(std::numeric_limits<int>::max()) || count==0)return;
 try {
  dir_partner_.assign(count,0);
  // Centers within a tiled list are monotone. No other center can own
  // the opposite edge in this tile, regardless of its ghost index.
  const int lo=mix_tile_rows_?edges[0].i:0;
  const int hi=mix_tile_rows_?edges[count-1].i+1:owned_;
  std::vector<int> heads(hi-lo,-1),link(count,-1);
  for(int k=0;k<int(count);++k) {
   const auto& e=edges[k];
   if(e.j<lo || e.j>=hi || e.i==e.j)continue;
   const double r=std::sqrt(e.d[0]*e.d[0]+e.d[1]*e.d[1]+e.d[2]*e.d[2]);
   if(r>=model_.angular_max_dist)continue;
   int tries=0;
   for(int other=heads[e.j-lo];other>=0 && tries<128;other=link[other],++tries) {
    if(dir_partner_[other])continue;
    const auto& b=edges[other];
    if(b.j!=e.i || b.d[0]!=-e.d[0] || b.d[1]!=-e.d[1] || b.d[2]!=-e.d[2])continue;
    dir_partner_[other]=k+1;
    dir_partner_[k]=-other-1;
    break;
   }
   if(!dir_partner_[k]){link[k]=heads[e.i-lo];heads[e.i-lo]=k;}
  }
 }catch(const std::bad_alloc&){std::vector<int>().swap(dir_partner_);}
}

// A matching inverse image in a different outer tile still owns an
// immutable inner curve from the gate pass. Reuse its values and slopes
// only. Each tile keeps its own ordered projection and adjoint.
inline const double* Kernel::opposite_inner(const Edge* e,const double* local) {
 const auto L=std::size_t(model_.lmax+1);
 if(local)return local+4*L*L+2*gate_rank_;
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
 if(!global_partner_.empty()){
   const auto other=std::abs(global_partner_[e-edges_.data()]);
   if(other){
     const auto* row=inner_record(std::size_t(other-1));
     if(row)return row+(mix_inner_stride_>2*L*gate_rank_?4*L*L:0)+2*gate_rank_;
   }
 }
#endif
 return nullptr;
}

// Project the source moment onto the ray j -> i. Parity converts the
// available i -> j harmonics (and their derivatives) to the opposite ray.
// The self term uses the ordered reverse pair, even for periodic self images.
void Kernel::directional_forward(const Edge&e,double r,const double* y,bool derivatives,
                                 const double* direct,const double* opposite,double* mirrored,bool features_only){
 const auto count=std::size_t(dir_lmax_)*gate_rank_;
 // The current edge's inner response has already been evaluated. Only
 // equal species are guaranteed to share the ordered reverse warp.
 if(!opposite && types_[e.i]==types_[e.j])opposite=direct;
 if(opposite){
   std::copy_n(opposite,count,dir_self_.data());
   if(derivatives)std::copy_n(opposite+mix_->rows(true,1),count,dir_self_dr_.data());
 }else mix_->evaluate(r,types_[e.j],types_[e.i],true,1,derivatives,dir_self_.data(),dir_self_dr_.data());
 if(dir_joint_){
  if(direct) {
    std::copy_n(direct,count,dir_forward_.data());
    if(derivatives)std::copy_n(direct+mix_->rows(true,1),count,dir_forward_dr_.data());
  }else mix_->evaluate(r,types_[e.i],types_[e.j],true,1,derivatives,dir_forward_.data(),dir_forward_dr_.data());
  const auto nf=std::size_t(dir_lmax_)*gate_rank_;
  if(derivatives)std::copy_n(dir_forward_dr_.data(),nf,dir_polar_.data()+2*nf);
 }
 const sus2_azimuth::Response response{dir_lmax_,gate_rank_,dir_transverse_,dir_azimuth_,dir_cross_,dir_joint_,
        dir_signal_.size(),dir_features_.size(),dir_weights_.data(),nullptr,dir_frame_};
 const auto i=std::size_t(e.i)*dir_width_, j=std::size_t(e.j)*dir_width_;
 if(channel_response_){
  channel_response_->evaluate<false>(response,dir_z_.data()+i,dir_z_.data()+j,
      dir_self_.data(),y,dir_features_.data(),dir_polar_.data(),dir_forward_.data());
  const int width=static_cast<int>(dir_features_.size());
  const int one=channel_response_->plan.one;
  if(!features_only)for(std::size_t row=0;row<dir_signal_.size();++row){
    const double* w=dir_weights_.data()+row*width;
    const double common=directional_gate::project_row(w+one,dir_features_.data()+one,width-one);
    dir_signal_[row]=common+directional_gate::project_row(w,dir_features_.data(),one);
    if(mirrored)mirrored[row]=common+directional_gate::project_row(w,dir_polar_.data()+count,one);
  }
  if(mirrored){
    // Pack the second orientation's ordered self derivatives and both
    // longitudinal values. Reverse visits the same edge ordering.
    double* z=mirrored+dir_signal_.size();
    std::copy_n(dir_forward_dr_.data(),count,z);
    std::copy_n(dir_polar_.data()+count,count,z+count);
    std::copy_n(dir_polar_.data(),count,z+2*count);
    std::copy_n(dir_self_dr_.data(),count,z+3*count);
  }
  return;
 }
 response.forward(dir_z_.data()+i,dir_z_.data()+j,dir_self_.data(),y,
                  dir_features_.data(),dir_signal_.data(),dir_forward_.data(),dir_polar_.data());
}

void Kernel::directional_reverse(const Edge&e,double r,const double* y,const double* dy,
                                 std::array<double,3>& gradient,const double* first_seed,const double* projected){
 const sus2_azimuth::Response response{dir_lmax_,gate_rank_,dir_transverse_,dir_azimuth_,dir_cross_,dir_joint_,
        dir_signal_.size(),dir_features_.size(),dir_weights_.data(),nullptr,dir_frame_};
 const auto i=std::size_t(e.i)*dir_width_, j=std::size_t(e.j)*dir_width_;
 double *source=tally_ ? tally_->clear_source(dir_width_) : dir_z_adj_.data()+j;
 double dr;
 if(channel_response_){
  const auto width=dir_features_.size();
  const auto one=dir_opposite_.size();
  if(projected){
   std::copy_n(projected,width,dir_features_.data());
   if(first_seed)std::fill_n(dir_features_.data(),one,0.);
  }else std::fill(dir_features_.begin(),dir_features_.end(),0.);
  if(first_seed)std::fill(dir_opposite_.begin(),dir_opposite_.end(),0.);
  if(!projected || first_seed)for(std::size_t row=0;row<dir_seed_.size();++row){
   const double* w=dir_weights_.data()+row*width;
   const double z=dir_seed_[row];
   for(std::size_t k=0;k<one;++k)dir_features_[k]+=z*w[k];
   if(first_seed)for(std::size_t k=0;k<one;++k)dir_opposite_[k]+=first_seed[row]*w[k];
   if(projected)continue;
   const double sum=z+(first_seed?first_seed[row]:0.);
   for(std::size_t k=one;k<width;++k)dir_features_[k]+=sum*w[k];
  }
  dr=channel_response_->evaluate<true>(response,dir_z_.data()+i,dir_z_.data()+j,
      dir_self_dr_.data(),y,dir_features_.data(),dir_polar_.data(),dir_polar_.data()+2*dir_lmax_*gate_rank_,
      dy,dir_z_adj_.data()+i,source,&gradient,first_seed?dir_opposite_.data():nullptr);
 } else dr=response.reverse(dir_z_.data()+i,dir_z_.data()+j,dir_self_dr_.data(),
         y,dy,dir_seed_.data(),dir_features_.data(),dir_z_adj_.data()+i,source,gradient,dir_polar_.data());
 if(tally_)AtomicVirial::scatter(tally_->direction,e.d,e.j,dir_width_,source,dir_z_adj_.data());
 for(int q=0;q<3;++q)gradient[q]+=dr*e.d[q]/r;
}

#include "sus2_sl_cross_batch.inc"

// A full set of output channels shares the same harmonic and radial
// source row. Lane order is n,o locally and o,n on the wire.
static void reorder_adaptive_columns(double* values,int atoms,int L,int O,int N,bool reverse,
                                     const unsigned char* active) {
 alignas(64) double tmp[64*16];
 for(int i=0;i<atoms;++i){
  if(active && !active[i])continue;
  for(int l=0;l<L;++l){
   auto* q=values+(std::size_t(i)*L+l)*O*N;
   if(reverse)for(int o=0;o<O;++o)for(int t=0;t<N;++t)tmp[o*N+t]=q[t*O+o];
   else for(int t=0;t<N;++t)for(int o=0;o<O;++o)tmp[t*O+o]=q[o*N+t];
   std::copy_n(tmp,std::size_t(O)*N,q);
  }
 }
}

template<int Channels,bool Reverse,bool AdaptiveMix>
static inline void contract_output_channels(
 int rank,int width,int l,int L,int H,const double* __restrict values,const double* __restrict slopes,
 double* __restrict direction_adj,
 const std::array<double,4>* __restrict coeff,double* __restrict gate_adj,
 const double* __restrict signals,double* __restrict signals_adj,bool shared,
 const double* __restrict y,const double* __restrict dy,const double* __restrict d,
 double r,double* __restrict row,double* __restrict gradient) {
 const int O=Channels?Channels:rank;
 const int nm=2*l+1;
 const int base=O*(H-l*l);
 alignas(64) double val[16]={},slope[16]={},seed[16]={};
 if(Reverse)for(int a=0;a<O;++a){
  const auto* h=row+base-(a+1)*nm;
  for(int j=0;j<nm;++j)seed[a]+=h[j]*y[j];
 }
 if(AdaptiveMix){
  for(int a=0;a<O;++a){
   val[a]=values[a];
   if(Reverse)slope[a]=slopes[a];
  }
  for(int lane=0;lane<width-1;++lane){
   const int start=(lane+1)*O;
   if(shared){
    const double signal=signals[lane];
    double g=0.;
    #pragma omp simd reduction(+:g)
    for(int a=0;a<O;++a){
     val[a]+=signal*values[start+a];
     if(Reverse){
      slope[a]+=signal*slopes[start+a];
      g+=seed[a]*values[start+a];
     }
    }
    if(Reverse)signals_adj[lane]+=g;
   }else{
    #pragma omp simd
    for(int a=0;a<O;++a){
     const int pos=lane*O+a;
     const double signal=signals[pos];
     val[a]+=signal*values[start+a];
     if(Reverse){
      slope[a]+=signal*slopes[start+a];
      signals_adj[pos]+=seed[a]*values[start+a];
     }
    }
   }
  }
 }else{
  for(int k=0;k<width;++k){
   const int mu=k*L+l,idx=k*O;
   const auto& c=coeff[mu];
   const double signal=c[0]*c[3],coupling=c[0]*c[2];
   double g=0.;
   #pragma omp simd reduction(+:g)
   for(int a=0;a<O;++a){
    const double v=values[idx+a];
    val[a]+=signal*v;
    if(Reverse){
     slope[a]+=signal*slopes[idx+a];
     g+=seed[a]*coupling*v;
    }
   }
   if(Reverse){
    gate_adj[mu]+=g;
    if(direction_adj)direction_adj[k]+=g;
   }
  }
 }
 if(Reverse){
  double da[9]{},dr=0.;
  for(int a=0;a<O;++a){
   dr+=seed[a]*slope[a];
   const auto* h=row+base-(a+1)*nm;
   for(int j=0;j<nm;++j)da[j]+=val[a]*h[j];
  }
  for(int q=0;q<3;++q)gradient[q]+=dr*d[q]/r;
  for(int j=0;j<nm;++j)for(int q=0;q<3;++q)gradient[q]+=da[j]*dy[3*j+q];
 }else for(int a=0;a<O;++a){
  auto* h=row+base-(a+1)*nm;
  for(int j=0;j<nm;++j)h[j]+=val[a]*y[j];
 }
}

template<bool Gate,bool Reverse,bool AdaptiveMix,bool Moments>
void Kernel::mix_edges(std::size_t offset,std::size_t count){
 static_assert(!Moments || (Gate && Reverse && !AdaptiveMix),"Virial rows require the inner pullback");
 const Edge* list=offset?edges_.data()+offset:edges_.data();
 count=std::min(count,edges_.size()-offset);
#ifdef SUS2_SL_ENABLE_BATCH_BLAS
 if(!AdaptiveMix && batch_active_){batch_mix_edges<Gate,Reverse>();return;}
#endif
 const auto&m=model_;
 const int L=m.lmax+1,H=L*L,F=m.radial_funcs,M=m.moments;
 const int rank=Gate?gate_rank_:outer_rank_,begin=Gate?gate_begin_:outer_begin_;
 const int stride=Gate?1:mix_->outer_stride();
 const int pw=AdaptiveMix?adaptive_->projection_width():0;
 const bool tensor=AdaptiveMix && adaptive_->has_tensor();
 auto& array=Gate?(Reverse?gate_moment_adj_:gate_moments_):(Reverse?outer_adj_:outer_moments_);
 const bool compact=Gate && mix_tile_rows_;
 const auto records=mix_cache_stride_?std::min(count,mix_edge_cache_.size()/mix_cache_stride_):0;
 const std::size_t cached=Gate?0:records;
 const int tile=cached && project_cross_ ? dense::tile(static_cast<int>(std::min<std::size_t>(128,cached)),
                    dir_features_.size(),dir_signal_.size(),projection_batch_) : 0;
 if(!Reverse && tile){
  if(radial_mode_!=RadialTableMode::Direct){
   for(std::size_t a=0;a<cached;++a){
    const auto& e=list[a];const auto& d=e.d;
    mix_->admit_outer(std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]),types_[e.i],types_[e.j]);
   }
  }
  batch_cross_signals<false>(list,cached,tile);
 }
 const auto first_edge=!AdaptiveMix && mix_->cross_packed()?cached:0;
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
 if(!Gate && !Reverse && transport_)transport_->begin(count);
#endif
 if(first_edge)batch_cross_outer<Reverse>(list,first_edge,tile!=0);
 std::size_t filled=0;
 const auto lane_end=Gate && !Reverse && (mix_lanes_ || mix_misses_) && compact
    ?std::min(count,(mix_edge_cache_.size()-mix_tile_rows_*mix_cache_stride_)/mix_inner_stride_)
    :records;
 constexpr std::size_t chunk=256;
 unsigned char masks[chunk];
 std::size_t miss_from=0,miss_end=0;
 // The probe never builds a key or advances table accounting. A shell
 // charged here bypasses only its own scalar evaluation. A hit in the
 // other shell still overwrites the precomputed value and slope.
 const bool gather=!Reverse && mix_misses_ &&
     (mix_->stats().domain_fallbacks || mix_->stats().memory_fallbacks);
 for(std::size_t ei=first_edge;ei<count;++ei){
  if(gather && ei>=miss_end && ei<lane_end){
    miss_from=ei;
    miss_end=std::min(lane_end,ei+chunk);
    fill_split_lanes(offset+ei,ei,miss_end-ei,Gate?MixRadial::Inner:MixRadial::Outer,masks);
  }
  if(Gate && !Reverse && mix_lanes_ && ei>=filled && ei+8<=lane_end){
   const auto stage=compact?MixRadial::Inner:MixRadial::Both;
   if(m.angular_max_dist<m.max_dist){
    filled=std::min(lane_end,ei+128);
    fill_split_lanes(ei,ei,filled-ei,stage);
   }else if(fill_mix_lanes(ei,ei,stage))filled=ei+8;
  }
  const auto& e=list[ei];
  const double r=std::sqrt(e.d[0]*e.d[0]+e.d[1]*e.d[1]+e.d[2]*e.d[2]);
  if(r>=m.max_dist)continue;
  const bool moment=Reverse && !Gate && tally_;
  double *source_adj=nullptr, *projection_adj=nullptr;
  if(Reverse && !Gate) {
   if(!AdaptiveMix || tensor) {
    source_adj=moment ? tally_->signal.data() : gate_adj_.data()+std::size_t(e.j)*feature_width_;
    if(moment)std::fill_n(source_adj,feature_width_,0.);
   }
   if(AdaptiveMix) {
    projection_adj=moment ? tally_->projection.data() : adaptive_projected_adj_.data()+std::size_t(e.j)*pw;
    if(moment)std::fill_n(projection_adj,pw,0.);
   }
  }
  const int active=r<m.angular_max_dist?L:1;
  double* small=compact?inner_record(ei):nullptr;
  double *cache=compact ? (mix_inner_stride_>2*std::size_t(L)*gate_rank_?small:nullptr)
                         : (ei<records ? mix_edge_cache_.data()+ei*mix_cache_stride_:nullptr);
  // Long l=0 edges still query all directional orders of the source.
  const int angular=std::max(active,dir_lmax_+1);
  if(cache && Gate && !Reverse){
   if(angular<=fast_ops::kMaxFastL+1)low_harmonics<true>(e.d,r,angular-1,y_scratch_,dy_scratch_);
   else harmonics<true>(e.d,angular-1,y_scratch_,dy_scratch_);
   std::copy_n(y_scratch_.data(),angular*angular,cache);
   std::copy_n(dy_scratch_.data(),3*angular*angular,cache+H);
  }else if(!cache){
   if(angular<=fast_ops::kMaxFastL+1)low_harmonics<Reverse>(e.d,r,angular-1,y_scratch_,dy_scratch_);
   else harmonics<Reverse>(e.d,angular-1,y_scratch_,dy_scratch_);
  }
  const double *y=cache?cache:y_scratch_.data(),*dy=cache?cache+H:dy_scratch_.data();
  double* curves=cache?cache+4*H:small;
  if(Gate && !Reverse && curves && fuse_mix_ && ei>=filled)
   mix_->fused(r,types_[e.i],types_[e.j],curves,compact?MixRadial::Inner:MixRadial::Both,
               compact && mix_warp_width_ ? curves+2*L*gate_rank_ : nullptr);
  const int partner=!Gate && ei<dir_partner_.size()?dir_partner_[ei]:0;
  double *saved=nullptr,*first_seed=nullptr;
  if(!Gate && dir_lmax_){
   // Save the projected response and reverse-pair slopes. Joint models
   // also retain both axial values and the forward-pair slopes. Rebuild
   // all transverse derivatives from endpoint blocks and harmonics.
   const auto ns=dir_signal_.size(),nf=std::size_t(dir_lmax_)*gate_rank_;
   const auto tail=cache?mix_cache_stride_-ns-nf-dir_polar_.size():0;
   saved=cache?cache+tail:nullptr;
   double* other=partner?mix_edge_cache_.data()+std::size_t(std::abs(partner)-1)*mix_cache_stride_:nullptr;
   if(partner<0)first_seed=other+tail;
   if(tile && saved){
    std::copy_n(saved,ns,dir_signal_.data());
   }else if((Reverse || partner<0) && saved){
    std::copy_n(saved,ns,dir_signal_.data());
    std::copy_n(saved+ns,nf,dir_self_dr_.data());
    if(dir_joint_)std::copy_n(saved+ns+nf,dir_polar_.size(),dir_polar_.data());
   }else{
    directional_forward(e,r,y,Reverse || saved,
        cache && active>1 ? cache+4*H+2*gate_rank_:nullptr,
        opposite_inner(&e,other),other?other+tail:nullptr);
    if(saved){
     std::copy_n(dir_signal_.data(),ns,saved);
     std::copy_n(dir_self_dr_.data(),nf,saved+ns);
     if(dir_joint_)std::copy_n(dir_polar_.data(),dir_polar_.size(),saved+ns+nf);
    }
   }
   if(Reverse)std::fill(dir_seed_.begin(),dir_seed_.end(),0.);
  }
  const unsigned char mask=ei<miss_end ? masks[ei-miss_from] : 0;
  if(mask)mix_->charge_analytic(r,mask);
  const bool bank=!Reverse && mix_banks_ && curves && !mask &&
      mix_->fallback_bank(r,types_[e.i],types_[e.j],Gate,curves);
  if(curves && !Gate)curves+=2*L*gate_rank_;
  if(!Gate && !AdaptiveMix){
   prepare_edge_coefficients<false>(e);
   if(dir_lmax_)for(int mu=0;mu<F;++mu){
    auto& c=edge_coeff_scratch_[mu];
    c[3]+=c[2]*dir_signal_[(mu%L)*m.kmax+mu/L];
   }
  }
  auto* row=array.data()+e.i*M+begin;
  std::array<double,3> gradient{{0,0,0}};
  AtomicVirial::Gradient correction;
  if(Moments)correction={};
  for(int shell=0;shell<(active==1?1:2);++shell){
   const int width=mix_->rows(Gate,shell);
   double *values=curves,*slopes=curves?curves+width:nullptr;
   if(!curves){
    mix_values_.resize(width);if(Reverse)mix_derivatives_.resize(width);
    values=mix_values_.data();slopes=mix_derivatives_.data();
   }
   if(!curves || (!Reverse && !fuse_mix_ && !bank && !(mask&(1<<shell))))
    mix_->evaluate(r,types_[e.i],types_[e.j],Gate,shell,Reverse || curves,values,slopes);
   if(curves)curves+=2*width;
   const int first=shell?1:0,last=shell?active:1;
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
   // Scalar l=0 still uses the unmodified radial path. All other orders
   // share one bond frame and a single pullback to the projected gate.
   if(!Gate && !AdaptiveMix && shell && transport_){
    double* amp=transport_->amplitude.data();
    std::fill_n(amp+rank,(L-1)*rank,0.);
    for(int l=1;l<L;++l)for(int k=0;k<stride;++k){
     const auto& c=edge_coeff_scratch_[k*L+l];
     const double signal=c[0]*c[3];
     const auto* v=values+((l-1)*stride+k)*rank;
     for(int o=0;o<rank;++o)amp[l*rank+o]+=signal*v[o];
    }
    if(!Reverse)transport_->forward(e.i,e.j,ei,y,amp,row);
    else{
     const auto* da=transport_->reverse(e.i,e.j,ei,y,dy,amp,row,gradient);
     double dr=0.;
     for(int l=1;l<L;++l)for(int k=0;k<stride;++k){
      const int mu=k*L+l,base=((l-1)*stride+k)*rank;
      const auto& c=edge_coeff_scratch_[mu];
      double value=0.,slope=0.;
      for(int o=0;o<rank;++o){
       const double u=da[l*rank+o];
       value+=u*values[base+o];slope+=u*slopes[base+o];
      }
      const double adj=c[0]*c[2]*value;
      source_adj[mu]+=adj;
      dir_seed_[l*stride+k]+=adj;
      dr+=c[0]*c[3]*slope;
     }
     for(int q=0;q<3;++q)gradient[q]+=dr*e.d[q]/r;
    }
    continue;
   }
#endif
   // Each harmonic and its spatial derivative are shared by all
   // output channels of this l. Pull their adjoints back once per l.
   auto pull=[&](int l,double dr,const double* angular_adj) {
    for(int q=0;q<3;++q)gradient[q]+=dr*e.d[q]/r;
    for(int j=0;j<2*l+1;++j)for(int q=0;q<3;++q)
     gradient[q]+=angular_adj[j]*dy[3*(l*l+j)+q];
   };
   if(Moments) {
    // Same inner basis and shell order as the energy pullback. Share
    // Y, dY, R, R' and the edge lookup across the three moments.
    const auto* seeds=virial_store_->panel.data()+std::size_t(e.i)*rank*H;
    for(int l=first;l<last;++l)for(int a=0;a<rank;++a) {
     const int idx=(l-first)*rank+a;
     const int b=rank*(H-(l+1)*(l+1))+(rank-1-a)*(2*l+1);
     const double v=values[idx],dr=slopes[idx]/r;
     for(int j=0;j<2*l+1;++j) {
      const int sh=l*l+j;
      const double u=dr*y[sh];
      AtomicVirial::add_gradient(correction,seeds[b+j],u*e.d[0]+v*dy[3*sh],
                                 u*e.d[1]+v*dy[3*sh+1],u*e.d[2]+v*dy[3*sh+2]);
     }
    }
    continue;
   }
   if(Gate && Reverse && mix_reduce_ && rank>=2) {
    for(int l=first;l<last;++l) {
     const int nm=2*l+1;
     double da[9]{},dr=0.;
     for(int a=0;a<rank;++a) {
      const int b=rank*(H-(l+1)*(l+1))+(rank-1-a)*nm;
      const int idx=(l-first)*rank+a;
      double dv=0.;
      for(int j=0;j<nm;++j){
       dv+=row[b+j]*y[l*l+j];
       da[j]+=row[b+j]*values[idx];
      }
      dr+=dv*slopes[idx];
     }
     pull(l,dr,da);
    }
    continue;
   }
   if(!Gate && mix_contiguous_){
    const bool shared=AdaptiveMix && !adaptive_->mix_projection_start(0,1);
    for(int l=first;l<last;++l){
     const auto src=AdaptiveMix?std::size_t(e.j)*pw+adaptive_->mix_projection_start(l,0):0;
     const int row_offset=(l-first)*stride*rank;
     const auto run=[&](auto channels){
      contract_output_channels<decltype(channels)::value,Reverse,AdaptiveMix>(
        rank,stride,l,L,H,values+row_offset,Reverse?slopes+row_offset:nullptr,
        !AdaptiveMix && Reverse && dir_lmax_?dir_seed_.data()+l*stride:nullptr,
        edge_coeff_scratch_.data(),!AdaptiveMix && Reverse?source_adj:nullptr,
        AdaptiveMix?adaptive_projected_.data()+src:nullptr,
        AdaptiveMix && Reverse?projection_adj+adaptive_->mix_projection_start(l,0):nullptr,shared,
        y+l*l,Reverse?dy+3*l*l:nullptr,e.d.data(),r,row,gradient.data());
     };
     if(rank==8)run(std::integral_constant<int,8>{});
     else if(rank==16)run(std::integral_constant<int,16>{});
     else run(std::integral_constant<int,0>{});
    }
    continue;
   }
   if(!Gate && rank>=4 && (!AdaptiveMix || (!dir_lmax_ && !tensor))){
    for(int l=first;l<last;++l){
     double da[9]{},dr=0.;
     for(int start=0;start<rank;start+=4){
      const int count=std::min(4,rank-start);
      double val[4]{},slope[4]{},seed[4]{};
      const int nm=2*l+1;
      const int base=rank*(H-(l+1)*(l+1))+(rank-1-start)*nm;
      if(Reverse)for(int a=0;a<count;++a)for(int j=0;j<nm;++j)
       seed[a]+=row[base-a*nm+j]*y[l*l+j];
      if(AdaptiveMix){
       // Model projections retain [l,o,lane] order (o is broadcast for
       // shared-o). Walk four neighboring outputs of each curve row.
       const int lanes=stride-1;
       const int pitch=adaptive_->mix_projection_start(0,1);
       const auto src=std::size_t(e.j)*pw+adaptive_->mix_projection_start(l,start);
       const double* projected=adaptive_projected_.data()+src;
       double* projected_adj=Reverse?projection_adj+adaptive_->mix_projection_start(l,start):nullptr;
       const int base_row=(l-first)*stride*rank+start;
       for(int a=0;a<count;++a){
        val[a]=values[base_row+a];
        if(Reverse)slope[a]=slopes[base_row+a];
       }
       for(int lane=0;lane<lanes;++lane){
        const int idx=base_row+(lane+1)*rank;
        for(int a=0;a<count;++a){
         const int pos=a*pitch+lane;
         const double signal=projected[pos];
         val[a]+=signal*values[idx+a];
         if(Reverse){
          slope[a]+=signal*slopes[idx+a];
          projected_adj[pos]+=seed[a]*values[idx+a];
         }
        }
       }
      }else for(int k=0;k<stride;++k){
       int mu=k*L+l,idx=((l-first)*stride+k)*rank+start;
       const auto& c=edge_coeff_scratch_[mu];
       double signal=c[0]*c[3],coupling=c[0]*c[2],adj=0;
       for(int a=0;a<count;++a){
        double curve=values[idx+a];
        val[a]+=signal*curve;
        if(Reverse){slope[a]+=signal*slopes[idx+a];adj+=seed[a]*coupling*curve;}
       }
       if(Reverse){
        source_adj[mu]+=adj;
        if(dir_lmax_)dir_seed_[l*m.kmax+k]+=adj;
       }
      }
      for(int a=0;a<count;++a){
       if(Reverse && mix_reduce_){
        dr+=seed[a]*slope[a];
        for(int j=0;j<nm;++j)da[j]+=row[base-a*nm+j]*val[a];
       }else if(Reverse){
        for(int q=0;q<3;++q)gradient[q]+=seed[a]*slope[a]*e.d[q]/r;
        for(int j=0;j<nm;++j)for(int q=0;q<3;++q)
         gradient[q]+=row[base-a*nm+j]*val[a]*dy[3*(l*l+j)+q];
       }else for(int j=0;j<nm;++j)row[base-a*nm+j]+=val[a]*y[l*l+j];
      }
     }
     if(Reverse && mix_reduce_)pull(l,dr,da);
    }
    continue;
   }
   for(int l=first;l<last;++l) for(int a=0;a<rank;++a){
    double v=0,d=0;
    const int offset=rank*(H-(l+1)*(l+1))+(rank-1-a)*(2*l+1);
    const double *message=y+l*l;
    double tensor_message[9];  // 2*lmax+1, with lmax <= 4 checked by the loader.
    if(tensor){
     for(int j=0;j<2*l+1;++j)
      tensor_message[j]=message[j]+adaptive_->mix_tensor(l,a,j,gate_.data()+e.j*feature_width_);
     message=tensor_message;
    }
    double angular_seed=0;
    if(Reverse)for(int j=0;j<2*l+1;++j)angular_seed+=row[offset+j]*message[j];
    const int base=(l-first)*stride*rank+a;
    if(AdaptiveMix){
     // Row zero is W contracted with the basis. Each subsequent row is a
     // response to one h lane, already summed over all input k.
     v=values[base];
     if(Reverse)d=slopes[base];
     const int start=adaptive_->mix_projection_start(l,a);
     const auto projection=static_cast<std::size_t>(e.j)*pw+start;
     for(int lane=1;lane<stride;++lane){
      const int idx=base+lane*rank;
      const auto source=projection+lane-1;
      double signal=adaptive_projected_[source];
      const int lane_row=start+lane-1;
      if(dir_lmax_)signal+=dir_signal_[lane_row];
      v+=signal*values[idx];
      if(Reverse){
       d+=signal*slopes[idx];
       projection_adj[lane_row]+=angular_seed*values[idx];
       if(dir_lmax_)dir_seed_[lane_row]+=angular_seed*values[idx];
      }
     }
    }else{
     for(int k=0;k<stride;++k){
      const int idx=base+k*rank;
      double signal=1.;
      if(!Gate){
       const int mu=k*L+l;
       const auto& c=edge_coeff_scratch_[mu];
       signal=c[0]*c[3];
       if(Reverse){
        const double adj=angular_seed*c[0]*c[2]*values[idx];
        source_adj[mu]+=adj;
        if(dir_lmax_)dir_seed_[l*m.kmax+k]+=adj;
       }
      }
      v+=signal*values[idx];
      if(Reverse)d+=signal*slopes[idx];
     }
    }
    if(Reverse){
     for(int q=0;q<3;++q)gradient[q]+=angular_seed*d*e.d[q]/r;
     for(int j=0;j<2*l+1;++j)for(int q=0;q<3;++q)
      gradient[q]+=row[offset+j]*v*dy[3*(l*l+j)+q];
     if(tensor)for(int j=0;j<2*l+1;++j)
      adaptive_->mix_tensor(l,a,j,gate_.data()+e.j*feature_width_,row[offset+j]*v,source_adj);
    }else for(int j=0;j<2*l+1;++j)row[offset+j]+=v*message[j];
   }
  }
  if(moment){
   if(source_adj)AtomicVirial::scatter(tally_->gate,e.d,e.j,feature_width_,source_adj,gate_adj_.data());
   if(projection_adj)AtomicVirial::scatter(tally_->projected,e.d,e.j,pw,projection_adj,adaptive_projected_adj_.data());
  }
  if(!Gate && Reverse && dir_lmax_){
   // The first signal has been consumed. Its old storage can now hold
   // the seed needed at the second visit, with no second per-edge array.
   if(partner>0 || (tile && saved))std::copy(dir_seed_.begin(),dir_seed_.end(),saved);
   else directional_reverse(e,r,y,dy,gradient,first_seed);
  }
  if(Moments)virial_store_->edge_correction(e.i,e.j,correction);
  else if(Reverse)add_force(partial_,e,gradient);
 }
 if(Reverse && tile)batch_cross_signals<true>(list,cached,tile);
}
// Project a tile of centers together. The product graph and readout
// keep their own native indexing, even when graph nodes are repeated.
bool Kernel::batch_gate(bool reverse) {
 if(body_combo_ || mix_tanh_ || adaptive_mode_)return false;
 const int Q=int(gate_nodes_.size()),F=model_.radial_funcs,M=model_.moments;
 const int tile=dense::tile(owned_,Q,F,projection_batch_);
 if(!tile)return false;
 double* x=projection_batch_.data();
 for(int i=0;i<owned_;) {
   const int n=std::min(tile,owned_-i);
   double* y=(reverse?gate_adj_:gate_).data()+std::size_t(i)*F;
   if(!reverse)for(int a=0;a<n;++a) {
     const auto* row=gate_moments_.data()+std::size_t(i+a)*M;
     for(int q=0;q<Q;++q)x[a*Q+q]=row[gate_nodes_[q]];
   }
   dense::apply(n,Q,F,weights_.data(),x,y,reverse);
   if(reverse)for(int a=0;a<n;++a){
     double* row=gate_moment_adj_.data()+std::size_t(i+a)*M;
     for(int q=0;q<Q;++q)row[gate_nodes_[q]]+=x[a*Q+q];
   }
   i+=n;
 }
 return true;
}
// Gather the gate readout once per center. The matrix is serialized as
// mu-major rows. The adjoint scatters once, allowing repeated graph nodes.
void Kernel::project_gate(double* moments,double* signal,bool reverse) {
 const int Q=int(gate_nodes_.size()),F=model_.radial_funcs;
 if(body_combo_){
   for(int mu=0;mu<F;++mu)for(int q=0;q<Q;++q){
     if(reverse)moments[gate_nodes_[q]]+=signal[mu]*gate_weight(mu,q);
     else signal[mu]+=gate_weight(mu,q)*moments[gate_nodes_[q]];
   }
   return;
 }
 projection_row_.resize(Q);
 if(reverse) {
   std::fill(projection_row_.begin(),projection_row_.end(),0.);
   for(int mu=0;mu<F;++mu){
     const auto* w=weights_.data()+std::size_t(mu)*Q;
     const double z=signal[mu];
     for(int q=0;q<Q;++q)projection_row_[q]+=w[q]*z;
   }
   for(int q=0;q<Q;++q)moments[gate_nodes_[q]]+=projection_row_[q];
 }else{
   for(int q=0;q<Q;++q)projection_row_[q]=moments[gate_nodes_[q]];
   for(int mu=0;mu<F;++mu)
     signal[mu]+=directional_gate::project_row(weights_.data()+std::size_t(mu)*Q,projection_row_.data(),Q);
 }
}
void Kernel::graph(double* v,bool gate,bool reverse,const double* values)const {
 int lo=gate?gate_product_begin_:outer_product_;
 int hi=gate?gate_product_end_:int(model_.products.size());
 for(int q=0;q<hi-lo;++q){const auto&p=model_.products[reverse?hi-1-q:lo+q];
  if(reverse){double z=p.c*v[p.out];v[p.a]+=z*values[p.b];v[p.b]+=z*values[p.a];}else v[p.out]+=p.c*v[p.a]*v[p.b]; }
}
double Kernel::gate_weight(int mu,int q)const {
 if(!body_combo_)return weights_.at(mu*gate_nodes_.size()+q);
 return weights_.at(q)*body_mix_.at(mu*body_count_+body_.at(q)-2);
}
template<bool Gate>
void Kernel::prepare_edge_coefficients(const Edge&e){
 const Model&m=model_;const int F=m.radial_funcs,R=m.radial_size,C=m.species_count,ti=types_[e.i],tj=types_[e.j];
 edge_coeff_scratch_.resize(F);
 if(effect_source_cache_ && (Gate || effect_source_ready_[e.j])){
  const std::size_t center=std::size_t(ti)*F,source=std::size_t(tj)*F;
  for(int mu=0;mu<F;++mu){auto&x=edge_coeff_scratch_[mu];
   if(Gate){x[0]=effect_gate_type_[center+mu];x[1]=effect_gate_type_[source+mu];}
   else {x[0]=effect_outer_type_[center+mu];x[2]=effect_gate_add_[source+mu];
    // Outer consumers need x0/x2/x3; x1 is only used by the uncached formula.
    x[3]=effect_source_signal_[std::size_t(e.j)*F+mu];}
  }
  return;
 }
 for(int mu=0;mu<F;++mu){auto&x=edge_coeff_scratch_[mu];
  if(Gate){x[0]=at(gate_type_,ti*F+mu,at(gate_type_,ti,1));x[1]=at(gate_type_,tj*F+mu,at(gate_type_,tj,1));}
  else {x[0]=at(m.radial_coeffs,mu*(R+C)+R+ti);x[1]=at(m.radial_coeffs,mu*(R+C)+R+tj);x[2]=at(gate_add_,tj*F+mu,at(gate_add_,tj,1));
   // Only this already-parenthesized inner signal is hoisted. In particular,
   // adj*c*a*v and adj*c*signal are not reassociated or premultiplied.
   x[3]=x[1]+(gated_?x[2]*gate_[e.j*F+mu]:0);}}
}
// Populate exactly the same per-edge cache as the scalar first pass. The
// endpoints can have unrelated species and need not share the same receiver.
// Only the warp, recurrence and radial contraction are batched. Accumulation
// into receiver moments and all force/virial reductions remain in edge order.
template<bool OuterOnly,bool Scatter>
void Kernel::prefill_adaptive_gate(std::size_t first,const std::size_t* ids,int cnt) {
 static_assert(OuterOnly || !Scatter,"Only outer bases can use scattered records");
 const Model& m=model_;
 const int L=m.lmax+1, F=m.radial_funcs, R=m.radial_size, C=m.species_count;
 const auto& scale=OuterOnly || gate_scal_.empty()?scal_:gate_scal_;
 const std::size_t capacity=!step_fixed_ready_.empty() && step_adaptive_width_ ?
     step_adaptive_radial_.size()/step_adaptive_width_:0;
 if(!OuterOnly && adaptive_same_scale_ && first<capacity && first+8>capacity)return;
 const bool outer=OuterOnly || (adaptive_same_scale_ && first<capacity);
 const auto& coeff=gate_radial_.empty()?m.radial_coeffs:gate_radial_;
 const int stride=gate_radial_.empty()?R+C:R;
 const bool split=m.angular_max_dist!=m.max_dist;
 alignas(64) double r[8],ra[8],slope[8],shift[8];
 alignas(64) double rb[fast_ops::kMaxFastR][8],dr[fast_ops::kMaxFastR][8];
 alignas(64) double rv[kAdaptiveLaneF][8],rd[kAdaptiveLaneF][8];
 int pair[8];
 double *val[8],*der[8];
 for(int p=0;p<8;++p) {
  const auto& e=edges_[Scatter ? ids[p<cnt?p:0] : first+p];
  double r2=0.;for(double x:e.d)r2+=x*x;
  r[p]=std::sqrt(r2);
  if(!(r[p]>0.))throw std::runtime_error("distributed EFS neighborhood contains an invalid source or distance");
  ra[p]=std::min(r[p],m.angular_max_dist);
  r[p]=std::min(r[p],m.max_dist);
  pair[p]=types_[e.i]*C+types_[e.j];
 }
 for(int k=0;k<(OuterOnly?outer_rank_:m.kmax);++k)for(int l=0;l<L;++l){
  const int mu=k*L+l;
  if(l==0||(l==1&&split)||scaling_mode_==1||scaling_mode_==3){
   const int sb=scaling_mode_==2?k:(scaling_mode_==1?l:(scaling_mode_==0?0:mu));
   for(int p=0;p<8;++p){
    const int sc=2*sb*C*C+pair[p];
    slope[p]=at(scale,sc,1);shift[p]=at(scale,sc+C*C,0);
   }
   fast_ops::eval_channel_lane8<true>(adaptive_asym_,k,m.kmax,l?ra:r,slope,shift,
                  l?m.angular_max_dist:m.max_dist,m.scaling,R,rb,dr);
  }
  if(outer && k<outer_rank_){
   const int shell=scaling_mode_==2?int(l>0 && split):l;
   if(shell==l){
    for(int p=0;p<(Scatter?cnt:8);++p){
     const auto id=first+p;
     const auto slot=Scatter ? ids[p]-first : (OuterOnly?id%capacity:id);
     val[p]=step_adaptive_radial_.data()+slot*step_adaptive_width_
            +std::size_t(2)*R*(shell*outer_rank_+k);
     der[p]=val[p]+R;
    }
    fast_ops::transpose_Nx8_to_8xN(rb,Scatter?cnt:8,R,val);
    fast_ops::transpose_Nx8_to_8xN(dr,Scatter?cnt:8,R,der);
   }
  }
  if(OuterOnly)continue;
  const int off=mu*stride;
  for(int p=0;p<8;++p){rv[mu][p]=0.;rd[mu][p]=0.;}
  for(int q=0;q<R;++q){
   const double a=at(coeff,off+q);
   #pragma omp simd
   for(int p=0;p<8;++p){rv[mu][p]+=a*rb[q][p];rd[mu][p]+=a*dr[q][p];}
  }
 }
 if(OuterOnly)return;
 for(int p=0;p<8;++p){
  const auto slot=2*(first+p)+1;
  val[p]=step_fixed_radial_.data()+(first+p)*2*F;
  der[p]=val[p]+F;
  step_fixed_ready_[slot]=1;
 }
 fast_ops::transpose_Nx8_to_8xN(rv,8,F,val);
 fast_ops::transpose_Nx8_to_8xN(rd,8,F,der);
}
template<bool Frozen,bool Gate,bool Stream>
void Kernel::forward_moments(std::vector<double>& moments){
 const int M=model_.moments;
 auto&v=v_scratch_;auto&d=d_scratch_;
 const auto batch_end=Gate && !Frozen && adaptive_lanes_ && radial_mode_==RadialTableMode::Direct ?
    (step_fixed_ready_.size()/2/8)*8:0;
 for(const auto&e:edges_){
  if(Gate && !Frozen && batch_end) {
   const auto id=std::size_t(&e-edges_.data());
   if(id<batch_end && (id&7u)==0)prefill_adaptive_gate<false>(id);
  }
  edge_basis<Frozen,false,!Stream>(e,Gate,v,d);
  prepare_edge_coefficients<Gate>(e);
  // The active set is empty outside the outer cutoff. Scratch values outside
  // that set may be stale and must never be read or accumulated.
  for(int b:*active_basic_){
   const int mu=basic_mu_[b];const auto&x=edge_coeff_scratch_[mu];
   const double basis=Stream?rv_scratch_[mu]*y_scratch_[basic_sh_[b]]:v[b];
   moments[e.i*M+b]+=x[0]*x[Gate?1:3]*basis;
  }
 }
}
// Reduce all channels that use the same harmonic before applying its
// coordinate derivative. Use distinct slots for periodic images, and
// accumulate endpoint forces in the original neighbor-list order.
template<bool Moments>
bool Kernel::pull_adaptive_gate(std::size_t first,const double* adj,Result& out)const{
 const auto& m=model_;
 const int F=m.radial_funcs;
 const int center=edges_[first].i;
 const double* src[8];
 const double* curves[8];
 const auto* ci=gate_type_.data()+std::size_t(types_[center])*F;
 alignas(64) double ux[8],uy[8],uz[8],ir[8],within[8];
 for(int p=0;p<8;++p){
  const auto id=first+p;
  const auto& e=edges_[id];
  if(e.i!=center || !step_fixed_ready_[2*id+1])return false;
  double r2=0.;for(double v:e.d)r2+=v*v;
  const double r=std::sqrt(r2);
  if(!(r>0. && r<m.max_dist))return false;
  ir[p]=1./r; ux[p]=e.d[0]*ir[p]; uy[p]=e.d[1]*ir[p]; uz[p]=e.d[2]*ir[p];
  within[p]=r<m.angular_max_dist?1.:0.;
  curves[p]=step_fixed_radial_.data()+id*2*F;
  src[p]=gate_type_.data()+std::size_t(types_[e.j])*F;
 }
 alignas(64) double y[fast_ops::kMaxFastH][8],da[fast_ops::kMaxFastH][8]={};
 alignas(64) double v[2*kAdaptiveLaneF][8],neighbor[kAdaptiveLaneF][8];
 alignas(64) double gx[8],gy[8],gz[8],dr[8]={};
 fast_ops::blocked_sh_lane8(m.lmax,ux,uy,uz,y);
 fast_ops::transpose_8xN_to_Nx8(curves,8,2*F,v);
 fast_ops::transpose_8xN_to_Nx8(src,8,F,neighbor);
 if(Moments) {
  // The three moment pullbacks have common geometry and ordered curves.
  // Keep their derivatives in neighbor lanes, including dual-cutoff masks.
  auto& site=*virial_store_;
  const auto *row=site.panel.data()+std::size_t(center)*site.columns;
  alignas(64) double angular[3][fast_ops::kMaxFastH][8]={},radial[3][8]={};
  for(std::size_t b=0;b<basic_mu_.size();++b){
   const int mu=basic_mu_[b],sh=basic_sh_[b];
   const double cx=row[b][0]*ci[mu],cy=row[b][1]*ci[mu],cz=row[b][2]*ci[mu];
   #pragma omp simd
   for(int p=0;p<8;++p) {
    const double w=neighbor[mu][p]*(sh?within[p]:1.);
    const double u=w*y[sh][p]*v[F+mu][p],z=w*v[mu][p];
    radial[0][p]+=cx*u; radial[1][p]+=cy*u; radial[2][p]+=cz*u;
    angular[0][sh][p]+=cx*z; angular[1][sh][p]+=cy*z; angular[2][sh][p]+=cz*z;
   }
  }
  for(int a=0;a<3;++a) {
   fast_ops::blocked_sh_reverse_lane8(m.lmax,ux,uy,uz,ir,radial[a],y,angular[a],gx,gy,gz);
   double *dst=&site.w[center][3*a];
   for(int p=0;p<8;++p) {
    double *srcw=&site.w[edges_[first+p].j][3*a];
    dst[0]+=gx[p]; dst[1]+=gy[p]; dst[2]+=gz[p];
    srcw[0]-=gx[p]; srcw[1]-=gy[p]; srcw[2]-=gz[p];
   }
  }
  return true;
 }
 const double* row=adj+std::size_t(center)*m.moments;
 for(std::size_t b=0;b<basic_mu_.size();++b){
  const int mu=basic_mu_[b],sh=basic_sh_[b];
  const double seed=row[b]*ci[mu];
  #pragma omp simd
  for(int p=0;p<8;++p){
   const double alpha=seed*neighbor[mu][p]*(sh?within[p]:1.);
   dr[p]+=alpha*y[sh][p]*v[F+mu][p];
   da[sh][p]+=alpha*v[mu][p];
  }
 }
 fast_ops::blocked_sh_reverse_lane8(m.lmax,ux,uy,uz,ir,dr,y,da,gx,gy,gz);
 for(int p=0;p<8;++p)add_force(out,edges_[first+p],{{gx[p],gy[p],gz[p]}});
 return true;
}
template<bool Frozen,bool Stream,bool Gate>
void Kernel::coordinate_reverse(const std::vector<double>&moment_adj,Result&result){
 const Model&m=model_;const int M=m.moments,F=m.radial_funcs;
 auto&v=v_scratch_;auto&d=d_scratch_;
 const auto batch_end=Gate && adaptive_pull_lanes_ ? step_fixed_ready_.size()/2 : 0;
 for(std::size_t id=0;id<edges_.size();){
  if(Gate && id+8<=batch_end && edges_[id].i==edges_[id+7].i &&
     pull_adaptive_gate(id,moment_adj.data(),result)){id+=8;continue;}
  const auto& e=edges_[id++];
  const double r=edge_basis<Frozen,true,!Stream>(e,Gate,v,d);
  prepare_edge_coefficients<Gate>(e);
  const bool within=r<m.max_dist;std::array<double,3>g{{0,0,0}};
  for(int b:*active_basic_){const int mu=basic_mu_[b],sh=basic_sh_[b];const auto&x=edge_coeff_scratch_[mu];
   double adj;
   if(Gate)adj=moment_adj[e.i*M+b]*x[0]*x[1];
   else {
    const double basis=Stream?(within?rv_scratch_[mu]*y_scratch_[sh]:0.):v[b];
    if(gated_){
     const double seed=moment_adj[e.i*M+b]*x[0]*x[2]*basis;
     gate_adj_[e.j*F+mu]+=seed;
     if(tally_)tally_->feature(e.j*F+mu,e.d,seed);
    }
    adj=moment_adj[e.i*M+b]*x[0]*x[3];
   }
   for(int q=0;q<3;++q){
    // Keep each original gradient expression and the b/q accumulation order.
    // Outside cutoff, materialized edge_basis supplied positive-zero entries.
    const double gradient=Stream?(within?rd_scratch_[mu]*e.d[q]/r*y_scratch_[sh]+rv_scratch_[mu]*dy_scratch_[3*sh+q]:0.):d[3*b+q];
    g[q]+=adj*gradient;
   }
  }
  add_force(result,e,g);
 }
}
// Two exact cache layouts share the same per-rank step budget. The regular
// layout keeps whole edge records. If a large fraction would fall off the
// end, retain the narrow inner responses and recycle a working set of full
// records over complete centers. No extra halo communication is necessary.
void Kernel::plan_mix_cache() {
 const std::size_t L=model_.lmax+1, N=edges_.size(), budget=step_radial_budget_/sizeof(double);
 const auto inner=2*L*gate_rank_;
 const auto full=4*L*L+inner;
 mix_cache_stride_=full+(mix_->cross_packed()?mix_->cross_basis_width()+L*outer_rank_:
             2*L*std::size_t(mix_->outer_stride())*outer_rank_);
 mix_cache_stride_+=dir_polar_.size()+dir_signal_.size()+std::size_t(dir_lmax_)*gate_rank_;
 const auto count=std::min(N,budget/mix_cache_stride_);
 auto need=count*mix_cache_stride_;
 // All edges of a center must fit together. A shuffled list, a very small
 // budget, or one unusually large environment stays on the prefix path.
 // A complete edge array that fits in the memory budget can still be
 // much larger than the CPU cache. Stream only large working sets.
 // Small lists benefit more from keeping all pairs in the same batch.
 constexpr std::size_t large=16u*1024u*1024u/sizeof(double);
 constexpr std::size_t target=576u*1024u/sizeof(double);
 // The packed projection already stores a short basis bank, performs a
 // single inner/outer basis sweep, and projects batches of exact inverse
 // images. Cutting such lists into very small center groups repeats the
 // sweep and discards pair reuse. Preserve its full-list route if it fits.
 const bool stream=!mix_->cross_packed() && N>large/mix_cache_stride_;
 const auto hot_rows=std::max<std::size_t>(8,target/mix_cache_stride_);
 if(mix_tiles_allowed_ && count>=64 && (stream || count<N-N/5) && inner &&
    (adaptive_mode_ || dir_lmax_)) {
   std::size_t longest=0,run=0;
   int last=-1;
   bool grouped=true;
   for(const auto& e:edges_) {
     if(e.i<last){grouped=false;break;}
     run=e.i==last ? run+1 : 1;
     last=e.i;
     longest=std::max(longest,run);
   }
   const auto reserve=std::max(longest,std::min<std::size_t>(stream?hot_rows:2048,count/2));
   if(grouped && reserve<=count) {
     const auto remain=budget-reserve*mix_cache_stride_;
     // For a large list, regenerating low-degree harmonics is cheaper
     // than carrying 4*L*L doubles per neighbor across both MPI passes.
     mix_inner_stride_=!stream && N<=remain/full ? full : inner;
     // Caching the inexpensive symmetric warp costs more traffic than
     // recomputing it in lanes. Retain it for log-cosh or scalar Adaptive.
     const bool warp_reuse=model_.text("radial_basis_type")=="RBChebyshev_sss_asym" ||
                           (adaptive_mode_ && !mix_lanes_);
     if(fuse_mix_ && mix_warp_allowed_ && warp_reuse && N<=remain/(full+mix_->warp_width())) {
       mix_warp_width_=mix_->warp_width();
       mix_inner_stride_=full+mix_warp_width_;
     }
     const auto kept=std::min(N,remain/mix_inner_stride_);
     // Keep the tile small enough for hot forward data to be read again
     // immediately by the adjoint pass, including for wide models.
     mix_tile_rows_=std::max(reserve,std::min<std::size_t>(stream?hot_rows:4096,
                             (budget-kept*mix_inner_stride_)/mix_cache_stride_));
     need=mix_tile_rows_*mix_cache_stride_+kept*mix_inner_stride_;
   }
 }
 try {
   if(need>mix_edge_cache_.capacity())std::vector<double>(need).swap(mix_edge_cache_);
   else mix_edge_cache_.resize(need);
 }catch(const std::bad_alloc&){
   std::vector<double>().swap(mix_edge_cache_);
   mix_tile_rows_=mix_inner_stride_=0;
 }
}

// The bank at the front is overwritten between tiles. Its tail retains
// the compact records through the reverse message exchange.
double* Kernel::inner_record(std::size_t edge) {
 const auto start=mix_tile_rows_*mix_cache_stride_;
 if(edge>=(mix_edge_cache_.size()-start)/mix_inner_stride_)return nullptr;
 return mix_edge_cache_.data()+start+edge*mix_inner_stride_;
}

bool Kernel::fill_mix_lanes(std::size_t first,std::size_t slot,MixRadial::Stage stage) {
 const int L=model_.lmax+1,H=L*L;
 double r[8],*values[8],*warp[8];
 int ti[8],tj[8];
 const int head=4*H;
 const auto inner=2*std::size_t(L)*gate_rank_;
 for(int p=0;p<8;++p){
  const auto& e=edges_[first+p];
  const auto& d=e.d;
  r[p]=std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
  if(r[p]>=model_.max_dist)return false;
  ti[p]=types_[e.i];tj[p]=types_[e.j];
  values[p]=stage==MixRadial::Inner
     ? inner_record(first+p)+(mix_inner_stride_>inner?head:0)
     : mix_edge_cache_.data()+(slot+p)*mix_cache_stride_+head;
  if(mix_warp_width_)warp[p]=inner_record(first+p)+head+inner;
 }
 mix_->lanes(r,ti,tj,values,mix_warp_width_?warp:nullptr,stage);
 return true;
}

// Group only the radial work by shell. Every result goes back to its
// original slot. The order and handedness of the edges, angular queries
// on the source and the forward/reverse accumulation order are unchanged.
void Kernel::fill_split_lanes(std::size_t first,std::size_t slot,std::size_t count,
                              MixRadial::Stage stage,unsigned char* misses){
 struct Batch {
  double r[8],*values[8],*warp[8];
  int ti[8],tj[8],used=0;
 } batches[2];
 const int L=model_.lmax+1,head=4*L*L;
 const auto inner=2*std::size_t(L)*gate_rank_;
 if(misses)std::fill_n(misses,count,0);
 for(std::size_t k=0;k<count;++k){
  const auto& e=edges_[first+k];
  const auto& d=e.d;
  const double r=std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
  if(r>=model_.max_dist)continue;
  if(misses) {
   misses[k]=mix_->analytic_mask(r,types_[e.i],types_[e.j],stage==MixRadial::Inner);
   if(!misses[k])continue;
  }
  const bool scalar=r>=model_.angular_max_dist;
  auto& b=batches[scalar];
  const int p=b.used++;
  b.r[p]=r;
  b.ti[p]=types_[e.i];b.tj[p]=types_[e.j];
  b.values[p]=stage==MixRadial::Inner && mix_tile_rows_
    ?inner_record(first+k)+(mix_inner_stride_>inner?head:0)
    :mix_edge_cache_.data()+(slot+k)*mix_cache_stride_+head;
  if(mix_warp_width_)b.warp[p]=inner_record(first+k)+head+inner;
  if(b.used==8){
   mix_->lanes(b.r,b.ti,b.tj,b.values,mix_warp_width_?b.warp:nullptr,stage,scalar);
   b.used=0;
  }
 }
 for(int shell=0;shell<2;++shell){
  auto& b=batches[shell];
  if(misses && b.used>=2){
   // Pad inputs only. The transpose writes exactly b.used destinations.
   for(int p=b.used;p<8;++p){b.r[p]=b.r[0];b.ti[p]=b.ti[0];b.tj[p]=b.tj[0];}
   mix_->lanes(b.r,b.ti,b.tj,b.values,nullptr,stage,shell==1,b.used);
  }else for(int p=0;p<b.used;++p)
   mix_->fused(b.r[p],b.ti[p],b.tj[p],b.values[p],stage,mix_warp_width_?b.warp[p]:nullptr);
 }
}

void Kernel::prepare_mix_tile(std::size_t first,std::size_t count) {
 const int L=model_.lmax+1,H=L*L,ng=L*gate_rank_;
 const bool keep_y=mix_inner_stride_>2*std::size_t(ng);
 std::size_t filled=0;
 for(std::size_t k=0;k<count;++k) {
   if(mix_lanes_ && k>=filled && count-k>=8){
     const bool split=model_.angular_max_dist<model_.max_dist;
     const auto end=split?std::min(count,k+128):k+8;
     const auto stage=dir_lmax_ && !inner_record(first+end-1)?MixRadial::Both:MixRadial::Outer;
     if(split){
       fill_split_lanes(first+k,k,end-k,stage);
       filled=end;
     }else if(fill_mix_lanes(first+k,k,stage))filled=end;
   }
   const auto& e=edges_[first+k];
   const auto& d=e.d;
   const double r=std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
   if(r>=model_.max_dist)continue;
   const bool angular=r<model_.angular_max_dist;
   const int l=angular?model_.lmax:dir_lmax_;
   double* cache=mix_edge_cache_.data()+k*mix_cache_stride_;
   double* inner=inner_record(first+k);
   if(inner && keep_y) {
     const int h=(l+1)*(l+1);
     std::copy_n(inner,h,cache);
     std::copy_n(inner+H,3*h,cache+H);
     inner+=4*H;
   } else {
     if(l<=fast_ops::kMaxFastL)low_harmonics<true>(d,r,l,y_scratch_,dy_scratch_);
     else harmonics<true>(d,l,y_scratch_,dy_scratch_);
     std::copy(y_scratch_.begin(),y_scratch_.end(),cache);
     std::copy(dy_scratch_.begin(),dy_scratch_.end(),cache+H);
   }
   // Only a directional outer pass needs the ordered inner curves. The
   // reverse image may have a different species warp, even at the same r.
   double* curves=cache+4*H;
   const bool need_inner=dir_lmax_ && angular;
   if(need_inner && inner)std::copy_n(inner,2*ng,curves);
   if(k<filled)continue;
   if(fuse_mix_)mix_->fused(r,types_[e.i],types_[e.j],curves,
                   need_inner && !inner ? MixRadial::Both : MixRadial::Outer,
                   mix_warp_width_ && inner ? inner+2*ng : nullptr);
   else if(need_inner && !inner) {
     auto* v=curves+2*gate_rank_;
     mix_->evaluate(r,types_[e.i],types_[e.j],true,1,true,v,v+mix_->rows(true,1));
   }
 }
 // Pair only exact reverse images inside this tile. Cross-tile edges
 // remain separate, including their adjoints and virials.
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
 if(!global_partner_.empty()){
   dir_partner_.assign(count,0);
   for(std::size_t k=0;k<count;++k){
     const int z=global_partner_[first+k];
     const auto pos=std::size_t(std::abs(z));
     if(pos>first && pos<=first+count)dir_partner_[k]=z>0?z-int(first):z+int(first);
   }
 }else
#endif
 if(channel_response_)pair_local_images(edges_.data()+first,count);
}


void Kernel::begin(int n,int all,const std::vector<int>&t,const std::vector<Edge>&e){
 if(blocked_) {
   types_=t; edges_=e;
   if(frozen_enabled_)begin_impl_loaded<true>(n,all);else begin_impl_loaded<false>(n,all);
   return;
 }
 dir_frame_=dir_azimuth_ && dir_lmax_>1 && sus2_azimuth::use_frame();
 if(frozen_enabled_)begin_impl<true>(n,all,t,e);else begin_impl<false>(n,all,t,e);
}
template<bool Frozen>
void Kernel::begin_impl(int n,int all,const std::vector<int>& t,const std::vector<Edge>& e){
 const Model&m=model_;int M=m.moments,F=m.radial_funcs,W=feature_width_;
 if(n<0||all<n||t.size()!=static_cast<std::size_t>(all))throw std::runtime_error("SUS2 embedded: invalid atom layout");
 // Graph and communication offsets below intentionally use LAMMPS int indices.
 // Check before multiplying or allocating; a huge layout must fail clearly,
 // not wrap into a small allocation. Empty ranks remain legal.
 const auto limit=static_cast<std::size_t>(std::numeric_limits<int>::max());
 if(static_cast<std::size_t>(n)*M>limit || static_cast<std::size_t>(all)*W>limit || static_cast<std::size_t>(all)*communication_width()>limit || (adaptive_ && static_cast<std::size_t>(all)*adaptive_->projection_width()>limit))
  throw std::runtime_error("SUS2 embedded: atom graph/communication layout exceeds int index capacity; use more MPI ranks");
 owned_=n;all_=all;types_=t;edges_=e;
 mix_tile_rows_=mix_inner_stride_=mix_warp_width_=0;
#ifdef SUS2_SL_ENABLE_BATCH_BLAS
 batch_active_=false;
 if(batch_requested_ && mix_cache_enabled_ && n>0 && e.size()/n>=4 && radial_mode_==RadialTableMode::Direct){
  const std::size_t L=model_.lmax+1;
  const auto shells=scaling_mode_==2?(L>1 && model_.max_dist!=model_.angular_max_dist?2u:1u):L;
  const auto stride=4*L*L+2*std::size_t(model_.radial_size)*model_.kmax*shells*(mix_->shared_scale()?1:2)+L*(std::size_t(gate_rank_)+outer_rank_);
  if(std::size_t(model_.radial_size)*model_.kmax<=limit && e.size()<=step_radial_budget_/sizeof(double)/stride){
   try{
    const auto size=e.size()*stride;
    if(size>mix_edge_cache_.capacity())std::vector<double>(size).swap(mix_edge_cache_);
    else mix_edge_cache_.resize(size);
    mix_cache_stride_=stride;batch_active_=true;
   }catch(const std::bad_alloc&){}
  }
 }
 if(!batch_active_){
#endif
 if(mix_cache_enabled_)plan_mix_cache();
 else mix_cache_stride_=0;
#ifdef SUS2_SL_ENABLE_BATCH_BLAS
 }
#endif
 if(effect_source_cache_){
  effect_source_signal_.resize(std::size_t(all)*F);
  effect_source_ready_.assign(all,0);
 }
 // Reset validity only. Keep the vectors live across consecutive steps;
 // every slot is written before use. Clearing them forces a redundant
 // zero-fill of up to the entire per-rank budget on the next resize.
 step_fixed_ready_.clear();
 adaptive_tile_rows_=0;
 step_adaptive_width_=adaptive_ && !mix_?adaptive_->cached_radial_width():0;
 if(step_radial_cache_enabled_ && !edges_.empty()){
  // Retain complete slots for a bounded prefix; all other edges evaluate normally.
  const std::size_t fixed_width=(adaptive_mode_?2:4)*std::size_t(F);
  const std::size_t bytes_per_edge=(fixed_width+step_adaptive_width_)*sizeof(double)+2;
  std::size_t cached_edges=std::min(edges_.size(),step_radial_budget_/bytes_per_edge);
  // With a frozen gate, the uncontracted basis is only needed from
  // the outer forward pass until its coordinate/feature adjoints. Reuse
  // a small group of complete receivers. The direct same-scale pass,
  // by contrast, writes these slots during the inner gate evaluation.
  const bool prefilled=!Frozen && adaptive_same_scale_ && radial_mode_==RadialTableMode::Direct;
  if(adaptive_tiles_allowed_ && step_adaptive_width_>0 && cached_edges){
   std::size_t run=0,longest=0;
   int last=-1;
   bool grouped=true;
   for(const auto& edge:edges_){
    if(edge.i<last){grouped=false;break;}
    run=edge.i==last?run+1:1;
    last=edge.i;
    longest=std::max(longest,run);
   }
   if(grouped && longest<=cached_edges){
    const auto target=(640u*1024u)/sizeof(double)/step_adaptive_width_;
    adaptive_tile_rows_=std::min(cached_edges,std::max(longest,std::min<std::size_t>(512,target)));
   }
  }
  std::size_t radial_rows=adaptive_tile_rows_ && !prefilled?adaptive_tile_rows_:cached_edges;
  std::size_t reserved_edges=cached_edges;
  // Inner records cross both halo exchanges. Retain as many as possible.
  // Outer rows are much wider, but only a single tile has to stay live.
  // Reserve inner slots in coarse blocks so small neighbor list changes
  // do not keep reallocating the outer basis.
  if(adaptive_tile_rows_ && cached_edges<edges_.size()){
   const std::size_t row=step_adaptive_width_*sizeof(double);
   const std::size_t fixed=fixed_width*sizeof(double)+2;
   const auto limit=(step_radial_budget_-adaptive_tile_rows_*row)/fixed;
   const auto target=(edges_.size()+1023)/1024*1024;
   reserved_edges=std::min(target,limit);
   cached_edges=std::min(edges_.size(),reserved_edges);
   if(prefilled)radial_rows=(step_radial_budget_-reserved_edges*fixed)/row;
  }
  const std::size_t inner=reserved_edges*fixed_width,outer=radial_rows*step_adaptive_width_;
  // A new neighbor list can change how much space belongs to each part.
  // Release excess capacities before growing the other one, even on a
  // transition back to an untiled neighborhood.
  const auto ready=std::max(2*reserved_edges,step_fixed_ready_.capacity());
  if(ready>step_radial_budget_ ||
     std::max(inner,step_fixed_radial_.capacity())+std::max(outer,step_adaptive_radial_.capacity())>
         (step_radial_budget_-ready)/sizeof(double)){
   if(step_fixed_radial_.capacity()>inner)std::vector<double>().swap(step_fixed_radial_);
   if(step_adaptive_radial_.capacity()>outer)std::vector<double>().swap(step_adaptive_radial_);
   if(step_fixed_ready_.capacity()>2*reserved_edges)std::vector<unsigned char>().swap(step_fixed_ready_);
  }
  const auto resize_exact=[](std::vector<double>& values,std::size_t size){
   if(size>values.capacity()){
    std::vector<double>().swap(values);
    values.reserve(size);
   }
   values.resize(size);
  };
  try{
   resize_exact(step_fixed_radial_,inner);
   resize_exact(step_adaptive_radial_,outer);
   if(2*reserved_edges>step_fixed_ready_.capacity()){
    std::vector<unsigned char>().swap(step_fixed_ready_);
    step_fixed_ready_.reserve(2*reserved_edges);
   }
   step_fixed_ready_.assign(2*cached_edges,0);
  }catch(const std::bad_alloc&){
   std::vector<double>().swap(step_fixed_radial_);
   adaptive_tile_rows_=0;
   std::vector<double>().swap(step_adaptive_radial_);
   std::vector<unsigned char>().swap(step_fixed_ready_);
  }
 }
 for(int a:t)if(a<0||a>=m.species_count)throw std::runtime_error("SUS2 embedded: atom species index out of range");
 // This separate 64 MiB cap is not the configured radial knot-storage budget.
 // Bound metadata independently of model shape and table capacity. Uncached
 // edges use precisely the existing evaluation path, in the same edge order.
 const std::size_t metadata_cap=64*1024*1024;
 const std::size_t metadata_count=Frozen&&metadata_cache_enabled_?std::min(edges_.size(),metadata_cap/sizeof(EdgeMetadata)):0;
 try {
  // Explicit exact-size replacement avoids vector's geometric growth taking
  // reserved storage above the metadata cap when a neighbor list grows.
  if(metadata_count>edge_metadata_.capacity())std::vector<EdgeMetadata>(metadata_count).swap(edge_metadata_);
  else edge_metadata_.resize(metadata_count);
 }
 catch(const std::bad_alloc&){edge_metadata_.clear();}
 for(std::size_t k=0;k<edges_.size();++k){const auto&x=edges_[k];double r2=0;for(double a:x.d)r2+=a*a;if(x.i<0||x.i>=n||x.j<0||x.j>=all||!(r2>0)||!std::isfinite(r2))throw std::runtime_error("distributed EFS neighborhood contains an invalid source or distance");
  if(Frozen&&k<edge_metadata_.size()){auto&meta=edge_metadata_[k];meta.distance=std::sqrt(r2);meta.pair=t[x.i]*m.species_count+t[x.j];meta.interpolation.shell[0].ready=false;meta.interpolation.shell[1].ready=false;}}
 // outer() initializes each complete adjoint row before seeding/backpropagation.
 if(adaptive_projected_comm_){
  const std::size_t width=adaptive_->projection_width();
  adaptive_projected_.assign(std::size_t(all)*width,0);
  adaptive_projected_adj_.assign(std::size_t(all)*width,0);
 }
 gate_.assign(all*W,0);gate_adj_.assign(all*W,0);outer_moments_.assign(n*M,0);outer_adj_.resize(n*M);
 local_gate_adj_.assign(joint_?n*M:0,0);extra_energy_.assign(n,0);
 // finish() assigns every owned site energy before gate-readout/ZBL additions.
 partial_.energy=0;partial_.virial.fill(0);partial_.force.assign(all,std::array<double,3>{{0,0,0}});partial_.site_energy.resize(n);
 if(!gated_)return;gate_moments_.assign(n*M,0);
 if(dir_lmax_){
  dir_z_.resize(std::size_t(all)*dir_width_);
  dir_z_adj_.assign(dir_z_.size(),0.);
 }
 if(mix_tanh_)mix_hidden_.resize(static_cast<std::size_t>(n)*m.kmax);
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
 global_partner_.clear();
 if(channel_response_ && mix_tile_rows_ && fuse_mix_ && edges_.size()<=(8u<<20)/sizeof(int) &&
    inner_record(0)){
   pair_local_images(edges_.data(),edges_.size());
   global_partner_.swap(dir_partner_);
 }
#endif
 if(channel_response_ && !mix_tile_rows_)
   pair_local_images(edges_.data(),mix_cache_stride_?mix_edge_cache_.size()/mix_cache_stride_:0);
 if(mix_)mix_edges<true,false>();
 else if(adaptive_fast_ || effect_forward_stream_)forward_moments<Frozen,true,true>(gate_moments_);
 else forward_moments<Frozen,true,false>(gate_moments_);
 for(int i=0;i<n;++i){double*a=gate_moments_.data()+i*M;contract(a,true);
  if(dir_lmax_)std::copy_n(a+dir_begin_,dir_width_,dir_z_.data()+std::size_t(i)*dir_width_);
  graph(a,true);
  if(adaptive_mode_)for(int q=0;q<W;++q)gate_[i*W+q]=a[feature_nodes_[q]];
  else if(mix_tanh_)project_mix_tanh<false>(i,a);
 }
 if(!adaptive_mode_ && !mix_tanh_ && !batch_gate(false))
  for(int i=0;i<n;++i)project_gate(gate_moments_.data()+i*M,gate_.data()+i*F,false);
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
 if(transport_)transport_->endpoints(n,gate_moments_.data()+gate_begin_,M);
#endif
 if(adaptive_projected_comm_)
  adaptive_->project_cloud(n,nullptr,types_.data(),gate_.data(),adaptive_projected_.data(),
                           nullptr,nullptr,projection_batch_);
}
void Kernel::pack_forward(int atom,double* output)const {
 const auto& values=adaptive_projected_comm_?adaptive_projected_:gate_;
 const std::size_t width=communication_width()-dir_width_;
 std::copy(values.begin()+atom*width,values.begin()+(atom+1)*width,output);
 if(dir_lmax_)std::copy_n(dir_z_.data()+std::size_t(atom)*dir_width_,dir_width_,output+width);
}
void Kernel::unpack_forward(int atom,const double* input) {
 auto& values=adaptive_projected_comm_?adaptive_projected_:gate_;
 const std::size_t width=communication_width()-dir_width_;
 std::copy(input,input+width,values.begin()+atom*width);
 if(dir_lmax_)std::copy_n(input+width,dir_width_,dir_z_.data()+std::size_t(atom)*dir_width_);
}
void Kernel::pack_reverse(int atom,double* output)const {
 const auto& values=adaptive_projected_comm_?adaptive_projected_adj_:gate_adj_;
 const std::size_t width=communication_width()-dir_width_;
 std::copy(values.begin()+atom*width,values.begin()+(atom+1)*width,output);
 if(dir_lmax_)std::copy_n(dir_z_adj_.data()+std::size_t(atom)*dir_width_,dir_width_,output+width);
}
void Kernel::add_reverse(int atom,const double* input) {
 auto& values=adaptive_projected_comm_?adaptive_projected_adj_:gate_adj_;
 const std::size_t width=communication_width()-dir_width_;
 for(std::size_t q=0;q<width;++q)values[atom*width+q]+=input[q];
 if(dir_lmax_)for(int q=0;q<dir_width_;++q)dir_z_adj_[std::size_t(atom)*dir_width_+q]+=input[width+q];
}
void Kernel::descriptors(double* dst,std::size_t length) {
 if(!supports_descriptors() || owned_!=all_ || frozen_enabled_ || !dst ||
    length!=std::size_t(owned_)*model_.scalar_count)
  throw std::invalid_argument("SUS2 embedded: invalid analytic descriptor request");
 if(blocked_)outer_blocked<false>(dst);
 else outer_impl<false>(dst);
}
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
void Kernel::outer_with_descriptors(double* dst,std::size_t length) {
 if(!supports_descriptors() || owned_!=all_ || frozen_enabled_ || !dst ||
    length!=std::size_t(owned_)*model_.scalar_count)
  throw std::invalid_argument("invalid combined analytic descriptor request");
 // The compact graph consumes its scalar rows in tiles. The other routes
 // retain unweighted rows until the next begin(). Never keep a NumPy
 // pointer beyond the lifetime of this call, including on failure.
 if(blocked_ && outer_energy_fused_){
  descriptor_sink_=dst;
  try{outer();}catch(...){descriptor_sink_=nullptr;throw;}
  descriptor_sink_=nullptr;
 }else{
  outer();
  for(int i=0;i<owned_;++i){
   const double* row=outer_moments_.data()+std::size_t(i)*model_.moments;
   for(int q=0;q<model_.scalar_count;++q)
    dst[std::size_t(i)*model_.scalar_count+q]=row[model_.scalar_mapping[q]];
  }
 }
}
#endif
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
void Kernel::site_rows(int first,int end,double* descriptors) {
 const auto& m=model_;
 const int M=m.moments;
 const int batch=site_->batched()?site_->group_width():1;
 for(int start=first;start<end;){
  const int n=end-start>=batch?batch:1;
  double* x=outer_moments_.data()+std::size_t(start)*M+outer_begin_;
  if(n>1)site_->forward_group(x,M);
  else site_->forward(x,site_->work[0]);
  for(int i=start;i<start+n;++i){
   auto* row=outer_moments_.data()+std::size_t(i)*M;
   auto* seed=descriptors?nullptr:outer_adj_.data()+std::size_t(i)*M;
   auto* dst=descriptors?descriptors+std::size_t(i)*m.scalar_count:nullptr;
   const auto scale=species_readout_?1.:at(species_,types_[i]);
   const auto offset=species_readout_?std::size_t(types_[i])*m.scalar_count:0;
   if(site_graph_)site_graph_->apply(row,seed,m.scalar_mapping.data(),scale,linear_.data()+offset,dst);
   else{
    graph(row,false);
    if(dst){
     for(int q=0;q<m.scalar_count;++q)dst[q]=row[m.scalar_mapping[q]];
    }else{
     std::fill_n(seed,M,0.);
     for(int q=0;q<m.scalar_count;++q)seed[m.scalar_mapping[q]]+=scale*linear_[offset+q];
     graph(seed,false,true,row);
    }
   }
  }
  if(!descriptors){
   auto* dx=outer_adj_.data()+std::size_t(start)*M+outer_begin_;
   if(n>1)site_->reverse_group(dx,M);
   else site_->reverse(dx,site_->work[0]);
  }
  start+=n;
 }
}
#endif
void Kernel::descriptor_rows(int first,int end,double* dst) {
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
 if(site_){site_rows(first,end,dst);return;}
#endif
 const auto& m=model_;
 if(site_)site_->reserve(1);
 for(int i=first;i<end;++i){
  auto* row=outer_moments_.data()+std::size_t(i)*m.moments;
  if(site_)site_->forward(row+outer_begin_,site_->work[0]);
  graph(row,false);
  for(int q=0;q<m.scalar_count;++q)
   dst[std::size_t(i)*m.scalar_count+q]=row[m.scalar_mapping[q]];
 }
}
void Kernel::outer_rows(int first,int end) {
 const auto& m=model_;
 const int M=m.moments;
 if(site_){
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
  if(n_threads_==1){site_rows(first,end,nullptr);return;}
#endif
  const int threads=std::max(1,std::min(n_threads_,end-first));
  site_->reserve(threads);
  #pragma omp parallel for if(threads>1) num_threads(threads) schedule(static)
  for(int i=first;i<end;++i){
   auto& scratch=site_->work[sus2_omp_tid()];
   double* row=outer_moments_.data()+std::size_t(i)*M;
   double* seed=outer_adj_.data()+std::size_t(i)*M;
   site_->forward(row+outer_begin_,scratch);
   const double scale=species_readout_?1.:at(species_,types_[i]);
   const auto offset=species_readout_?std::size_t(types_[i])*m.scalar_count:0;
   graph(row,false);
   std::fill_n(seed,M,0.);
   for(int q=0;q<m.scalar_count;++q)seed[m.scalar_mapping[q]]+=scale*linear_[offset+q];
   graph(seed,false,true,row);
   site_->reverse(seed+outer_begin_,scratch);
  }
  return;
 }
 for(int i=first;i<end;++i) {
  auto* row=outer_moments_.data()+i*M;
  auto* seed=outer_adj_.data()+i*M;
  graph(row,false);
  std::fill_n(seed,M,0.);
  const auto scale=species_readout_?1.:at(species_,types_[i]);
  const int offset=species_readout_?types_[i]*m.scalar_count:0;
  for(int q=0;q<m.scalar_count;++q)seed[m.scalar_mapping[q]]+=scale*linear_[offset+q];
  if(joint_)extra_energy_[i]=joint_->evaluate(types_[i],at(species_,types_[i]),row,
     gate_moments_.data()+i*M,seed,local_gate_adj_.data()+i*M);
  graph(seed,false,true,row);
  contract(seed,false,true);
 }
}
void Kernel::outer(){if(blocked_ && !sparse_table_){if(frozen_enabled_) outer_blocked<true>();else outer_blocked<false>();return;} if(frozen_enabled_)outer_impl<true>();else outer_impl<false>();}
template<bool Frozen>
void Kernel::outer_impl(double* descriptors){const Model&m=model_;int M=m.moments,F=m.radial_funcs;
 typedef std::chrono::steady_clock Clock;Clock::time_point stamp;
 if(profile_enabled_){outer_profile_.fill(0);stamp=Clock::now();}
 const auto stage=[&](int index){if(profile_enabled_){const auto now=Clock::now();outer_profile_[index]+=std::chrono::duration<double>(now-stamp).count();stamp=now;}};
 // Project only receiving slots referenced by this rank's edges. Retain scratch
 // capacity across MD steps, but rebuild values after forward communication.
 const int PW=adaptive_?adaptive_->projection_width():0;
 auto& projected=adaptive_projected_;
 auto& projected_adj=adaptive_projected_adj_;
 auto& active=adaptive_active_;
 if(PW && !adaptive_projected_comm_){
  projected.resize(types_.size()*PW);
  projected_adj.assign(types_.size()*PW,0);
  active.assign(types_.size(),0);
  for(const auto& edge:edges_)active[edge.j]=1;
  adaptive_->project_cloud(int(types_.size()),active.data(),types_.data(),gate_.data(),
       projected.data(),nullptr,nullptr,projection_batch_);
 }
 const bool transpose=adaptive_ && mix_contiguous_ && adaptive_->mix_projection_start(0,1);
 const auto reorder=[&](std::vector<double>& buffer,bool restore){
  reorder_adaptive_columns(buffer.data(),int(types_.size()),model_.lmax+1,outer_rank_,mix_->outer_stride()-1,
                           restore,adaptive_projected_comm_?nullptr:active.data());
 };
 if(transpose)reorder(projected,false);
 if(effect_source_cache_){
  for(const auto&e:edges_)if(!effect_source_ready_[e.j]){
   const std::size_t row=std::size_t(e.j)*F,type=std::size_t(types_[e.j])*F;
   for(int mu=0;mu<F;++mu)
    effect_source_signal_[row+mu]=effect_outer_type_[type+mu]+effect_gate_add_[type+mu]*gate_[row+mu];
   effect_source_ready_[e.j]=1;
  }
 }
 if(!pure_&&!adaptive_mode_){
  if(effect_forward_stream_)forward_moments<Frozen,false,true>(outer_moments_);
  else forward_moments<Frozen,false,false>(outer_moments_);
 }
 auto&v=v_scratch_;auto&d=d_scratch_;auto&s=s_scratch_;
 for(int i=0;i<owned_;++i)contract(outer_moments_.data()+i*M,false);
 stage(0);
 const bool prefilled=!Frozen && adaptive_same_scale_ && radial_mode_==RadialTableMode::Direct;
 const auto capacity=!step_fixed_ready_.empty() && step_adaptive_width_ ?
     step_adaptive_radial_.size()/step_adaptive_width_:0;
 const auto adaptive_cache=[&](std::size_t id,std::size_t first)->double*{
  if(!capacity || (!adaptive_tile_rows_ && id>=capacity))return nullptr;
  // Direct gate reuse lives in the original prefix. A tile never has
  // more edges than slots, so only previously consumed slots can wrap.
  const auto slot=prefilled?(id<capacity?id:id%capacity):id-first;
  return step_adaptive_radial_.data()+slot*step_adaptive_width_;
 };
 std::size_t extra=0;
 const auto adaptive_forward=[&](std::size_t id,std::size_t first,bool analytical=false){
  const auto& e=edges_[id];
  double* cache=adaptive_cache(id,first);
  bool ready=prefilled && (id<capacity || id<extra);
  if(Frozen && cache && adaptive_fast_){
   const auto* md=edge_metadata(e);
   double dist;
   if(md)dist=md->distance;
   else {double r2=0;for(double x:e.d)r2+=x*x;dist=std::sqrt(r2);}
   ready=radial_.eval_adaptive_tables(dist,types_[e.i],types_[e.j],cache,step_adaptive_width_,analytical);
  }
  auto* moments=outer_moments_.data()+e.i*M+outer_begin_;
  adaptive_->edge(radial_,e.d,types_[e.i],types_[e.j],gate_.data()+e.j*feature_width_,
                  v,d,s,false,nullptr,nullptr,projected.data()+e.j*PW,nullptr,
                  cache,ready,
                  adaptive_fast_?moments:nullptr);
  if(!adaptive_fast_)for(std::size_t b=0;b<v.size();++b)moments[b]+=v[b];
 };
 const auto adaptive_reverse=[&](std::size_t id,std::size_t first){
  const auto& e=edges_[id];
  double* cache=adaptive_cache(id,first);
  const auto* adj=outer_adj_.data()+e.i*M+outer_begin_;
  std::array<double,3>g{{0,0,0}};
  auto* raw=tally_ ? tally_->signal.data() : gate_adj_.data()+e.j*feature_width_;
  auto* proj=tally_ ? tally_->projection.data() : projected_adj.data()+e.j*PW;
  if(tally_){std::fill_n(raw,feature_width_,0.);std::fill_n(proj,PW,0.);}
  adaptive_->edge(radial_,e.d,types_[e.i],types_[e.j],gate_.data()+e.j*feature_width_,
                  v,d,s,true,adj,raw,projected.data()+e.j*PW,proj,cache,true,nullptr,adaptive_fast_?&g:nullptr);
  if(tally_){
   AtomicVirial::scatter(tally_->gate,e.d,e.j,feature_width_,raw,gate_adj_.data());
   AtomicVirial::scatter(tally_->projected,e.d,e.j,PW,proj,projected_adj.data());
  }
  if(!adaptive_fast_)for(std::size_t b=0;b<v.size();++b)for(int q=0;q<3;++q)g[q]+=adj[b]*d[3*b+q];
  add_force(partial_,e,g);
 };
 const auto tile_rows=adaptive_tile_rows_?adaptive_tile_rows_:mix_tile_rows_;
 if(tile_rows){
  std::size_t first=0;
  int start_atom=0;
  while(first<edges_.size()) {
   std::size_t stop=first+std::min(tile_rows,edges_.size()-first);
   const int end_atom=stop==edges_.size()?owned_:edges_[stop].i;
   while(stop>first && edges_[stop-1].i==end_atom)--stop;
   if(stop==first)throw std::logic_error("SUS2 embedded: split center in outer tile");
   if(adaptive_tile_rows_){
    if(prefilled && adaptive_lanes_ && stop>capacity){
     // Refill only fully consumed cache slots, then process any short tail
     // with the scalar evaluator. No work crosses a receiver boundary.
     extra=std::max(first,capacity);
     for(;extra+8<=stop;extra+=8)prefill_adaptive_gate<true>(extra);
    }
    if(Frozen && adaptive_misses_ && radial_.has_adaptive_fallbacks()){
     // Group existing capacity or domain misses within a bounded tile.
     // The normal loop still performs all first requests and all moment
     // accumulations in edge order. No table hit becomes a direct result.
     constexpr std::size_t batch=128;
     for(auto start=first;start<stop;start+=batch){
      const auto end=std::min(stop,start+batch);
      bool ready[batch]={};
      std::size_t ids[8];
      int count=0;
      for(auto k=start;k<end;++k){
       const auto& e=edges_[k];
       const auto* md=edge_metadata(e);
       double r;
       if(md)r=md->distance;
       else {double r2=0.;for(double x:e.d)r2+=x*x;r=std::sqrt(r2);}
       if(!radial_.adaptive_table_miss(r,types_[e.i],types_[e.j]))continue;
       ready[k-start]=true;
       ids[count++]=k;
       if(count==8){prefill_adaptive_gate<true,true>(first,ids);count=0;}
      }
      if(count)prefill_adaptive_gate<true,true>(first,ids,count);
      for(auto k=start;k<end;++k)adaptive_forward(k,first,ready[k-start]);
     }
    }else for(auto k=first;k<stop;++k)adaptive_forward(k,first);
   }else{
    prepare_mix_tile(first,stop-first);
    if(adaptive_mode_)mix_edges<false,false,true>(first,stop-first);
    else mix_edges<false,false>(first,stop-first);
   }
   stage(1);
   if(descriptors){
    descriptor_rows(start_atom,end_atom,descriptors);
    start_atom=end_atom;
    first=stop;
    continue;
   }
   outer_rows(start_atom,end_atom);
   stage(2);
   if(adaptive_tile_rows_){
    for(auto k=first;k<stop;++k)adaptive_reverse(k,first);
   }else if(adaptive_mode_)mix_edges<false,true,true>(first,stop-first);
   else mix_edges<false,true>(first,stop-first);
   stage(4);
   start_atom=end_atom;
   first=stop;
  }
 }else{
 if(mix_ && adaptive_mode_)mix_edges<false,false,true>();
 else if(mix_)mix_edges<false,false>();
 else if(mixing_)for(const auto&e:edges_){edge_mixer<Frozen,false>(e,v,d,s);for(std::size_t b=0;b<v.size();++b)outer_moments_[e.i*M+outer_begin_+b]+=v[b];}
 if(adaptive_ && !mix_)for(std::size_t k=0;k<edges_.size();++k)adaptive_forward(k,0);
 stage(1);
 if(descriptors){descriptor_rows(0,owned_,descriptors);return;}
 outer_rows(0,owned_);
 stage(2);
 // Outer coordinate and gate adjoints; coordinates are accumulated in finish.
 if(!pure_&&!adaptive_mode_){if(reverse_stream_)coordinate_reverse<Frozen,true,false>(outer_adj_,partial_);else coordinate_reverse<Frozen,false,false>(outer_adj_,partial_);}
 stage(3);
 if(mix_ && adaptive_mode_)mix_edges<false,true,true>();
 else if(mix_)mix_edges<false,true>();
 else if(mixing_)for(const auto&e:edges_){
  edge_mixer<Frozen,true>(e,v,d,s);
  std::array<double,3>g{{0,0,0}};
  for(std::size_t b=0;b<v.size();++b){
   const double adj=outer_adj_[e.i*M+outer_begin_+b];
   if(gated_)for(int mu=0;mu<F;++mu){
    const double seed=adj*s[b*F+mu];
    gate_adj_[e.j*F+mu]+=seed;
    if(tally_)tally_->feature(e.j*F+mu,e.d,seed);
   }
   for(int q=0;q<3;++q)g[q]+=adj*d[3*b+q];
  }
  add_force(partial_,e,g);
 }
 if(adaptive_ && !mix_)for(std::size_t k=0;k<edges_.size();++k)adaptive_reverse(k,0);
 }
 // The next begin() rebuilds both the projected signals and adjoints.
 if(descriptors)return;
 if(transpose){
  reorder(projected,true);reorder(projected_adj,true);
  if(tally_)for(auto& row:tally_->projected)reorder(row,true);
 }
 // Reduce to the original q-width signal before the existing reverse MPI exchange.
 if(PW && !adaptive_projected_comm_){
  adaptive_->project_cloud(int(types_.size()),active.data(),types_.data(),gate_.data(),
      projected.data(),projected_adj.data(),gate_adj_.data(),projection_batch_);
  if(tally_)for(int a=0;a<3;++a)
   adaptive_->project_cloud(int(types_.size()),active.data(),types_.data(),gate_.data(),
      projected.data(),tally_->projected[a].data(),tally_->gate[a].data(),projection_batch_);
 }
 stage(4);
}
void Kernel::add_force(Result&r,const Edge&e,const std::array<double,3>&g)const {for(int a=0;a<3;++a){r.force[e.i][a]+=g[a];r.force[e.j][a]-=g[a];}
 if(tally_)tally_->endpoint(e.j,e.d[0],e.d[1],e.d[2],g[0],g[1],g[2]);
 r.virial[0]-=e.d[0]*g[0];r.virial[1]-=e.d[1]*g[1];r.virial[2]-=e.d[2]*g[2];r.virial[3]-=e.d[0]*g[1];r.virial[4]-=e.d[0]*g[2];r.virial[5]-=e.d[1]*g[2];}
// The ZBL correction is additive after the two model passes. Use the
// original directed edges including image copies, with one half of each
// pair assigned to its center. The LAMMPS SoA path need not materialize
// Edge objects for distances outside the pair-specific ZBL cutoff.
void Kernel::add_zbl(Result& out)const {
 const int C=model_.species_count;
 auto accumulate=[&](const Edge& e,int pair,double r) {
   const auto p=sus2_sl_zbl::ComputePairHostCached(zbl_constants_[pair],r,
                       zbl_inner_[pair],zbl_outer_[pair]);
   out.site_energy[e.i]+=.5*p.energy;
   out.energy+=.5*p.energy;
   std::array<double,3> g;
   for(int q=0;q<3;++q)g[q]=.5*p.dEdr*e.d[q]/r;
   add_force(out,e,g);
 };
 if(lammps_soa_direct_){
   for(int i=0;i<owned_;++i) {
     const auto base=types_[i]*C;
     for(int k=atom_edge_start_[i];k<atom_edge_end_[i];++k){
       const int pair=base+edge_tj_[k];
       if(edge_r_[k]>=zbl_outer_[pair])continue;
       accumulate(Edge{i,edge_j_[k],{{edge_dx_[k],edge_dy_[k],edge_dz_[k]}}},pair,edge_r_[k]);
     }
   }
 }else for(const auto& e:edges_) {
   const int pair=types_[e.i]*C+types_[e.j];
   double r2=0.;
   for(double d:e.d)r2+=d*d;
   const double r=std::sqrt(r2);
   if(r<zbl_outer_[pair])accumulate(e,pair,r);
 }
}
const Result& Kernel::finish(){if(blocked_ && !sparse_table_)return frozen_enabled_?finish_blocked<true>():finish_blocked<false>();return frozen_enabled_?finish_impl<true>():finish_impl<false>();}
template<bool Frozen, bool Moment>
const Result& Kernel::finish_impl(){const Model&m=model_;int M=m.moments,F=m.radial_funcs;Result&out=partial_;
 if(adaptive_projected_comm_)
  adaptive_->project_cloud(owned_,nullptr,types_.data(),gate_.data(),adaptive_projected_.data(),
      adaptive_projected_adj_.data(),gate_adj_.data(),projection_batch_);
 const auto&species=species_;const auto&bias=bias_;bool sp=species_readout_;
 const auto&gate_readout=gate_readout_;
 const int readout_offset=gate_readout_enabled_ && m.boolean("two_layer_gate_readout_include_constant");
 if(!Moment){
  for(int i=0;i<owned_;++i){
   double E=at(species,types_[i])+at(bias,types_[i])+extra_energy_[i];
   for(int q=0;q<m.scalar_count;++q)
    E+=(sp?1:at(species,types_[i]))*linear_[(sp?types_[i]*m.scalar_count:0)+q]*outer_moments_[i*M+m.scalar_mapping[q]];
   out.site_energy[i]=E;
   out.energy+=E;
  }
  if(gate_readout_enabled_)for(int i=0;i<owned_;++i){
   double E=readout_offset?(sp?1:at(species,types_[i]))*gate_readout[0]:0;
   for(std::size_t q=0;q<gate_nodes_.size();++q)
    E+=(sp?1:at(species,types_[i]))*gate_readout.at(q+readout_offset)*gate_moments_[i*M+gate_nodes_[q]];
   out.site_energy[i]+=E;
   out.energy+=E;
  }
 }
 if(gated_){
  auto& adj=gate_moment_adj_;
  if(!Moment && joint_)adj=local_gate_adj_;
  else adj.assign(owned_*M,0.);
  const bool projected=batch_gate(true);
  for(int i=0;i<owned_;++i){
   double* a=adj.data()+i*M;
   if(adaptive_mode_) {
    for(int q=0;q<feature_width_;++q)a[feature_nodes_[q]]+=gate_adj_[i*feature_width_+q];
   } else if(mix_tanh_)project_mix_tanh<true>(i,a);
   else if(!projected)project_gate(a,gate_adj_.data()+i*F,true);
   if(!Moment && gate_readout_enabled_)for(std::size_t q=0;q<gate_nodes_.size();++q)
    a[gate_nodes_[q]]+=(sp?1:at(species,types_[i]))*gate_readout.at(q+readout_offset);
   graph(a,true,true,gate_moments_.data()+i*M);
   contract(a,true,true);
  }
  if(dir_lmax_)for(int i=0;i<owned_;++i)
   for(int q=0;q<dir_width_;++q)adj[i*M+dir_begin_+q]+=dir_z_adj_[std::size_t(i)*dir_width_+q];
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
  if(transport_)transport_->pull_endpoints(owned_,adj.data()+gate_begin_,M);
#endif
  if(Moment && virial_store_->columns)return out;
  if(mix_)mix_edges<true,true>();else if(reverse_stream_&&!pure_&&!adaptive_mode_)coordinate_reverse<Frozen,true,true>(adj,out);else coordinate_reverse<Frozen,false,true>(adj,out);}
 if(!Moment && zbl_)add_zbl(out);
 return out;
}
#include "sus2_sl_blocked.inc"
#include "sus2_sl_atomic_virial.inc"

double Kernel::memory_usage() const {
 const std::vector<double>* arrays[]={&dir_forward_,&dir_forward_dr_,&dir_polar_,&dir_z_,&dir_z_adj_,&dir_weights_,&dir_self_,&dir_self_dr_,&dir_features_,&dir_signal_,&dir_seed_,&gate_moments_,&gate_,&gate_adj_,&outer_moments_,&outer_adj_,&local_gate_adj_,&extra_energy_,&weights_,&linear_,&mult_,&gate_type_,&gate_add_,&gate_radial_,&scal_,&gate_scal_,&gate_rank_weights_,&outer_rank_weights_,&species_,&bias_,&body_mix_,&mixer_,&y_scratch_,&dy_scratch_,&rb_scratch_,&dr_scratch_,&rv_scratch_,&rd_scratch_,&v_scratch_,&d_scratch_,&s_scratch_,&gate_moment_adj_,&adaptive_projected_,&adaptive_projected_adj_,&partial_.site_energy};
 std::size_t bytes=sizeof(*this)+(site_?site_->bytes():0)+sizeof(Edge)*edges_.capacity()+sizeof(int)*(types_.capacity()+gate_nodes_.capacity()+body_.capacity()+feature_nodes_.capacity()+basic_mu_.capacity()+basic_sh_.capacity()+basic_all_.capacity()+basic_l0_.capacity())+sizeof(Contraction)*(gate_contraction_.capacity()+outer_contraction_.capacity())+sizeof(std::array<double,3>)*partial_.force.capacity()+radial_stats().bytes+radial_.basis_index_bytes();
 // Report allocated capacities after the initial force evaluation. The
 // interpolation knots are already in radial_stats().bytes, including any
 // node-shared tables. Do not add the same storage a second time here.
 const std::vector<double>* working[]={
  &edge_dx_,&edge_dy_,&edge_dz_,&edge_r_,&edge_inv_r_,&edge_ux_,&edge_uy_,&edge_uz_,
  &step_aoa8_gate_v_,&step_aoa8_gate_d_,&step_aoa8_outer_v_,&step_aoa8_outer_d_,
  &step_mix_gate_v_,&step_mix_gate_d_,&step_mix_outer_v_,&step_mix_outer_d_,
  &mix_mv8_scratch_,&mix_md8_scratch_,&mix_tmp_v_,&mix_tmp_d_,&gate_weights_T_,
  &gate_val_cache_,&outer_site_dot_,&gate_node_vals_,&gate_rank_w_flat_,&outer_rank_w_flat_,
  &gate_fused_rad_c_,&single_static_c0s0_,&gate_weights_flat_,&outer_rad_coeff_flat_,
  &gate_rad_coeff_flat_,&omp_gate_adj_buf_,&omp_virial_buf_,&omp_mix_mv8_buf_,&omp_mix_md8_buf_};
 for(const auto* v:working)bytes+=sizeof(double)*v->capacity();
 bytes+=sizeof(int)*(edge_j_.capacity()+edge_ti_.capacity()+edge_tj_.capacity()+
                    atom_edge_start_.capacity()+atom_edge_end_.capacity()+atom_blk_start_.capacity()+
                    gate_nodes_rel_.capacity()+outer_smap_rel_.capacity());
 bytes+=sizeof(FastProd)*(fast_products_.capacity()+gate_prods_rel_.capacity()+outer_prods_rel_.capacity());
 bytes+=sizeof(std::int16_t)*mu_m_to_basic_.capacity()+sizeof(std::array<double,3>)*omp_force_buf_.capacity();
 bytes+=step_aoa8_gate_rdy_.capacity()+step_aoa8_outer_rdy_.capacity()+
        step_mix_gate_blk_rdy_.capacity()+step_mix_outer_blk_rdy_.capacity();
 if(blocked_mix_)bytes+=blocked_mix_->storage_bytes();
 if(adaptive_)bytes+=adaptive_->storage_bytes();
 if(mix_)bytes+=mix_->fusion_bytes();
 bytes+=sizeof(double)*(projection_row_.capacity()+projection_batch_.capacity()+dir_opposite_.capacity());
 bytes+=sizeof(int)*dir_partner_.capacity();
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
 bytes+=sizeof(int)*global_partner_.capacity();
#endif
 bytes+=sizeof(double)*(mix_values_.capacity()+mix_derivatives_.capacity()+mix_hidden_.capacity()+mix_edge_cache_.capacity());
#ifdef SUS2_SL_ENABLE_BATCH_BLAS
 bytes+=sizeof(double)*(batch_weights_[0].capacity()+batch_weights_[1].capacity()+batch_raw_.capacity()+
                        batch_out_.capacity()+batch_factor_.capacity()+batch_coupling_.capacity());
#endif
 if(joint_)bytes+=joint_->memory_usage();
 bytes+=sizeof(EdgeMetadata)*edge_metadata_.capacity();
 bytes+=sizeof(double)*(step_fixed_radial_.capacity()+step_adaptive_radial_.capacity());
 bytes+=sizeof(unsigned char)*step_fixed_ready_.capacity();
 bytes+=sizeof(unsigned char)*adaptive_active_.capacity();
 bytes+=sizeof(double)*(effect_outer_type_.capacity()+effect_gate_type_.capacity()+effect_gate_add_.capacity()+effect_source_signal_.capacity());
 bytes+=sizeof(unsigned char)*effect_source_ready_.capacity();
 bytes+=sizeof(std::array<double,4>)*edge_coeff_scratch_.capacity();
 for(const auto*v:arrays)bytes+=sizeof(double)*v->capacity();
 // Include the immutable model's principal numeric storage; strings/maps are
 // allocator-dependent and are not part of the MD workspace estimate.
 bytes+=sizeof(double)*model_.radial_coeffs.capacity()+sizeof(Product)*model_.products.capacity()+sizeof(std::array<int,3>)*model_.basic.capacity()+sizeof(int)*model_.scalar_mapping.capacity();
 if(virial_store_)bytes+=sizeof(AtomicVirial)+virial_store_->bytes();
 return double(bytes);
}
} }
