#include "sus2_sl_dense.h"
#include "sus2_sl_adaptive.h"
#if __has_include("sus2_sl_cross.h")
#include "sus2_sl_cross.h"
#else
#include "../../../dev_src/sus2_sl_cross.h"
#endif
#include <cstdlib>
#include <cmath>
#include "sus2_sl_fast_ops.h"
#include <stdexcept>
#include <type_traits>
namespace LAMMPS_NS { namespace SUS2SL {
namespace {
int node(int rank,int H,int l,int a,int m){return rank*(H-(l+1)*(l+1))+(rank-1-a)*(2*l+1)+m+l;}
// The full linear projection already supplies base + amplitude * h_j.
// Reduce the derivative of each real harmonic across o before multiplying
// by its three coordinate derivatives. Keep the original projected adjoint
// (including the amplitude) on every edge, including ghost sources.
template<bool Reverse, int Fixed>
inline void cached_scalar_edge(const Model& m,int active_L,int O,bool by_k,bool split,int ti,int tj,
    const double* rb_all,const double* projected,const double* amp,const double* y,const double* dy,
    const std::array<double,3>& d,double r,const double* adj,double* pa,double* moments,
    std::array<double,3>* gradient){
 const int L=m.lmax+1,H=L*L,R=Fixed?Fixed:m.radial_size,C=m.species_count;
 double radial_seed=0.;
 for(int l=0;l<active_L;++l){
  const int shell=by_k?int(split && l>0):l;
  const int width=2*l+1;
  double angular_seed[9]={}; // Model::validate requires l <= 4
  for(int o=0;o<O;++o){
   const auto row=std::size_t(l*O+o)*R;
   const double* rb=rb_all+std::size_t(shell*O+o)*2*R;
   const double* coeff=projected+row;
   const double* s=m.radial_coeffs.data()+std::size_t(o*L+l)*(R+C)+R;
   const double species=s[ti]*s[tj];
   double rv=0.,rd=0.;
   for(int n=0;n<R;++n){
    rv+=coeff[n]*rb[n];
    if(Reverse)rd+=coeff[n]*rb[R+n];
   }
   const double scale=species*rv;
   const int base=node(O,H,l,o,-l);
   if(Reverse){
    double value=0.;
    for(int j=0;j<width;++j){
     value+=adj[base+j]*y[l*l+j];
     angular_seed[j]+=adj[base+j]*scale;
    }
    const double seed=species*value;
    radial_seed+=seed*rd;
    for(int n=0;n<R;++n)pa[row+n]+=seed*rb[n]*amp[row+n];
   }else for(int j=0;j<width;++j)moments[base+j]+=scale*y[l*l+j];
  }
  if(Reverse)for(int j=0;j<width;++j)for(int a=0;a<3;++a)
   (*gradient)[a]+=angular_seed[j]*dy[3*(l*l+j)+a];
 }
 if(Reverse)for(int a=0;a<3;++a)(*gradient)[a]+=radial_seed*d[a]/r;
}
}
Adaptive::Adaptive(const Model&m):model_(m),q_(m.integer("two_layer_gate_scalar_count")),o_(m.integer("outer_k_rank",1)),g_(m.integer("two_layer_gate_k_rank")),tl_(m.integer("tensor_message_lmax")),latent_(1),rows_((m.lmax+1)*o_*m.radial_size),width_(q_),shared_n_(m.text("adaptive_radial_projection","full")=="shared-n"),species_(m.text("adaptive_radial_amplitude_mode","shared")=="species"),tanh_(m.text("adaptive_radial_activation","none")=="tanh") {
 m.validate();mix_=m.text("outer_radial_mode")=="adaptive-mix-basis";if(!mix_ && m.text("outer_radial_mode")!="adaptive-coefficients")throw std::runtime_error("Adaptive requires adaptive-coefficients model");
 const char* cc=std::getenv("SUS2_SL_ADAPTIVE_COEFFICIENT_CACHE");
 if(cc && std::string(cc)!="0" && std::string(cc)!="1")throw std::runtime_error("SUS2_SL_ADAPTIVE_COEFFICIENT_CACHE must be 0 or 1");
 // Cache exact source coefficients by default for linear full projections.
 // Other projections retain activated source features for the reverse pass.
 shared_o_=m.text("adaptive_radial_projection","full")=="shared-o";
 // A shared-o projection is a single row per (l,n). The per-output
 // amplitudes remain distinct and reverse seeds add into that common row.
 coefficient_cache_=!mix_ && (!cc || std::string(cc)=="1") && !shared_n_ && !shared_o_ && !tanh_ && !tl_;
 latent_=shared_n_?m.integer("adaptive_radial_shared_n_rank",1):1;
 const std::string sm=m.text("scaling_map","LK");scaling_map_=sm=="pair"?0:sm=="L"?1:sm=="K"?2:3;
 mix_lanes_=shared_n_?latent_:m.radial_size;
 projection_rows_=(m.lmax+1)*(shared_o_?1:o_)*mix_lanes_;
 width_+=g_*((tl_+1)*(tl_+1)-1);
 if(!mix_)amplitude_=m.numbers("adaptive_radial_amplitudes");
 weight_=m.numbers("adaptive_radial_weights");tensor_=m.numbers("tensor_message_coeffs");scale_=m.numbers("scal_coeffs");
 y_.reserve((m.lmax+1)*(m.lmax+1));dy_.reserve(3*(m.lmax+1)*(m.lmax+1));rq_.reserve(q_);
 gate_nodes_=m.integers("two_layer_gate_scalar_moment_indices");
 if(gate_nodes_.empty())for(int q:m.integers("two_layer_gate_scalar_indices"))gate_nodes_.push_back(m.scalar_mapping.at(q));
}
// The receiver can exchange either raw features or their mixed basis
// projection. In the first case only the active, communicated slots
// are legal inputs. Tensor coordinates after q are not projected.
void Adaptive::project_cloud(int n,const unsigned char* active,const int* types,const double* raw,
                             double* values,const double* seeds,double* adj,
                             std::vector<double>& scratch) const {
 const int outputs=projection_width();
 const int tile=dense::tile(n,q_,outputs,scratch);
 if(!tile) {
   for(int i=0;i<n;++i)if(!active || active[i]){
     const auto base=std::size_t(i)*outputs,off=std::size_t(i)*width_;
     if(seeds)project_reverse(seeds+base,adj+off,values+base);
     else {
       project(raw+off,values+base);
       prepare_coefficients(values+base,types[i]);
     }
   }
   return;
 }
 double* x=scratch.data();
 double* y=x+std::size_t(tile)*q_;
 int indices[128];
 for(int i=0;i<n;) {
   int m=0;
   for(;i<n && m<tile;++i)if(!active || active[i])indices[m++]=i;
   if(!m)break;
   for(int a=0;a<m;++a) {
     const int id=indices[a];
     const auto base=std::size_t(id)*outputs;
     if(seeds)for(int r=0;r<outputs;++r) {
       const double f=values[base+r];
       y[a*outputs+r]=tanh_ ? seeds[base+r]*(1.-f*f) : seeds[base+r];
     } else std::copy_n(raw+std::size_t(id)*width_,q_,x+a*q_);
   }
   dense::apply(m,q_,outputs,weight_.data(),x,y,seeds!=nullptr);
   for(int a=0;a<m;++a) {
     const int id=indices[a];
     if(seeds){
       double* row=adj+std::size_t(id)*width_;
       for(int q=0;q<q_;++q)row[q]+=x[a*q_+q];
     }else{
       double* row=values+std::size_t(id)*outputs;
       for(int r=0;r<outputs;++r)row[r]=tanh_ ? std::tanh(y[a*outputs+r]) : y[a*outputs+r];
       prepare_coefficients(row,types[id]);
     }
   }
 }
}
void Adaptive::project(const double* raw,double* projected)const {
 const int count=projection_rows_;
 for(int r=0;r<count;++r){
  const double value=directional_gate::project_row(weight_.data()+std::size_t(r)*q_,raw,q_);
  projected[r]=tanh_?std::tanh(value):value;
 }
}
void Adaptive::prepare_coefficients(double* projected,int source_type)const {
 if(mix_ || !coefficient_cache_)return;
 const int radial_size=model_.radial_size;
 const int species_count=model_.species_count;
 const int angular_count=model_.lmax+1;
 if(source_type<0 || source_type>=species_count)
  throw std::runtime_error("adaptive coefficient cache species out of range");
 const auto* amp=amplitude_.data()+(species_?source_type*rows_:0);
 for(int l=0;l<angular_count;++l)for(int o=0;o<o_;++o){
  const int row=(l*o_+o)*radial_size;
  const auto* base=model_.radial_coeffs.data()+(o*angular_count+l)*(radial_size+species_count);
  for(int n=0;n<radial_size;++n)
    projected[row+n]=base[n]+amp[row+n]*projected[row+n];
 }
}
void Adaptive::project_reverse(const double* adj,double* raw,const double* projected)const{
 const int count=projection_rows_;
 for(int r=0;r<count;++r){
  const double z=tanh_?adj[r]*(1.-projected[r]*projected[r]):adj[r];
  for(int q=0;q<q_;++q)raw[q]+=z*weight_[r*q_+q];
 }
}
double Adaptive::mix_tensor(int l,int o,int component,const double* raw,double adj,double* raw_adj)const {
 if(l==0 || l>tl_)return 0.;
 double value=0.;
 for(int g=0;g<g_;++g){
  const int idx=q_+(l*l-1)*g_+g*(2*l+1)+component;
  const double weight=tensor_[((l-1)*o_+o)*g_+g];
  value+=weight*raw[idx];
  if(raw_adj)raw_adj[idx]+=adj*weight;
 }
 return value;
}
int Adaptive::signal_width()const{return width_;}
std::size_t Adaptive::cached_radial_width()const {
 const int shells=scaling_map_==2?(model_.angular_max_dist==model_.max_dist?1:2):model_.lmax+1;
 return std::size_t(2)*model_.radial_size*o_*shells;
}
int Adaptive::feature_moment_index(int f)const{
 if(f<0 || f>=width_)throw std::runtime_error("adaptive feature index out of range");
 if(f<q_)return gate_nodes_.at(f);
 f-=q_;for(int l=1;l<=tl_;++l){int n=g_*(2*l+1);if(f<n){int g=f/(2*l+1),m=f%(2*l+1)-l;return model_.integer("two_layer_gate_k_rank_basic_begin")+node(g_,(model_.lmax+1)*(model_.lmax+1),l,g,m);}f-=n;}
 throw std::runtime_error("adaptive tensor feature index out of range");
}
void Adaptive::edge(Radial&radial,const std::array<double,3>&d,int ti,int tj,const double*signal,std::vector<double>&value,std::vector<double>&coord,std::vector<double>&signal_der,bool derivatives,const double* adj,double* signal_adj,const double* projected,double* projected_adj,double* cached_radial,bool cached_ready,
                    double* moments,std::array<double,3>* gradient)const{
 const Model&m=model_;const int L=m.lmax+1,H=L*L,R=m.radial_size,C=m.species_count,N=o_*H;
 if(ti<0||ti>=C||tj<0||tj>=C)throw std::runtime_error("adaptive species out of range");
 // A caller requesting a full Jacobian still gets one. During MD the
 // outer adjoint is available: reduce m first, then accumulate only the
 // source projection and the independent tensor adjoints.
 const bool jacobian=derivatives && !adj;
 if(gradient && (!derivatives || !adj))
  throw std::invalid_argument("adaptive gradient accumulation requires derivatives and an outer adjoint");
 // MD can accumulate directly into the receiver instead of writing and
 // rereading N values or 3*N Cartesian derivatives for every edge.
 if(!moments && !gradient)value.assign(N,0);
 if(derivatives && !gradient)coord.assign(3*N,0);
 if(jacobian)signal_der.assign(std::size_t(N)*width_,0);
 double r2=0;for(double x:d)r2+=x*x;
 const double r=std::sqrt(r2);
 if(r>=m.max_dist)return;
 if(!(r>0))throw std::runtime_error("adaptive edge has zero/nonfinite distance");
 const int active_L=r>=m.angular_max_dist?1:L;
 const double ir=1./r,x=d[0]*ir,y=d[1]*ir,z=d[2]*ir;
 y_.resize(active_L*active_L);
 if(derivatives){
  dy_.resize(3*active_L*active_L);
  fast_ops::eval_real_sh_scalar<true>(x,y,z,ir,active_L-1,y_.data(),dy_.data());
 }else fast_ops::eval_real_sh_scalar<false>(x,y,z,ir,active_L-1,y_.data(),nullptr);

 const bool effective=projected && coefficient_cache_;
 if(!projected){
  phi_.resize(projection_rows_);
  project(signal,phi_.data());
  projected=phi_.data();
 }
 double* pa=projected_adj;
 if(adj && !pa){
  local_adj_.assign(projection_rows_,0.);
  pa=local_adj_.data();
 }
 const auto* amp=amplitude_.data()+(species_?tj*rows_*latent_:0);
 const bool by_k=scaling_map_==2;
 const bool split=m.angular_max_dist!=m.max_dist;
 if(effective && cached_radial && cached_ready &&
    ((moments && !derivatives && !adj) || (gradient && adj && projected_adj))){
  auto apply=[&](auto size){
   constexpr int fixed=decltype(size)::value;
   if(gradient)cached_scalar_edge<true,fixed>(m,active_L,o_,by_k,split,ti,tj,cached_radial,projected,
       amp,y_.data(),dy_.data(),d,r,adj,pa,moments,gradient);
   else cached_scalar_edge<false,fixed>(m,active_L,o_,by_k,split,ti,tj,cached_radial,projected,
       amp,y_.data(),nullptr,d,r,nullptr,nullptr,moments,nullptr);
  };
  if(R==8)apply(std::integral_constant<int,8>{});
  else if(R==10)apply(std::integral_constant<int,10>{});
  else apply(std::integral_constant<int,0>{});
  return;
 }
 const bool need_dr=derivatives || cached_radial;
 // With K scaling only the scalar shell and the first angular shell
 // can differ. Read cached basis vectors in place in both passes.
 const int pitch=need_dr?2*R:R;
 if(!cached_radial && by_k && active_L>(split?2:1))
  basis_cache_.resize(std::size_t(pitch)*o_);
 double radial_seed=0.;
 for(int l=0;l<active_L;++l)for(int o=0;o<o_;++o){
  const int mu=o*L+l,row=(l*o_+o)*R,start=mix_projection_start(l,o);
  const int shell=by_k?int(split && l>0):l;
  const bool reuse=by_k && l>shell;
  double* cache=cached_radial?cached_radial+std::size_t(2)*R*(shell*o_+o):nullptr;
  if(!cache && by_k && active_L>(split?2:1))cache=basis_cache_.data()+std::size_t(pitch)*o;
  const double *rb,*dr;
  if(cache && ((cached_radial && cached_ready) || reuse)){
   rb=cache;dr=cache+R;
  }else{
   const int sb=scaling_map_==0?0:scaling_map_==1?l:by_k?o:mu,sc=2*sb*C*C+ti*C+tj;
   radial.eval_view(r,scale_.at(sc),scale_.at(sc+C*C),o,rb,dr,need_dr,l>0);
   if(cache){
    std::copy_n(rb,R,cache);
    if(need_dr)std::copy_n(dr,R,cache+R);
   }
  }
  const auto* base=m.radial_coeffs.data()+mu*(R+C);
  const auto* gains=amp+row*latent_;
  const auto* source=projected+start;
  double rv=0,rd=0;
  if(jacobian)rq_.assign(q_,0.);
  for(int n=0;n<R;++n){
   double coeff=effective?source[n]:base[n];
   if(!effective || jacobian)for(int t=0;t<latent_;++t){
    const int lane=shared_n_?t:n;
    const double gain=gains[n*latent_+t];
    if(!effective)coeff+=gain*source[lane];
    if(jacobian){
     const double f=rb[n]*gain*(tanh_?1.-source[lane]*source[lane]:1.);
     for(int q=0;q<q_;++q)rq_[q]+=f*weight_[(start+lane)*q_+q];
    }
   }
   rv+=coeff*rb[n];
   if(derivatives)rd+=coeff*dr[n];
  }
  const double species=base[R+ti]*base[R+tj],scaled=species*rv;
  double contraction=0;
  const int offset=node(o_,H,l,o,-l);
  for(int j=0;j<2*l+1;++j){
   const int at=offset+j,h=l*l+j;
   double angular=y_[h];
   if(l>=1 && l<=tl_)for(int g=0;g<g_;++g){
    const int feature=q_+(l*l-1)*g_+g*(2*l+1)+j;
    const double w=tensor_[((l-1)*o_+o)*g_+g];
    angular+=w*signal[feature];
    if(adj)signal_adj[feature]+=adj[at]*scaled*w;
    else if(jacobian)signal_der[std::size_t(at)*width_+feature]=scaled*w;
   }
   if(gradient){
    const double seed=adj[at]*scaled;
    for(int a=0;a<3;++a)(*gradient)[a]+=seed*dy_[3*h+a];
   }else{
    if(moments)moments[at]+=scaled*angular;
    else value[at]=scaled*angular;
    if(derivatives)for(int a=0;a<3;++a)
     coord[3*at+a]=species*(rd*d[a]/r*angular+rv*dy_[3*h+a]);
   }
   if(adj)contraction+=adj[at]*angular;
   else if(jacobian)for(int q=0;q<q_;++q)signal_der[std::size_t(at)*width_+q]=species*rq_[q]*angular;
  }
  if(adj){
   const double seed=species*contraction;
   if(gradient)radial_seed+=seed*rd;
   if(shared_n_){
    for(int n=0;n<R;++n)for(int t=0;t<latent_;++t)pa[start+t]+=seed*rb[n]*gains[n*latent_+t];
   }else for(int n=0;n<R;++n)pa[start+n]+=seed*rb[n]*gains[n];
  }
 }
 if(gradient)for(int a=0;a<3;++a)(*gradient)[a]+=radial_seed*d[a]/r;
 if(adj && !projected_adj)project_reverse(pa,signal_adj,projected);
}
} }
