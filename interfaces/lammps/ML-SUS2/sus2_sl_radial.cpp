#include "sus2_sl_radial.h"
#if __has_include("sus2_sl_warp.h")
#include "sus2_sl_warp.h"
#else
#include "../../../src/sus2_sl_warp.h"
#endif
#include "sus2_sl_fast_ops.h"
#include "sus2_sl_model.h"
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstring>
#include <cstdlib>
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
#include <mpi.h>
#endif
namespace LAMMPS_NS { namespace SUS2SL {
namespace {
// Inference counterpart of RadialBasis_Chebyshev_sss_asym. The k index
// selects a fixed eta over K input channels, including for LK warp sharing.
class AsymmetricChebyshev final : public radial_math::AnyRadialBasis {
  std::vector<double> eta_;
  template<bool Deriv> void evaluate(double r,double slope,double shift,int k) {
    if(k<0 || std::size_t(k)>=eta_.size()) throw std::out_of_range("Invalid asymmetric warp channel");
    if(TryInferenceRadialTable(r,slope,shift,k)) return;
    const auto warp=sus2_sl_warp::evaluate<Deriv ? 1 : 0>(slope*(r-shift)/2,eta_[k]);
    const double x=warp.x, dx=warp.first*slope/2;
    double f,df;
    CalcRadialCutoff(r,f,df);
    rb_vals[0]=scaling*f;
    if(Deriv)rb_ders[0]=scaling*df;
    if(rb_size==1)return;
    rb_vals[1]=scaling*(x*f);
    if(Deriv)rb_ders[1]=scaling*(dx*f+x*df);
    for(int n=2;n<rb_size;++n) {
      rb_vals[n]=2*x*rb_vals[n-1]-rb_vals[n-2];
      if(Deriv)rb_ders[n]=2*(dx*rb_vals[n-1]+x*rb_ders[n-1])-rb_ders[n-2];
    }
  }
 public:
  AsymmetricChebyshev(double lo,double hi,int n,int channels)
      : AnyRadialBasis(lo,hi,n),eta_(channels) {
    channel_dependent_warp_=true;
    for(int k=0;k<channels;++k)eta_[k]=sus2_sl_warp::channel_eta(k,channels);
  }
  std::string GetRBTypeString() override {return "RBChebyshev_sss_asym";}
  void RB_Calc(double r,double s,double t,int k) override {evaluate<true>(r,s,t,k);}
  void RB_CalcRDerOnly(double r,double s,double t,int k) override {evaluate<true>(r,s,t,k);}
  void RB_CalcValsOnly(double r,double s,double t,int k) override {evaluate<false>(r,s,t,k);}
};
}
struct Radial::SharedState {
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0;
  int size = 1;
  std::vector<MPI_Win> wins;
#endif
};
Radial::~Radial() {
  free_shared_windows();
}
void Radial::free_shared_windows() {
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
  if (shared_ && !shared_->wins.empty()) {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) {
      for (MPI_Win& w : shared_->wins) {
        if (w != MPI_WIN_NULL) MPI_Win_free(&w);
      }
    }
    shared_->wins.clear();
  }
#endif
  shared_pair_built_.clear();
  local_contig_tables_.clear();
  for (auto& g : fast_groups_) {
    if (g.state == 2) { g.state = 0; g.shared_knots = nullptr; }
  }
}
void Radial::configure_shared_comm(void* mpi_comm_ptr) {
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
  if (!mpi_comm_ptr) { free_shared_windows(); shared_.reset(); return; }
  MPI_Comm c = *static_cast<MPI_Comm*>(mpi_comm_ptr);
  if (c == MPI_COMM_NULL) { free_shared_windows(); shared_.reset(); return; }
  if (shared_ && shared_->comm == c) return;
  free_shared_windows();
  if (!shared_) shared_.reset(new SharedState);
  shared_->comm = c;
  MPI_Comm_rank(c, &shared_->rank);
  MPI_Comm_size(c, &shared_->size);
#else
  (void)mpi_comm_ptr;
#endif
}
Radial::Radial(const std::string& type, double lo, double hi, int n,
               double scaling, const std::string& cutoff, int p, double angular, int asymmetric_channels) {
  angular_cutoff_=angular>0?angular:hi;
  if(angular!=0 && (!std::isfinite(angular)||angular<=0||angular>hi))
    throw std::invalid_argument("Invalid angular cutoff");
  const bool asymmetric=type=="RBChebyshev_sss_asym" && asymmetric_channels>0;
  if(angular_cutoff_!=hi && !asymmetric && type!="RBChebyshev_sss" && type!="RBLaguerre_log1p")
    throw std::invalid_argument("Two cutoffs require RBChebyshev_sss, RBLaguerre_log1p or RBChebyshev_sss_asym");
  if (n <= 0 || !std::isfinite(lo) || !std::isfinite(hi) || !(hi > lo) ||
      !std::isfinite(scaling)) throw std::invalid_argument("Invalid radial basis metadata");
  if (asymmetric) basis_.reset(new AsymmetricChebyshev(lo,hi,n,asymmetric_channels));
  else if (type == "RBShapeev") basis_.reset(new radial_math::RadialBasis_Shapeev(lo,hi,n));
  else if (type == "RBChebyshev") basis_.reset(new radial_math::RadialBasis_Chebyshev(lo,hi,n));
  else if (type == "RBChebyshev_s") basis_.reset(new radial_math::RadialBasis_Chebyshev_s(lo,hi,n));
  else if (type == "RBChebyshev_ss") basis_.reset(new radial_math::RadialBasis_Chebyshev_ss(lo,hi,n));
  else if (type == "RBChebyshev_ssw") basis_.reset(new radial_math::RadialBasis_Chebyshev_ssw(lo,hi,n));
  else if (type == "RBChebyshev_sss") basis_.reset(new radial_math::RadialBasis_Chebyshev_sss(lo,hi,n));
  else if (type == "RBChebyshev_sss_rational") basis_.reset(new radial_math::RadialBasis_Chebyshev_sss_rational(lo,hi,n));
  else if (type == "RBChebyshev_sssw") basis_.reset(new radial_math::RadialBasis_Chebyshev_sssw(lo,hi,n));
  else if (type == "RBChebyshev_sss_lmp") basis_.reset(new radial_math::RadialBasis_Chebyshev_sss_lmp(lo,hi,n));
  else if (type == "RBChebyshev_sss_rational_lmp") basis_.reset(new radial_math::RadialBasis_Chebyshev_sss_rational_lmp(lo,hi,n));
  else if (type == "RBChebyshev_sssw_lmp") basis_.reset(new radial_math::RadialBasis_Chebyshev_sssw_lmp(lo,hi,n));
  else if (type == "RBChebyshev_ss_lmp") basis_.reset(new radial_math::RadialBasis_Chebyshev_ss_lmp(lo,hi,n));
  else if (type == "RBChebyshev_ssw_lmp") basis_.reset(new radial_math::RadialBasis_Chebyshev_ssw_lmp(lo,hi,n));
  else if (type == "RBChebyshev_s_lmp") basis_.reset(new radial_math::RadialBasis_Chebyshev_s_lmp(lo,hi,n));
  else if (type == "RBChebyshev_ssss") basis_.reset(new radial_math::RadialBasis_Chebyshev_ssss(lo,hi,n));
  else if (type == "RBChebyshev_sssss") basis_.reset(new radial_math::RadialBasis_Chebyshev_sssss(lo,hi,n));
  else if (type == "RBChebyshev_sigma") basis_.reset(new radial_math::RadialBasis_Chebyshev_sigma(lo,hi,n));
  else if (type == "RBLaguerre_log1p") basis_.reset(new radial_math::RadialBasis_Laguerre_log1p(lo,hi,n));
  else if (type == "RBLaguerre_log1p_lmp") basis_.reset(new radial_math::RadialBasis_Laguerre_log1p_lmp(lo,hi,n));
  else if (type == "RBLaguerre_log1p_pos") basis_.reset(new radial_math::RadialBasis_Laguerre_log1p_pos(lo,hi,n));
  else if (type == "RBLaguerre_log1p_pos_lmp") basis_.reset(new radial_math::RadialBasis_Laguerre_log1p_pos_lmp(lo,hi,n));
  else if (type == "RBLaguerre_log1p_noenv") basis_.reset(new radial_math::RadialBasis_Laguerre_log1p_noenv(lo,hi,n));
  else if (type == "RBLaguerre_log1p_noenv_lmp") basis_.reset(new radial_math::RadialBasis_Laguerre_log1p_noenv_lmp(lo,hi,n));
  else if (type == "RBJacobi_sss") basis_.reset(new radial_math::RadialBasis_Jacobi_sss(lo,hi,n));
  else if (type == "RBJacobi_sss_lmp") basis_.reset(new radial_math::RadialBasis_Jacobi_sss_lmp(lo,hi,n));
  else if (type == "RBJacobi_sss_noweight") basis_.reset(new radial_math::RadialBasis_Jacobi_sss_noweight(lo,hi,n));
  else if (type == "RBJacobi_sss_noweight_lmp") basis_.reset(new radial_math::RadialBasis_Jacobi_sss_noweight_lmp(lo,hi,n));
  else if (type == "RBBessel") basis_.reset(new radial_math::RadialBasis_Bessel(lo,hi,n));
  else if (type == "RBBesselw") basis_.reset(new radial_math::RadialBasis_Besselw(lo,hi,n));
  else if (type == "RBChebyshev_Tri") basis_.reset(new radial_math::RadialBasis_Chebyshev_Tri(lo,hi,n));
  else if (type == "RBBessel_sss") basis_.reset(new radial_math::RadialBasis_Bessel_sss(lo,hi,n));
  else if (type == "RBBessel_sssw") basis_.reset(new radial_math::RadialBasis_Bessel_sssw(lo,hi,n));
  else if (type == "RBChebyshev_tanhexp") basis_.reset(new radial_math::RadialBasis_Chebyshev_tanhexp(lo,hi,n));
  else if (type == "RBChebyshev_tanhexp_w") basis_.reset(new radial_math::RadialBasis_Chebyshev_tanhexp_w(lo,hi,n));
  else if (type == "RBChebyshev_repuls") basis_.reset(new radial_math::RadialBasis_Chebyshev_repuls(lo,hi,n));
  else if (type == "RBTaylor") basis_.reset(new radial_math::RadialBasis_Taylor(lo,hi,n));
  else throw std::invalid_argument("Unsupported radial basis: " + type);
  basis_->scaling = scaling;
  basis_->SetRadialCutoff(cutoff,p);
  basis_->EnableSplitCutoff(angular_cutoff_!=hi);
  basis_->SetInferenceRadialTableActive(true);
}
void Radial::configure(RadialTableMode mode, double spacing, std::size_t max_bytes) {
  basis_groups_.clear();
  basis_->ConfigureInferenceRadialTable(mode,spacing,max_bytes);
  mode_=mode;spacing_=spacing;budget_=max_bytes;
  frozen_stats_=RadialTableStats();retired_stats_=RadialTableStats();
  const char* layout=std::getenv("SUS2_SL_FROZEN_LAYOUT");
  if(layout&&std::strcmp(layout,"scalar")&&std::strcmp(layout,"tile4")&&std::strcmp(layout,"tile8"))
    throw std::invalid_argument("SUS2_SL_FROZEN_LAYOUT must be scalar, tile4 or tile8");
  tiled_=!layout||std::strcmp(layout,"scalar")!=0;
  tile_width_=layout&&std::strcmp(layout,"tile8")==0?8:4;
  const char* bulk=std::getenv("SUS2_SL_FROZEN_BULK");
  if(bulk&&std::strcmp(bulk,"0")&&std::strcmp(bulk,"1"))
    throw std::invalid_argument("SUS2_SL_FROZEN_BULK must be 0 or 1");
  bulk_=!bulk||std::strcmp(bulk,"1")==0;
  for(auto& f:frozen_){f.status=0;f.packed=false;f.intervals=0;std::vector<double>().swap(f.knots);}
  for(auto& t:frozen_tiles_){t.lanes=0;std::vector<double>().swap(t.knots);}
  frozen_tiles_.clear(); fast_groups_.clear();
  free_shared_windows();
  tile_tail_.fill(std::numeric_limits<std::size_t>::max());
}
void Radial::eval(double r,double slope,double shift,int k,
                  std::vector<double>& vals,std::vector<double>& ders,bool derivatives,bool positive_l) {
  basis_->RB_CalcForCutoff(r,slope,shift,k,positive_l?angular_cutoff_:basis_->max_dist,derivatives);
  vals.assign(basis_->rb_vals.begin(),basis_->rb_vals.begin()+basis_->rb_size);
  if(derivatives)ders.assign(basis_->rb_ders.begin(),basis_->rb_ders.begin()+basis_->rb_size);
}
namespace {
void add_stats(RadialTableStats& a,const RadialTableStats& b) {
 a.tables+=b.tables;a.bytes+=b.bytes;a.hits+=b.hits;
 a.direct_fallbacks+=b.direct_fallbacks;a.domain_fallbacks+=b.domain_fallbacks;
 a.memory_fallbacks+=b.memory_fallbacks;a.invalid_fallbacks+=b.invalid_fallbacks;
}
double number(const std::vector<double>& v,std::size_t i,double fallback=0) {
 return i<v.size()?v[i]:fallback;
}
template<bool Derivatives>
void interpolate_four(const double* a,const double* b,const double* w,double* values,double* ders) {
 // Independent lanes preserve the original four-term arithmetic. Small local
 // output arrays let the compiler load contiguous packed inputs without alias
 // checks against the caller's reusable output vectors.
 double v[4],d[4];
 for(int lane=0;lane<4;++lane){
  v[lane]=w[0]*a[2*lane]+w[1]*a[2*lane+1]+w[2]*b[2*lane]+w[3]*b[2*lane+1];
  if(Derivatives)d[lane]=w[4]*a[2*lane]+w[5]*a[2*lane+1]+w[6]*b[2*lane]+w[7]*b[2*lane+1];
 }
 for(int lane=0;lane<4;++lane){values[lane]=v[lane];if(Derivatives)ders[lane]=d[lane];}
}
}
RadialTableStats Radial::stats() const {
 auto s=basis_->GetInferenceRadialTableStats();add_stats(s,retired_stats_);add_stats(s,frozen_stats_);return s;
}
std::size_t Radial::basis_index_bytes() const {
 std::size_t bytes=basis_groups_.capacity()*sizeof(BasisGroup);
 for(const auto& q:basis_groups_)bytes+=q.lanes.capacity()*sizeof(radial_math::AnyRadialBasis::InferenceLane);
 return bytes;
}
void Radial::reset_generic_budget() {
 basis_groups_.clear();
 auto s=basis_->GetInferenceRadialTableStats();s.tables=0;s.bytes=0;add_stats(retired_stats_,s);
 basis_->ConfigureInferenceRadialTable(mode_,spacing_,budget_-frozen_stats_.bytes);
}
void Radial::freeze(const Model& m) {
 std::vector<int> species;
 try {if(m.species_count>0){species.resize(m.species_count);for(int i=0;i<m.species_count;++i)species[i]=i;}}
 catch(const std::bad_alloc&){species.clear();}
 catch(const std::length_error&){species.clear();}
 freeze(m,species);
}
void Radial::freeze(const Model& m,const std::vector<int>& used_species) {
 configure(mode_,spacing_,budget_);
 basis_batch_=false;
 if(m.text("outer_radial_mode")=="adaptive-coefficients"){
  basis_orders_=m.lmax+1;
  basis_outputs_=m.integer("outer_k_rank",1);
  basis_by_k_=m.text("scaling_map","LK")=="K";
  const char* flag=std::getenv("SUS2_SL_ADAPTIVE_TABLE_BATCH");
  if(flag&&std::strcmp(flag,"0")&&std::strcmp(flag,"1"))
    throw std::invalid_argument("SUS2_SL_ADAPTIVE_TABLE_BATCH must be 0 or 1");
  basis_batch_=(!flag||flag[0]=='1') && basis_outputs_>0 && basis_outputs_<=m.kmax &&
    std::size_t(m.radial_funcs)==std::size_t(basis_orders_)*m.kmax;
 }
 frozen_.clear();frozen_ids_.clear();frozen_tiles_.clear(); fast_groups_.clear();frozen_species_slots_.clear();frozen_pairs_=0;frozen_model_pairs_=0;frozen_used_species_=0;frozen_model_species_=0;frozen_funcs_=0;
 if(used_species.empty()||m.species_count<=0||m.radial_funcs<=0||m.radial_size<=0||m.lmax<0)return;
 try {
 std::vector<int> species=used_species;
 for(int t:species)if(t<0||t>=m.species_count)throw std::out_of_range("Frozen radial species index");
 std::sort(species.begin(),species.end());species.erase(std::unique(species.begin(),species.end()),species.end());
 const std::size_t Csize=std::size_t(m.species_count),Fsize=std::size_t(m.radial_funcs),used=species.size();
 const std::size_t limit=std::numeric_limits<std::size_t>::max();
 if(Csize>limit/Csize||used>limit/used)return;
 const std::size_t model_pairs=Csize*Csize,pairs=used*used;
 if(model_pairs>std::size_t(std::numeric_limits<int>::max())||pairs>limit/2/Fsize)return;
 const std::size_t requests=2*pairs*Fsize;
 if(requests>frozen_ids_.max_size())return;
 frozen_pairs_=pairs;frozen_model_pairs_=model_pairs;frozen_funcs_=m.radial_funcs;frozen_ids_.reserve(requests);
 frozen_model_species_=m.species_count;frozen_used_species_=used;
 frozen_species_slots_.assign(Csize,-1);
 for(std::size_t slot=0;slot<used;++slot)frozen_species_slots_[species[slot]]=int(slot);
 const auto scale=m.numbers("scal_coeffs"),gscale=m.numbers("two_layer_gate_scaling_coeffs");
 const auto gc=m.numbers("two_layer_gate_radial_coeffs");
 const std::string sm=m.text("scaling_map","LK");const int L=m.lmax+1,R=m.radial_size,C=m.species_count;
 // The immutable request index is the hot-path handle. Identical requests share
 // one table, including gate/outer coefficients and exact signed-zero warps.
 std::map<std::vector<std::uint64_t>,std::size_t> unique;
 for(int gate=0;gate<2;++gate)for(int ti:species)for(int tj:species)for(int mu=0;mu<frozen_funcs_;++mu){
  const std::size_t pair=std::size_t(ti)*Csize+std::size_t(tj);
  Frozen f;f.channel=mu/L;const int l=mu%L;f.cutoff=l?angular_cutoff_:basis_->max_dist;
  const int sb=sm=="K"?f.channel:(sm=="L"?l:(sm=="pair"?0:mu));
  const auto& sc=gate&&!gscale.empty()?gscale:scale;const std::size_t off=2*std::size_t(sb)*model_pairs+pair;
  f.slope=number(sc,off,1);f.shift=number(sc,off+model_pairs);
  const auto& co=gate&&!gc.empty()?gc:m.radial_coeffs;const int stride=gate&&!gc.empty()?R:R+C;
  f.coeff.resize(R);bool finite=std::isfinite(f.slope)&&std::isfinite(f.shift);
  for(int b=0;b<R;++b){f.coeff[b]=number(co,std::size_t(mu)*stride+b);finite=finite&&std::isfinite(f.coeff[b]);}
  // Avoid floating-point map comparison for NaNs. Such requests remain direct.
  std::vector<std::uint64_t> key;auto bits=[&](double x){std::uint64_t u;std::memcpy(&u,&x,sizeof(u));key.push_back(u);};
  bits(f.slope);bits(f.shift);bits(f.cutoff);key.push_back(std::uint64_t(f.channel));for(double x:f.coeff)bits(x);
  auto it=finite?unique.find(key):unique.end();
  if(it!=unique.end())frozen_ids_.push_back(it->second);
  else {std::size_t id=frozen_.size();frozen_ids_.push_back(id);frozen_.push_back(std::move(f));if(finite)unique.emplace(std::move(key),id);}
 }
 frozen_tiles_.clear(); fast_groups_.clear();
 }catch(const std::bad_alloc&){std::vector<Frozen>().swap(frozen_);std::vector<std::size_t>().swap(frozen_ids_);std::vector<Tile>().swap(frozen_tiles_);frozen_species_slots_.clear();frozen_pairs_=0;frozen_model_pairs_=0;frozen_used_species_=0;frozen_model_species_=0;frozen_funcs_=0;}
 catch(const std::length_error&){std::vector<Frozen>().swap(frozen_);std::vector<std::size_t>().swap(frozen_ids_);std::vector<Tile>().swap(frozen_tiles_);frozen_species_slots_.clear();frozen_pairs_=0;frozen_model_pairs_=0;frozen_used_species_=0;frozen_model_species_=0;frozen_funcs_=0;}
}
namespace {
template<int Fixed>
inline void basis_interpolate(const double* a, const double* b, int n, const double* w,
                              double* __restrict values) {
 const int R=Fixed?Fixed:n;
 double* slopes=values+R;
 for(int q=0;q<R;++q){
  const double l=a[q],dl=a[R+q],h=b[q],dh=b[R+q];
  values[q]=w[0]*l+w[1]*dl+w[2]*h+w[3]*dh;
  slopes[q]=w[4]*l+w[5]*dl+w[6]*h+w[7]*dh;
 }
}
template<int Fixed>
void basis_batch(const radial_math::AnyRadialBasis::InferenceLane* lanes,int count,
                 int n,std::size_t node,const double* w,bool packed,double* __restrict dst) {
 const int R=Fixed?Fixed:n;
 if(packed){
  const double* row=lanes[0].data+node*lanes[0].pitch;
  const double* next=row+lanes[0].pitch;
  for(int j=0;j<count;++j){
   const auto pos=std::size_t(j)*2*R;
   basis_interpolate<Fixed>(row+pos,next+pos,R,w,dst+pos);
  }
 }else for(int j=0;j<count;++j){
  const double* a=lanes[j].data+node*lanes[j].pitch;
  basis_interpolate<Fixed>(a,a+lanes[j].pitch,R,w,dst+std::size_t(j)*2*R);
 }
}
}
// Read-only probe. Do not bind, reorder or make a lazy request here. Only
// a group whose members have already resolved can use the batched fallback.
bool Radial::adaptive_table_miss(double r,int ti,int tj) const {
 if(!basis_batch_ || frozen_ids_.empty() || mode_==RadialTableMode::Direct ||
    ti<0 || tj<0 || ti>=frozen_model_species_ || tj>=frozen_model_species_ ||
    !(r>0 && r<basis_->max_dist))return false;
 const int a=frozen_species_slots_[ti],b=frozen_species_slots_[tj];
 if(a<0 || b<0)return false;
 if(r<basis_->min_dist)return true;
 if(basis_groups_.empty())return false;
 const bool split=angular_cutoff_!=basis_->max_dist;
 const auto* q=basis_groups_.data()+(std::size_t(a)*frozen_used_species_+b)*(split?2:1);
 const bool second=split && r<angular_cutoff_ && basis_orders_>1;
 return !q[0].lanes.empty() && (!second || !q[1].lanes.empty()) &&
        (q[0].missing || (second && q[1].missing));
}
bool Radial::eval_adaptive_tables(double r,int ti,int tj,double* record,std::size_t width,
                                  bool direct_ready){
 if(!basis_batch_ || !record || frozen_ids_.empty() || mode_==RadialTableMode::Direct ||
    ti<0 || tj<0 || ti>=frozen_model_species_ || tj>=frozen_model_species_)return false;
 const int a=frozen_species_slots_[ti],b=frozen_species_slots_[tj];
 const double lo=std::max(0.,basis_->min_dist);
 if(a<0 || b<0 || !(r>0 && r<basis_->max_dist))return false;
 const bool split=angular_cutoff_!=basis_->max_dist;
 const int R=basis_->rb_size,O=basis_outputs_;
 const int shells=basis_by_k_?(split?2:1):basis_orders_;
 if(width!=std::size_t(2)*R*O*shells)return false;
 if(r<lo){
  if(direct_ready)basis_->AddInferenceFallbacks(O*(r<angular_cutoff_?shells:1),true);
  return direct_ready;
 }
 // Nothing to read before the ordinary evaluator has populated the cache.
 const auto tables=basis_->InferenceEntryCount();
 if(!tables)return false;
 const std::size_t pair=std::size_t(a)*frozen_used_species_+b;
 const auto* ids=frozen_ids_.data()+pair*frozen_funcs_;
 const int groups=(split && r<angular_cutoff_ && basis_orders_>1)?2:1;
 // Bind the full shell before writing a value. Never build a new knot,
 // consume table budget, or change the order of lazy table admission.
 try{
  if(basis_groups_.empty())basis_groups_.resize(frozen_pairs_*(split?2:1));
  auto* bg=basis_groups_.data()+pair*(split?2:1);
  for(int s=0;s<groups;++s){
   auto& q=bg[s];
   if(!q.lanes.empty())continue;
   if(q.attempted==tables)return false;
   q.attempted=tables;
   const int count=O*(split ? (s?shells-1:1) : shells);
   std::vector<radial_math::AnyRadialBasis::InferenceKey> keys(count);
   for(int i=0;i<count;++i){
    const auto& f=frozen_[ids[(i%O)*basis_orders_+s+i/O]];
    keys[i]={f.slope,f.shift,f.cutoff,f.channel};
   }
   if(!basis_->InferenceKnots(keys,q.lanes,q.intervals,q.step,q.packed))return false;
   q.missing=0;
   for(const auto& lane:q.lanes)q.missing+=!lane.data;
  }
  for(int s=0;s<groups;++s)if(bg[s].missing && !direct_ready)return false;
  for(int s=0;s<groups;++s){
   const auto& q=bg[s];
   if(q.missing){
    basis_->AddInferenceFallbacks(q.missing,false);
    if(q.missing==q.lanes.size())continue;
   }
   const auto i=std::min(std::size_t((r-lo)/q.step),q.intervals-1);
   const double h=q.step,t=(r-(lo+i*h))/h,t2=t*t,t3=t2*t;
   const double w[8]={2*t3-3*t2+1,(t3-2*t2+t)*h,-2*t3+3*t2,(t3-t2)*h,
                      (6*t2-6*t)/h,3*t2-4*t+1,(-6*t2+6*t)/h,3*t2-2*t};
   const int count=int(q.lanes.size());
   double* output=record+std::size_t(s)*2*O*R;
   if(q.missing){
    // Keep the analytical channels in place. Only overwrite table hits.
    for(int j=0;j<count;++j)if(q.lanes[j].data){
     const auto& lane=q.lanes[j];
     const double* left=lane.data+i*lane.pitch;
     basis_interpolate<0>(left,left+lane.pitch,R,w,output+std::size_t(j)*2*R);
    }
   }else if(R==8)basis_batch<8>(q.lanes.data(),count,R,i,w,q.packed,output);
   else if(R==10)basis_batch<10>(q.lanes.data(),count,R,i,w,q.packed,output);
   else basis_batch<0>(q.lanes.data(),count,R,i,w,q.packed,output);
   basis_->AddInferenceHits(count-q.missing);
  }
  return true;
 }catch(const std::bad_alloc&){basis_batch_=false;}
 catch(const std::length_error&){basis_batch_=false;}
 return false;
}
void Radial::pack_frozen(Frozen& f) {
 if(!tiled_)return;
 // Only two immutable grids exist. A per-grid tail avoids a quadratic scan
 // through the already-built tiles for models with many element pairs.
 auto& tail=tile_tail_[f.cutoff<basis_->max_dist?1:0];
 std::size_t group=tail;
 if(group>=frozen_tiles_.size()||frozen_tiles_[group].lanes==tile_width_){
  group=frozen_tiles_.size();
  try{frozen_tiles_.emplace_back();}catch(const std::bad_alloc&){return;}
  tail=group;
 }
 Tile& tile=frozen_tiles_[group];const std::size_t old=tile.lanes,lanes=old+1,nodes=f.intervals+1;
 // Bound transient repacking to one small tile. Large grids retain scalar
 // ownership. No knot is duplicated persistently or reserved before admission.
 if(nodes>1024*1024/sizeof(double)/2/lanes)return;
 try {
  std::vector<double> packed(nodes*lanes*2);
  for(std::size_t g=0;g<nodes;++g){
   for(std::size_t lane=0;lane<old;++lane){
    packed[(g*lanes+lane)*2]=tile.knots[(g*old+lane)*2];
    packed[(g*lanes+lane)*2+1]=tile.knots[(g*old+lane)*2+1];
   }
   packed[(g*lanes+old)*2]=f.knots[g*2];
   packed[(g*lanes+old)*2+1]=f.knots[g*2+1];
  }
  tile.knots.swap(packed);tile.lanes=lanes;
  f.tile=group;f.lane=old;f.packed=true;std::vector<double>().swap(f.knots);
 }catch(const std::bad_alloc&){ /* Keep the already-qualified scalar table. */ }
}
void Radial::build_frozen(Frozen& f) {
 const double lo=std::max(0.0,basis_->min_dist),hi=f.cutoff;
 const double count=std::ceil((hi-lo)/spacing_);const std::size_t available=budget_-frozen_stats_.bytes;
 if(!std::isfinite(count)||count<1||count>=double(std::numeric_limits<std::size_t>::max())){f.status=3;return;}
 const std::size_t n=std::size_t(count);
 if(n>=available/sizeof(double)/2||n>=f.knots.max_size()/2){f.status=3;return;}
 reset_generic_budget(); // Free generic knots before allocating contracted knots.
 f.step=(hi-lo)/double(n);const int R=basis_->rb_size;
 const bool active=basis_->SetInferenceRadialTableActive(false);
 struct Restore {radial_math::AnyRadialBasis* b;bool a;~Restore(){b->SetInferenceRadialTableActive(a);}}restore{basis_.get(),active};
 try {
  std::vector<double> knots((n+1)*2),leftv(R),leftd(R),rightv(R),rightd(R);
  auto sample=[&](double r,double* dest,std::vector<double>&v,std::vector<double>&d){
   basis_->RB_CalcForCutoff(r,f.slope,f.shift,f.channel,f.cutoff,true);double value=0,der=0;
   for(int b=0;b<R;++b){v[b]=basis_->rb_vals[b];d[b]=basis_->rb_ders[b];
    if(!std::isfinite(v[b])||!std::isfinite(d[b]))return false;
    value+=f.coeff[b]*v[b];der+=f.coeff[b]*d[b];}
   dest[0]=value;dest[1]=der;return std::isfinite(value)&&std::isfinite(der);
  };
  if(!sample(lo,knots.data(),leftv,leftd)){f.status=2;return;}
  for(std::size_t i=0;i<n;++i){
   if(!sample(i+1==n?hi:lo+(i+1)*f.step,knots.data()+2*(i+1),rightv,rightd)){f.status=2;return;}
   basis_->RB_CalcForCutoff(lo+(i+0.5)*f.step,f.slope,f.shift,f.channel,f.cutoff,true);
   double midv=0,midd=0;
   for(int b=0;b<R;++b){const double v=basis_->rb_vals[b],d=basis_->rb_ders[b];
    const double hv=.5*(leftv[b]+rightv[b])+.125*f.step*(leftd[b]-rightd[b]);
    const double hd=1.5*(rightv[b]-leftv[b])/f.step-.25*(leftd[b]+rightd[b]);
    if(!std::isfinite(v)||!std::isfinite(d)||std::abs(hv-v)>1e-7*(1+std::abs(v))||std::abs(hd-d)>1e-4*(1+std::abs(d))){f.status=2;return;}
    midv+=f.coeff[b]*v;midd+=f.coeff[b]*d;
   }
   const double* a=knots.data()+2*i;const double* b=a+2;
   const double hv=.5*(a[0]+b[0])+.125*f.step*(a[1]-b[1]);
   const double hd=1.5*(b[0]-a[0])/f.step-.25*(a[1]+b[1]);
   if(!std::isfinite(midv)||!std::isfinite(midd)||std::abs(hv-midv)>1e-7*(1+std::abs(midv))||std::abs(hd-midd)>1e-4*(1+std::abs(midd))){f.status=2;return;}
   leftv.swap(rightv);leftd.swap(rightd);
  }
  f.knots.swap(knots);f.intervals=n;f.status=1;
  frozen_stats_.bytes+=f.knots.size()*sizeof(double);++frozen_stats_.tables;
  pack_frozen(f);
 }catch(const std::bad_alloc&){f.status=3;}
 catch(const std::length_error&){f.status=3;}
 // Generic tables and frozen tables share one knot-storage budget. Generic
 // counters survive eviction, and accepted frozen knots remain stable.
 if(f.status==1)reset_generic_budget();
}
bool Radial::eval_frozen(double r,int pair,bool gate,std::vector<double>& vals,std::vector<double>& ders,
                         RadialInterpolation* interpolation,bool derivatives) {
 if(mode_==RadialTableMode::Direct||frozen_ids_.empty())return false;
 if(pair<0||std::size_t(pair)>=frozen_model_pairs_)throw std::out_of_range("Frozen radial pair index");
 const int si=frozen_species_slots_[pair/frozen_model_species_],sj=frozen_species_slots_[pair%frozen_model_species_];
 if(si<0||sj<0)return false;
 const std::size_t pair_slot=std::size_t(si)*frozen_used_species_+std::size_t(sj);
 vals.resize(frozen_funcs_);if(derivatives)ders.resize(frozen_funcs_);
 const double lo=std::max(0.0,basis_->min_dist);
 bool have_direct=false;int direct_channel=0;
 RadialInterpolation local;RadialInterpolation& contexts=interpolation?*interpolation:local;
 double direct_slope=0,direct_shift=0,direct_cutoff=0;
 const std::size_t* handles=frozen_ids_.data()+(std::size_t(gate)*frozen_pairs_+pair_slot)*std::size_t(frozen_funcs_);
 for(int mu=0;mu<frozen_funcs_;++mu){Frozen& f=frozen_[handles[mu]];
  if(f.cutoff<basis_->max_dist && r>=f.cutoff){vals[mu]=0;if(derivatives)ders[mu]=0;continue;}
  const double hi=f.cutoff;const bool domain=std::isfinite(r)&&r>=lo&&r<=hi&&hi>lo;
  auto& context=contexts.shell[f.cutoff<basis_->max_dist?1:0];double* w=context.weights.data();
  if(domain&&f.status==0){build_frozen(f);have_direct=false;}
  if(domain&&f.status==1){const std::size_t n=f.intervals;
   if(!context.ready){context.interval=std::min(std::size_t((r-lo)/f.step),n-1);
    const double t=r==hi?1:(r-(lo+context.interval*f.step))/f.step,t2=t*t,t3=t2*t;
    w[0]=2*t3-3*t2+1;w[1]=(t3-2*t2+t)*f.step;w[2]=-2*t3+3*t2;w[3]=(t3-t2)*f.step;
    w[4]=(6*t2-6*t)/f.step;w[5]=3*t2-4*t+1;w[6]=(-6*t2+6*t)/f.step;w[7]=3*t2-2*t;context.ready=true;
   }
   const std::size_t width=f.packed?2*frozen_tiles_[f.tile].lanes:2;
   const double* data=f.packed?frozen_tiles_[f.tile].knots.data()+2*f.lane:f.knots.data();
   const double* a=data+width*context.interval;const double* b=a+width;
   // Only inspect already-built neighbors. Building a later mu here would
   // change lazy admission order and could invalidate a/b by repacking a tile.
   if(bulk_&&f.packed&&frozen_funcs_-mu>=4&&f.lane+4<=width/2){
    bool consecutive=true;
    for(int lane=1;lane<4;++lane){const Frozen& next=frozen_[handles[mu+lane]];
     if(next.status!=1||!next.packed||next.tile!=f.tile||next.lane!=f.lane+std::size_t(lane)){consecutive=false;break;}
    }
    if(consecutive){
     if(derivatives)interpolate_four<true>(a,b,w,vals.data()+mu,ders.data()+mu);
     else interpolate_four<false>(a,b,w,vals.data()+mu,nullptr);
     frozen_stats_.hits+=4;mu+=3;continue;
    }
   }
   vals[mu]=w[0]*a[0]+w[1]*a[1]+w[2]*b[0]+w[3]*b[1];
   if(derivatives)ders[mu]=w[4]*a[0]+w[5]*a[1]+w[6]*b[0]+w[7]*b[1];
   ++frozen_stats_.hits;
  }else{
   ++frozen_stats_.direct_fallbacks;if(!domain)++frozen_stats_.domain_fallbacks;
   else if(f.status==3)++frozen_stats_.memory_fallbacks;else ++frozen_stats_.invalid_fallbacks;
   if(!have_direct||direct_channel!=f.channel||direct_cutoff!=f.cutoff||
      std::memcmp(&direct_slope,&f.slope,sizeof(double))||std::memcmp(&direct_shift,&f.shift,sizeof(double))){
    const bool active=basis_->SetInferenceRadialTableActive(false);
    struct Restore {radial_math::AnyRadialBasis* b;bool a;~Restore(){b->SetInferenceRadialTableActive(a);}}restore{basis_.get(),active};
    basis_->RB_CalcForCutoff(r,f.slope,f.shift,f.channel,f.cutoff,derivatives);
    have_direct=true;direct_channel=f.channel;direct_slope=f.slope;direct_shift=f.shift;direct_cutoff=f.cutoff;
   }
   double v=0,d=0;for(int b=0;b<basis_->rb_size;++b){v+=f.coeff[b]*basis_->rb_vals[b];if(derivatives)d+=f.coeff[b]*basis_->rb_ders[b];}
   vals[mu]=v;if(derivatives)ders[mu]=d;
  }
 }
 return true;
}

void Radial::compile_fast_group(std::size_t gidx, const std::size_t* handles) {
  FastGroup& g = fast_groups_[gidx];
  g.runs.clear();
  if (angular_cutoff_ != basis_->max_dist || frozen_funcs_ <= 0) {
    g.state = -1;
    return;
  }
  const double lo = std::max(0.0, basis_->min_dist);
  const double hi = basis_->max_dist;
  double step = 0.0;
  std::size_t intervals = 0;
  for (int mu = 0; mu < frozen_funcs_; ++mu) {
    Frozen& f = frozen_[handles[mu]];
    if (f.status == 0) build_frozen(f);
    if (f.status != 1 || f.cutoff != hi) {
      g.state = -1;
      return;
    }
    if (mu == 0) {
      step = f.step;
      intervals = f.intervals;
    } else if (f.step != step || f.intervals != intervals) {
      g.state = -1;
      return;
    }
  }
  g.lo = lo; g.hi = hi; g.step = step; g.inv_step = 1.0 / step; g.intervals = intervals;
  int mu = 0;
  while (mu < frozen_funcs_) {
    const Frozen& f = frozen_[handles[mu]];
    FastRun run;
    run.mu_start = mu;
    run.packed = f.packed;
    if (f.packed) {
      run.tile = f.tile;
      run.lane_start = f.lane;
      int cnt = 1;
      while (mu + cnt < frozen_funcs_) {
        const Frozen& nxt = frozen_[handles[mu + cnt]];
        if (!nxt.packed || nxt.tile != f.tile || nxt.lane != f.lane + static_cast<std::size_t>(cnt)) break;
        ++cnt;
      }
      run.count = cnt;
      mu += cnt;
    } else {
      run.scalar_id = handles[mu];
      run.count = 1;
      ++mu;
    }
    g.runs.push_back(run);
  }
  g.state = 1;
}

bool Radial::eval_frozen_fast(double r, int ti, int tj, bool gate,
                              double* __restrict vals, double* __restrict ders,
                              bool derivatives) {
  if (mode_ == RadialTableMode::Direct || frozen_ids_.empty()) return false;
  const int si = frozen_species_slots_[ti];
  const int sj = frozen_species_slots_[tj];
  if (si < 0 || sj < 0) return false;
  const std::size_t pair_slot = static_cast<std::size_t>(si) * frozen_used_species_ + static_cast<std::size_t>(sj);
  const std::size_t gidx = static_cast<std::size_t>(gate) * frozen_pairs_ + pair_slot;
  if (fast_groups_.size() != 2 * frozen_pairs_) fast_groups_.resize(2 * frozen_pairs_);
  FastGroup& g = fast_groups_[gidx];
  if (g.state == 0) {
    const std::size_t* handles = frozen_ids_.data() + gidx * static_cast<std::size_t>(frozen_funcs_);
    compile_fast_group(gidx, handles);
  }
  if (g.state != 1 && g.state != 2) return false;
  if (!(std::isfinite(r) && r >= g.lo && r <= g.hi && g.hi > g.lo)) return false;

  const std::size_t interval = std::min(static_cast<std::size_t>((r - g.lo) * g.inv_step), g.intervals - 1);
  const double t = (r == g.hi) ? 1.0 : (r - (g.lo + static_cast<double>(interval) * g.step)) * g.inv_step;
  const double t2 = t * t, t3 = t2 * t;
  const double w0 = 2.0 * t3 - 3.0 * t2 + 1.0;
  const double w1 = (t3 - 2.0 * t2 + t) * g.step;
  const double w2 = -2.0 * t3 + 3.0 * t2;
  const double w3 = (t3 - t2) * g.step;
  const double w4 = derivatives ? (6.0 * t2 - 6.0 * t) * g.inv_step : 0.0;
  const double w5 = derivatives ? (3.0 * t2 - 4.0 * t + 1.0) : 0.0;
  const double w6 = derivatives ? (-6.0 * t2 + 6.0 * t) * g.inv_step : 0.0;
  const double w7 = derivatives ? (3.0 * t2 - 2.0 * t) : 0.0;

  if (g.state == 2) {
    const int F = frozen_funcs_;
    const std::size_t stride = 2 * static_cast<std::size_t>(F);
    const double* __restrict av = g.shared_knots + interval * stride;
    const double* __restrict ad = av + F;
    const double* __restrict bv = av + stride;
    const double* __restrict bd = bv + F;
    if (derivatives) {
      #pragma omp simd
      for (int mu = 0; mu < F; ++mu) {
        const double a0 = av[mu], a1 = ad[mu], b0 = bv[mu], b1 = bd[mu];
        vals[mu] = w0 * a0 + w1 * a1 + w2 * b0 + w3 * b1;
        ders[mu] = w4 * a0 + w5 * a1 + w6 * b0 + w7 * b1;
      }
    } else {
      #pragma omp simd
      for (int mu = 0; mu < F; ++mu) {
        vals[mu] = w0 * av[mu] + w1 * ad[mu] + w2 * bv[mu] + w3 * bd[mu];
      }
    }
    frozen_stats_.hits += static_cast<unsigned long long>(F);
    return true;
  }

  for (const auto& run : g.runs) {
    if (run.packed) {
      const Tile& tile = frozen_tiles_[run.tile];
      const std::size_t stride = 2 * tile.lanes;
      const double* __restrict a = tile.knots.data() + stride * interval + 2 * run.lane_start;
      const double* __restrict b = a + stride;
      double* __restrict vo = vals + run.mu_start;
      if (derivatives) {
        double* __restrict do_ = ders + run.mu_start;
        #pragma omp simd
        for (int lane = 0; lane < run.count; ++lane) {
          const double a0 = a[2 * lane], a1 = a[2 * lane + 1];
          const double b0 = b[2 * lane], b1 = b[2 * lane + 1];
          vo[lane] = w0 * a0 + w1 * a1 + w2 * b0 + w3 * b1;
          do_[lane] = w4 * a0 + w5 * a1 + w6 * b0 + w7 * b1;
        }
      } else {
        #pragma omp simd
        for (int lane = 0; lane < run.count; ++lane) {
          vo[lane] = w0 * a[2 * lane] + w1 * a[2 * lane + 1] + w2 * b[2 * lane] + w3 * b[2 * lane + 1];
        }
      }
    } else {
      const double* __restrict a = frozen_[run.scalar_id].knots.data() + 2 * interval;
      const double* __restrict b = a + 2;
      vals[run.mu_start] = w0 * a[0] + w1 * a[1] + w2 * b[0] + w3 * b[1];
      if (derivatives) ders[run.mu_start] = w4 * a[0] + w5 * a[1] + w6 * b[0] + w7 * b[1];
    }
  }
  frozen_stats_.hits += static_cast<unsigned long long>(frozen_funcs_);
  return true;
}

bool Radial::eval_frozen_fast_lane8(const double r[8], int ti, const int tj[8], int cnt,
                                    bool gate, bool derivatives,
                                    double (* __restrict dst_v)[8],
                                    double (* __restrict dst_d)[8],
                                    unsigned long long* hits_out) {
  if (mode_ == RadialTableMode::Direct || frozen_ids_.empty()) return false;
  const int F = frozen_funcs_;
  if (F <= 0 || F > fast_ops::kMaxFastF) return false;
  const int si = frozen_species_slots_[ti];
  if (si < 0) return false;
  if (fast_groups_.size() != 2 * frozen_pairs_) return false;

  const std::size_t gbase = static_cast<std::size_t>(gate) * frozen_pairs_
                          + static_cast<std::size_t>(si) * frozen_used_species_;
  const std::size_t stride = 2 * static_cast<std::size_t>(F);
  const double rc = basis_->max_dist;

  const double* av_ptr[8];
  double w0[8], w1[8], w2[8], w3[8], w4[8], w5[8], w6[8], w7[8];
  unsigned char kind[8]; // 0=pad, 1=table, 2=zero(>=rc)

  for (int p = 0; p < cnt; ++p) {
    const double rp = r[p];
    if (rp >= rc) {
      kind[p] = 2;
      av_ptr[p] = nullptr;
      continue;
    }
    const int sj = frozen_species_slots_[tj[p]];
    if (sj < 0) return false;
    const FastGroup& g = fast_groups_[gbase + static_cast<std::size_t>(sj)];
    if (g.state != 2) return false;
    if (!(std::isfinite(rp) && rp >= g.lo && rp <= g.hi && g.hi > g.lo)) return false;
    const std::size_t interval = std::min(static_cast<std::size_t>((rp - g.lo) * g.inv_step), g.intervals - 1);
    const double t = (rp == g.hi) ? 1.0 : (rp - (g.lo + static_cast<double>(interval) * g.step)) * g.inv_step;
    const double t2 = t * t, t3 = t2 * t;
    w0[p] = 2.0 * t3 - 3.0 * t2 + 1.0;
    w1[p] = (t3 - 2.0 * t2 + t) * g.step;
    w2[p] = -2.0 * t3 + 3.0 * t2;
    w3[p] = (t3 - t2) * g.step;
    if (derivatives) {
      w4[p] = (6.0 * t2 - 6.0 * t) * g.inv_step;
      w5[p] = 3.0 * t2 - 4.0 * t + 1.0;
      w6[p] = (-6.0 * t2 + 6.0 * t) * g.inv_step;
      w7[p] = 3.0 * t2 - 2.0 * t;
    }
    av_ptr[p] = g.shared_knots + interval * stride;
    kind[p] = 1;
  }
  for (int p = cnt; p < 8; ++p) { kind[p] = 0; av_ptr[p] = nullptr; }

  auto prefetch_row = [&](const double* ap) {
    if (!ap) return;
    const std::size_t nlines = std::min<std::size_t>((stride * 2 + 7) >> 3, 24);
    for (std::size_t c = 0; c < nlines; ++c) fast_ops::prefetch_t0(ap + c * 8);
  };
  if (cnt > 0 && kind[0] == 1) prefetch_row(av_ptr[0]);

  alignas(64) double tv[8][fast_ops::kMaxFastF];
  alignas(64) double td[8][fast_ops::kMaxFastF];
  std::size_t hit_edges = 0;
  for (int p = 0; p < cnt; ++p) {
    if (p + 1 < cnt && kind[p + 1] == 1) prefetch_row(av_ptr[p + 1]);
    if (kind[p] != 1) {
      for (int mu = 0; mu < F; ++mu) { tv[p][mu] = 0.0; if (derivatives) td[p][mu] = 0.0; }
      continue;
    }
    const double* __restrict av = av_ptr[p];
    const double* __restrict ad = av + F;
    const double* __restrict bv = av + stride;
    const double* __restrict bd = bv + F;
    const double c0 = w0[p], c1 = w1[p], c2 = w2[p], c3 = w3[p];
    double* __restrict vp = tv[p];
    if (derivatives) {
      const double c4 = w4[p], c5 = w5[p], c6 = w6[p], c7 = w7[p];
      double* __restrict dp = td[p];
      #pragma omp simd
      for (int mu = 0; mu < F; ++mu) {
        const double a0 = av[mu], a1 = ad[mu], b0 = bv[mu], b1 = bd[mu];
        vp[mu] = c0 * a0 + c1 * a1 + c2 * b0 + c3 * b1;
        dp[mu] = c4 * a0 + c5 * a1 + c6 * b0 + c7 * b1;
      }
    } else {
      #pragma omp simd
      for (int mu = 0; mu < F; ++mu) {
        vp[mu] = c0 * av[mu] + c1 * ad[mu] + c2 * bv[mu] + c3 * bd[mu];
      }
    }
    ++hit_edges;
  }
  const double* tv_rows[8] = { tv[0], tv[1], tv[2], tv[3], tv[4], tv[5], tv[6], tv[7] };
  fast_ops::transpose_8xN_to_Nx8(tv_rows, cnt, F, dst_v);
  if (derivatives) {
    const double* td_rows[8] = { td[0], td[1], td[2], td[3], td[4], td[5], td[6], td[7] };
    fast_ops::transpose_8xN_to_Nx8(td_rows, cnt, F, dst_d);
  }
  const unsigned long long h = static_cast<unsigned long long>(hit_edges * static_cast<std::size_t>(F));
  if (hits_out) *hits_out += h;
  else frozen_stats_.hits += h;
  return true;
}

void Radial::prepare_shared_tables(const std::vector<unsigned char>& active_pairs) {
  if (mode_ == RadialTableMode::Direct || frozen_ids_.empty() || frozen_funcs_ <= 0) return;
  if (angular_cutoff_ != basis_->max_dist) return;
  const std::size_t C = static_cast<std::size_t>(frozen_model_species_);
  if (active_pairs.size() != C * C) return;
  if (shared_pair_built_.size() != C * C) shared_pair_built_.assign(C * C, 0);
  if (fast_groups_.size() != 2 * frozen_pairs_) fast_groups_.resize(2 * frozen_pairs_);

  const double lo = std::max(0.0, basis_->min_dist);
  const double hi = basis_->max_dist;
  if (!(hi > lo)) return;
  const double count_d = std::ceil((hi - lo) / spacing_);
  if (!std::isfinite(count_d) || count_d < 1.0 || count_d >= double(std::numeric_limits<std::size_t>::max())) return;
  const std::size_t n = static_cast<std::size_t>(count_d);
  const double step = (hi - lo) / double(n);
  const double inv_step = 1.0 / step;
  const int F = frozen_funcs_;
  const int R = basis_->rb_size;
  if(n>=(budget_-frozen_stats_.bytes)/sizeof(double)/2/std::size_t(F)) return;
  const std::size_t table_doubles = (n + 1) * 2 * static_cast<std::size_t>(F);
  const std::size_t table_bytes = table_doubles * sizeof(double);

  // Collect newly active groups across (gate=0,1) and deduplicate identical handle vectors.
  struct PendingGroup {
    std::size_t gidx;
    std::size_t unique_idx;
  };
  std::vector<PendingGroup> pending;
  std::vector<std::vector<std::size_t>> unique_handles;
  std::map<std::vector<std::size_t>, std::size_t> handle_map;
  // Seed map with already-built shared groups to preserve dedup across rebuilds
  for (std::size_t gidx = 0; gidx < 2 * frozen_pairs_; ++gidx) {
    if (fast_groups_[gidx].state == 2 && fast_groups_[gidx].shared_knots) {
      const std::size_t* h = frozen_ids_.data() + gidx * static_cast<std::size_t>(F);
      std::vector<std::size_t> key(h, h + F);
      handle_map.emplace(std::move(key), std::numeric_limits<std::size_t>::max() - gidx);
    }
  }

  std::size_t new_bytes = 0;
  for (std::size_t ti = 0; ti < C; ++ti) {
    const int si = frozen_species_slots_[ti];
    if (si < 0) continue;
    for (std::size_t tj = 0; tj < C; ++tj) {
      if (!active_pairs[ti * C + tj] || shared_pair_built_[ti * C + tj]) continue;
      const int sj = frozen_species_slots_[tj];
      if (sj < 0) continue;
      shared_pair_built_[ti * C + tj] = 1;
      const std::size_t pair_slot = static_cast<std::size_t>(si) * frozen_used_species_ + static_cast<std::size_t>(sj);
      for (int gate = 0; gate < 2; ++gate) {
        const std::size_t gidx = static_cast<std::size_t>(gate) * frozen_pairs_ + pair_slot;
        if (fast_groups_[gidx].state != 0) continue;
        const std::size_t* h = frozen_ids_.data() + gidx * static_cast<std::size_t>(F);
        std::vector<std::size_t> key(h, h + F);
        auto it = handle_map.find(key);
        if (it != handle_map.end()) {
          if (it->second > std::numeric_limits<std::size_t>::max() / 2) {
            const std::size_t src_gidx = std::numeric_limits<std::size_t>::max() - it->second;
            fast_groups_[gidx] = fast_groups_[src_gidx];
          } else {
            pending.push_back({gidx, it->second});
          }
        } else {
          if (table_bytes > budget_-frozen_stats_.bytes-new_bytes) continue;
          const std::size_t uid = unique_handles.size();
          handle_map.emplace(key, uid);
          unique_handles.push_back(std::move(key));
          pending.push_back({gidx, uid});
          new_bytes += table_bytes;
        }
      }
    }
  }
  if (unique_handles.empty()) return;

  const std::size_t n_unique = unique_handles.size();
  const std::size_t total_doubles = n_unique * table_doubles;
  double* base_ptr = nullptr;
  int shm_rank = 0, shm_size = 1;
  bool using_mpi_win = false;

#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
  MPI_Win win = MPI_WIN_NULL;
  if (shared_ && shared_->comm != MPI_COMM_NULL && shared_->size > 1) {
    shm_rank = shared_->rank;
    shm_size = shared_->size;
    MPI_Aint alloc_bytes = (shm_rank == 0) ? static_cast<MPI_Aint>(total_doubles * sizeof(double)) : 0;
    void* local_ptr = nullptr;
    if (MPI_Win_allocate_shared(alloc_bytes, sizeof(double), MPI_INFO_NULL, shared_->comm, &local_ptr, &win) == MPI_SUCCESS) {
      MPI_Aint sz = 0; int disp = 0;
      void* qptr = nullptr;
      MPI_Win_shared_query(win, 0, &sz, &disp, &qptr);
      base_ptr = static_cast<double*>(qptr);
      using_mpi_win = (base_ptr != nullptr);
      if (using_mpi_win) shared_->wins.push_back(win);
      else MPI_Win_free(&win);
    }
  }
#endif

  if (!using_mpi_win) {
    shm_rank=0; shm_size=1;
    try {
      local_contig_tables_.emplace_back(total_doubles);
      base_ptr = local_contig_tables_.back().data();
    } catch (const std::bad_alloc&) {
      return;
    }
  }

  const bool prev_active = basis_->SetInferenceRadialTableActive(false);
  struct Restore { radial_math::AnyRadialBasis* b; bool a; ~Restore(){ b->SetInferenceRadialTableActive(a); } } restore{basis_.get(), prev_active};

  // Sample all grid knots in parallel across shm ranks, reusing RB_CalcForCutoff across shared (slope,shift,channel)
  std::vector<unsigned char> valid_u(n_unique, 1);
  auto eval_point = [&](const std::vector<std::size_t>& h, double r, double* out_v, double* out_d) -> bool {
    bool have = false;
    int prev_ch = -1;
    double prev_sl = 0.0, prev_sh = 0.0;
    for (int mu = 0; mu < F; ++mu) {
      const Frozen& f = frozen_[h[mu]];
      if (!have || f.channel != prev_ch ||
          std::memcmp(&prev_sl, &f.slope, sizeof(double)) != 0 ||
          std::memcmp(&prev_sh, &f.shift, sizeof(double)) != 0) {
        basis_->RB_CalcForCutoff(r, f.slope, f.shift, f.channel, f.cutoff, true);
        have = true; prev_ch = f.channel; prev_sl = f.slope; prev_sh = f.shift;
      }
      double v = 0.0, d = 0.0;
      for (int b = 0; b < R; ++b) {
        const double bv = basis_->rb_vals[b], bd = basis_->rb_ders[b];
        if (!std::isfinite(bv) || !std::isfinite(bd)) return false;
        v += f.coeff[b] * bv;
        d += f.coeff[b] * bd;
      }
      if (!std::isfinite(v) || !std::isfinite(d)) return false;
      out_v[mu] = v;
      out_d[mu] = d;
    }
    return true;
  };

  for (std::size_t u = 0; u < n_unique; ++u) {
    double* tbl = base_ptr + u * table_doubles;
    const auto& h = unique_handles[u];
    const std::size_t stride = 2 * static_cast<std::size_t>(F);
    for (std::size_t i = static_cast<std::size_t>(shm_rank); i <= n; i += static_cast<std::size_t>(shm_size)) {
      const double r = (i == n) ? hi : (lo + static_cast<double>(i) * step);
      double* row = tbl + i * stride;
      if (!eval_point(h, r, row, row + F)) { valid_u[u] = 0; break; }
    }
  }

#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
  if (using_mpi_win) {
    MPI_Win_fence(0, shared_->wins.back());
  }
#endif

  // Midpoint Hermite accuracy check in parallel across shm ranks
  std::vector<double> mid_v(F), mid_d(F);
  for (std::size_t u = 0; u < n_unique; ++u) {
    if (!valid_u[u]) continue;
    const double* tbl = base_ptr + u * table_doubles;
    const auto& h = unique_handles[u];
    const std::size_t stride = 2 * static_cast<std::size_t>(F);
    for (std::size_t i = static_cast<std::size_t>(shm_rank); i < n; i += static_cast<std::size_t>(shm_size)) {
      const double rmid = lo + (static_cast<double>(i) + 0.5) * step;
      if (!eval_point(h, rmid, mid_v.data(), mid_d.data())) { valid_u[u] = 0; break; }
      const double* av = tbl + i * stride;
      const double* ad = av + F;
      const double* bv = av + stride;
      const double* bd = bv + F;
      for (int mu = 0; mu < F; ++mu) {
        const double hv = 0.5 * (av[mu] + bv[mu]) + 0.125 * step * (ad[mu] - bd[mu]);
        const double hd = 1.5 * (bv[mu] - av[mu]) * inv_step - 0.25 * (ad[mu] + bd[mu]);
        if (!(std::abs(hv - mid_v[mu]) <= 1e-7 * (1.0 + std::abs(mid_v[mu])) &&
              std::abs(hd - mid_d[mu]) <= 1e-4 * (1.0 + std::abs(mid_d[mu])))) {
          valid_u[u] = 0; break;
        }
      }
      if (!valid_u[u]) break;
    }
  }

#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
  if (using_mpi_win) {
    MPI_Allreduce(MPI_IN_PLACE, valid_u.data(), static_cast<int>(n_unique), MPI_UNSIGNED_CHAR, MPI_BAND, shared_->comm);
  }
#endif

  for (std::size_t u = 0; u < n_unique; ++u) {
    if (valid_u[u]) {
      frozen_stats_.tables += static_cast<unsigned long long>(F);
    }
  }
  frozen_stats_.bytes+=new_bytes;
  for (const auto& pg : pending) {
    if (valid_u[pg.unique_idx]) {
      FastGroup& g = fast_groups_[pg.gidx];
      g.state = 2;
      g.lo = lo; g.hi = hi; g.step = step; g.inv_step = inv_step;
      g.intervals = n;
      g.shared_knots = base_ptr + pg.unique_idx * table_doubles;
    }
  }
  reset_generic_budget();
}

}}
