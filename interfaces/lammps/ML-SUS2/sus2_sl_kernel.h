#ifndef LMP_SUS2_SL_KERNEL_H
#define LMP_SUS2_SL_KERNEL_H
#include "sus2_sl_model.h"
#include "sus2_sl_radial.h"
#include "sus2_sl_mix_radial.h"
#include "sus2_sl_joint.h"
#include "sus2_sl_adaptive.h"
#include "sus2_sl_zbl.h"
#include <memory>
#include <limits>
namespace LAMMPS_NS { namespace SUS2SL {
// Edges are directed, owned-center full neighbors. d = x[j]-x[i].
struct Edge { int i,j; std::array<double,3> d; };
struct Result { double energy=0; std::vector<double> site_energy;
  std::vector<std::array<double,3> > force; std::array<double,6> virial{{0,0,0,0,0,0}}; };
class Kernel {
 public:
  explicit Kernel(const Model&);
  void configure_radial(RadialTableMode,double spacing=0.001,
                        std::size_t max_bytes=std::numeric_limits<std::size_t>::max());
  // Opt-in after configure_radial(), before evaluating the first frame.
  void enable_radial_blocks() {
    if(!mix_) throw std::invalid_argument("radial blocks require a mix-basis model");
    mix_->enable_blocks();
  }
  // Model species IDs, not compact LAMMPS type numbers. An explicitly empty
  // selection admits no frozen tables; an unset selection preserves standalone
  // callers' historical all-model-species behavior.
  void configure_species(std::vector<int>);
  int species_count() const { return model_.species_count; }
  const Model& model() const { return model_; }
  int communication_width() const;
  double cutoff() const { return model_.cutoff(); }
  RadialTableStats radial_stats() const { return mix_ ? mix_->stats() : radial_.stats(); }
  bool batch_blas_active() const {
#ifdef SUS2_SL_ENABLE_BATCH_BLAS
    return batch_active_;
#else
    return false;
#endif
  }
  double memory_usage() const;
  void configure_profile(bool enabled) { profile_enabled_=enabled; outer_profile_.fill(0); }
  // Per-call seconds: forward+contract, mixer/Adaptive forward, readout+graph
  // reverse, Legacy coordinate reverse, mixer/Adaptive coordinate reverse.
  const std::array<double,5>& outer_profile() const { return outer_profile_; }
  void begin(int nowned,int nall,const std::vector<int>& types,const std::vector<Edge>&);
  void pack_forward(int atom,double*) const;
  void unpack_forward(int atom,const double*);
  void outer();
  void pack_reverse(int atom,double*) const;
  void add_reverse(int atom,const double*);
  // The result remains valid until the next begin() or finish().
  const Result& finish();
 private:
  Model model_; Radial radial_; int owned_=0,all_=0;
  std::vector<int> types_; std::vector<Edge> edges_;
  std::vector<double> gate_moments_,gate_,gate_adj_,outer_moments_,outer_adj_;
  std::vector<double> weights_,linear_,mult_,gate_type_,gate_add_,gate_radial_;
  std::vector<double> scal_,gate_scal_,gate_rank_weights_,outer_rank_weights_,species_,bias_,body_mix_;
  std::vector<double> mixer_;
  std::unique_ptr<MixRadial> mix_;
  bool mix_tanh_=false;
  // Contiguous J=Jmax..1 block of inner primitives, including ghost atoms.
  // The original scalar communication layout remains a separate prefix.
  int dir_lmax_=0,dir_begin_=0,dir_width_=0;
  bool dir_transverse_=false,dir_azimuth_=false,dir_cross_=false,dir_joint_=false,dir_frame_=false;
  std::vector<double> dir_forward_,dir_forward_dr_,dir_polar_;
  std::vector<double> dir_z_,dir_z_adj_,dir_weights_,dir_self_,dir_self_dr_;
  std::vector<double> dir_features_,dir_signal_,dir_seed_;
  void directional_forward(const Edge&,double,const double*,bool);
  void directional_reverse(const Edge&,double,const double*,const double*,std::array<double,3>&);
  // A bounded prefix of the directed edges shares Y, dY and radial curves
  // across gate/outer forward and reverse in a single MD force call.
  std::vector<double> mix_edge_cache_;
  std::size_t mix_cache_stride_=0;
  bool mix_cache_enabled_=false;
  std::vector<double> mix_hidden_,mix_values_,mix_derivatives_;
#ifdef SUS2_SL_ENABLE_BATCH_BLAS
  bool batch_requested_=false,batch_active_=false;
  std::vector<double> batch_weights_[2],batch_raw_,batch_out_,batch_factor_,batch_coupling_;
  template<bool Gate,bool Reverse> void batch_mix_edges();
#endif
  template<bool Gate,bool Reverse,bool AdaptiveMix=false> void mix_edges();
  template<bool Reverse> void project_mix_tanh(int i,double *moments);
  std::vector<double> gate_readout_;
  bool zbl_=false;
  std::vector<SUS2SLZBLPairConstants> zbl_constants_;
  std::vector<double> zbl_inner_,zbl_outer_;
  std::unique_ptr<JointReadout> joint_;
  std::unique_ptr<Adaptive> adaptive_;
  std::vector<double> local_gate_adj_,extra_energy_;
  Result partial_;
  std::vector<int> gate_nodes_,body_;
  int gate_rank_=0,outer_rank_=0,gate_begin_=0,outer_begin_=0,outer_product_=0;
  bool gated_=false;
  bool pure_=false,mixing_=false;
  bool adaptive_mode_=false;
  // Scratch capacities survive timesteps; contents are rebuilt after ghost forward.
  bool adaptive_projected_comm_=false;
  std::vector<double> adaptive_projected_,adaptive_projected_adj_;
  std::vector<unsigned char> adaptive_active_;
  int feature_width_=0;
  std::vector<int> feature_nodes_;
  int scaling_mode_=3,gate_product_begin_=0,gate_product_end_=0,body_count_=0;
  bool species_readout_=false,body_combo_=false,gate_readout_enabled_=false;
  std::vector<double> y_scratch_,dy_scratch_,rb_scratch_,dr_scratch_,rv_scratch_,rd_scratch_;
  std::vector<double> v_scratch_,d_scratch_,s_scratch_,gate_moment_adj_;
  std::vector<std::array<double,4>> edge_coeff_scratch_;
  bool effect_source_cache_=false,effect_forward_stream_=false;
  // Immutable type rows plus current-step source modulation. Ghost gates must
  // be received before source rows are populated in outer().
  std::vector<double> effect_outer_type_,effect_gate_type_,effect_gate_add_,effect_source_signal_;
  std::vector<unsigned char> effect_source_ready_;
  std::vector<int> basic_mu_,basic_sh_,basic_all_,basic_l0_,basic_none_;
  const std::vector<int>* active_basic_=nullptr;
  struct Contraction { int src,dst; double coefficient; };
  std::vector<Contraction> gate_contraction_,outer_contraction_;
  // Geometry/interpolation metadata only. Rebuilt for the current directed
  // edge list on every begin(); no atom identity or periodic image survives.
  struct EdgeMetadata { double distance=0; int pair=0; RadialInterpolation interpolation; };
  std::vector<EdgeMetadata> edge_metadata_;
  bool metadata_cache_enabled_=false;
  bool frozen_enabled_=false;
  bool species_configured_=false,edge_metadata_requested_=false;
  std::vector<int> active_species_;
  RadialTableMode radial_mode_=RadialTableMode::Direct;
  bool reverse_stream_=true;
  // These values belong to one force evaluation. begin() invalidates all slots.
  bool step_radial_cache_enabled_=false,step_radial_cache_auto_=true;
  std::size_t step_radial_budget_=0;
  std::vector<double> step_fixed_radial_,step_adaptive_radial_;
  std::vector<unsigned char> step_fixed_ready_;
  int step_adaptive_width_=0;
  bool profile_enabled_=false;
  std::array<double,5> outer_profile_{};
  EdgeMetadata* edge_metadata(const Edge&);
  template<bool Frozen,bool Derivatives,bool Materialize=true>
  double edge_basis(const Edge&,bool,std::vector<double>&,std::vector<double>&);
  template<bool Frozen,bool Derivatives>
  void edge_mixer(const Edge&,std::vector<double>&,std::vector<double>&,std::vector<double>&);
  template<bool Frozen> void begin_impl(int,int,const std::vector<int>&,const std::vector<Edge>&);
  template<bool Frozen> void outer_impl();
  template<bool Frozen> const Result& finish_impl();
  template<bool Gate> void prepare_edge_coefficients(const Edge&);
  template<bool Frozen,bool Gate,bool Stream> void forward_moments(std::vector<double>&);
  template<bool Frozen,bool Stream,bool Gate>
  void coordinate_reverse(const std::vector<double>&,Result&);
  void contract(double*,bool,bool reverse=false) const;
  void graph(double*,bool,bool reverse=false,const double* values=nullptr) const;
  double gate_weight(int,int) const;
  void add_force(Result&,const Edge&,const std::array<double,3>&) const;
};
} }
#endif
