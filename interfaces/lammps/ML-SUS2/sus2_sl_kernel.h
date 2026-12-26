#ifndef LMP_SUS2_SL_KERNEL_H
#define LMP_SUS2_SL_KERNEL_H
#include "sus2_sl_model.h"
#include "sus2_sl_wbn.h"
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
#include "frame_transport.h"
#include "site_graph.h"
#endif
#include "sus2_sl_atomic_virial.h"
#include "sus2_sl_radial.h"
#include "sus2_sl_mix_radial.h"
#include "sus2_sl_blocked_mix_radial.h"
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
  // In-process clients may select the radial work layout before configure_radial().
  // This switch has no effect on the model's mathematical projection.
  void set_mix_lanes_allowed(bool enabled) { mix_lanes_allowed_=enabled; }
  bool uses_mix_lanes() const { return mix_lanes_; }
  void configure_radial(RadialTableMode,double spacing=0.001,
                        std::size_t max_bytes=std::numeric_limits<std::size_t>::max());
  // Opt-in after configure_radial(), before evaluating the first frame.
  void enable_radial_blocks() {
    if(!mix_) throw std::invalid_argument("radial blocks require a mix-basis model");
    mix_->enable_blocks();
  }
  void set_num_threads(int n) { n_threads_ = (n > 1) ? n : 1; }
  int num_threads() const { return n_threads_; }
  void configure_shared_comm(void* mpi_comm_ptr);
  void prepare_shared_tables(const std::vector<unsigned char>& active_pairs);
  bool supports_lammps_soa() const;
  void load_lammps_neigh(int nowned, int nall, const int* lmp_type, const int* type_map,
                         const double* const* x, int inum, const int* ilist,
                         const int* numneigh, int* const* firstneigh, int neighmask,
                         std::vector<unsigned char>* active_pairs_out = nullptr);
  void begin_loaded();
  void begin_swap(int,int,std::vector<int>&,std::vector<Edge>&);
  // Model species IDs, not compact LAMMPS type numbers. An explicitly empty
  // selection admits no frozen tables; an unset selection preserves standalone
  // callers' historical all-model-species behavior.
  void configure_species(std::vector<int>);
  int species_count() const { return model_.species_count; }
  const Model& model() const { return model_; }
  int communication_width() const;
  double cutoff() const { return total_cutoff_; }
  RadialTableStats radial_stats() const { return blocked_mix_ ? blocked_mix_->stats() : (mix_ ? mix_->stats() : radial_.stats()); }
  bool uses_blocked_kernel() const { return blocked_; }
  bool cross_batch_active() const {
    return mix_ && mix_->cross_packed() && mix_cache_stride_ && !mix_edge_cache_.empty();
  }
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
  // In-process inference only. After begin(), consume a complete, local
  // analytic frame and stop at the scalar graph (no finish() call).
  bool supports_descriptors() const {
    return radial_mode_ == RadialTableMode::Direct && !joint_ && !gate_readout_enabled_;
  }
  void descriptors(double* dst,std::size_t length);
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
  void outer_with_descriptors(double* dst,std::size_t length);
  // Set before configure_radial. Never edit process-wide environment
  // variables to give two independent calculators different budgets.
  void set_radial_cache_bytes(std::size_t n) { radial_override_=true; radial_bytes_=n; }
  std::size_t radial_cache_bytes() const { return step_radial_cache_enabled_ || mix_cache_enabled_ ? step_radial_budget_ : 0; }
  bool has_site_graph() const { return bool(site_graph_); }
  bool has_site_batch() const { return site_ && site_->batched(); }
  void set_forward_only(bool value) {forward_only_=value;}
#endif
  void pack_reverse(int atom,double*) const;
  void add_reverse(int atom,const double*);
  // The result remains valid until the next begin() or finish().
  const Result& finish();
  // Optional, after setting the layout and before begin(). LAMMPS invokes
  // reverse_comm between seed and pull for each requested spatial moment.
  void request_atom_virial(bool enabled,int nowned,int nall);
  bool start_atom_virial();
  void seed_atom_virial(int axis);
  void pull_atom_virial(int axis);
  void emit_atom_virial(double** v,double** cv) const;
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
  std::unique_ptr<directional_gate::ChannelResponse> channel_response_;
  std::vector<double> dir_features_,dir_signal_,dir_seed_;
  bool fuse_mix_=false;
  std::vector<double> projection_row_,projection_batch_;
  bool batch_gate(bool reverse);
  void project_gate(double* moments,double* signal,bool reverse);
  // Positive partner indices mark the first visit. Only exact reverse
  // images on this rank share the symmetric part of the response.
  std::vector<int> dir_partner_;
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
  std::vector<int> global_partner_;
#endif
  const double* opposite_inner(const Edge*,const double*);
  std::vector<double> dir_opposite_;
  bool pair_cross_=false;
  void pair_local_images(const Edge*,std::size_t);
  template<bool Reverse> void batch_cross_outer(const Edge*,std::size_t,bool);
  template<bool Reverse> void batch_cross_signals(const Edge*,std::size_t,int);
  bool project_cross_=false;
  void directional_forward(const Edge&,double,const double*,bool,const double*,const double*,double*,bool=false);
  void directional_reverse(const Edge&,double,const double*,const double*,std::array<double,3>&,const double*,const double* = nullptr);
  // A bounded prefix of the directed edges shares Y, dY and radial curves
  // across gate/outer forward and reverse in a single MD force call.
  std::vector<double> mix_edge_cache_;
  std::size_t mix_cache_stride_=0;
  bool mix_cache_enabled_=false;
  bool mix_banks_=false,mix_banks_allowed_=true;
  bool mix_lanes_=false,mix_lanes_allowed_=true;
  bool fill_mix_lanes(std::size_t first,std::size_t slot,MixRadial::Stage stage);
  void fill_split_lanes(std::size_t first,std::size_t slot,std::size_t count,MixRadial::Stage stage,
                        unsigned char* misses=nullptr);
  bool mix_contiguous_=false,mix_misses_=false;
  bool mix_tiles_allowed_=true,mix_reduce_=true,mix_warp_allowed_=true;
  std::size_t mix_warp_width_=0;
  std::size_t mix_tile_rows_=0,mix_inner_stride_=0;
  void plan_mix_cache();
  double* inner_record(std::size_t);
  void prepare_mix_tile(std::size_t,std::size_t);
  std::unique_ptr<SiteBilinear> site_;
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
  std::unique_ptr<FrameTransport> transport_;
  std::unique_ptr<SiteGraph> site_graph_;
  double* descriptor_sink_=nullptr;
  bool forward_only_=false;
  void site_rows(int first,int end,double* descriptor);
#endif
  void outer_rows(int,int);
  void descriptor_rows(int first,int end,double* dst);
  std::vector<double> mix_hidden_,mix_values_,mix_derivatives_;
#ifdef SUS2_SL_ENABLE_BATCH_BLAS
  bool batch_requested_=false,batch_active_=false;
  std::vector<double> batch_weights_[2],batch_raw_,batch_out_,batch_factor_,batch_coupling_;
  template<bool Gate,bool Reverse> void batch_mix_edges();
#endif
  template<bool Frozen> void pull_primitive_virial();
  template<bool Gate,bool Reverse,bool AdaptiveMix=false,bool Moments=false>
  void mix_edges(std::size_t offset=0,std::size_t count=std::numeric_limits<std::size_t>::max());
  template<bool Reverse> void project_mix_tanh(int i,double *moments);
  std::vector<double> gate_readout_;
  bool zbl_=false;
  double total_cutoff_=0;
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
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
  bool radial_override_=false;
  std::size_t radial_bytes_=0;
#endif
  std::vector<double> step_fixed_radial_,step_adaptive_radial_;
  std::vector<unsigned char> step_fixed_ready_;
  std::size_t step_adaptive_width_=0;
  bool adaptive_tiles_allowed_=false;
  std::size_t adaptive_tile_rows_=0;
  bool adaptive_pull_lanes_=false;
  template<bool Moments=false> bool pull_adaptive_gate(std::size_t first,const double* adj,Result& out)const;
  bool adaptive_asym_=false,adaptive_lanes_=false,adaptive_misses_=false;
  template<bool OuterOnly,bool Scatter=false>
  void prefill_adaptive_gate(std::size_t first,const std::size_t* ids=nullptr,int cnt=8);
  bool adaptive_fast_=false,adaptive_same_scale_=false;
  bool profile_enabled_=false;
  std::array<double,5> outer_profile_{};
  EdgeMetadata* edge_metadata(const Edge&);
  template<bool Frozen,bool Derivatives,bool Materialize=true>
  double edge_basis(const Edge&,bool,std::vector<double>&,std::vector<double>&);
  template<bool Frozen,bool Derivatives>
  void edge_mixer(const Edge&,std::vector<double>&,std::vector<double>&,std::vector<double>&);
  template<bool Frozen> void begin_impl(int,int,const std::vector<int>&,const std::vector<Edge>&);
  template<bool Frozen> void outer_impl(double* descriptors=nullptr);
  template<bool Frozen, bool Moment=false> const Result& finish_impl();
  template<bool Gate> void prepare_edge_coefficients(const Edge&);
  template<bool Frozen,bool Gate,bool Stream> void forward_moments(std::vector<double>&);
  template<bool Frozen,bool Stream,bool Gate>
  void coordinate_reverse(const std::vector<double>&,Result&);
  void contract(double*,bool,bool reverse=false) const;
  void graph(double*,bool,bool reverse=false,const double* values=nullptr) const;
  double gate_weight(int,int) const;
  bool blocked_=false;
  bool sparse_table_=false;
  std::unique_ptr<BlockedMixRadial> blocked_mix_;
  void initialize_blocks(const Model&);
  template<bool Frozen> void outer_blocked(double* descriptors=nullptr);
  template<bool Frozen, bool Moment=false> const Result& finish_blocked();
  struct FastProd { std::uint16_t a, b, out; double c; };
  std::vector<FastProd> fast_products_;
  std::vector<double> gate_weights_flat_;
  std::vector<double> outer_rad_coeff_flat_, gate_rad_coeff_flat_;
  std::vector<std::int16_t> mu_m_to_basic_; // [F * 9]
  bool fast_basic_ready_ = false;
  bool fast_cheb_sss_ = false,blocked_asym_ = false;
  bool fast_single_cutoff_ = false;
  // Per-step SoA edge geometry & atom-grouped ranges
  std::size_t edge_count_ = 0;
  bool lammps_soa_direct_ = false;
  std::vector<int> edge_j_;
  std::vector<double> edge_dx_, edge_dy_, edge_dz_;
  std::vector<double> edge_r_, edge_inv_r_, edge_ux_, edge_uy_, edge_uz_;
  std::vector<int> edge_ti_, edge_tj_;
  std::vector<int> atom_edge_start_, atom_edge_end_, atom_blk_start_;
  std::size_t total_edge_blks_ = 0;
  bool edges_atom_grouped_ = false;
  // Rank-contraction fusion & graph active ranges
  bool rank_fused_gate_ = false, rank_fused_outer_ = false;
  bool gate_type_all_ones_ = false, single_species_static_ = false;
  std::vector<double> gate_rank_w_flat_, outer_rank_w_flat_;
  std::vector<double> gate_fused_rad_c_, single_static_c0s0_;
  int gate_graph_min_m_ = 0, gate_graph_max_m_ = 0;
  int outer_graph_min_m_ = 0, outer_graph_max_m_ = 0;
  // AoSoA-8 zero-copy step radial caches (split value & derivative buffers for 2x denser forward L2/L3)
  int step_aoa8_gate_w_ = 0, step_aoa8_outer_w_ = 0;
  std::size_t step_aoa8_blks_ = 0;
  std::vector<double> step_aoa8_gate_v_, step_aoa8_gate_d_;
  std::vector<double> step_aoa8_outer_v_, step_aoa8_outer_d_;
  std::vector<unsigned char> step_aoa8_gate_rdy_, step_aoa8_outer_rdy_;
  std::size_t step_mix_aoa8_blks_ = 0;
  // Direct Effect mix. Persistent outer prefix followed by a recyclable
  // eight-center window. Both are reset before the next force call.
  std::size_t step_mix_window_ = 0, step_mix_prefix_ = 0;
  void mix_outer_windowed(int stride,double* descriptors=nullptr);
  std::vector<double> step_mix_gate_v_, step_mix_gate_d_;
  std::vector<double> step_mix_outer_v_, step_mix_outer_d_;
  std::vector<unsigned char> step_mix_gate_blk_rdy_, step_mix_outer_blk_rdy_;
  std::vector<double> mix_mv8_scratch_, mix_md8_scratch_, mix_tmp_v_, mix_tmp_d_;
  // Pre-indexed relative product graphs & fused batch8 graph/projection caches
  std::vector<FastProd> gate_prods_rel_, outer_prods_rel_;
  std::vector<int> gate_nodes_rel_, outer_smap_rel_;
  std::vector<double> gate_weights_T_;
  int gate_rev_v_cnt_ = 0;
  bool can_fused_outer_graph_ = false, can_fused_gate_graph_ = false;
  bool outer_energy_fused_ = false, gate_graph_fused_active_ = false;
  std::vector<double> gate_val_cache_, outer_site_dot_;
  // Persistent scratch for gate dot products & deterministic OpenMP reductions
  std::vector<double> gate_node_vals_;
  int n_threads_ = 1;
  std::vector<std::array<double, 3>> omp_force_buf_;
  std::vector<double> omp_gate_adj_buf_, omp_virial_buf_;
  std::vector<double> omp_mix_mv8_buf_, omp_mix_md8_buf_;
  template<bool Frozen> void begin_impl_loaded(int n, int all);
  template<bool Frozen> void begin_impl_soa_loaded(int n, int all);
  template<bool Frozen, bool Gate> void forward_moments_fast(std::vector<double>& moments);
  template<bool Frozen, bool Gate> __attribute__((noinline))
  void forward_moments_range(int i_beg, int i_end, double* moments_ptr, unsigned long long* hits_out);
  template<bool Frozen, bool Gate> void coordinate_reverse_fast(const std::vector<double>& moment_adj, Result& result);
  template<bool Frozen, bool Gate, bool Tally> __attribute__((noinline))
  void coordinate_reverse_range(int i_beg, int i_end, const double* adj_ptr,
                                std::array<double, 3>* f_dst, double* ga_dst,
                                double vir_out[6], unsigned long long* hits_out);
  template<bool Gate, bool Reverse> void mix_edges_fast();
  template<bool Gate, bool Reverse, bool Tally> __attribute__((noinline))
  void mix_edges_range(int i_beg, int i_end, double* array_ptr,
                       double* mv8_stk, double* md8_stk,
                       std::array<double, 3>* f_dst, double* ga_dst,
                       double vir_out[6], unsigned long long* hits_out);
  void graph_fast(double* v, bool gate, bool reverse=false, const double* values=nullptr) const;
  void graph_batch8_fwd(double* base, int M, int count, bool gate) const;
  __attribute__((noinline))
  void graph_batch8_fwd_range(int bi_beg, int bi_end, double* base, int M, int count, bool gate) const;
  void graph_batch8_rev(double* adj_base, const double* val_base, int M, int count, bool gate) const;
  __attribute__((noinline))
  void graph_batch8_rev_range(int bi_beg, int bi_end, double* adj_base, const double* val_base, int M, int count, bool gate) const;
  void graph_batch8_outer_fwd_rev(int M, int count);
  __attribute__((noinline))
  void graph_batch8_outer_fwd_rev_range(int bi_beg, int bi_end, int M, int count,
                                        double* workspace=nullptr,double* descriptors=nullptr);
  void graph_batch8_gate_fwd_proj(int M, int count);
  __attribute__((noinline))
  void graph_batch8_gate_fwd_proj_range(int bi_beg, int bi_end, int M, int count);
  void graph_batch8_gate_rev_proj(int M, int count);
  __attribute__((noinline))
  void graph_batch8_gate_rev_proj_range(int bi_beg, int bi_end, int M, int count);
  std::unique_ptr<AtomicVirial> virial_store_;
  AtomicVirial* tally_=nullptr;
  void add_zbl(Result&) const;
  void add_force(Result&,const Edge&,const std::array<double,3>&) const;
};
} }
#endif
