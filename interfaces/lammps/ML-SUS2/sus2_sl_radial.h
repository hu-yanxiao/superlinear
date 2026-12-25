// Package-local inference radial evaluator. No training-library dependency.
#ifndef SUS2_SL_RADIAL_H
#define SUS2_SL_RADIAL_H
#include "sus2_sl_radial_math.h"
#include <memory>
#include <map>
#include <array>
namespace LAMMPS_NS { namespace SUS2SL {
struct Model;
using RadialTableMode = radial_math::RadialTableMode;
using RadialTableStats = radial_math::RadialTableStats;
// Caller invalidates this when geometry or radial configuration changes.
struct RadialInterpolationSlot {
  std::size_t interval=0;
  std::array<double,8> weights{};
  bool ready=false;
};
struct RadialInterpolation { std::array<RadialInterpolationSlot,2> shell; };
class Radial {
 public:
  Radial(const std::string& type, double min_dist, double max_dist, int size,
         double scaling = 1.0, const std::string& cutoff = "legacy", int p = 5, double angular_max_dist = 0,
         int asymmetric_channels = 0);
  ~Radial();
  void configure_shared_comm(void* mpi_comm_ptr);
  void prepare_shared_tables(const std::vector<unsigned char>& active_pairs);
  void configure(RadialTableMode mode, double spacing = 0.001,
                 std::size_t max_bytes = std::numeric_limits<std::size_t>::max());
  // With derivatives=false only vals is refreshed; ders remains unchanged.
  void eval(double r, double slope, double shift, int k,
            std::vector<double>& vals, std::vector<double>& ders,
            bool derivatives = true, bool positive_l = false);
  // Borrow until the next evaluation. Values-only calls do not refresh slopes.
  void eval_view(double r,double slope,double shift,int k,const double*& values,
                 const double*& slopes,bool derivatives,bool positive_l) {
    basis_->RB_CalcForCutoff(r,slope,shift,k,positive_l?angular_cutoff_:basis_->max_dist,derivatives);
    values=basis_->rb_vals.data();
    slopes=basis_->rb_ders.data();
  }
  // Frozen hits/fallbacks count scalar contraction requests; generic counts
  // count basis-vector requests. tables/bytes describe resident knot storage.
  RadialTableStats stats() const;
  std::size_t basis_index_bytes() const;
  // Fill an ordinary Adaptive edge record from already admitted basis tables.
  // On a miss no counters change and the caller evaluates the usual path.
  bool has_adaptive_fallbacks() const {
    if(!basis_batch_)return false;
    const auto s=basis_->GetInferenceRadialTableStats();
    return s.memory_fallbacks || s.domain_fallbacks;
  }
  bool adaptive_table_miss(double r,int ti,int tj) const;
  bool eval_adaptive_tables(double r,int ti,int tj,double* record,std::size_t width,
                            bool direct_ready=false);
  // Frozen Legacy coefficient contractions. Dynamic Adaptive coefficients must
  // use eval() or eval_view(). Calling configure invalidates knots, not requests.
  void freeze(const Model& model);
  // Only ordered pairs of these original model species receive requests.
  // An explicitly empty set creates no frozen requests; freeze(model) uses all.
  void freeze(const Model& model, const std::vector<int>& used_species);
  bool eval_frozen(double r, int pair, bool gate,
                   std::vector<double>& vals, std::vector<double>& ders,
                   RadialInterpolation* interpolation=nullptr, bool derivatives=true);
  bool eval_frozen_fast(double r, int ti, int tj, bool gate,
                        double* __restrict vals, double* __restrict ders,
                        bool derivatives=true);
  bool eval_frozen_fast_lane8(const double r[8], int ti, const int tj[8], int cnt,
                              bool gate, bool derivatives,
                              double (* __restrict dst_v)[8],
                              double (* __restrict dst_d)[8],
                              unsigned long long* hits_out = nullptr);
  void add_frozen_hits(unsigned long long hits) { frozen_stats_.hits += hits; }
  bool frozen_available() const { return mode_!=RadialTableMode::Direct&&!frozen_ids_.empty(); }
  int size() const { return basis_->rb_size; }
 private:
  std::unique_ptr<radial_math::AnyRadialBasis> basis_;
  double angular_cutoff_=0;
  struct Frozen {
    double slope=1, shift=0, step=0, cutoff=0;
    int channel=0, status=0; // 0 unbuilt, 1 table, 2 invalid, 3 capacity
    std::size_t intervals=0, tile=0, lane=0;
    bool packed=false;
    std::vector<double> coeff, knots;
  };
  struct Tile {
    std::size_t lanes=0;
    // [grid point][occupied lane][value, derivative], no padding lanes.
    std::vector<double> knots;
  };
  std::vector<Frozen> frozen_;
  std::vector<Tile> frozen_tiles_;
  struct FastRun {
    std::size_t tile=0, lane_start=0;
    int mu_start=0, count=0;
    bool packed=false;
    std::size_t scalar_id=0;
  };
  struct FastGroup {
    int state=0; // 0=uncompiled, 1=ready, 2=shared_contig, -1=fallback
    double lo=0, hi=0, step=0, inv_step=0;
    std::size_t intervals=0;
    const double* shared_knots=nullptr; // [grid][2][F] contiguous in MPI shared window or local vector
    std::vector<FastRun> runs;
  };
  std::vector<FastGroup> fast_groups_;
  struct BasisGroup {
    std::vector<radial_math::AnyRadialBasis::InferenceLane> lanes;
    bool packed=false;
    std::size_t intervals=0, attempted=0, missing=0;
    double step=0;
  };
  std::vector<BasisGroup> basis_groups_;
  int basis_orders_=0, basis_outputs_=0;
  bool basis_by_k_=false;
  bool basis_batch_=false;
  void compile_fast_group(std::size_t gidx, const std::size_t* handles);
  void free_shared_windows();
  struct SharedState;
  std::unique_ptr<SharedState> shared_;
  std::vector<unsigned char> shared_pair_built_;
  std::vector<std::vector<double>> local_contig_tables_;
  std::array<std::size_t,2> tile_tail_{{std::numeric_limits<std::size_t>::max(),std::numeric_limits<std::size_t>::max()}};
  std::vector<std::size_t> frozen_ids_;
  std::vector<int> frozen_species_slots_;
  std::size_t frozen_pairs_=0, frozen_model_pairs_=0;
  std::size_t frozen_used_species_=0;
  int frozen_model_species_=0, frozen_funcs_=0;
  RadialTableMode mode_=RadialTableMode::Direct;
  double spacing_=0.001;
  std::size_t budget_=std::numeric_limits<std::size_t>::max();
  RadialTableStats frozen_stats_, retired_stats_;
  bool tiled_=true;
  bool bulk_=true;
  std::size_t tile_width_=4;
  void build_frozen(Frozen& entry);
  void pack_frozen(Frozen& entry);
  void reset_generic_budget();
};
}}
#endif
