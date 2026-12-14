// Frozen radial rows for Effect mix-basis. Only the outer environment signal
// varies per neighbor; keep its k index until the atom's gate is available.
#ifndef LMP_SUS2_SL_BLOCKED_MIX_RADIAL_H
#define LMP_SUS2_SL_BLOCKED_MIX_RADIAL_H
#include "sus2_sl_radial.h"
#include "sus2_sl_model.h"
#include "sus2_sl_fast_ops.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
#include <mpi.h>
#endif

namespace LAMMPS_NS { namespace SUS2SL {
class BlockedMixRadial {
 public:
  explicit BlockedMixRadial(const Model &m)
      : model_(m), basis_(m.text("radial_basis_type"),m.min_dist,m.max_dist,m.radial_size,
                          m.scaling,m.text("radial_cutoff_type","legacy"),
                          m.integer("radial_cutoff_p",5),m.angular_max_dist,m.kmax),
        L_(m.lmax+1), K_(m.kmax), G_(m.integer("two_layer_gate_k_rank")), O_(m.integer("outer_k_rank",1)),
        inner_(m.numbers("effect_inner_mix_coeffs")), outer_(m.numbers("two_layer_gate_radial_mixing_coeffs")),
        scales_(m.numbers("scal_coeffs")), separate_(m.numbers("two_layer_gate_scaling_coeffs")),
        type_(m.numbers("two_layer_gate_type_coeffs")), by_k_(m.text("scaling_map")=="K") {
    const int C=m.species_count, F=m.radial_funcs;
    if(type_.size()!=static_cast<std::size_t>(C)*F) {
      const auto old=type_;
      type_.resize(static_cast<std::size_t>(C)*F);
      for(int t=0;t<C;++t) for(int mu=0;mu<F;++mu)
        type_[t*F+mu]=old.empty()?m.radial_coeffs[mu*(m.radial_size+C)+m.radial_size+t]:old.at(t);
    }
    basis_.configure(RadialTableMode::Direct);
    flat_tables_.resize(4*static_cast<std::size_t>(C)*C);
    asymmetric_ = m.text("radial_basis_type")=="RBChebyshev_sss_asym";
    fast_cheb_sss_ = (asymmetric_ || m.text("radial_basis_type")=="RBChebyshev_sss")
                  && (m.text("radial_cutoff_type","legacy")=="legacy")
                  && (m.radial_size<=fast_ops::kMaxFastR)
                  && (by_k_ || m.text("scaling_map","LK")=="LK");
    const int B = m.radial_size;
    if (B > 0 && inner_.size() == static_cast<std::size_t>(L_) * G_ * K_ * B) {
      inner_k_packed_.resize(inner_.size());
      for (int k = 0; k < K_; ++k)
        for (int l = 0; l < L_; ++l)
          for (int g = 0; g < G_; ++g) {
            const double* src = inner_.data() + ((l * G_ + g) * K_ + k) * B;
            double* dst = inner_k_packed_.data() + ((k * L_ + l) * G_ + g) * B;
            for (int b = 0; b < B; ++b) dst[b] = src[b];
          }
    }
    if (B > 0 && outer_.size() == static_cast<std::size_t>(L_) * O_ * K_ * B) {
      outer_k_packed_.resize(outer_.size());
      for (int k = 0; k < K_; ++k)
        for (int l = 0; l < L_; ++l)
          for (int o = 0; o < O_; ++o) {
            const double* src = outer_.data() + ((l * O_ + o) * K_ + k) * B;
            double* dst = outer_k_packed_.data() + ((k * L_ + l) * O_ + o) * B;
            for (int b = 0; b < B; ++b) dst[b] = src[b];
          }
    }
  }

  ~BlockedMixRadial() { free_shared_windows(); }

  void free_shared_windows() {
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
    if (!shm_wins_.empty()) {
      int finalized = 0;
      MPI_Finalized(&finalized);
      if (!finalized) {
        for (MPI_Win& w : shm_wins_) {
          if (w != MPI_WIN_NULL) MPI_Win_free(&w);
        }
      }
      shm_wins_.clear();
    }
#endif
    shared_pair_built_.clear();
    local_shared_tables_.clear();
    for (auto& st : shared_merged_) { st.state = 0; st.knots = nullptr; }
  }

  void configure_shared_comm(void* mpi_comm_ptr) {
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
    if (!mpi_comm_ptr) { free_shared_windows(); shm_comm_ = MPI_COMM_NULL; shm_rank_ = 0; shm_size_ = 1; return; }
    MPI_Comm c = *static_cast<MPI_Comm*>(mpi_comm_ptr);
    if (c == MPI_COMM_NULL) { free_shared_windows(); shm_comm_ = MPI_COMM_NULL; shm_rank_ = 0; shm_size_ = 1; return; }
    if (shm_comm_ == c) return;
    free_shared_windows();
    shm_comm_ = c;
    MPI_Comm_rank(c, &shm_rank_);
    MPI_Comm_size(c, &shm_size_);
#else
    (void)mpi_comm_ptr;
#endif
  }

  void configure(RadialTableMode mode,double spacing,std::size_t budget) {
    if(!std::isfinite(spacing)||spacing<=0) throw std::invalid_argument("Invalid radial table spacing");
    mode_=mode; spacing_=spacing; budget_=budget;
    for(auto &t : flat_tables_) { t.state=0; t.intervals=0; t.step=0; std::vector<double>().swap(t.knots); }
    free_shared_windows();
    shared_merged_.assign(2*static_cast<std::size_t>(model_.species_count)*model_.species_count, SharedTable{});
    stats_=RadialTableStats();
  }

  // Each shell is independent so interpolation never crosses a cutoff.
  // Layout within a shell: inner [l,g], outer [l,k,o].
  int rows(bool gate,int shell) const {return (shell?L_-1:1)*(gate?G_:K_*O_);}
  int total_rows(bool gate) const {return L_*(gate?G_:K_*O_);}
  double cutoff(int shell) const {return shell?model_.angular_max_dist:model_.max_dist;}
  const RadialTableStats& stats() const {return stats_;}
  bool can_fast_direct_merged() const { return mode_==RadialTableMode::Direct && fast_cheb_sss_; }
  bool can_fast_direct_both() const { return can_fast_direct_merged() && separate_.empty(); }
  bool is_table_mode() const { return mode_!=RadialTableMode::Direct; }
  bool single_cutoff() const { return model_.angular_max_dist == model_.max_dist; }

  struct SharedTable {
    int state = 0; // 0=unbuilt, 1=ready
    std::size_t intervals = 0;
    double step = 0, inv_step = 0;
    const double* knots = nullptr; // [intervals+1][2][tot_w]
  };

  void prepare_shared_tables(const std::vector<unsigned char>& active_pairs) {
    if (mode_ == RadialTableMode::Direct || !single_cutoff()) return;
    const int C = model_.species_count;
    const std::size_t C2 = static_cast<std::size_t>(C) * C;
    if (active_pairs.size() != C2) return;
    if (shared_pair_built_.size() != C2) shared_pair_built_.assign(C2, 0);
    if (shared_merged_.size() != 2 * C2) shared_merged_.assign(2 * C2, SharedTable{});

    const double lo = model_.min_dist, hi = model_.max_dist, span = hi - lo;
    if (!(span > 0.0)) return;
    const double iv_d = std::ceil(span / spacing_);
    if (!std::isfinite(iv_d) || iv_d < 1.0 || iv_d>=double(budget_/sizeof(double)/2)) return;
    const std::size_t iv = static_cast<std::size_t>(iv_d);
    const double step = span / static_cast<double>(iv);
    const double inv_step = 1.0 / step;

    struct Req { int ti, tj; bool gate; std::size_t slot; int width; std::size_t offset_dbl; };
    std::vector<Req> reqs;
    std::size_t total_dbl = 0;
    std::size_t add_bytes = 0;
    for (int ti = 0; ti < C; ++ti) {
      for (int tj = 0; tj < C; ++tj) {
        const std::size_t pair = static_cast<std::size_t>(ti) * C + tj;
        if (!active_pairs[pair] || shared_pair_built_[pair]) continue;
        shared_pair_built_[pair] = 1;
        for (int g = 0; g < 2; ++g) {
          const std::size_t slot = 2 * pair + static_cast<std::size_t>(g);
          const int w = total_rows(g != 0);
          if (w <= 0 || shared_merged_[slot].state != 0) continue;
          const std::size_t remaining=budget_-stats_.bytes-add_bytes;
          if(iv>=remaining/sizeof(double)/2/std::size_t(w))continue;
          const std::size_t dbl = (iv + 1) * 2 * static_cast<std::size_t>(w);
          const std::size_t byt = dbl * sizeof(double);
          reqs.push_back({ti, tj, g != 0, slot, w, total_dbl});
          total_dbl += dbl;
          add_bytes += byt;
        }
      }
    }
    if (reqs.empty()) return;

    double* base_ptr = nullptr;
    bool using_mpi_win = false;
    int srank = 0, ssize = 1;
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
    if (shm_comm_ != MPI_COMM_NULL && shm_size_ > 1) {
      srank = shm_rank_; ssize = shm_size_;
      MPI_Aint alloc_bytes = (srank == 0) ? static_cast<MPI_Aint>(total_dbl * sizeof(double)) : 0;
      void* lptr = nullptr;
      MPI_Win win = MPI_WIN_NULL;
      if (MPI_Win_allocate_shared(alloc_bytes, sizeof(double), MPI_INFO_NULL, shm_comm_, &lptr, &win) == MPI_SUCCESS) {
        MPI_Aint sz = 0; int disp = 0; void* qptr = nullptr;
        MPI_Win_shared_query(win, 0, &sz, &disp, &qptr);
        base_ptr = static_cast<double*>(qptr);
        using_mpi_win = (base_ptr != nullptr);
        if (using_mpi_win) shm_wins_.push_back(win);
        else MPI_Win_free(&win);
      }
    }
#endif
    if (!using_mpi_win) {
      srank=0; ssize=1;
      try {
        local_shared_tables_.emplace_back(total_dbl);
        base_ptr = local_shared_tables_.back().data();
      } catch (const std::bad_alloc&) { return; }
    }

    auto eval_merged_pt = [&](double r, int ti, int tj, bool gate, double* vo, double* do_) {
      const int w0 = rows(gate, 0);
      direct(r, ti, tj, gate, 0, true, vo, do_);
      if (L_ > 1) direct(r, ti, tj, gate, 1, true, vo + w0, do_ + w0);
    };

    for (const auto& rq : reqs) {
      double* tbl = base_ptr + rq.offset_dbl;
      const std::size_t stride = 2 * static_cast<std::size_t>(rq.width);
      for (std::size_t i = static_cast<std::size_t>(srank); i <= iv; i += static_cast<std::size_t>(ssize)) {
        const double r = (i == iv) ? hi : (lo + static_cast<double>(i) * step);
        double* row = tbl + i * stride;
        eval_merged_pt(r, rq.ti, rq.tj, rq.gate, row, row + rq.width);
      }
    }
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
    if (using_mpi_win) MPI_Win_fence(0, shm_wins_.back());
#endif

    std::vector<unsigned char> valid(reqs.size(), 1);
    std::vector<double> mv, md;
    for (std::size_t ridx = 0; ridx < reqs.size(); ++ridx) {
      const auto& rq = reqs[ridx];
      const int w = rq.width;
      mv.resize(w); md.resize(w);
      const double* tbl = base_ptr + rq.offset_dbl;
      const std::size_t stride = 2 * static_cast<std::size_t>(w);
      for (std::size_t i = static_cast<std::size_t>(srank); i < iv; i += static_cast<std::size_t>(ssize)) {
        const double rmid = lo + (static_cast<double>(i) + 0.5) * step;
        eval_merged_pt(rmid, rq.ti, rq.tj, rq.gate, mv.data(), md.data());
        const double* av = tbl + i * stride;
        const double* ad = av + w;
        const double* bv = av + stride;
        const double* bd = bv + w;
        for (int j = 0; j < w; ++j) {
          const double hv = 0.5 * (av[j] + bv[j]) + step * 0.125 * (ad[j] - bd[j]);
          const double hd = 1.5 * (bv[j] - av[j]) * inv_step - 0.25 * (ad[j] + bd[j]);
          if (!(std::abs(hv - mv[j]) <= 1e-7 * (1.0 + std::abs(mv[j])) &&
                std::abs(hd - md[j]) <= 1e-4 * (1.0 + std::abs(md[j])))) {
            valid[ridx] = 0; break;
          }
        }
        if (!valid[ridx]) break;
      }
    }
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
    if (using_mpi_win) {
      MPI_Allreduce(MPI_IN_PLACE, valid.data(), static_cast<int>(reqs.size()), MPI_UNSIGNED_CHAR, MPI_BAND, shm_comm_);
    }
#endif
    // The whole allocation stays live even if some curves failed validation.
    stats_.bytes+=add_bytes;
    for (std::size_t ridx = 0; ridx < reqs.size(); ++ridx) {
      if (!valid[ridx]) continue;
      const auto& rq = reqs[ridx];
      SharedTable& st = shared_merged_[rq.slot];
      st.state = 1; st.intervals = iv; st.step = step; st.inv_step = inv_step;
      st.knots = base_ptr + rq.offset_dbl;
      stats_.tables += (L_ > 1) ? 2 : 1;
    }
  }

  bool eval_shared_merged_fast(double r, int ti, int tj, bool gate, bool deriv,
                               double* __restrict v, double* __restrict d) {
    if (mode_ == RadialTableMode::Direct || !single_cutoff() || shared_merged_.empty()) return false;
    if (!(r >= model_.min_dist && r < model_.max_dist)) return false;
    const std::size_t pair = static_cast<std::size_t>(ti) * model_.species_count + tj;
    const SharedTable& st = shared_merged_[2 * pair + static_cast<std::size_t>(gate)];
    if (st.state != 1) return false;
    const int width = total_rows(gate);
    const double x = (r - model_.min_dist) * st.inv_step;
    const std::size_t i = std::min(st.intervals - 1, static_cast<std::size_t>(x));
    const double u = x - static_cast<double>(i), w = 1.0 - u;
    const std::size_t stride = 2 * static_cast<std::size_t>(width);
    const double* __restrict a = st.knots + i * stride;
    const double* __restrict ad_ptr = a + width;
    const double* __restrict b = a + stride;
    const double* __restrict bd_ptr = b + width;
    const double av = (1.0 + 2.0 * u) * w * w;
    const double ad = st.step * u * w * w;
    const double bv = u * u * (3.0 - 2.0 * u);
    const double bd = -st.step * u * u * w;
    if (deriv) {
      const double dv = 6.0 * u * w * st.inv_step;
      const double da = w * (1.0 - 3.0 * u);
      const double db = u * (3.0 * u - 2.0);
      #pragma omp simd
      for (int j = 0; j < width; ++j) {
        const double aj = a[j], bj = b[j], adj = ad_ptr[j], bdj = bd_ptr[j];
        v[j] = av * aj + ad * adj + bv * bj + bd * bdj;
        d[j] = dv * (bj - aj) + da * adj + db * bdj;
      }
    } else {
      #pragma omp simd
      for (int j = 0; j < width; ++j) {
        v[j] = av * a[j] + ad * ad_ptr[j] + bv * b[j] + bd * bd_ptr[j];
      }
    }
    stats_.hits += (L_ > 1) ? 2 : 1;
    return true;
  }

  bool eval_shared_merged_lane8(const double r[8], int ti, const int tj[8], int cnt,
                                bool gate, bool deriv,
                                double* __restrict dst_v, double* __restrict dst_d,
                                unsigned long long* hits_out = nullptr) {
    if (mode_ == RadialTableMode::Direct || !single_cutoff() || shared_merged_.empty()) return false;
    const int width = total_rows(gate);
    if (width <= 0 || width > 128) return false;
    const double lo = model_.min_dist, hi = model_.max_dist;
    const int C = model_.species_count;
    const std::size_t stride = 2 * static_cast<std::size_t>(width);

    const double* a_ptr[8];
    double av_w[8], ad_w[8], bv_w[8], bd_w[8], dv_w[8], da_w[8], db_w[8];
    unsigned char st_kind[8]; // 0=pad, 1=table, 2=zero(>=rc)
    const std::size_t base_row = static_cast<std::size_t>(ti) * C;

    for (int p = 0; p < cnt; ++p) {
      const double rp = r[p];
      if (rp >= hi) {
        st_kind[p] = 2;
        a_ptr[p] = nullptr;
        continue;
      }
      if (!(rp >= lo)) return false;
      const std::size_t pair = base_row + static_cast<std::size_t>(tj[p]);
      const SharedTable& st = shared_merged_[2 * pair + static_cast<std::size_t>(gate)];
      if (st.state != 1) return false;
      const double x = (rp - lo) * st.inv_step;
      const std::size_t idx = std::min(st.intervals - 1, static_cast<std::size_t>(x));
      const double u = x - static_cast<double>(idx), w = 1.0 - u;
      a_ptr[p] = st.knots + idx * stride;
      av_w[p] = (1.0 + 2.0 * u) * w * w;
      ad_w[p] = st.step * u * w * w;
      bv_w[p] = u * u * (3.0 - 2.0 * u);
      bd_w[p] = -st.step * u * u * w;
      if (deriv) {
        dv_w[p] = 6.0 * u * w * st.inv_step;
        da_w[p] = w * (1.0 - 3.0 * u);
        db_w[p] = u * (3.0 * u - 2.0);
      }
      st_kind[p] = 1;
    }
    for (int p = cnt; p < 8; ++p) { st_kind[p] = 0; a_ptr[p] = nullptr; }

    auto prefetch_edge = [&](const double* ap) {
      if (!ap) return;
      const std::size_t nlines = std::min<std::size_t>((stride * 2 + 7) >> 3, 40);
      for (std::size_t c = 0; c < nlines; ++c) fast_ops::prefetch_t0(ap + c * 8);
    };
    if (cnt > 0 && st_kind[0] == 1) prefetch_edge(a_ptr[0]);

    alignas(64) double tv[8][128];
    alignas(64) double td[8][128];
    std::size_t hit_edges = 0;
    for (int p = 0; p < cnt; ++p) {
      if (p + 1 < cnt && st_kind[p + 1] == 1) prefetch_edge(a_ptr[p + 1]);
      if (st_kind[p] != 1) {
        for (int j = 0; j < width; ++j) { tv[p][j] = 0.0; if (deriv) td[p][j] = 0.0; }
        continue;
      }
      const double* __restrict a = a_ptr[p];
      const double* __restrict ad_p = a + width;
      const double* __restrict b = a + stride;
      const double* __restrict bd_p = b + width;
      const double av = av_w[p], ad = ad_w[p], bv = bv_w[p], bd = bd_w[p];
      double* __restrict vp = tv[p];
      if (deriv) {
        const double dv = dv_w[p], da = da_w[p], db = db_w[p];
        double* __restrict dp = td[p];
        #pragma omp simd
        for (int j = 0; j < width; ++j) {
          const double aj = a[j], bj = b[j], adj = ad_p[j], bdj = bd_p[j];
          vp[j] = av * aj + ad * adj + bv * bj + bd * bdj;
          dp[j] = dv * (bj - aj) + da * adj + db * bdj;
        }
      } else {
        #pragma omp simd
        for (int j = 0; j < width; ++j) {
          vp[j] = av * a[j] + ad * ad_p[j] + bv * b[j] + bd * bd_p[j];
        }
      }
      ++hit_edges;
    }
    const double* tv_rows[8] = { tv[0], tv[1], tv[2], tv[3], tv[4], tv[5], tv[6], tv[7] };
    fast_ops::transpose_8xN_to_Nx8(tv_rows, cnt, width, reinterpret_cast<double (*)[8]>(dst_v));
    if (deriv) {
      const double* td_rows[8] = { td[0], td[1], td[2], td[3], td[4], td[5], td[6], td[7] };
      fast_ops::transpose_8xN_to_Nx8(td_rows, cnt, width, reinterpret_cast<double (*)[8]>(dst_d));
    }
    const unsigned long long h = static_cast<unsigned long long>(hit_edges * ((L_ > 1) ? 2 : 1));
    if (hits_out) *hits_out += h;
    else stats_.hits += h;
    return true;
  }
  void add_shared_hits(unsigned long long hits) { stats_.hits += hits; }

  struct Table {int state=0; std::size_t intervals=0; double step=0; std::vector<double> knots;};

  Table build_table(int ti,int tj,bool gate,int shell) {
    Table table;
    if(rows(gate,shell)) build(table,ti,tj,gate,shell);
    return table;
  }

  void evaluate(double r,int ti,int tj,bool gate,int shell,bool deriv,double* __restrict v,double* __restrict d) {
    const int width=rows(gate,shell);
    if(!width)return;
    if(r>=cutoff(shell)) {
      std::fill(v,v+width,0.0); if(deriv) std::fill(d,d+width,0.0); return;
    }
    const auto pair=static_cast<std::size_t>(ti)*model_.species_count+tj;
    if(mode_!=RadialTableMode::Direct && r>=model_.min_dist) {
      auto &t=flat_tables_[4*pair+2*static_cast<int>(gate)+shell];
      if(!t.state) build(t,ti,tj,gate,shell);
      if(t.state==1) {
        const double x=(r-model_.min_dist)/t.step;
        const auto i=std::min(t.intervals-1,static_cast<std::size_t>(x));
        const double u=x-static_cast<double>(i), w=1-u;
        const auto stride=2*static_cast<std::size_t>(width);
        const double* __restrict a=t.knots.data()+i*stride;
        const double* __restrict b=a+stride;
        const double* __restrict ad_ptr=a+width;
        const double* __restrict bd_ptr=b+width;
        const double av=(1+2*u)*w*w, ad=t.step*u*w*w, bv=u*u*(3-2*u), bd=-t.step*u*u*w;
        if(deriv) {
          const double dv=6*u*w/t.step, da=w*(1-3*u), db=u*(3*u-2);
          #pragma omp simd
          for(int j=0;j<width;++j) {
            const double aj=a[j], bj=b[j], adj=ad_ptr[j], bdj=bd_ptr[j];
            v[j]=av*aj+ad*adj+bv*bj+bd*bdj;
            d[j]=dv*(bj-aj)+da*adj+db*bdj;
          }
        } else {
          #pragma omp simd
          for(int j=0;j<width;++j) {
            v[j]=av*a[j]+ad*ad_ptr[j]+bv*b[j]+bd*bd_ptr[j];
          }
        }
        ++stats_.hits; return;
      }
      if(t.state==2) ++stats_.memory_fallbacks; else ++stats_.invalid_fallbacks;
    } else if(mode_!=RadialTableMode::Direct) ++stats_.domain_fallbacks;
    if(mode_!=RadialTableMode::Direct) ++stats_.direct_fallbacks;
    direct(r,ti,tj,gate,shell,deriv,v,d);
  }

  // Merged single-cutoff Lane8 direct RBChebyshev_sss evaluation across all l=0..L-1 at once.
  // Output layout: v_out[idx * 8 + p], d_out[idx * 8 + p]
  //   gate=true:  idx = l * G_ + g      (width = L_ * G_)
  //   gate=false: idx = (l * K_ + k) * O_ + o  (width = L_ * K_ * O_)
  // The same k selects the asymmetric warp for all l. Use an independent
  // block for each l in LK, or for each distinct cutoff in K.
  int ranges_per_k() const {
    return !by_k_ ? L_ : (L_>1 && !single_cutoff() ? 2 : 1);
  }
  template<bool Deriv>
  void evaluate_block(int k,int first,const double r[8],const double slope[8],
      const double shift[8],double (*rb)[8],double (*dr)[8]) const {
    const double* rp=r;
    const double rc=first?model_.angular_max_dist:model_.max_dist;
    double clipped[8];
    if(first && !single_cutoff()) {
      // At r=rc both the value and the slope of the legacy cutoff vanish.
      for(int p=0;p<8;++p)clipped[p]=std::min(r[p],rc);
      rp=clipped;
    }
    fast_ops::eval_channel_lane8<Deriv>(asymmetric_,k,K_,rp,slope,shift,
        rc,model_.scaling,model_.radial_size,rb,dr);
  }
  template <bool Gate, bool Deriv>
  void evaluate_direct_merged_lane8(
      const double r[8], const int ti[8], const int tj[8], int cnt,
      double* __restrict v_out, double* __restrict d_out) const {
    const auto &m=model_;
    const int C=m.species_count, F=m.radial_funcs, B=m.radial_size;
    const int channels=Gate?G_:O_;
    const int width=total_rows(Gate);
    const auto &scale=(Gate && !separate_.empty())?separate_:scales_;
    const auto &weights=Gate?inner_:outer_;
    const std::size_t C2=static_cast<std::size_t>(C)*C;

    if(Gate) {
      std::fill(v_out, v_out + width * 8, 0.0);
      if(Deriv) std::fill(d_out, d_out + width * 8, 0.0);
    }

    double rb[fast_ops::kMaxFastR][8];
    double dr[fast_ops::kMaxFastR][8];
    double slope[8], shift[8];

    const int ranges=ranges_per_k();
    for(int k=0;k<K_;++k) for(int group=0;group<ranges;++group) {
      const int first=group,stop=(by_k_ && group+1==ranges)?L_:first+1;
      const std::size_t base_sc = 2 * static_cast<std::size_t>(by_k_?k:k*L_+first) * C2;
      for(int p=0;p<cnt;++p) {
        const std::size_t pair = static_cast<std::size_t>(ti[p])*C + tj[p];
        slope[p] = scale[base_sc + pair];
        shift[p] = scale[base_sc + C2 + pair];
      }
      for(int p=cnt;p<8;++p) { slope[p]=slope[0]; shift[p]=shift[0]; }

      evaluate_block<Deriv>(k,first,r,slope,shift,rb,dr);

      for(int l=first;l<stop;++l) {
        const int mu = k*L_ + l;
        double fac[8];
        if(Gate) {
          for(int p=0;p<cnt;++p) fac[p] = type_[ti[p]*F+mu]*type_[tj[p]*F+mu];
          for(int p=cnt;p<8;++p) fac[p] = 0.0;
        }
        for(int c=0;c<channels;++c) {
          const double* __restrict w = weights.data() + ((l*channels+c)*K_+k)*B;
          double acc_v[8] = {0,0,0,0,0,0,0,0};
          double acc_d[8] = {0,0,0,0,0,0,0,0};
          for(int n=0;n<B;++n) {
            const double wn = w[n];
            #pragma omp simd
            for(int p=0;p<8;++p) {
              acc_v[p] += wn * rb[n][p];
              if(Deriv) acc_d[p] += wn * dr[n][p];
            }
          }
          if(Gate) {
            const int idx = l*G_ + c;
            double* __restrict vo = v_out + idx*8;
            double* __restrict do_ = Deriv ? (d_out + idx*8) : nullptr;
            #pragma omp simd
            for(int p=0;p<8;++p) {
              vo[p] += fac[p] * acc_v[p];
              if(Deriv) do_[p] += fac[p] * acc_d[p];
            }
          } else {
            const int idx = (l*K_+k)*O_ + c;
            double* __restrict vo = v_out + idx*8;
            double* __restrict do_ = Deriv ? (d_out + idx*8) : nullptr;
            #pragma omp simd
            for(int p=0;p<8;++p) {
              vo[p] = acc_v[p];
              if(Deriv) do_[p] = acc_d[p];
            }
          }
        }
      }
    }
  }

  // A tied scaling map allows the gate and outer rows to share each block.
  void evaluate_direct_both_lane8(
      const double r[8], const int ti[8], const int tj[8], int cnt,
      double* __restrict gv_out, double* __restrict gd_out,
      double* __restrict ov_out, double* __restrict od_out) const {
    const auto &m = model_;
    const int C = m.species_count, F = m.radial_funcs, B = m.radial_size;
    const int gw = L_ * G_;
    const std::size_t C2 = static_cast<std::size_t>(C) * C;

    alignas(64) double gv_acc[64][8];
    alignas(64) double gd_acc[64][8];
    const bool use_stack_g = (gw <= 64);
    if (use_stack_g) {
      for (int idx = 0; idx < gw; ++idx) {
        #pragma omp simd
        for (int p = 0; p < 8; ++p) { gv_acc[idx][p] = 0.0; gd_acc[idx][p] = 0.0; }
      }
    } else {
      std::fill(gv_out, gv_out + gw * 8, 0.0);
      std::fill(gd_out, gd_out + gw * 8, 0.0);
    }

    alignas(64) double rb[fast_ops::kMaxFastR][8];
    alignas(64) double dr[fast_ops::kMaxFastR][8];
    alignas(64) double slope[8], shift[8];
    alignas(64) double fac_blk[fast_ops::kMaxFastF][8];

    bool same_ti = true;
    for (int p = 1; p < cnt; ++p) if (ti[p] != ti[0]) { same_ti = false; break; }
    const bool use_fac_blk = (same_ti && F <= fast_ops::kMaxFastF);
    if (use_fac_blk) {
      const double* __restrict ci_t = type_.data() + static_cast<std::size_t>(ti[0]) * F;
      const double* t_rows[8];
      for (int p = 0; p < cnt; ++p) t_rows[p] = type_.data() + static_cast<std::size_t>(tj[p]) * F;
      for (int p = cnt; p < 8; ++p) t_rows[p] = t_rows[0];
      fast_ops::load_mul_transpose_8xN_to_Nx8<false>(t_rows, ci_t, nullptr, cnt, F, fac_blk);
    }
    const bool use_packed = (!inner_k_packed_.empty() && !outer_k_packed_.empty());

    const int ranges=ranges_per_k();
    for(int k=0;k<K_;++k) for(int group=0;group<ranges;++group) {
      const int first=group,stop=(by_k_ && group+1==ranges)?L_:first+1;
      const std::size_t base_sc = 2 * static_cast<std::size_t>(by_k_?k:k*L_+first) * C2;
      if (same_ti) {
        const std::size_t row_off = base_sc + static_cast<std::size_t>(ti[0]) * C;
        for (int p = 0; p < cnt; ++p) {
          const std::size_t idx = row_off + static_cast<std::size_t>(tj[p]);
          slope[p] = scales_[idx];
          shift[p] = scales_[idx + C2];
        }
      } else {
        for (int p = 0; p < cnt; ++p) {
          const std::size_t pair = static_cast<std::size_t>(ti[p]) * C + tj[p];
          slope[p] = scales_[base_sc + pair];
          shift[p] = scales_[base_sc + C2 + pair];
        }
      }
      for (int p = cnt; p < 8; ++p) { slope[p] = slope[0]; shift[p] = shift[0]; }

      evaluate_block<true>(k,first,r,slope,shift,rb,dr);

      if (use_packed && G_ == 3 && O_ == 3 && use_fac_blk && use_stack_g) {
        // Three gate and three output rows share one pass over each radial array.
        for(int l=first;l<stop;++l) {
          const double* __restrict fp = fac_blk[k * L_ + l];
          const double* __restrict wg0 = inner_k_packed_.data() + ((k * L_ + l) * 3 + 0) * B;
          const double* __restrict wg1 = wg0 + B;
          const double* __restrict wg2 = wg0 + 2 * B;
          const double* __restrict wo0 = outer_k_packed_.data() + ((k * L_ + l) * 3 + 0) * B;
          const double* __restrict wo1 = wo0 + B;
          const double* __restrict wo2 = wo0 + 2 * B;
          const int g0 = l * 3;
          double* __restrict gv0 = gv_acc[g0 + 0], * __restrict gv1 = gv_acc[g0 + 1], * __restrict gv2 = gv_acc[g0 + 2];
          double* __restrict gd0 = gd_acc[g0 + 0], * __restrict gd1 = gd_acc[g0 + 1], * __restrict gd2 = gd_acc[g0 + 2];
          const int o0 = (l * K_ + k) * 3;
          double* __restrict ov0 = ov_out + (o0 + 0) * 8, * __restrict ov1 = ov_out + (o0 + 1) * 8, * __restrict ov2 = ov_out + (o0 + 2) * 8;
          double* __restrict od0 = od_out + (o0 + 0) * 8, * __restrict od1 = od_out + (o0 + 1) * 8, * __restrict od2 = od_out + (o0 + 2) * 8;
          if (B == 10) {
#define SUS2_MIX6_STEP(ARR, N) do { \
  const double v_ = (ARR)[(N)][p]; \
  sg0 += wg0[(N)] * v_; sg1 += wg1[(N)] * v_; sg2 += wg2[(N)] * v_; \
  so0 += wo0[(N)] * v_; so1 += wo1[(N)] * v_; so2 += wo2[(N)] * v_; \
} while (0)
            #pragma omp simd
            for (int p = 0; p < 8; ++p) {
              double sg0 = 0.0, sg1 = 0.0, sg2 = 0.0;
              double so0 = 0.0, so1 = 0.0, so2 = 0.0;
              SUS2_MIX6_STEP(rb, 0); SUS2_MIX6_STEP(rb, 1); SUS2_MIX6_STEP(rb, 2); SUS2_MIX6_STEP(rb, 3); SUS2_MIX6_STEP(rb, 4);
              SUS2_MIX6_STEP(rb, 5); SUS2_MIX6_STEP(rb, 6); SUS2_MIX6_STEP(rb, 7); SUS2_MIX6_STEP(rb, 8); SUS2_MIX6_STEP(rb, 9);
              const double f = fp[p];
              gv0[p] += f * sg0; gv1[p] += f * sg1; gv2[p] += f * sg2;
              ov0[p] = so0; ov1[p] = so1; ov2[p] = so2;
            }
            #pragma omp simd
            for (int p = 0; p < 8; ++p) {
              double sg0 = 0.0, sg1 = 0.0, sg2 = 0.0;
              double so0 = 0.0, so1 = 0.0, so2 = 0.0;
              SUS2_MIX6_STEP(dr, 0); SUS2_MIX6_STEP(dr, 1); SUS2_MIX6_STEP(dr, 2); SUS2_MIX6_STEP(dr, 3); SUS2_MIX6_STEP(dr, 4);
              SUS2_MIX6_STEP(dr, 5); SUS2_MIX6_STEP(dr, 6); SUS2_MIX6_STEP(dr, 7); SUS2_MIX6_STEP(dr, 8); SUS2_MIX6_STEP(dr, 9);
              const double f = fp[p];
              gd0[p] += f * sg0; gd1[p] += f * sg1; gd2[p] += f * sg2;
              od0[p] = so0; od1[p] = so1; od2[p] = so2;
            }
#undef SUS2_MIX6_STEP
          } else {
            #pragma omp simd
            for (int p = 0; p < 8; ++p) {
              double sg0 = 0.0, sg1 = 0.0, sg2 = 0.0;
              double so0 = 0.0, so1 = 0.0, so2 = 0.0;
              for (int n = 0; n < B; ++n) {
                const double bv = rb[n][p];
                sg0 += wg0[n] * bv; sg1 += wg1[n] * bv; sg2 += wg2[n] * bv;
                so0 += wo0[n] * bv; so1 += wo1[n] * bv; so2 += wo2[n] * bv;
              }
              const double f = fp[p];
              gv0[p] += f * sg0; gv1[p] += f * sg1; gv2[p] += f * sg2;
              ov0[p] = so0; ov1[p] = so1; ov2[p] = so2;
            }
            #pragma omp simd
            for (int p = 0; p < 8; ++p) {
              double sg0 = 0.0, sg1 = 0.0, sg2 = 0.0;
              double so0 = 0.0, so1 = 0.0, so2 = 0.0;
              for (int n = 0; n < B; ++n) {
                const double dv = dr[n][p];
                sg0 += wg0[n] * dv; sg1 += wg1[n] * dv; sg2 += wg2[n] * dv;
                so0 += wo0[n] * dv; so1 += wo1[n] * dv; so2 += wo2[n] * dv;
              }
              const double f = fp[p];
              gd0[p] += f * sg0; gd1[p] += f * sg1; gd2[p] += f * sg2;
              od0[p] = so0; od1[p] = so1; od2[p] = so2;
            }
          }
        }
        continue;
      }

      for(int l=first;l<stop;++l) {
        const int mu = k * L_ + l;
        alignas(64) double fac_loc[8];
        const double* __restrict fac = nullptr;
        if (use_fac_blk) {
          fac = fac_blk[mu];
        } else {
          if (same_ti) {
            const double c_ti0 = type_[ti[0] * F + mu];
            for (int p = 0; p < cnt; ++p) fac_loc[p] = c_ti0 * type_[tj[p] * F + mu];
          } else {
            for (int p = 0; p < cnt; ++p) fac_loc[p] = type_[ti[p] * F + mu] * type_[tj[p] * F + mu];
          }
          for (int p = cnt; p < 8; ++p) fac_loc[p] = 0.0;
          fac = fac_loc;
        }

        if (B == 8) {
          for (int g = 0; g < G_; ++g) {
            const double* __restrict w = inner_.data() + ((l * G_ + g) * K_ + k) * 8;
            const double w0=w[0],w1=w[1],w2=w[2],w3=w[3],w4=w[4],w5=w[5],w6=w[6],w7=w[7];
            const int gidx = l * G_ + g;
            double* __restrict vo = use_stack_g ? gv_acc[gidx] : (gv_out + gidx * 8);
            double* __restrict do_ = use_stack_g ? gd_acc[gidx] : (gd_out + gidx * 8);
            #pragma omp simd
            for (int p = 0; p < 8; ++p) {
              const double av = w0*rb[0][p] + w1*rb[1][p] + w2*rb[2][p] + w3*rb[3][p]
                              + w4*rb[4][p] + w5*rb[5][p] + w6*rb[6][p] + w7*rb[7][p];
              const double ad = w0*dr[0][p] + w1*dr[1][p] + w2*dr[2][p] + w3*dr[3][p]
                              + w4*dr[4][p] + w5*dr[5][p] + w6*dr[6][p] + w7*dr[7][p];
              vo[p] += fac[p] * av;
              do_[p] += fac[p] * ad;
            }
          }
          for (int o = 0; o < O_; ++o) {
            const double* __restrict w = outer_.data() + ((l * O_ + o) * K_ + k) * 8;
            const double w0=w[0],w1=w[1],w2=w[2],w3=w[3],w4=w[4],w5=w[5],w6=w[6],w7=w[7];
            const int oidx = (l * K_ + k) * O_ + o;
            double* __restrict vo = ov_out + oidx * 8;
            double* __restrict do_ = od_out + oidx * 8;
            #pragma omp simd
            for (int p = 0; p < 8; ++p) {
              vo[p] = w0*rb[0][p] + w1*rb[1][p] + w2*rb[2][p] + w3*rb[3][p]
                    + w4*rb[4][p] + w5*rb[5][p] + w6*rb[6][p] + w7*rb[7][p];
              do_[p] = w0*dr[0][p] + w1*dr[1][p] + w2*dr[2][p] + w3*dr[3][p]
                     + w4*dr[4][p] + w5*dr[5][p] + w6*dr[6][p] + w7*dr[7][p];
            }
          }
        } else if (B == 10) {
          for (int g = 0; g < G_; ++g) {
            const double* __restrict w = inner_.data() + ((l * G_ + g) * K_ + k) * 10;
            const double w0=w[0],w1=w[1],w2=w[2],w3=w[3],w4=w[4];
            const double w5=w[5],w6=w[6],w7=w[7],w8=w[8],w9=w[9];
            const int gidx = l * G_ + g;
            double* __restrict vo = use_stack_g ? gv_acc[gidx] : (gv_out + gidx * 8);
            double* __restrict do_ = use_stack_g ? gd_acc[gidx] : (gd_out + gidx * 8);
            #pragma omp simd
            for (int p = 0; p < 8; ++p) {
              const double av = w0*rb[0][p] + w1*rb[1][p] + w2*rb[2][p] + w3*rb[3][p] + w4*rb[4][p]
                              + w5*rb[5][p] + w6*rb[6][p] + w7*rb[7][p] + w8*rb[8][p] + w9*rb[9][p];
              const double ad = w0*dr[0][p] + w1*dr[1][p] + w2*dr[2][p] + w3*dr[3][p] + w4*dr[4][p]
                              + w5*dr[5][p] + w6*dr[6][p] + w7*dr[7][p] + w8*dr[8][p] + w9*dr[9][p];
              vo[p] += fac[p] * av;
              do_[p] += fac[p] * ad;
            }
          }
          for (int o = 0; o < O_; ++o) {
            const double* __restrict w = outer_.data() + ((l * O_ + o) * K_ + k) * 10;
            const double w0=w[0],w1=w[1],w2=w[2],w3=w[3],w4=w[4];
            const double w5=w[5],w6=w[6],w7=w[7],w8=w[8],w9=w[9];
            const int oidx = (l * K_ + k) * O_ + o;
            double* __restrict vo = ov_out + oidx * 8;
            double* __restrict do_ = od_out + oidx * 8;
            #pragma omp simd
            for (int p = 0; p < 8; ++p) {
              vo[p] = w0*rb[0][p] + w1*rb[1][p] + w2*rb[2][p] + w3*rb[3][p] + w4*rb[4][p]
                    + w5*rb[5][p] + w6*rb[6][p] + w7*rb[7][p] + w8*rb[8][p] + w9*rb[9][p];
              do_[p] = w0*dr[0][p] + w1*dr[1][p] + w2*dr[2][p] + w3*dr[3][p] + w4*dr[4][p]
                     + w5*dr[5][p] + w6*dr[6][p] + w7*dr[7][p] + w8*dr[8][p] + w9*dr[9][p];
            }
          }
        } else {
          for (int g = 0; g < G_; ++g) {
            const double* __restrict w = inner_.data() + ((l * G_ + g) * K_ + k) * B;
            double av[8] = {0,0,0,0,0,0,0,0}, ad[8] = {0,0,0,0,0,0,0,0};
            for (int n = 0; n < B; ++n) {
              const double wn = w[n];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) { av[p] += wn * rb[n][p]; ad[p] += wn * dr[n][p]; }
            }
            const int gidx = l * G_ + g;
            double* __restrict vo = use_stack_g ? gv_acc[gidx] : (gv_out + gidx * 8);
            double* __restrict do_ = use_stack_g ? gd_acc[gidx] : (gd_out + gidx * 8);
            #pragma omp simd
            for (int p = 0; p < 8; ++p) { vo[p] += fac[p] * av[p]; do_[p] += fac[p] * ad[p]; }
          }
          for (int o = 0; o < O_; ++o) {
            const double* __restrict w = outer_.data() + ((l * O_ + o) * K_ + k) * B;
            double av[8] = {0,0,0,0,0,0,0,0}, ad[8] = {0,0,0,0,0,0,0,0};
            for (int n = 0; n < B; ++n) {
              const double wn = w[n];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) { av[p] += wn * rb[n][p]; ad[p] += wn * dr[n][p]; }
            }
            const int oidx = (l * K_ + k) * O_ + o;
            double* __restrict vo = ov_out + oidx * 8;
            double* __restrict do_ = od_out + oidx * 8;
            #pragma omp simd
            for (int p = 0; p < 8; ++p) { vo[p] = av[p]; do_[p] = ad[p]; }
          }
        }
      }
    }
    if (use_stack_g) {
      for (int idx = 0; idx < gw; ++idx) {
        double* __restrict vo = gv_out + idx * 8;
        double* __restrict do_ = gd_out + idx * 8;
        #pragma omp simd
        for (int p = 0; p < 8; ++p) { vo[p] = gv_acc[idx][p]; do_[p] = gd_acc[idx][p]; }
      }
    }
  }

 private:
  const Model &model_;
  Radial basis_;
  const int L_,K_,G_,O_;
  std::vector<double> inner_,outer_,inner_k_packed_,outer_k_packed_,scales_,separate_,type_,rb_,dr_;
  bool by_k_;
  bool fast_cheb_sss_=false, asymmetric_=false;
  RadialTableMode mode_=RadialTableMode::Direct;
  double spacing_=0.001;
  std::size_t budget_=0;
  std::vector<Table> flat_tables_;
  std::vector<SharedTable> shared_merged_;
  std::vector<unsigned char> shared_pair_built_;
  std::vector<std::vector<double>> local_shared_tables_;
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
  MPI_Comm shm_comm_ = MPI_COMM_NULL;
  int shm_rank_ = 0, shm_size_ = 1;
  std::vector<MPI_Win> shm_wins_;
#endif
  RadialTableStats stats_;

  void direct(double r,int ti,int tj,bool gate,int shell,bool deriv,double* v,double* d) {
    const auto &m=model_;
    const int C=m.species_count, F=m.radial_funcs, B=m.radial_size, channels=gate?G_:O_;
    const auto &scale=gate && !separate_.empty()?separate_:scales_;
    const auto &weights=gate?inner_:outer_;
    const int first=shell?1:0, end=shell?L_:1;
    if(gate){std::fill(v,v+rows(true,shell),0.);if(deriv)std::fill(d,d+rows(true,shell),0.);}
    for(int k=0;k<K_;++k) for(int l=first;l<end;++l) {
      const int mu=k*L_+l;
      if(!by_k_ || l==first) {
        const int ix=2*(by_k_?k:mu)*C*C+ti*C+tj;
        basis_.eval(r,scale[ix],scale[ix+C*C],k,rb_,dr_,deriv,shell!=0);
      }
      const double factor=gate?type_[ti*F+mu]*type_[tj*F+mu]:1.;
      for(int c=0;c<channels;++c){
        const double *w=weights.data()+((l*channels+c)*K_+k)*B;
        double a=0,b=0;
        for(int n=0;n<B;++n){a+=w[n]*rb_[n];if(deriv)b+=w[n]*dr_[n];}
        if(gate){const int idx=(l-first)*G_+c;v[idx]+=factor*a;if(deriv)d[idx]+=factor*b;}
        else {const int idx=((l-first)*K_+k)*O_+c;v[idx]=a;if(deriv)d[idx]=b;}
      }
    }
  }

  void build(Table& t,int ti,int tj,bool gate,int shell) {
    const int width=rows(gate,shell);
    const double lo=model_.min_dist, hi=cutoff(shell), span=hi-lo;
    if(!(span>0.)){t.state=3;return;}
    const double intervals=std::ceil(span/spacing_);
    const auto rowbytes=2*sizeof(double)*static_cast<std::size_t>(width);
    if(!std::isfinite(intervals)||intervals<1||intervals>=static_cast<double>((budget_-stats_.bytes)/rowbytes)){
      t.state=2;return;
    }
    t.intervals=static_cast<std::size_t>(intervals); t.step=span/t.intervals;
    const auto stride=2*static_cast<std::size_t>(width);
    std::vector<double> knots, mid;
    if(t.intervals+1>knots.max_size()/stride){t.state=2;return;}
    try {
      knots.resize((t.intervals+1)*stride);
      mid.resize(stride);
    } catch(const std::bad_alloc&) { t.state=2; return; }
    for(std::size_t i=0;i<=t.intervals;++i){
      auto *b=knots.data()+i*stride;
      direct(i==t.intervals?hi:lo+i*t.step,ti,tj,gate,shell,true,b,b+width);
      if(!i)continue;
      const auto *a=b-stride;
      direct(lo+(i-0.5)*t.step,ti,tj,gate,shell,true,mid.data(),mid.data()+width);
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
