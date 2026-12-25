/* LAMMPS ownership and communication for the package-local CPU + CUDA MD engine.
   Model parsing, SH graphs, radial tables and differentiation all live in
   ML-SUS2 source units. There is no MLMTPR or training-library dependency. */
#include "pair_sus2_embedded.h"
#include "sus2_sl_kernel.h"
#if defined(LMP_KOKKOS) && __has_include("sus2_sl_kokkos_native.cpp")
#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_CUDA
#define SUS2_SL_KOKKOS_CUDA 1
#endif
#endif
#if defined(SUS2_SL_USE_CUDA) || defined(SUS2_SL_KOKKOS_CUDA)
#include "sus2_sl_cuda.h"
#include "sus2_sl_cuda_columns.h"
#endif
#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <cstdio>
#include <stdexcept>
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI) && defined(__linux__)
#include <sched.h>
#include <fstream>
#endif

using namespace LAMMPS_NS;
namespace {
const std::vector<std::string>& symbols()
{
  static const std::vector<std::string> names={
    "X","H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S","Cl","Ar",
    "K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga","Ge","As","Se","Br","Kr",
    "Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","In","Sn","Sb","Te","I","Xe",
    "Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
    "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg","Tl","Pb","Bi","Po","At","Rn","Fr","Ra",
    "Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr","Rf","Db",
    "Sg","Bh","Hs","Mt","Ds","Rg","Cn","Nh","Fl","Mc","Lv","Ts","Og"};
  return names;
}
std::vector<std::string> parse_elements(const char* input)
{
  std::vector<std::string> result;
  std::istringstream stream(input);
  std::string item;
  while (std::getline(stream,item,',')) {
    if (item.empty() || std::find(symbols().begin()+1,symbols().end(),item)==symbols().end())
      throw std::runtime_error("model_elements must be comma-separated chemical symbols in model species order");
    if (std::find(result.begin(),result.end(),item)!=result.end())
      throw std::runtime_error("model_elements contains a duplicate symbol");
    result.push_back(item);
  }
  if (result.empty() || std::string(input).back()==',')
    throw std::runtime_error("model_elements must not be empty or end with a comma");
  return result;
}
double positive_number(const char* input,const std::string& key,bool zero=false)
{
  const std::string text(input); size_t used=0;
  const double value=std::stod(text,&used);
  if (used!=text.size() || !std::isfinite(value) || (zero ? value<0 : value<=0))
    throw std::runtime_error(key+" must be finite and "+(zero?"nonnegative":"positive"));
  return value;
}

#if defined(SUS2_SL_USE_CUDA) || defined(SUS2_SL_KOKKOS_CUDA)
double vec_at(const std::vector<double>& v, int i, double fallback = 0.0) {
  return (i >= 0 && i < static_cast<int>(v.size())) ? v[i] : fallback;
}

struct CudaHostStaging {
  SUS2SL::CudaColumns columns;
  std::vector<SUS2SL::CudaWBNRow> wbn_rows;
  std::vector<SUS2SL::CudaWBNTerm> wbn_terms;
  std::vector<int> wbn_offset;
  std::vector<double> wbn_weights;
  std::vector<double> scal_coeffs, gate_scal_coeffs;
  std::vector<double> outer_rad_c, gate_rad_c, gate_fused_rad_c, static_fused_rad_c;
  std::vector<double> effect_outer_type, effect_gate_type, effect_gate_add;
  std::vector<double> gate_rank_w, outer_rank_w;
  std::vector<double> mix_inner_c, mix_outer_c;
  std::vector<double> gate_weights_flat, gate_readout;
  std::vector<double> species_coeffs, shift_coeffs, linear_coeffs;
  std::vector<int> gate_nodes, scalar_mapping;
  std::vector<std::int16_t> mu_m_to_basic;
  std::vector<SUS2SL::CudaProd> products;
  std::vector<SUS2SL::CudaContraction> gate_contr, outer_contr;
  std::vector<SUS2SL::CudaZBLConst> zbl_consts;
  std::vector<double> zbl_inner, zbl_outer;
};

bool build_cuda_model_desc(const SUS2SL::Model& m, CudaHostStaging& st,
                           SUS2SL::CudaModelDesc& d, std::string& reason) {
  const std::string outer_mode = m.text("outer_radial_mode", "legacy-plus-mixer");
  const bool adaptive=outer_mode=="adaptive-mix-basis" || outer_mode=="adaptive-coefficients";
  const bool physical_mix=outer_mode=="adaptive-mix-basis" || outer_mode=="effect-mix-basis";
  const bool pure=outer_mode=="pure-matrix";
  // Reuse the same channel-major kernel for older ranked layouts. A
  // diagonal Adaptive output has only one k per row and stays compact.
  // A rankless Static potential feeds the K*H raw primitives directly into
  // the graph. It must not be lowered to a (nonexistent) ranked contraction.
  const bool raw_static=!m.boolean("two_layer_gate_enabled") &&
      !m.boolean("outer_k_rank1_enabled") && outer_mode=="legacy-plus-mixer";
  const bool asymmetric=m.text("radial_basis_type")=="RBChebyshev_sss_asym";
  const bool promote=!physical_mix && (adaptive || pure ||
      (!raw_static && (m.angular_max_dist!=m.max_dist || asymmetric)) ||
      m.kmax>16 || m.radial_size>64 || m.radial_funcs>64 ||
      m.integer("two_layer_gate_k_rank")>8 || m.integer("outer_k_rank",1)>8);
  const bool mix_basis=physical_mix || promote;
  if (m.integer("tensor_message_lmax")!=0) {
    reason="tensor messages require the embedded CPU or Kokkos engine";
    return false;
  }
  if (outer_mode != "legacy-plus-mixer" && !adaptive && !pure && !physical_mix) {
    reason = "outer_radial_mode=" + outer_mode;
    return false;
  }
  if (outer_mode=="legacy-plus-mixer" && m.text("two_layer_gate_radial_mixing", "none") == "full") {
    reason = "legacy full radial mixing";
    return false;
  }
  if (m.boolean("joint_readout_enabled")) {
    reason = "joint_readout_enabled";
    return false;
  }
  const std::string rbt = m.text("radial_basis_type");
  int rb_type = -1;
  if (rbt == "RBChebyshev_sss") rb_type = 0;
  else if (rbt == "RBChebyshev_sss_rational") rb_type = 1;
  else if ((mix_basis || raw_static) && asymmetric) rb_type = 2;
  else {
    reason = "radial_basis_type=" + rbt;
    return false;
  }
  const std::string ctt = m.text("radial_cutoff_type", "legacy");
  int cutoff_type = -1;
  if (ctt == "legacy") cutoff_type = 0;
  else if (ctt == "polynomial") cutoff_type = 1;
  else {
    reason = "radial_cutoff_type=" + ctt;
    return false;
  }

  const int C = m.species_count;
  const int lmax = m.lmax;
  const int L = lmax + 1;
  const int H = L * L;
  const int K = m.kmax;
  const int R = m.radial_size;
  const int F = m.radial_funcs;
  const int M = m.moments;
  const int nb = static_cast<int>(m.basic.size());
  const int S = m.scalar_count;

  if (lmax < 0 || lmax > 4 || K <= 0 || R <= 0 || F <= 0 || (!mix_basis && (K>16 || R>64 || F>64))) {
    reason = "invalid CUDA dimensions or limits exceeded (lmax<=4, legacy K<=16, R<=64, F<=64)";
    return false;
  }

  const bool gated = m.boolean("two_layer_gate_enabled");
  const int gate_rank = m.integer("two_layer_gate_k_rank");
  const int outer_rank = m.boolean("outer_k_rank1_enabled") ? m.integer("outer_k_rank", 1) : 0;
  if (!mix_basis && (gate_rank > 8 || outer_rank > 8)) {
    reason = "rank > 8";
    return false;
  }
  if (!mix_basis && (gate_rank * H > 200 || outer_rank * H > 200)) {
    reason = "rank * H > 200";
    return false;
  }

  // Validate basic layout for non-mix models
  st.mu_m_to_basic.assign(static_cast<std::size_t>(F) * 9, -1);
  bool fast_basic_ready = (nb == K * H && nb <= 400);
  if (fast_basic_ready) {
    for (int b = 0; b < nb; ++b) {
      const int k = m.basic[b][0], l = m.basic[b][1], mm = m.basic[b][2];
      const int mu = k * L + l;
      if (k < 0 || k >= K || l < 0 || l >= L || mm < -l || mm > l || mu < 0 || mu >= F) {
        fast_basic_ready = false; break;
      }
      st.mu_m_to_basic[static_cast<std::size_t>(mu) * 9 + (mm + l)] = static_cast<std::int16_t>(b);
    }
    if (fast_basic_ready) {
      for (int k = 0; k < K && fast_basic_ready; ++k)
        for (int l = 0; l < L && fast_basic_ready; ++l)
          for (int jm = 0; jm < 2 * l + 1; ++jm)
            if (st.mu_m_to_basic[static_cast<std::size_t>(k * L + l) * 9 + jm] < 0)
              fast_basic_ready = false;
    }
  }
  if (!mix_basis && !fast_basic_ready) {
    reason = "non-standard alpha_index_basic layout or nb > 400";
    return false;
  }

  d = SUS2SL::CudaModelDesc{};
  if(m.wbn()){
    SUS2SL::SiteBilinear(m).pack(st.wbn_rows,st.wbn_terms,st.wbn_offset,st.wbn_weights);
    d.wbn={int(st.wbn_rows.size()),m.wbn_cross(),st.wbn_rows.data(),st.wbn_terms.data(),
           st.wbn_offset.data(),st.wbn_weights.data()};
    d.wbn_weights=st.wbn_weights.size();
    d.wbn_terms=st.wbn_terms.size();
  }
  d.species_count = C;
  d.lmax = lmax;
  d.kmax = K;
  d.radial_size = R;
  d.radial_funcs = F;
  d.moments = M;
  d.basic_count = nb;
  d.scalar_count = S;
  d.min_dist = m.min_dist;
  d.max_dist = m.max_dist;
  d.angular_max_dist = m.angular_max_dist;
  d.scaling = m.scaling;
  d.total_cutoff = m.cutoff();
  d.rb_type = rb_type;
  d.cutoff_type = cutoff_type;
  d.cutoff_p = m.integer("radial_cutoff_p", 5);
  const std::string sm = m.text("scaling_map", "LK");
  d.scaling_mode = (sm == "pair") ? 0 : (sm == "L" ? 1 : (sm == "K" ? 2 : 3));

  d.gated = gated;
  d.mix_basis = mix_basis;
  d.mix_tanh = mix_basis && m.has("effect_gate_projection");
  d.species_readout = (m.text("readout_mode") == "species");
  d.gate_readout_enabled = m.boolean("two_layer_gate_readout_enabled");
  d.zbl_enabled = m.boolean("zbl_enabled");
  d.gate_rank = gate_rank;
  d.outer_rank = outer_rank;
  d.gate_begin = m.integer("two_layer_gate_k_rank_basic_begin");
  d.outer_begin = m.integer("outer_k_rank1_basic_begin");
  d.outer_prod_begin = outer_rank ? m.integer("outer_k_rank1_product_begin") : 0;
  d.gate_prod_begin = m.integer("two_layer_gate_k_rank_product_begin", 0);
  d.gate_prod_end = gate_rank ? m.integer("two_layer_gate_k_rank_product_end", d.outer_prod_begin) : d.outer_prod_begin;
  if (!outer_rank && !gate_rank) d.gate_prod_end = static_cast<int>(m.products.size());
  d.prod_count = static_cast<int>(m.products.size());

  if (promote && (!outer_rank || (gated && !gate_rank) || (adaptive && outer_rank>K))) {
    reason="extended radial layout requires ranked primitives";
    return false;
  }
  st.columns.prepare(m,d);
  if (promote) d.mix.extended=true;
  st.scal_coeffs = m.numbers("scal_coeffs");
  st.gate_scal_coeffs = m.numbers("two_layer_gate_scaling_coeffs");
  st.species_coeffs = m.numbers("species_coeffs");
  st.shift_coeffs = m.numbers("shift_coeffs");
  st.linear_coeffs = m.numbers("moment_coeffs");
  st.scalar_mapping = m.scalar_mapping;

  st.outer_rad_c.resize(static_cast<std::size_t>(F) * R);
  for (int mu = 0; mu < F; ++mu)
    for (int q = 0; q < R; ++q)
      st.outer_rad_c[static_cast<std::size_t>(mu) * R + q] = vec_at(m.radial_coeffs, mu * (R + C) + q);

  const auto gate_radial = m.numbers("two_layer_gate_radial_coeffs");
  if (!gate_radial.empty()) {
    st.gate_rad_c.resize(static_cast<std::size_t>(F) * R);
    for (int mu = 0; mu < F; ++mu)
      for (int q = 0; q < R; ++q)
        st.gate_rad_c[static_cast<std::size_t>(mu) * R + q] = vec_at(gate_radial, mu * R + q);
  }

  const auto gate_type = m.numbers("two_layer_gate_type_coeffs");
  const auto gate_add = m.numbers("two_layer_gate_additive_coeffs");
  st.effect_outer_type.resize(static_cast<std::size_t>(C) * F);
  st.effect_gate_type.resize(static_cast<std::size_t>(C) * F);
  st.effect_gate_add.resize(static_cast<std::size_t>(C) * F);
  for (int t = 0; t < C; ++t) {
    for (int mu = 0; mu < F; ++mu) {
      const std::size_t idx = static_cast<std::size_t>(t) * F + mu;
      const double ot = vec_at(m.radial_coeffs, mu * (R + C) + R + t);
      st.effect_outer_type[idx] = ot;
      if (gate_type.empty()) st.effect_gate_type[idx] = ot;
      else st.effect_gate_type[idx] = vec_at(gate_type, t * F + mu, vec_at(gate_type, t, 1.0));
      st.effect_gate_add[idx] = vec_at(gate_add, t * F + mu, vec_at(gate_add, t, 1.0));
    }
  }

  d.gate_type_all_ones = !st.effect_gate_type.empty();
  for (double v : st.effect_gate_type) {
    if (v != 1.0) { d.gate_type_all_ones = false; break; }
  }
  d.single_species_static = (!gated && !mix_basis && C == 1 && fast_basic_ready);

  if (gated) {
    st.gate_nodes = m.integers("two_layer_gate_scalar_moment_indices");
    if (st.gate_nodes.empty()) {
      for (int q : m.integers("two_layer_gate_scalar_indices"))
        st.gate_nodes.push_back(m.scalar_mapping.at(q));
    }
    d.gate_node_count = static_cast<int>(st.gate_nodes.size());
    const auto weights = m.numbers("two_layer_gate_weights");
    if (adaptive) {
      st.gate_weights_flat=m.numbers("adaptive_radial_weights");
    } else if (d.mix_tanh) {
      st.gate_weights_flat = weights;
    } else {
      const bool body_combo = (m.text("two_layer_gate_mode") == "mu-body-linear-combo");
      const auto body = m.integers("two_layer_gate_scalar_body_orders");
      const auto body_mix = m.numbers("two_layer_gate_body_mix_weights");
      const int body_count = m.integer("two_layer_gate_body_order_max") - 1;
      const int Q = d.gate_node_count;
      st.gate_weights_flat.resize(static_cast<std::size_t>(F) * Q);
      for (int mu = 0; mu < F; ++mu) {
        for (int q = 0; q < Q; ++q) {
          st.gate_weights_flat[static_cast<std::size_t>(mu) * Q + q] = body_combo
              ? (weights.at(q) * body_mix.at(static_cast<std::size_t>(mu) * body_count + body.at(q) - 2))
              : weights.at(static_cast<std::size_t>(mu) * Q + q);
        }
      }
    }
    if (d.gate_readout_enabled) {
      st.gate_readout = m.numbers("two_layer_gate_readout_coeffs");
      if(m.boolean("two_layer_gate_readout_include_constant")) {
        if (st.gate_readout.empty()) throw std::logic_error("missing gate readout constant");
        for(int t=0;t<C;++t) st.shift_coeffs.at(t)+=
          (d.species_readout ? 1. : st.species_coeffs.at(t))*st.gate_readout.front();
        st.gate_readout.erase(st.gate_readout.begin());
      }
      if(st.gate_readout.size()!=st.gate_nodes.size()) {
        reason="inconsistent gate readout";
        return false;
      }
    }
  }

  st.products.resize(m.products.size());
  for (std::size_t i = 0; i < m.products.size(); ++i) {
    st.products[i] = {m.products[i].a, m.products[i].b, m.products[i].out, m.products[i].c};
  }

  if (mix_basis) {
    if (promote) {
      auto uses_raw=[&](int lo,int hi,const std::vector<int>& ids) {
        for(int q=lo;q<hi;++q) {
          const auto& p=st.products.at(q);
          if(p.a<nb || p.b<nb || p.out<nb) return true;
        }
        for(int j:ids) if(j<nb) return true;
        return false;
      };
      if ((gated && uses_raw(d.gate_prod_begin,d.gate_prod_end,st.gate_nodes)) ||
          uses_raw(d.outer_prod_begin,d.prod_count,st.scalar_mapping)) {
        reason="legacy graph consumes pre-contraction primitives";
        return false;
      }
      if(gated) SUS2SL::CudaColumns::fuse(st.mix_inner_c,
          st.gate_rad_c.empty()?st.outer_rad_c:st.gate_rad_c,
          m.numbers("two_layer_gate_k_rank_weights"),L,gate_rank,K,R);
      if (d.mix.diagonal) {
        st.mix_outer_c.resize(std::size_t(L)*outer_rank*R);
        for(int l=0;l<L;++l) for(int o=0;o<outer_rank;++o) for(int n=0;n<R;++n)
          st.mix_outer_c[(l*outer_rank+o)*R+n]=st.outer_rad_c[(o*L+l)*R+n];
      } else if (pure)
        st.mix_outer_c=m.numbers("two_layer_gate_radial_mixing_coeffs");
      else SUS2SL::CudaColumns::fuse(st.mix_outer_c,st.outer_rad_c,
          m.numbers("outer_k_rank1_weights"),L,outer_rank,K,R);
    } else {
      st.mix_inner_c=m.numbers("effect_inner_mix_coeffs");
      st.mix_outer_c=m.numbers("two_layer_gate_radial_mixing_coeffs");
    }
    if(d.mix.extended){
      if(gated) SUS2SL::CudaColumns::pack(st.mix_inner_c,L*gate_rank,K*R);
      SUS2SL::CudaColumns::pack(st.mix_outer_c,L*outer_rank,(d.mix.diagonal?1:K)*R);
    }
    d.rank_fused_gate = true;
    d.rank_fused_outer = true;
  } else {
    const auto gate_rank_weights = m.numbers("two_layer_gate_k_rank_weights");
    const auto outer_rank_weights = m.numbers("outer_k_rank1_weights");

    // Contraction rows (for non-fused fallback)
    for (int gate_i = 0; gate_i < 2; ++gate_i) {
      const int rank = gate_i ? gate_rank : outer_rank;
      const int begin = gate_i ? d.gate_begin : d.outer_begin;
      const auto& w = gate_i ? gate_rank_weights : outer_rank_weights;
      auto& out = gate_i ? st.gate_contr : st.outer_contr;
      for (int a = 0; a < rank; ++a) {
        for (int b = 0; b < nb; ++b) {
          const int k = m.basic[b][0], l = m.basic[b][1], mm = m.basic[b][2];
          out.push_back({b, begin + rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * (2 * l + 1) + mm + l,
                         vec_at(w, (l * rank + a) * K + k, 1.0)});
        }
      }
    }

    // Exact rank-contraction fusion detection (identical to Kernel constructor)
    if (gated && gate_rank > 0 && gate_rank <= 8 && d.gate_begin >= nb && d.gate_begin + gate_rank * H <= M) {
      bool ok = true;
      for (int q = d.gate_prod_begin; q < d.gate_prod_end && ok; ++q) {
        if (m.products[q].a < nb || m.products[q].b < nb || m.products[q].out < nb) ok = false;
      }
      for (int idx : st.gate_nodes) if (idx < nb) { ok = false; break; }
      if (ok) {
        d.rank_fused_gate = true;
        st.gate_rank_w.resize(static_cast<std::size_t>(L) * gate_rank * K);
        for (int l = 0; l < L; ++l)
          for (int a = 0; a < gate_rank; ++a)
            for (int k = 0; k < K; ++k)
              st.gate_rank_w[(l * gate_rank + a) * K + k] = vec_at(gate_rank_weights, (l * gate_rank + a) * K + k, 1.0);
        if (d.gate_type_all_ones && d.scaling_mode == 0) {
          const double* gc = !st.gate_rad_c.empty() ? st.gate_rad_c.data() : st.outer_rad_c.data();
          st.gate_fused_rad_c.assign(static_cast<std::size_t>(L) * gate_rank * R, 0.0);
          for (int l = 0; l < L; ++l)
            for (int a = 0; a < gate_rank; ++a)
              for (int k = 0; k < K; ++k) {
                const double w = st.gate_rank_w[(l * gate_rank + a) * K + k];
                const double* cr = gc + static_cast<std::size_t>(k * L + l) * R;
                double* dst = st.gate_fused_rad_c.data() + static_cast<std::size_t>(l * gate_rank + a) * R;
                for (int q = 0; q < R; ++q) dst[q] += w * cr[q];
              }
        }
      }
    }

    if (outer_rank > 0 && outer_rank <= 8 && d.outer_begin >= nb && d.outer_begin + outer_rank * H <= M) {
      bool ok = true;
      for (int q = d.outer_prod_begin; q < d.prod_count && ok; ++q) {
        if (m.products[q].a < nb || m.products[q].b < nb || m.products[q].out < nb) ok = false;
      }
      for (int idx : m.scalar_mapping) if (idx < nb) { ok = false; break; }
      if (ok) {
        d.rank_fused_outer = true;
        st.outer_rank_w.resize(static_cast<std::size_t>(L) * outer_rank * K);
        for (int l = 0; l < L; ++l)
          for (int a = 0; a < outer_rank; ++a)
            for (int k = 0; k < K; ++k)
              st.outer_rank_w[(l * outer_rank + a) * K + k] = vec_at(outer_rank_weights, (l * outer_rank + a) * K + k, 1.0);
        if (d.single_species_static) {
          st.static_fused_rad_c.resize(static_cast<std::size_t>(K) * L * outer_rank * R);
          for (int k = 0; k < K; ++k) {
            for (int l = 0; l < L; ++l) {
              const int mu = k * L + l;
              const double c0s0 = st.effect_outer_type[mu] * st.effect_outer_type[mu];
              const double* cr = st.outer_rad_c.data() + static_cast<std::size_t>(mu) * R;
              for (int a = 0; a < outer_rank; ++a) {
                const double w = c0s0 * st.outer_rank_w[(l * outer_rank + a) * K + k];
                double* dst = st.static_fused_rad_c.data() + static_cast<std::size_t>((k * L + l) * outer_rank + a) * R;
                for (int q = 0; q < R; ++q) dst[q] = w * cr[q];
              }
            }
          }
        }
      }
    }
  }

  if (d.zbl_enabled) {
    const auto md = m.zbl();
    const int P = C * C;
    std::vector<SUS2SLZBLPairConstants> zc(P);
    sus2_sl_zbl::FillPairConstants(C, md.z.data(), zc.data());
    m.zbl_cutoffs(md, st.zbl_inner, st.zbl_outer);
    st.zbl_consts.resize(P);
    for (int p = 0; p < P; ++p) st.zbl_consts[p] = {zc[p].screening_inv, zc[p].prefactor};
  }

  d.scal_coeffs = st.scal_coeffs.empty() ? nullptr : st.scal_coeffs.data();
  d.scal_size = static_cast<int>(st.scal_coeffs.size());
  d.gate_scal_coeffs = st.gate_scal_coeffs.empty() ? nullptr : st.gate_scal_coeffs.data();
  d.gate_scal_size = static_cast<int>(st.gate_scal_coeffs.size());
  d.outer_rad_c = st.outer_rad_c.data();
  d.gate_rad_c = st.gate_rad_c.empty() ? nullptr : st.gate_rad_c.data();
  d.gate_fused_rad_c = st.gate_fused_rad_c.empty() ? nullptr : st.gate_fused_rad_c.data();
  d.static_fused_rad_c = st.static_fused_rad_c.empty() ? nullptr : st.static_fused_rad_c.data();
  d.effect_outer_type = st.effect_outer_type.data();
  d.effect_gate_type = st.effect_gate_type.data();
  d.effect_gate_add = st.effect_gate_add.data();
  d.gate_rank_w = st.gate_rank_w.empty() ? nullptr : st.gate_rank_w.data();
  d.outer_rank_w = st.outer_rank_w.empty() ? nullptr : st.outer_rank_w.data();
  d.mix_inner_c = st.mix_inner_c.empty() ? nullptr : st.mix_inner_c.data();
  d.mix_outer_c = st.mix_outer_c.empty() ? nullptr : st.mix_outer_c.data();
  d.gate_weights_flat = st.gate_weights_flat.empty() ? nullptr : st.gate_weights_flat.data();
  d.gate_nodes = st.gate_nodes.empty() ? nullptr : st.gate_nodes.data();
  d.gate_readout = st.gate_readout.empty() ? nullptr : st.gate_readout.data();
  d.species_coeffs = st.species_coeffs.data();
  d.shift_coeffs = st.shift_coeffs.data();
  d.linear_coeffs = st.linear_coeffs.data();
  d.scalar_mapping = st.scalar_mapping.data();
  d.mu_m_to_basic = st.mu_m_to_basic.data();
  d.products = st.products.empty() ? nullptr : st.products.data();
  d.gate_contr = st.gate_contr.empty() ? nullptr : st.gate_contr.data();
  d.gate_contr_count = static_cast<int>(st.gate_contr.size());
  d.outer_contr = st.outer_contr.empty() ? nullptr : st.outer_contr.data();
  d.outer_contr_count = static_cast<int>(st.outer_contr.size());
  d.zbl_consts = st.zbl_consts.empty() ? nullptr : st.zbl_consts.data();
  d.zbl_inner = st.zbl_inner.empty() ? nullptr : st.zbl_inner.data();
  d.zbl_outer = st.zbl_outer.empty() ? nullptr : st.zbl_outer.data();
  return true;
}
#endif
}

#ifdef SUS2_SL_KOKKOS_CUDA
SUS2SL::CudaContext* SUS2SL::cuda_create_for_kokkos(const SUS2SL::Model& model,
                                                     int device, int& width)
{
  CudaHostStaging staging;
  SUS2SL::CudaModelDesc desc;
  std::string why;
  if (!build_cuda_model_desc(model, staging, desc, why))
    throw std::runtime_error("Kokkos native CUDA: "+why);
  if (desc.gated && desc.mix.comm <= 0)
    throw std::runtime_error("Invalid native CUDA communication layout");
  char error[512] = {}, info[256] = {};
  auto* ctx=SUS2SL::cuda_create(desc,device,error,sizeof(error),info,sizeof(info));
  if (!ctx) throw std::runtime_error(error);
  width=desc.gated ? desc.mix.comm : 0;
  return ctx;
}
#endif

struct PairSUS2Embedded::Embedded {
  std::unique_ptr<SUS2SL::Kernel> kernel;
  std::vector<int> types;
  std::vector<SUS2SL::Edge> edges;
  std::vector<int> active_species_flags;
  std::vector<unsigned char> pair_seen;
  bool shared_tables_primed = false;
  bool virial_reported = false;
#ifdef SUS2_SL_USE_CUDA
  SUS2SL::CudaContext* cuda_ctx = nullptr;
  std::string cuda_info;
  std::string cuda_mode_tag;
  bool cuda_csr_valid = false;
  int cuda_csr_nlocal = -1;
  int cuda_csr_nall = -1;
  bigint cuda_csr_ncalls = -1;
  bool cuda_ghost_valid = false;
  double* cuda_h_gate = nullptr;
  double* cuda_h_gate_adj = nullptr;
  std::vector<int> csr_counts;
  std::vector<int> tag_to_local;
  std::vector<int> ghost_src;
#endif
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
  MPI_Comm shm_comm = MPI_COMM_NULL;
#endif
  ~Embedded() {
#ifdef SUS2_SL_USE_CUDA
    if (cuda_ctx) {
      SUS2SL::cuda_destroy(cuda_ctx);
      cuda_ctx = nullptr;
    }
#endif
    kernel.reset();
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
    if (shm_comm != MPI_COMM_NULL) {
      int finalized = 0;
      MPI_Finalized(&finalized);
      if (!finalized) MPI_Comm_free(&shm_comm);
      shm_comm = MPI_COMM_NULL;
    }
#endif
  }
};
PairSUS2Embedded::PairSUS2Embedded(LAMMPS* lmp) : Pair(lmp),embedded_(new Embedded)
{
  single_enable=0; restartinfo=0; one_coeff=1; manybody_flag=1;
  centroidstressflag=CENTROID_AVAIL;
  no_virial_fdotr_compute=1;
}
PairSUS2Embedded::~PairSUS2Embedded()
{
  if (copymode) return;
  if (allocated) { memory->destroy(setflag); memory->destroy(cutsq); }
}
void PairSUS2Embedded::allocate()
{
  allocated=1; const int n=atom->ntypes;
  memory->create(setflag,n+1,n+1,"sus2/embedded:setflag");
  memory->create(cutsq,n+1,n+1,"sus2/embedded:cutsq");
  for(int i=1;i<=n;++i) for(int j=1;j<=n;++j) setflag[i][j]=0;
}
void PairSUS2Embedded::settings(int narg,char** arg)
{
  if (embedded_->kernel) error->all(FLERR,"Set sus2/embedded options before pair_coeff");
  try {
    // Historical input convention: the optional first argument is the model
    // filename. Without it, retain the model-in-pair_coeff form.
    int first=0;
    if(narg%2!=0) {
      const std::string token(arg[0]);
      if(token=="model_elements" || token=="radial_mode" || token=="tabstep" ||
         token=="table_max_mb" || token=="profile_every" || token=="device")
        throw std::runtime_error("sus2/embedded options require key/value pairs");
      model_file_=token;
      first=1;
    }
    for(int i=first;i<narg;i+=2) {
      if(i+1>=narg) throw std::runtime_error("sus2/embedded options require key/value pairs");
      const std::string key(arg[i]);
      if(key=="model_elements") model_elements_=parse_elements(arg[i+1]);
      else if(key=="device") {
        device_=arg[i+1];
        device_explicit_=true;
        if(device_!="cpu" && device_!="cuda" && device_!="auto")
          throw std::runtime_error("device must be cpu, cuda or auto");
      } else if(key=="radial_mode") {
        radial_mode_=arg[i+1];
        if(radial_mode_!="direct" && radial_mode_!="table" && radial_mode_!="auto")
          throw std::runtime_error("radial_mode must be auto, direct or table");
      } else if(key=="tabstep") tabstep_=positive_number(arg[i+1],key);
      else if(key=="table_max_mb") {
        if(std::strcmp(arg[i+1],"auto")==0) {
          table_max_bytes_=std::numeric_limits<std::size_t>::max();
          continue;
        }
        const double mb=positive_number(arg[i+1],key,true);
        if(mb>=static_cast<double>(std::numeric_limits<std::size_t>::max())/(1024*1024))
          throw std::runtime_error("table_max_mb exceeds addressable memory");
        table_max_bytes_=static_cast<std::size_t>(mb*1024*1024);
      } else if(key=="profile_every") {
        const double count=positive_number(arg[i+1],key,true);
        if(count>std::numeric_limits<int>::max() || std::floor(count)!=count)
          throw std::runtime_error("profile_every must be a nonnegative integer");
        profile_every_=static_cast<int>(count);
      } else throw std::runtime_error("Unknown sus2/embedded option: "+key);
    }
  } catch(const std::exception& e) { error->all(FLERR,"{}",e.what()); }
}
void PairSUS2Embedded::coeff(int narg,char** arg)
{
  if(narg<2 || std::strcmp(arg[0],"*") || std::strcmp(arg[1],"*") ||
     (narg!=2 && narg!=3 && narg!=atom->ntypes+3))
    error->all(FLERR,"Expected pair_coeff * * [model.sus2 [symbol1 ... symbolN]] for sus2/embedded");
  try {
    if(narg==2 && model_file_.empty())
      throw std::runtime_error("Specify the model filename in pair_style or pair_coeff");
    if(narg>=3 && !model_file_.empty())
      throw std::runtime_error("Specify the model filename only once, in pair_style or pair_coeff");
    const bool numbered_types=narg<=3;
    SUS2SL::Model model; model.load(narg==2?model_file_:arg[2]);
    std::vector<std::string> metadata;
    const auto atomic_numbers=model.zbl().z;
    if(!atomic_numbers.empty()) {
      if(static_cast<int>(atomic_numbers.size())!=model.species_count)
        throw std::runtime_error("ZBL element metadata does not match species count");
      for(int z:atomic_numbers) {
        if(z<1 || z>=static_cast<int>(symbols().size()))
          throw std::runtime_error("Invalid atomic number in ZBL metadata");
        metadata.push_back(symbols()[z]);
      }
    }
    if(!model_elements_.empty() && static_cast<int>(model_elements_.size())!=model.species_count)
      throw std::runtime_error("model_elements length does not match model species count");
    if(!metadata.empty() && !model_elements_.empty() && metadata!=model_elements_)
      throw std::runtime_error("model_elements disagrees with ZBL atomic-number metadata");
    const auto& elements=model_elements_.empty()?metadata:model_elements_;
    if(!numbered_types && static_cast<int>(elements.size())!=model.species_count)
      throw std::runtime_error("Specify pair_style sus2/embedded model_elements H,O,... in model species order");
    std::vector<int> mapping(atom->ntypes+1,-1);
    if(numbered_types) {
      if(atom->ntypes>model.species_count)
        throw std::runtime_error("LAMMPS atom type count exceeds model species count for numbered mapping");
      for(int i=1;i<=atom->ntypes;++i) mapping[i]=i-1;
    } else {
      for(int i=1;i<=atom->ntypes;++i) {
        const auto found=std::find(elements.begin(),elements.end(),arg[i+2]);
        if(found==elements.end())
          throw std::runtime_error("Unmapped pair_coeff symbol: "+std::string(arg[i+2])+"; NULL/hybrid mappings are not supported");
        mapping[i]=static_cast<int>(found-elements.begin());
      }
    }
    std::unique_ptr<SUS2SL::Kernel> kernel(new SUS2SL::Kernel(model));
    kernel->configure_species({});
    const auto mode=radial_mode_=="direct"?SUS2SL::RadialTableMode::Direct:
      (radial_mode_=="table"?SUS2SL::RadialTableMode::Table:SUS2SL::RadialTableMode::Auto);
    kernel->configure_radial(mode,tabstep_,table_max_bytes_);
    kernel->configure_profile(profile_every_!=0);
    cutoff_=kernel->cutoff();
    comm_forward=comm_reverse=kernel->communication_width();

    // Resolve requested device (explicit option > SUS2_SL_DEVICE env var > default cpu)
    std::string effective_device = device_;
    if (!device_explicit_) {
      if (const char* env_dev = std::getenv("SUS2_SL_DEVICE")) {
        effective_device = env_dev;
        if (effective_device != "cpu" && effective_device != "cuda" && effective_device != "auto")
          throw std::runtime_error("SUS2_SL_DEVICE must be cpu, cuda or auto");
      }
    }

#ifdef SUS2_SL_USE_CUDA
    if (embedded_->cuda_ctx) {
      SUS2SL::cuda_destroy(embedded_->cuda_ctx);
      embedded_->cuda_ctx = nullptr;
    }
    embedded_->cuda_csr_valid = false;
    embedded_->cuda_ghost_valid = false;

#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
    const int backend_id=effective_device=="auto"?2:(effective_device=="cuda"?1:0);
    const int selection[2]={backend_id,-backend_id};
    int observed[2]={};
    MPI_Allreduce(selection,observed,2,MPI_INT,MPI_MIN,world);
    if (observed[0]!=-observed[1])throw std::runtime_error("Select the same device mode on all ranks");
#endif
    if (effective_device == "cuda" || effective_device == "auto") {
      int ndev = SUS2SL::cuda_device_count();
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
      // Every rank must use the same backend. Adaptive CPU and CUDA may
      // send different message widths, even for exactly the same model.
      int available=0;
      MPI_Allreduce(&ndev,&available,1,MPI_INT,MPI_MIN,world);
      ndev=available;
#endif
      if (ndev <= 0) {
        if (effective_device == "cuda")
          throw std::runtime_error("device cuda requested but at least one rank has no visible CUDA GPU");
        if (comm->me==0)
          utils::logmesg(lmp,"SUS2 embedded CUDA: no GPU on one or more ranks, selecting CPU for all ranks.\n");
      } else {
        CudaHostStaging staging;
        SUS2SL::CudaModelDesc desc;
        std::string fallback_reason;
        if (!build_cuda_model_desc(model, staging, desc, fallback_reason)) {
          if (effective_device == "cuda")
            throw std::runtime_error("device cuda cannot evaluate this model: "+fallback_reason);
          if (comm->me == 0) {
            utils::logmesg(lmp, "SUS2 embedded CUDA: model uses unsupported feature ({}); falling back to CPU kernel.\n",
                           fallback_reason);
          }
        } else {
          int local_rank = comm->me;
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
          MPI_Comm node_comm = MPI_COMM_NULL;
          MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
          if (node_comm != MPI_COMM_NULL) {
            MPI_Comm_rank(node_comm, &local_rank);
            MPI_Comm_free(&node_comm);
          }
#else
          if (const char* lr = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK")) local_rank = std::atoi(lr);
          else if (const char* lr2 = std::getenv("MPI_LOCALRANKID")) local_rank = std::atoi(lr2);
#endif
          if (const char* env_id = std::getenv("SUS2_SL_CUDA_DEVICE")) {
            char* end=nullptr;
            const long device=std::strtol(env_id,&end,10);
            if (end==env_id || *end || device<0 || device>std::numeric_limits<int>::max())
              throw std::runtime_error("SUS2_SL_CUDA_DEVICE must be a non-negative integer");
            local_rank=static_cast<int>(device);
          }
          char err_buf[512] = {0};
          char info_buf[256] = {0};
          SUS2SL::CudaContext* ctx = SUS2SL::cuda_create(desc, local_rank, err_buf, sizeof(err_buf), info_buf, sizeof(info_buf));
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
          int active=ctx?1:0,all_active=0;
          MPI_Allreduce(&active,&all_active,1,MPI_INT,MPI_MIN,world);
          if (!all_active && ctx) {
            SUS2SL::cuda_destroy(ctx);
            ctx=nullptr;
            std::snprintf(err_buf,sizeof(err_buf),"another rank could not initialize CUDA");
          }
#endif
          if (!ctx) {
            if (effective_device == "cuda")
              throw std::runtime_error(std::string("CUDA initialization failed: ") + err_buf);
            if (comm->me == 0)
              utils::logmesg(lmp, "SUS2 embedded CUDA: auto init failed ({}); falling back to CPU kernel.\n", err_buf);
          } else {
            embedded_->cuda_ctx = ctx;
            embedded_->cuda_info = info_buf;
            comm_forward=comm_reverse=desc.gated ? desc.mix.comm : 0;
            embedded_->cuda_mode_tag = desc.mix.j ? (desc.mix.adaptive ? "directional-adaptive" : "directional-effect")
                                     : desc.mix.diagonal ? "adaptive-coefficients"
                                     : desc.mix.adaptive ? "adaptive-mix-basis"
                                     : desc.mix_basis && !desc.gated ? "static-ranked"
                                     : desc.mix_basis ? "effect-mix-basis"
                                     : (desc.gated ? "two-layer-effect" : "static-sh");
            // Keep CPU kernel in Direct mode so no unnecessary CPU radial tables are built.
            kernel->configure_radial(SUS2SL::RadialTableMode::Direct, tabstep_, table_max_bytes_);
          }
        }
      }
    }
#else
    if (effective_device == "cuda")
      throw std::runtime_error("device cuda requested, but this LAMMPS binary was compiled without SUS2_SL_USE_CUDA");
#endif

    type_map_=std::move(mapping); embedded_->kernel=std::move(kernel);
    embedded_->active_species_flags.clear(); embedded_->shared_tables_primed=false; radial_reported_=false;
    profile_calls_=0; profile_seconds_.fill(0); profile_outer_seconds_.fill(0); profile_radial_previous_.fill(0);
    if(!allocated) allocate();
    for(int i=1;i<=atom->ntypes;++i) for(int j=1;j<=atom->ntypes;++j) setflag[i][j]=1;
  } catch(const std::exception& e) { error->one(FLERR,"Embedded SUS2 model: {}",e.what()); }
}
const SUS2SL::Model& PairSUS2Embedded::model_data() const
{
  return embedded_->kernel->model();
}
void PairSUS2Embedded::validate_configuration()
{
  if(std::strcmp(update->unit_style,"metal")) error->all(FLERR,"sus2/embedded requires units metal");
  if(force->newton_pair!=1) error->all(FLERR,"sus2/embedded requires newton pair on");
  if(!embedded_->kernel) error->all(FLERR,"sus2/embedded requires pair_coeff");
  if(force->pair_style && std::strncmp(force->pair_style,"hybrid",6)==0)
    error->all(FLERR,"sus2/embedded does not support hybrid pair styles");
  if(neighbor->includegroup || neighbor->nex_type || neighbor->nex_group || neighbor->nex_mol)
    error->all(FLERR,"sus2/embedded requires complete neighborhoods; neigh_modify include/exclude is not supported");
  if(atom->molecular) for(int k=1;k<=3;++k) if(force->special_lj[k]!=1.0)
    error->all(FLERR,"sus2/embedded requires special_bonds lj 1 1 1 for molecular atom styles");
}
void PairSUS2Embedded::init_style()
{
  validate_configuration();
  neighbor->add_request(this,NeighConst::REQ_FULL);
#ifdef SUS2_SL_USE_CUDA
  embedded_->cuda_csr_valid = false;
  embedded_->cuda_ghost_valid = false;
  if (embedded_->cuda_ctx) return;
#endif
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
  if (embedded_->shm_comm == MPI_COMM_NULL) {
    MPI_Comm node_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    if (node_comm != MPI_COMM_NULL) {
      int nrank = 0;
      MPI_Comm_rank(node_comm, &nrank);
      int socket_id = 0;
#ifdef __linux__
      int cpu = sched_getcpu();
      if (cpu >= 0) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
        int pkg = -1;
        if (f >> pkg && pkg >= 0) socket_id = pkg;
      }
#endif
      MPI_Comm_split(node_comm, socket_id, nrank, &embedded_->shm_comm);
      MPI_Comm_free(&node_comm);
    }
  }
  if (embedded_->shm_comm != MPI_COMM_NULL) {
    embedded_->kernel->configure_shared_comm(&embedded_->shm_comm);
  }
#endif
  try {update_table_species();}
  catch(const std::exception& e) {error->one(FLERR,"Embedded SUS2 species selection: {}",e.what());}
}
void PairSUS2Embedded::update_table_species()
{
  if(radial_mode_=="direct")return;
  const int count=embedded_->kernel->species_count();
  std::vector<int> flags(count,0);
  for(int i=0;i<atom->nlocal;++i) {
    const int type=atom->type[i];
    if(type<=0||type>=static_cast<int>(type_map_.size()))
      throw std::runtime_error("Atom type is outside the configured SUS2 mapping");
    flags[type_map_[type]]=1;
  }
  MPI_Allreduce(MPI_IN_PLACE,flags.data(),count,MPI_INT,MPI_MAX,world);
  if(flags==embedded_->active_species_flags)return;
  std::vector<int> species;
  for(int t=0;t<count;++t)if(flags[t])species.push_back(t);
  embedded_->kernel->configure_species(species);
  embedded_->active_species_flags=std::move(flags);
  // A species update may preserve rank-local tables in the mix backend.
  // Keep the shared window primed until the next pair_coeff.
  radial_reported_=false;
  profile_calls_=0;profile_seconds_.fill(0);profile_outer_seconds_.fill(0);
  profile_radial_previous_.fill(0);
  if(comm->me==0) {
    const std::size_t active=species.size(),total=static_cast<std::size_t>(count);
    utils::logmesg(lmp,"SUS2 radial table species: active={}/{} pairs={}/{} allocation={}\n",
      active,total,active*active,total*total,
      table_max_bytes_==std::numeric_limits<std::size_t>::max()?"adaptive":"explicit-cap");
  }
}
double PairSUS2Embedded::init_one(int i,int j)
{
  if(!setflag[i][j]) error->all(FLERR,"All sus2/embedded pair coefficients must be set");
  return cutoff_;
}
void PairSUS2Embedded::compute(int eflag,int vflag)
{
  ev_init(eflag,vflag);
  const bool site_virial=vflag_atom || cvflag_atom;
  try {
    double stamp=profile_every_?MPI_Wtime():0.;
    const auto stage=[&](int index) {
      if(profile_every_) { const double now=MPI_Wtime(); profile_seconds_[index]+=now-stamp; stamp=now; }
    };
    const int nlocal=atom->nlocal, nall=nlocal+atom->nghost;
    if(list->inum!=nlocal)
      throw std::runtime_error("sus2/embedded requires a full neighbor list for every owned atom");

    if(model.wbn() && effective_device!="cpu")
      throw std::runtime_error("WBN and WBN-Cross require CPU sus2/embedded");
#ifdef SUS2_SL_USE_CUDA
    if (embedded_->cuda_ctx) {
      if(site_virial)
        error->all(FLERR,"sus2/embedded native CUDA does not implement site virials; use device cpu for stress/atom or centroid/stress/atom");
      SUS2SL::CudaContext* ctx = embedded_->cuda_ctx;
      char err_buf[512] = {0};
      const int nghost = atom->nghost;
      const bool rebuild_csr = (!embedded_->cuda_csr_valid || neighbor->ago == 0 ||
                                nlocal != embedded_->cuda_csr_nlocal || nall != embedded_->cuda_csr_nall ||
                                neighbor->ncalls != embedded_->cuda_csr_ncalls);
      std::size_t raw_edges = 0;
      if (rebuild_csr) {
        const int* ilist = list->ilist;
        const int* numneigh = list->numneigh;
        for (int ii = 0; ii < list->inum; ++ii) raw_edges += static_cast<std::size_t>(numneigh[ilist[ii]]);
      }

      double* h_x = nullptr;
      int* h_type = nullptr;
      int* h_row_ptr = nullptr;
      int* h_col_idx = nullptr;
      if (!SUS2SL::cuda_prepare_step(ctx, nlocal, nall, rebuild_csr, raw_edges,
                                     &h_x, &h_type, &h_row_ptr, &h_col_idx,
                                     err_buf, sizeof(err_buf))) {
        throw std::runtime_error(err_buf);
      }

      // Pack coordinates into pinned host buffer
      if (nall > 0) {
        if (nall == 1 || atom->x[1] == atom->x[0] + 3) {
          std::memcpy(h_x, atom->x[0], static_cast<std::size_t>(nall) * 3 * sizeof(double));
        } else {
          for (int i = 0; i < nall; ++i) {
            h_x[3 * i + 0] = atom->x[i][0];
            h_x[3 * i + 1] = atom->x[i][1];
            h_x[3 * i + 2] = atom->x[i][2];
          }
        }
        const int C = embedded_->kernel->species_count();
        const int tmap_sz = static_cast<int>(type_map_.size());
        const int* ltype = atom->type;
        const int* tmap = type_map_.data();
        for (int i = 0; i < nall; ++i) {
          const int lt = ltype[i];
          if (lt <= 0 || lt >= tmap_sz)
            throw std::runtime_error("Atom type is outside the configured SUS2 mapping");
          const int mt = tmap[lt];
          if (mt < 0 || mt >= C)
            throw std::runtime_error("SUS2 embedded: atom species index out of range");
          h_type[i] = mt;
        }
      }

      if (rebuild_csr) {
        const int* ilist = list->ilist;
        const int* numneigh = list->numneigh;
        int* const* firstneigh = list->firstneigh;
        auto& counts = embedded_->csr_counts;
        counts.assign(nlocal, 0);
        for (int ii = 0; ii < list->inum; ++ii) {
          const int i = ilist[ii];
          counts[i] = numneigh[i];
        }
        int offset = 0;
        h_row_ptr[0] = 0;
        for (int i = 0; i < nlocal; ++i) {
          offset += counts[i];
          h_row_ptr[i + 1] = offset;
        }
        for (int ii = 0; ii < list->inum; ++ii) {
          const int i = ilist[ii];
          const int jnum = numneigh[i];
          const int* jlist = firstneigh[i];
          int* dst = h_col_idx + h_row_ptr[i];
          for (int jj = 0; jj < jnum; ++jj) dst[jj] = jlist[jj] & NEIGHMASK;
        }
        embedded_->cuda_csr_valid = true;
        embedded_->cuda_csr_nlocal = nlocal;
        embedded_->cuda_csr_nall = nall;
        embedded_->cuda_csr_ncalls = neighbor->ncalls;

        // Build exact 1-rank periodic ghost -> local owner map on GPU (zero mid-step PCIe sync!)
        bool ghost_ok = false;
        if (comm->nprocs == 1) {
          if (nghost == 0) {
            ghost_ok = true;
          } else if (atom->tag_enable && atom->tag != nullptr) {
            tagint max_tag = 0;
            bool tags_valid = true;
            const tagint tag_lim = static_cast<tagint>(4) * nlocal + 1024;
            for (int i = 0; i < nlocal; ++i) {
              const tagint t = atom->tag[i];
              if (t < 1 || t > tag_lim) { tags_valid = false; break; }
              if (t > max_tag) max_tag = t;
            }
            if (tags_valid && max_tag >= 1) {
              auto& t2l = embedded_->tag_to_local;
              t2l.assign(static_cast<std::size_t>(max_tag) + 1, -1);
              for (int i = 0; i < nlocal; ++i) {
                const std::size_t t = static_cast<std::size_t>(atom->tag[i]);
                if (t2l[t] != -1) { tags_valid = false; break; }
                t2l[t] = i;
              }
              if (tags_valid) {
                auto& gsrc = embedded_->ghost_src;
                gsrc.resize(nghost);
                ghost_ok = true;
                for (int g = 0; g < nghost; ++g) {
                  const tagint tg = atom->tag[nlocal + g];
                  if (tg < 1 || tg > max_tag || t2l[static_cast<std::size_t>(tg)] < 0) {
                    ghost_ok = false; break;
                  }
                  gsrc[g] = t2l[static_cast<std::size_t>(tg)];
                }
                if (ghost_ok) {
                  if (!SUS2SL::cuda_set_ghost_map(ctx, nghost, gsrc.data(), err_buf, sizeof(err_buf)))
                    throw std::runtime_error(err_buf);
                }
              }
            }
          }
        }
        embedded_->cuda_ghost_valid = ghost_ok;
      }

      const bool gpu_ghost = (comm->nprocs == 1 && embedded_->cuda_ghost_valid);
      stage(0);

      if (!SUS2SL::cuda_begin(ctx, rebuild_csr, gpu_ghost, &embedded_->cuda_h_gate, err_buf, sizeof(err_buf)))
        throw std::runtime_error(err_buf);
      stage(1);

      if (comm_forward && !gpu_ghost) comm->forward_comm(this);
      stage(2);

      if (!SUS2SL::cuda_outer(ctx, gpu_ghost, eflag_atom != 0, &embedded_->cuda_h_gate_adj, err_buf, sizeof(err_buf)))
        throw std::runtime_error(err_buf);
      stage(3);

      if (comm_reverse && !gpu_ghost) comm->reverse_comm(this);
      stage(4);

      const double* h_force = nullptr;
      const double* h_site_e = nullptr;
      int force_atoms = 0;
      double total_energy = 0.0;
      double vir[6] = {0, 0, 0, 0, 0, 0};
      if (!SUS2SL::cuda_finish(ctx, gpu_ghost, gpu_ghost, eflag_atom != 0,
                               &h_force, &force_atoms, &h_site_e,
                               &total_energy, vir, err_buf, sizeof(err_buf)))
        throw std::runtime_error(err_buf);
      stage(5);

      if (force_atoms > 0) {
        if (force_atoms == 1 || atom->f[1] == atom->f[0] + 3) {
          double* f0 = atom->f[0];
          const std::size_t nf = static_cast<std::size_t>(force_atoms) * 3;
          for (std::size_t k = 0; k < nf; ++k) f0[k] += h_force[k];
        } else {
          for (int i = 0; i < force_atoms; ++i) {
            atom->f[i][0] += h_force[3 * i + 0];
            atom->f[i][1] += h_force[3 * i + 1];
            atom->f[i][2] += h_force[3 * i + 2];
          }
        }
      }
      if (eflag_global) eng_vdwl += total_energy;
      if (eflag_atom && h_site_e) {
        for (int i = 0; i < nlocal; ++i) eatom[i] += h_site_e[i];
      }
      if (vflag_global) {
        for (int a = 0; a < 6; ++a) virial[a] += vir[a];
      }
      stage(6);

      if (!radial_reported_) {
        if (comm->me == 0) {
          const auto& m = embedded_->kernel->model();
          utils::logmesg(lmp,
            "SUS2 embedded CUDA: {} mode={} radial=direct_fp64 L={} K={} R={} C={} gpu_ghost_sync={} comm_width={} ranks={}\n",
            embedded_->cuda_info, embedded_->cuda_mode_tag,
            m.lmax, m.kmax, m.radial_size, m.species_count,
            gpu_ghost ? 1 : 0, comm_forward, comm->nprocs);
        }
        radial_reported_ = true;
      }
      if (profile_every_ && ++profile_calls_ % profile_every_ == 0) report_profile();
      return;
    }
#endif

    // CPU execution path
    if(neighbor->ago==0)update_table_species();
    auto& kernel=*embedded_->kernel;
    kernel.request_atom_virial(site_virial,nlocal,nall);
    if(kernel.supports_lammps_soa()) {
      // Only the initial shared-table allocation has a rank-independent
      // budget. Subsequent newly encountered pairs can use lazy local tables.
      const bool need_shared_prep = radial_mode_!="direct" && !embedded_->shared_tables_primed;
      kernel.load_lammps_neigh(nlocal, nall, atom->type, type_map_.data(), atom->x,
                               list->inum, list->ilist, list->numneigh, list->firstneigh, NEIGHMASK,
                               need_shared_prep ? &embedded_->pair_seen : nullptr);
      if(need_shared_prep) {
#if !defined(MPI_STUBS) && defined(SUS2_SL_USE_MPI)
        if(embedded_->shm_comm != MPI_COMM_NULL) {
          MPI_Allreduce(MPI_IN_PLACE, embedded_->pair_seen.data(),
                        static_cast<int>(embedded_->pair_seen.size()),
                        MPI_UNSIGNED_CHAR, MPI_BOR, embedded_->shm_comm);
        }
#endif
        kernel.prepare_shared_tables(embedded_->pair_seen);
        embedded_->shared_tables_primed = true;
      }
      stage(0);
      kernel.begin_loaded();
      stage(1);
    } else {
      auto& types=embedded_->types; types.resize(nall);
      for(int i=0;i<nall;++i) types[i]=type_map_[atom->type[i]];
      auto& edges=embedded_->edges; edges.clear();
      const double cutsq=cutoff_*cutoff_;
      for(int ii=0;ii<list->inum;++ii) {
        const int i=list->ilist[ii];
        for(int jj=0;jj<list->numneigh[i];++jj) {
          const int j=list->firstneigh[i][jj]&NEIGHMASK;
          SUS2SL::Edge edge; edge.i=i; edge.j=j; double rsq=0;
          for(int a=0;a<3;++a) { edge.d[a]=atom->x[j][a]-atom->x[i][a]; rsq+=edge.d[a]*edge.d[a]; }
          if(rsq<cutsq || !std::isfinite(rsq)) edges.push_back(edge);
        }
      }
      stage(0);
      kernel.begin_swap(nlocal,nall,types,edges);
      stage(1);
    }
    if(comm_forward) {
      static const bool diag_comm = (std::getenv("SUS2_DIAG_COMM") && std::strcmp(std::getenv("SUS2_DIAG_COMM"), "1") == 0);
      if (diag_comm) {
        static double t_bar = 0, t_fc = 0; static int n_dc = 0;
        double t0 = MPI_Wtime();
        MPI_Barrier(world);
        double t1 = MPI_Wtime();
        comm->forward_comm(this);
        double t2 = MPI_Wtime();
        t_bar += (t1 - t0); t_fc += (t2 - t1);
        if (++n_dc == 40) {
          double sb=0, sf=0;
          MPI_Reduce(&t_bar, &sb, 1, MPI_DOUBLE, MPI_SUM, 0, world);
          MPI_Reduce(&t_fc, &sf, 1, MPI_DOUBLE, MPI_SUM, 0, world);
          if (comm->me == 0) utils::logmesg(lmp, "DIAG_COMM(40): mean_barrier_wait={:.3f}ms mean_forward_comm={:.3f}ms\n", 1000.0*sb/comm->nprocs/40.0, 1000.0*sf/comm->nprocs/40.0);
          t_bar = t_fc = 0; n_dc = 0;
        }
      } else {
        comm->forward_comm(this);
      }
    }
    stage(2);
    kernel.outer();
    stage(3);
    if(profile_every_) {
      const auto& detail=kernel.outer_profile();
      for(std::size_t i=0;i<detail.size();++i) profile_outer_seconds_[i]+=detail[i];
    }
    if(comm_reverse) comm->reverse_comm(this);
    stage(4);
    const auto& result=kernel.finish();
    if(site_virial) {
      if(kernel.start_atom_virial()) {
        for(int axis=0;axis<3;++axis) {
          kernel.seed_atom_virial(axis);
          if(comm_reverse)comm->reverse_comm(this);
          kernel.pull_atom_virial(axis);
        }
      }
      // The stress computes perform their own ghost-to-owner reduction.
      kernel.emit_atom_virial(vflag_atom?vatom:nullptr,cvflag_atom?cvatom:nullptr);
      if(!embedded_->virial_reported) {
        if(comm->me==0)utils::logmesg(lmp,
          "SUS2 embedded CPU: stress/atom gives sym(W); use centroid/stress/atom NULL virial "
          "with heat/flux for the full GPUMD many-body current.\n");
        embedded_->virial_reported=true;
      }
    }
    stage(5);
    for(int i=0;i<nall;++i) for(int a=0;a<3;++a) atom->f[i][a]+=result.force[i][a];
    if(eflag_global) eng_vdwl+=result.energy;
    if(eflag_atom) for(int i=0;i<nlocal;++i) eatom[i]+=result.site_energy[i];
    if(vflag_global) for(int a=0;a<6;++a) virial[a]+=result.virial[a];
    stage(6);
    if(!radial_reported_) {
      const auto stats=kernel.radial_stats();
      if(comm->me==0) utils::logmesg(lmp,
        "SUS2 embedded CPU: radial_mode={} tabstep={} forward={} reverse={} rank0_tables={} bytes={} hits={} direct_fallbacks={} domain_fallbacks={} memory_fallbacks={} invalid_fallbacks={}\n",
        radial_mode_,tabstep_,comm_forward,comm_reverse,stats.tables,stats.bytes,stats.hits,
        stats.direct_fallbacks,stats.domain_fallbacks,stats.memory_fallbacks,stats.invalid_fallbacks);
      radial_reported_=true;
    }
    if(profile_every_ && ++profile_calls_%profile_every_==0) report_profile();
  } catch(const std::exception& e) { error->one(FLERR,"Embedded SUS2 evaluation: {}",e.what()); }
}
int PairSUS2Embedded::pack_forward_comm(int n,int* indices,double* buf,int,int*)
{
#ifdef SUS2_SL_USE_CUDA
  if (embedded_->cuda_ctx) {
    const double* src = embedded_->cuda_h_gate;
    for (int k = 0; k < n; ++k)
      std::memcpy(buf + static_cast<size_t>(k)*comm_forward,
                  src + static_cast<size_t>(indices[k])*comm_forward,
                  static_cast<size_t>(comm_forward)*sizeof(double));
    return n * comm_forward;
  }
#endif
  for(int k=0;k<n;++k) embedded_->kernel->pack_forward(indices[k],buf+static_cast<size_t>(k)*comm_forward);
  return n*comm_forward;
}
void PairSUS2Embedded::report_profile()
{
  std::array<double,7> sums{},maxima{};
  MPI_Reduce(profile_seconds_.data(),sums.data(),7,MPI_DOUBLE,MPI_SUM,0,world);
  MPI_Reduce(profile_seconds_.data(),maxima.data(),7,MPI_DOUBLE,MPI_MAX,0,world);
  std::array<double,5> outer_sums{},outer_maxima{};
  MPI_Reduce(profile_outer_seconds_.data(),outer_sums.data(),5,MPI_DOUBLE,MPI_SUM,0,world);
  MPI_Reduce(profile_outer_seconds_.data(),outer_maxima.data(),5,MPI_DOUBLE,MPI_MAX,0,world);
  const auto stats=embedded_->kernel->radial_stats();
  const std::array<unsigned long long,5> counts{{stats.hits,stats.direct_fallbacks,
    stats.domain_fallbacks,stats.memory_fallbacks,stats.invalid_fallbacks}};
  std::array<unsigned long long,5> delta{},global{};
  for(int i=0;i<5;++i) delta[i]=counts[i]-profile_radial_previous_[i];
  const unsigned long long bytes=stats.bytes;
  unsigned long long max_bytes=0;
#ifdef MPI_STUBS
  global=delta;
  max_bytes=bytes;
#else
  MPI_Reduce(delta.data(),global.data(),5,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,world);
  MPI_Reduce(&bytes,&max_bytes,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,0,world);
#endif
  if(comm->me==0) {
    const char* names[]={"neighbors","inner_forward","feature_forward","outer",
      "feature_reverse","inner_reverse_finish","scatter"};
    utils::logmesg(lmp,"SUS2 embedded profile: calls={} interval={} ranks={} allrank_table_hits={} allrank_direct_fallbacks={} domain={} memory={} invalid={} max_rank_table_bytes={}\n",
      profile_calls_,profile_every_,comm->nprocs,global[0],global[1],global[2],global[3],global[4],max_bytes);
    for(int i=0;i<7;++i) utils::logmesg(lmp,
      "SUS2 embedded profile stage={} mean_ms_per_call={} max_rank_ms_per_call={}\n",
      names[i],1000*sums[i]/comm->nprocs/profile_every_,1000*maxima[i]/profile_every_);
    const char* outer_names[]={"legacy_forward_contract","mixer_adaptive_forward",
      "readout_graph_reverse","legacy_coordinate_reverse","mixer_adaptive_reverse"};
    for(int i=0;i<5;++i) utils::logmesg(lmp,
      "SUS2 embedded profile detail={} mean_ms_per_call={} max_rank_ms_per_call={}\n",
      outer_names[i],1000*outer_sums[i]/comm->nprocs/profile_every_,1000*outer_maxima[i]/profile_every_);
  }
  profile_seconds_.fill(0); profile_outer_seconds_.fill(0); profile_radial_previous_=counts;
}
void PairSUS2Embedded::unpack_forward_comm(int n,int first,double* buf)
{
#ifdef SUS2_SL_USE_CUDA
  if (embedded_->cuda_ctx) {
    std::memcpy(embedded_->cuda_h_gate + static_cast<size_t>(first)*comm_forward,
                buf, static_cast<size_t>(n)*comm_forward*sizeof(double));
    return;
  }
#endif
  for(int k=0;k<n;++k) embedded_->kernel->unpack_forward(first+k,buf+static_cast<size_t>(k)*comm_forward);
}
int PairSUS2Embedded::pack_reverse_comm(int n,int first,double* buf)
{
#ifdef SUS2_SL_USE_CUDA
  if (embedded_->cuda_ctx) {
    std::memcpy(buf, embedded_->cuda_h_gate_adj + static_cast<size_t>(first)*comm_reverse,
                static_cast<size_t>(n)*comm_reverse*sizeof(double));
    return n * comm_reverse;
  }
#endif
  for(int k=0;k<n;++k) embedded_->kernel->pack_reverse(first+k,buf+static_cast<size_t>(k)*comm_reverse);
  return n*comm_reverse;
}
void PairSUS2Embedded::unpack_reverse_comm(int n,int* indices,double* buf)
{
#ifdef SUS2_SL_USE_CUDA
  if (embedded_->cuda_ctx) {
    double* dst = embedded_->cuda_h_gate_adj;
    for (int k = 0; k < n; ++k) {
      double* drow = dst + static_cast<size_t>(indices[k])*comm_reverse;
      const double* srow = buf + static_cast<size_t>(k)*comm_reverse;
      for (int q = 0; q < comm_reverse; ++q) drow[q] += srow[q];
    }
    return;
  }
#endif
  for(int k=0;k<n;++k) embedded_->kernel->add_reverse(indices[k],buf+static_cast<size_t>(k)*comm_reverse);
}
double PairSUS2Embedded::memory_usage()
{
  double bytes = type_map_.capacity()*sizeof(int)+embedded_->types.capacity()*sizeof(int)+
    embedded_->edges.capacity()*sizeof(SUS2SL::Edge)+(embedded_->kernel?embedded_->kernel->memory_usage():0);
#ifdef SUS2_SL_USE_CUDA
  if (embedded_->cuda_ctx) bytes += SUS2SL::cuda_memory_usage(embedded_->cuda_ctx);
#endif
  return bytes;
}
