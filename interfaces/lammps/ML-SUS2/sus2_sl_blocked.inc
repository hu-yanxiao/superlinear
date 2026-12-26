// Packed LAMMPS path adapted from MPtrj superlinear e7e41ca, included
// inside LAMMPS_NS::SUS2SL. The public model and scalar fallback are shared.
namespace {
// Fused graph kernels keep product intermediates in thread-local scratch.
// Only the edge-produced primitives cross the boundary between stages.
inline int primitive_width(const Model& m,int rank) {
  const int L=m.lmax+1;
  return rank ? rank*L*L : static_cast<int>(m.basic.size());
}
}

void Kernel::initialize_blocks(const Model& m) {
 {
  const int C=m.species_count, F=m.radial_funcs, R=m.radial_size, L=m.lmax+1;
  fast_single_cutoff_ = (m.angular_max_dist == m.max_dist);
  blocked_asym_ = m.text("radial_basis_type")=="RBChebyshev_sss_asym";
  fast_cheb_sss_ = (blocked_asym_ || m.text("radial_basis_type") == "RBChebyshev_sss")
                && (m.text("radial_cutoff_type", "legacy") == "legacy")
                && (R > 0 && R <= fast_ops::kMaxFastR)
                && (F > 0 && F <= fast_ops::kMaxFastF)
                && (m.lmax >= 0 && m.lmax <= 4);
  if (effect_outer_type_.empty()) {
    effect_outer_type_.resize(std::size_t(C)*F);
    effect_gate_type_.resize(std::size_t(C)*F);
    effect_gate_add_.resize(std::size_t(C)*F);
    for (int t=0; t<C; ++t) for (int mu=0; mu<F; ++mu) {
      const std::size_t idx = std::size_t(t)*F + mu;
      effect_outer_type_[idx] = at(m.radial_coeffs, mu*(R+C)+R+t);
      effect_gate_type_[idx] = at(gate_type_, t*F+mu, at(gate_type_, t, 1));
      effect_gate_add_[idx] = at(gate_add_, t*F+mu, at(gate_add_, t, 1));
    }
  }
  outer_rad_coeff_flat_.resize(std::size_t(F)*R);
  for (int mu=0; mu<F; ++mu) for (int q=0; q<R; ++q)
    outer_rad_coeff_flat_[std::size_t(mu)*R + q] = at(m.radial_coeffs, mu*(R+C)+q);
  if (!gate_radial_.empty()) {
    gate_rad_coeff_flat_.resize(std::size_t(F)*R);
    for (int mu=0; mu<F; ++mu) for (int q=0; q<R; ++q)
      gate_rad_coeff_flat_[std::size_t(mu)*R + q] = at(gate_radial_, mu*R+q);
  }
  mu_m_to_basic_.assign(std::size_t(F)*9, -1);
  fast_basic_ready_ = (m.lmax >= 0 && m.lmax <= 4 && F > 0 && F <= fast_ops::kMaxFastF
                       && int(m.basic.size()) == m.kmax * L * L);
  if (fast_basic_ready_) {
    for (std::size_t b=0; b<m.basic.size(); ++b) {
      const int k=m.basic[b][0], l=m.basic[b][1], mm=m.basic[b][2];
      const int mu = k*L + l;
      if (k<0 || k>=m.kmax || l<0 || l>=L || mm<-l || mm>l || mu<0 || mu>=F) { fast_basic_ready_=false; break; }
      mu_m_to_basic_[std::size_t(mu)*9 + (mm + l)] = static_cast<std::int16_t>(b);
    }
    if (fast_basic_ready_) {
      for (int k=0; k<m.kmax && fast_basic_ready_; ++k)
        for (int l=0; l<L && fast_basic_ready_; ++l)
          for (int j=0; j<2*l+1; ++j)
            if (mu_m_to_basic_[std::size_t(k*L+l)*9 + j] < 0) fast_basic_ready_ = false;
    }
  }
  if (m.moments <= 65535 && !m.products.empty()) {
    fast_products_.resize(m.products.size());
    for (std::size_t i=0; i<m.products.size(); ++i) {
      fast_products_[i].a = static_cast<std::uint16_t>(m.products[i].a);
      fast_products_[i].b = static_cast<std::uint16_t>(m.products[i].b);
      fast_products_[i].out = static_cast<std::uint16_t>(m.products[i].out);
      fast_products_[i].c = m.products[i].c;
    }
  }
  if (gated_ && !adaptive_mode_ && !mix_tanh_ && !gate_nodes_.empty()) {
    const std::size_t Q = gate_nodes_.size();
    gate_weights_flat_.resize(std::size_t(F)*Q);
    gate_weights_T_.resize(Q*std::size_t(F));
    for (int mu=0; mu<F; ++mu)
      for (std::size_t q=0; q<Q; ++q) {
        const double w = gate_weight(mu, int(q));
        gate_weights_flat_[std::size_t(mu)*Q + q] = w;
        gate_weights_T_[q*std::size_t(F) + std::size_t(mu)] = w;
      }
    gate_node_vals_.resize(Q);
  }

  // Active moment index ranges for graph_batch8_fwd/rev
  gate_graph_min_m_ = 0; gate_graph_max_m_ = m.moments > 0 ? m.moments - 1 : 0;
  outer_graph_min_m_ = 0; outer_graph_max_m_ = m.moments > 0 ? m.moments - 1 : 0;
  if (!fast_products_.empty()) {
    if (gate_product_end_ > gate_product_begin_) {
      int mn = m.moments, mx = 0;
      for (int q = gate_product_begin_; q < gate_product_end_; ++q) {
        mn = std::min(mn, std::min(int(fast_products_[q].a), std::min(int(fast_products_[q].b), int(fast_products_[q].out))));
        mx = std::max(mx, std::max(int(fast_products_[q].a), std::max(int(fast_products_[q].b), int(fast_products_[q].out))));
      }
      gate_graph_min_m_ = mn; gate_graph_max_m_ = mx;
    }
    if (int(fast_products_.size()) > outer_product_) {
      int mn = m.moments, mx = 0;
      for (int q = outer_product_; q < int(fast_products_.size()); ++q) {
        mn = std::min(mn, std::min(int(fast_products_[q].a), std::min(int(fast_products_[q].b), int(fast_products_[q].out))));
        mx = std::max(mx, std::max(int(fast_products_[q].a), std::max(int(fast_products_[q].b), int(fast_products_[q].out))));
      }
      outer_graph_min_m_ = mn; outer_graph_max_m_ = mx;
    }
  }

  // Automatic mathematically-exact rank-contraction fusion detection
  const int H = L * L;
  const int nb = int(m.basic.size());
  gate_type_all_ones_ = !effect_gate_type_.empty();
  for (double v : effect_gate_type_) if (v != 1.0) { gate_type_all_ones_ = false; break; }
  single_species_static_ = (!gated_ && !mix_ && !adaptive_mode_ && !mixing_ && C == 1 && fast_basic_ready_ && fast_cheb_sss_);
  if (single_species_static_) {
    single_static_c0s0_.resize(F);
    for (int mu = 0; mu < F; ++mu) single_static_c0s0_[mu] = effect_outer_type_[mu] * effect_outer_type_[mu];
  }
  if (gated_ && !mix_ && !adaptive_mode_ && !joint_ && fast_basic_ready_ && fast_cheb_sss_
      && gate_rank_ > 0 && gate_rank_ < m.kmax && gate_rank_ <= 8
      && gate_begin_ >= nb && gate_begin_ + gate_rank_ * H <= m.moments) {
    bool ok = true;
    for (int q = gate_product_begin_; q < gate_product_end_ && ok; ++q) {
      if (m.products[q].a < nb || m.products[q].b < nb || m.products[q].out < nb) ok = false;
    }
    for (int idx : gate_nodes_) if (idx < nb) { ok = false; break; }
    if (ok) {
      rank_fused_gate_ = true;
      gate_rank_w_flat_.resize(std::size_t(L) * gate_rank_ * m.kmax);
      for (int l = 0; l < L; ++l)
        for (int a = 0; a < gate_rank_; ++a)
          for (int k = 0; k < m.kmax; ++k)
            gate_rank_w_flat_[(l * gate_rank_ + a) * m.kmax + k] = at(gate_rank_weights_, (l * gate_rank_ + a) * m.kmax + k, 1.0);
      if (!blocked_asym_ && gate_type_all_ones_ && scaling_mode_ == 0) {
        const double* gc = !gate_rad_coeff_flat_.empty() ? gate_rad_coeff_flat_.data() : outer_rad_coeff_flat_.data();
        gate_fused_rad_c_.assign(std::size_t(L) * gate_rank_ * R, 0.0);
        for (int l = 0; l < L; ++l)
          for (int a = 0; a < gate_rank_; ++a)
            for (int k = 0; k < m.kmax; ++k) {
              const double w = gate_rank_w_flat_[(l * gate_rank_ + a) * m.kmax + k];
              const double* cr = gc + std::size_t(k * L + l) * R;
              double* dst = gate_fused_rad_c_.data() + std::size_t(l * gate_rank_ + a) * R;
              for (int q = 0; q < R; ++q) dst[q] += w * cr[q];
            }
      }
    }
  }
  if (!pure_ && !adaptive_mode_ && !mixing_ && !joint_ && fast_basic_ready_ && fast_cheb_sss_
      && outer_rank_ > 0 && outer_rank_ < m.kmax && outer_rank_ <= 8
      && outer_begin_ >= nb && outer_begin_ + outer_rank_ * H <= m.moments) {
    bool ok = true;
    for (int q = outer_product_; q < int(m.products.size()) && ok; ++q) {
      if (m.products[q].a < nb || m.products[q].b < nb || m.products[q].out < nb) ok = false;
    }
    for (int idx : m.scalar_mapping) if (idx < nb) { ok = false; break; }
    if (ok) {
      rank_fused_outer_ = true;
      outer_rank_w_flat_.resize(std::size_t(L) * outer_rank_ * m.kmax);
      for (int l = 0; l < L; ++l)
        for (int a = 0; a < outer_rank_; ++a)
          for (int k = 0; k < m.kmax; ++k)
            outer_rank_w_flat_[(l * outer_rank_ + a) * m.kmax + k] = at(outer_rank_weights_, (l * outer_rank_ + a) * m.kmax + k, 1.0);
    }
  }

  // A product graph may omit some primitive slots (for example, an l=0
  // readout). Include them explicitly when transposing the input rows.
  if (!outer_rank_ && fast_basic_ready_) {
    outer_graph_min_m_ = 0;
    outer_graph_max_m_ = std::max(outer_graph_max_m_,nb-1);
  }
  if (gated_ && !gate_rank_ && fast_basic_ready_) {
    gate_graph_min_m_ = 0;
    gate_graph_max_m_ = std::max(gate_graph_max_m_,nb-1);
  }

  // Pre-indexed relative product tables & fused batch8 graph/projection detection
  if (!fast_products_.empty()) {
    if (gate_product_end_ > gate_product_begin_) {
      const int n_gp = gate_product_end_ - gate_product_begin_;
      gate_prods_rel_.resize(n_gp);
      int vmax = 0;
      for (int i = 0; i < n_gp; ++i) {
        const auto& p = fast_products_[gate_product_begin_ + i];
        const std::uint16_t ra = static_cast<std::uint16_t>(int(p.a) - gate_graph_min_m_);
        const std::uint16_t rb = static_cast<std::uint16_t>(int(p.b) - gate_graph_min_m_);
        const std::uint16_t ro = static_cast<std::uint16_t>(int(p.out) - gate_graph_min_m_);
        gate_prods_rel_[i] = {ra, rb, ro, p.c};
        vmax = std::max(vmax, std::max(int(ra), int(rb)));
      }
      gate_rev_v_cnt_ = vmax + 1;
    }
    if (int(fast_products_.size()) > outer_product_) {
      const int n_op = int(fast_products_.size()) - outer_product_;
      outer_prods_rel_.resize(n_op);
      for (int i = 0; i < n_op; ++i) {
        const auto& p = fast_products_[outer_product_ + i];
        const std::uint16_t ra = static_cast<std::uint16_t>(int(p.a) - outer_graph_min_m_);
        const std::uint16_t rb = static_cast<std::uint16_t>(int(p.b) - outer_graph_min_m_);
        const std::uint16_t ro = static_cast<std::uint16_t>(int(p.out) - outer_graph_min_m_);
        outer_prods_rel_[i] = {ra, rb, ro, p.c};
      }
    }
  }
  {
    const int o_span = outer_graph_max_m_ - outer_graph_min_m_ + 1;
    if (!joint_ && !adaptive_mode_ && !outer_prods_rel_.empty() && int(outer_prods_rel_.size()) >= 150
        && (rank_fused_outer_ || mix_ || (!outer_rank_ && fast_basic_ready_))
        && o_span > 0 && o_span <= 4096
        && (!outer_rank_ || (outer_begin_ >= outer_graph_min_m_ && outer_begin_ + outer_rank_ * H - 1 <= outer_graph_max_m_))) {
      bool ok = true;
      outer_smap_rel_.resize(m.scalar_count);
      for (int q = 0; q < m.scalar_count; ++q) {
        const int idx = m.scalar_mapping[q];
        if (idx < outer_graph_min_m_ || idx > outer_graph_max_m_) { ok = false; break; }
        outer_smap_rel_[q] = idx - outer_graph_min_m_;
      }
      if (ok) can_fused_outer_graph_ = true;
    }
    const int g_span = gate_graph_max_m_ - gate_graph_min_m_ + 1;
    if (gated_ && !adaptive_mode_ && !mix_tanh_ && !joint_ && !gate_readout_enabled_
        && !gate_nodes_.empty() && !gate_prods_rel_.empty() && int(gate_prods_rel_.size()) >= 150
        && (rank_fused_gate_ || mix_ || (!gate_rank_ && fast_basic_ready_))
        && F > 0 && F <= fast_ops::kMaxFastF
        && g_span > 0 && g_span <= 4096
        && (!gate_rank_ || (gate_begin_ >= gate_graph_min_m_ && gate_begin_ + gate_rank_ * H - 1 <= gate_graph_max_m_))) {
      bool ok = true;
      gate_nodes_rel_.resize(gate_nodes_.size());
      for (std::size_t q = 0; q < gate_nodes_.size(); ++q) {
        const int idx = gate_nodes_[q];
        if (idx < gate_graph_min_m_ || idx > gate_graph_max_m_) { ok = false; break; }
        gate_nodes_rel_[q] = idx - gate_graph_min_m_;
      }
      if (ok) can_fused_gate_graph_ = true;
    }
  }
 }
}
void Kernel::configure_shared_comm(void* mpi_comm_ptr) {
  radial_.configure_shared_comm(mpi_comm_ptr);
  if (blocked_mix_) blocked_mix_->configure_shared_comm(mpi_comm_ptr);
}
void Kernel::prepare_shared_tables(const std::vector<unsigned char>& active_pairs) {
  if (blocked_mix_) blocked_mix_->prepare_shared_tables(active_pairs);
  else radial_.prepare_shared_tables(active_pairs);
}
bool Kernel::supports_lammps_soa() const {
  return blocked_ && !adaptive_mode_ && (mix_ != nullptr || !mixing_) && (mix_ || fast_cheb_sss_) && model_.lmax <= 4
      && (mix_ != nullptr || fast_basic_ready_);
}
void Kernel::load_lammps_neigh(int nowned, int nall, const int* lmp_type, const int* type_map,
                               const double* const* x, int inum, const int* ilist,
                               const int* numneigh, int* const* firstneigh, int neighmask,
                               std::vector<unsigned char>* active_pairs_out) {
  const Model& m = model_;
  const int C = m.species_count;
  owned_ = nowned; all_ = nall;
  types_.resize(nall);
  for (int i = 0; i < nall; ++i) {
    const int ti = type_map[lmp_type[i]];
    if (ti < 0 || ti >= C) throw std::runtime_error("SUS2 embedded: atom species index out of range");
    types_[i] = ti;
  }
  const double cutsq = cutoff() * cutoff();
  atom_edge_start_.assign(nowned, 0);
  atom_edge_end_.assign(nowned, 0);
  atom_blk_start_.assign(nowned, 0);

  // Estimate upper bound on edge count once with +25% headroom to avoid per-step realloc/mmap
  std::size_t max_e = 0;
  for (int ii = 0; ii < inum; ++ii) max_e += static_cast<std::size_t>(numneigh[ilist[ii]]);
  if (max_e > edge_j_.size()) {
    const std::size_t alloc_e = max_e + (max_e >> 2) + 1024;
    edge_j_.resize(alloc_e);
    edge_dx_.resize(alloc_e); edge_dy_.resize(alloc_e); edge_dz_.resize(alloc_e);
    edge_r_.resize(alloc_e); edge_inv_r_.resize(alloc_e);
    edge_ux_.resize(alloc_e); edge_uy_.resize(alloc_e); edge_uz_.resize(alloc_e);
    edge_ti_.resize(alloc_e); edge_tj_.resize(alloc_e);
  }

  unsigned char* pair_flags = nullptr;
  if (active_pairs_out) {
    active_pairs_out->assign(static_cast<std::size_t>(C) * C, 0);
    pair_flags = active_pairs_out->data();
  }

  std::size_t E = 0;
  std::size_t blks = 0;
  int* __restrict ej = edge_j_.data();
  double* __restrict edx = edge_dx_.data();
  double* __restrict edy = edge_dy_.data();
  double* __restrict edz = edge_dz_.data();
  double* __restrict er = edge_r_.data();
  double* __restrict eir = edge_inv_r_.data();
  double* __restrict eux = edge_ux_.data();
  double* __restrict euy = edge_uy_.data();
  double* __restrict euz = edge_uz_.data();
  int* __restrict eti = edge_ti_.data();
  int* __restrict etj = edge_tj_.data();
  const int* __restrict tdata = types_.data();

  for (int ii = 0; ii < inum; ++ii) {
    const int i = ilist[ii];
    const int ti = tdata[i];
    const double xi = x[i][0], yi = x[i][1], zi = x[i][2];
    const int* __restrict jlist = firstneigh[i];
    const int jnum = numneigh[i];
    const std::size_t beg = E;
    atom_edge_start_[i] = static_cast<int>(beg);
    atom_blk_start_[i] = static_cast<int>(blks);
    for (int jj = 0; jj < jnum; ++jj) {
      const int j = jlist[jj] & neighmask;
      const double dx = x[j][0] - xi;
      const double dy = x[j][1] - yi;
      const double dz = x[j][2] - zi;
      const double rsq = dx * dx + dy * dy + dz * dz;
      if (rsq < cutsq || !std::isfinite(rsq)) {
        if (!(rsq > 0.0) || !std::isfinite(rsq))
          throw std::runtime_error("distributed EFS neighborhood contains an invalid source or distance");
        ej[E] = j;
        edx[E] = dx; edy[E] = dy; edz[E] = dz;
        er[E] = rsq; // temporary store rsq for vectorized sqrt/inv_r below
        const int tj = tdata[j];
        eti[E] = ti; etj[E] = tj;
        if (pair_flags) pair_flags[static_cast<std::size_t>(ti) * C + tj] = 1;
        ++E;
      }
    }
    const std::size_t cnt = E - beg;
    atom_edge_end_[i] = static_cast<int>(E);
    blks += (cnt + 7) >> 3;
    // Vectorized sqrt + inv_r + unit vectors for atom i's neighbors (8-wide AVX-512 vsqrtpd + vdivpd)
    #pragma omp simd
    for (std::size_t k = beg; k < E; ++k) {
      const double r = std::sqrt(er[k]);
      const double ir = 1.0 / r;
      er[k] = r;
      eir[k] = ir;
      eux[k] = edx[k] * ir;
      euy[k] = edy[k] * ir;
      euz[k] = edz[k] * ir;
    }
  }
  edge_count_ = E;
  total_edge_blks_ = blks;
  edges_atom_grouped_ = true;
  lammps_soa_direct_ = true;
}
void Kernel::begin_loaded() {
  if (frozen_enabled_) begin_impl_soa_loaded<true>(owned_, all_);
  else begin_impl_soa_loaded<false>(owned_, all_);
}

void Kernel::begin_swap(int n,int all,std::vector<int>&t,std::vector<Edge>&e) {
 if(!blocked_){begin(n,all,t,e);return;}
 types_.swap(t); edges_.swap(e);
 if(frozen_enabled_)begin_impl_loaded<true>(n,all);else begin_impl_loaded<false>(n,all);
}
template<bool Frozen>
void Kernel::begin_impl_loaded(int n,int all){
 const auto& t=types_;
 const Model&m=model_;
 if(n<0||all<n||t.size()!=static_cast<std::size_t>(all))throw std::runtime_error("SUS2 embedded: invalid atom layout");
 for(int a:t)if(a<0||a>=m.species_count)throw std::runtime_error("SUS2 embedded: atom species index out of range");
 const std::size_t metadata_cap=64*1024*1024;
 const std::size_t metadata_count=Frozen&&metadata_cache_enabled_?std::min(edges_.size(),metadata_cap/sizeof(EdgeMetadata)):0;
 try {
  if(metadata_count>edge_metadata_.capacity())std::vector<EdgeMetadata>(metadata_count).swap(edge_metadata_);
  else edge_metadata_.resize(metadata_count);
 }
 catch(const std::bad_alloc&){edge_metadata_.clear();}
 const std::size_t E=edges_.size();
 if(E>edge_r_.size()){
  edge_j_.resize(E);
  edge_dx_.resize(E); edge_dy_.resize(E); edge_dz_.resize(E);
  edge_r_.resize(E); edge_inv_r_.resize(E); edge_ux_.resize(E); edge_uy_.resize(E); edge_uz_.resize(E);
  edge_ti_.resize(E); edge_tj_.resize(E);
 }
 atom_edge_start_.assign(n, 0);
 atom_edge_end_.assign(n, 0);
 atom_blk_start_.assign(n, 0);
 edges_atom_grouped_ = true;
 int prev_atom = -1;
 for(std::size_t k=0;k<E;++k){
  const auto& x=edges_[k];
  const double dx=x.d[0], dy=x.d[1], dz=x.d[2];
  const double r2=dx*dx+dy*dy+dz*dz;
  if(x.i<0||x.i>=n||x.j<0||x.j>=all||!(r2>0)||!std::isfinite(r2))
   throw std::runtime_error("distributed EFS neighborhood contains an invalid source or distance");
  const double r=std::sqrt(r2), inv_r=1.0/r;
  edge_j_[k]=x.j;
  edge_dx_[k]=dx; edge_dy_[k]=dy; edge_dz_[k]=dz;
  edge_r_[k]=r; edge_inv_r_[k]=inv_r;
  edge_ux_[k]=dx*inv_r; edge_uy_[k]=dy*inv_r; edge_uz_[k]=dz*inv_r;
  const int ti=t[x.i], tj=t[x.j];
  edge_ti_[k]=ti; edge_tj_[k]=tj;
  if(x.i != prev_atom){
   if(atom_edge_end_[x.i] != 0) edges_atom_grouped_ = false;
   else atom_edge_start_[x.i] = static_cast<int>(k);
   prev_atom = x.i;
  }
  atom_edge_end_[x.i] = static_cast<int>(k+1);
  if(Frozen&&k<edge_metadata_.size()){auto&meta=edge_metadata_[k];meta.distance=r;meta.pair=ti*m.species_count+tj;meta.interpolation.shell[0].ready=false;meta.interpolation.shell[1].ready=false;}
 }
 std::size_t blks = 0;
 if(edges_atom_grouped_){
  for(int i=0;i<n;++i){
   atom_blk_start_[i] = static_cast<int>(blks);
   const int cnt = atom_edge_end_[i] - atom_edge_start_[i];
   if(cnt > 0) blks += static_cast<std::size_t>((cnt + 7) >> 3);
  }
 }
 edge_count_ = E;
 total_edge_blks_ = blks;
 lammps_soa_direct_ = false;
 begin_impl_soa_loaded<Frozen>(n, all);
}

template<bool Frozen>
void Kernel::begin_impl_soa_loaded(int n, int all){
 const Model&m=model_;int M=m.moments,F=m.radial_funcs,W=feature_width_,L=m.lmax+1;
 const auto limit=static_cast<std::size_t>(std::numeric_limits<int>::max());
 if(static_cast<std::size_t>(n)*M>limit || static_cast<std::size_t>(all)*W>limit || (adaptive_projected_comm_ && static_cast<std::size_t>(all)*adaptive_->projection_width()>limit))
  throw std::runtime_error("SUS2 embedded: atom graph/communication layout exceeds int index capacity; use more MPI ranks");
 owned_=n;all_=all;
 // For a narrow split-shell table, padding one or two active neighbors
 // to a full block costs more than a scalar lookup. Base the decision on
 // the current occupied slots, not on a fixed atom count or model name.
 const bool sparse=Frozen && !mix_ && m.angular_max_dist!=m.max_dist &&
       m.lmax<=2 && F<=8 && M<=128 && edges_atom_grouped_ &&
       edge_count_<3*total_edge_blks_;
 if(sparse!=sparse_table_){
  // Do not retain two copies of the same per-step cache when the density changes.
  if(sparse){
   std::vector<double>().swap(step_aoa8_gate_v_);
   std::vector<double>().swap(step_aoa8_gate_d_);
   std::vector<double>().swap(step_aoa8_outer_v_);
   std::vector<double>().swap(step_aoa8_outer_d_);
   std::vector<unsigned char>().swap(step_aoa8_gate_rdy_);
   std::vector<unsigned char>().swap(step_aoa8_outer_rdy_);
   step_aoa8_blks_=0;
  }else{
   std::vector<double>().swap(step_fixed_radial_);
   std::vector<unsigned char>().swap(step_fixed_ready_);
  }
  sparse_table_=sparse;
 }
 if(sparse_table_){
  if(lammps_soa_direct_){
   edges_.resize(edge_count_);
   for(int i=0;i<n;++i)for(int j=atom_edge_start_[i];j<atom_edge_end_[i];++j)
    edges_[j]={i,edge_j_[j],{edge_dx_[j],edge_dy_[j],edge_dz_[j]}};
  }
  begin_impl<true>(n,all,types_,edges_);
  return;
 }
 if(effect_source_cache_){
  effect_source_signal_.resize(std::size_t(all)*F);
  effect_source_ready_.assign(all,0);
 }
 const auto ensure_size=[](std::vector<double>& values,std::size_t size){
  if(size>values.capacity()){
   const std::size_t cap = size + (size >> 2) + 4096;
   std::vector<double> tmp(cap);
   values.swap(tmp);
  } else if(size>values.size()){
   values.resize(size);
  }
 };
 const auto ensure_zero_dbl=[](std::vector<double>& values,std::size_t size){
  if(size>values.capacity()) values.reserve(size + (size >> 2) + 1024);
  values.assign(size, 0.0);
 };
 // Grow in small increments for fluctuating NPT neighborhoods. Bound the
 // reserved number of blocks as well as the number actually used. Records
 // are overwritten on first access, only the validity bits must be reset.
 const auto ensure_records=[](auto& v,std::size_t used,std::size_t limit,
                              std::size_t stride,std::size_t pad) {
  const auto need=used*stride+pad;
  // A change of layout can move part of the budget between banks.
  if(v.capacity()>limit*stride+pad){
   using Buffer=typename std::remove_reference<decltype(v)>::type;
   Buffer().swap(v);
  }
  if(need>v.capacity()){
   const auto cap=std::min(limit,used+used/8+1);
   using Buffer=typename std::remove_reference<decltype(v)>::type;
   Buffer(cap*stride+pad).swap(v);
  }else if(need>v.size())v.resize(need);
 };
 const auto step_buffers=[&](std::vector<double>& v,std::vector<double>& d,
                              std::vector<unsigned char>& ready,std::size_t used,
                              std::size_t limit,std::size_t width) {
  if(!used){ready.clear();return;}
  ensure_records(v,used,limit,width,8);
  ensure_records(d,used,limit,width,8);
  ensure_records(ready,used,limit,1,0);
  std::fill_n(ready.begin(),used,0);
 };
 step_adaptive_width_=adaptive_?adaptive_->cached_radial_width():0;
 const bool fast_legacy = (!mix_ && !adaptive_mode_ && !mixing_ && fast_basic_ready_ && fast_cheb_sss_ && edges_atom_grouped_);
 const bool fast_mix = (mix_ != nullptr && m.lmax<=4 && edges_atom_grouped_);

 // AoSoA-8 step radial cache for fast legacy/effect path (split v and d arrays)
 // Reuse the interpolated value/derivative pair for blocked Static models.
 // Cap automatic Static reuse separately, even with a large table budget.
 const bool static_reuse=Frozen && !gated_ && step_radial_cache_auto_;
 if(fast_legacy && (step_radial_cache_enabled_ || static_reuse) && total_edge_blks_ > 0){
  step_aoa8_gate_w_ = (gated_ && rank_fused_gate_) ? (L * gate_rank_) : F;
  step_aoa8_outer_w_ = (single_species_static_ && rank_fused_outer_) ? (L * outer_rank_) : F;
  const std::size_t gate_blk_dbl = gated_ ? (static_cast<std::size_t>(step_aoa8_gate_w_) * 8) : 0;
  const std::size_t outer_blk_dbl = static_cast<std::size_t>(step_aoa8_outer_w_) * 8;
  const std::size_t bytes_per_blk = 2 * (gate_blk_dbl + outer_blk_dbl) * sizeof(double) + 2;
  const auto budget=static_reuse?std::min<std::size_t>(step_radial_budget_,32u<<20):step_radial_budget_;
  const auto blocks=budget/bytes_per_blk;
  const auto cblks=std::min(total_edge_blks_,blocks);
  try{
   if(gated_)step_buffers(step_aoa8_gate_v_,step_aoa8_gate_d_,step_aoa8_gate_rdy_,cblks,blocks,gate_blk_dbl);
   else step_aoa8_gate_rdy_.clear();
   step_buffers(step_aoa8_outer_v_,step_aoa8_outer_d_,step_aoa8_outer_rdy_,cblks,blocks,outer_blk_dbl);
   step_aoa8_blks_ = cblks;
  }catch(const std::bad_alloc&){
   step_aoa8_blks_ = 0;
   step_aoa8_gate_rdy_.clear();
   step_aoa8_outer_rdy_.clear();
  }
  step_fixed_ready_.clear();
 } else {
  step_aoa8_blks_ = 0;
  step_aoa8_gate_rdy_.clear();
  step_aoa8_outer_rdy_.clear();
  if(!fast_mix && step_radial_cache_enabled_ && !edges_.empty()){
   const std::size_t fixed_width=4*std::size_t(F);
   const std::size_t bytes_per_edge=(fixed_width+step_adaptive_width_)*sizeof(double)+2;
   const std::size_t cached_edges=std::min(edges_.size(),step_radial_budget_/bytes_per_edge);
   try{
    ensure_size(step_fixed_radial_,cached_edges*fixed_width);
    ensure_size(step_adaptive_radial_,cached_edges*step_adaptive_width_);
    step_fixed_ready_.assign(2*cached_edges,0);
   }catch(const std::bad_alloc&){
    std::vector<double>().swap(step_fixed_radial_);
    std::vector<double>().swap(step_adaptive_radial_);
    std::vector<unsigned char>().swap(step_fixed_ready_);
   }
  } else {
   step_fixed_ready_.clear();
  }
 }

 // AoSoA-8 step radial cache for MixRadial (split v and d arrays, both direct & table modes)
 step_mix_window_=step_mix_prefix_=0;
 if(fast_mix && step_radial_cache_enabled_ && total_edge_blks_ > 0){
  const std::size_t gw = static_cast<std::size_t>(blocked_mix_->total_rows(true)) * 8;
  const std::size_t ow = static_cast<std::size_t>(blocked_mix_->total_rows(false)) * 8;
  const std::size_t bpb = 2 * (gw + ow) * sizeof(double) + 2;
  const auto blocks=step_radial_budget_/bpb;
  const auto cblks=std::min(total_edge_blks_,blocks);
  // The inner pass spans the MPI exchanges, but the outer readout
  // is local to each center. If a full cache would miss over 1/3 of the
  // blocks, recycle outer records in batches of eight complete centers.
  // Leave table lookup and thread-private accumulation on the usual path.
  std::size_t gc=cblks, oc=cblks, gc_limit=blocks, oc_limit=blocks;
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
  // WBN needs the site update between radial projection and the graph.
  // It can still recycle the much larger radial records by center tile.
  const bool local_update=site_ && !forward_only_;
#else
  constexpr bool local_update=false;
#endif
  if(mix_tiles_allowed_ && blocked_mix_->can_fast_direct_merged() &&
     (can_fused_outer_graph_ || local_update) && n_threads_==1 && n>=16 &&
     total_edge_blks_>blocks && (local_update || total_edge_blks_-blocks>blocks/2)){
   std::size_t max_blocks=0;
   for(int i=0;i<n;i+=8){
    std::size_t need=0;
    for(int j=i;j<std::min(i+8,n);++j)
     need+=(std::size_t(atom_edge_end_[j]-atom_edge_start_[j])+7)/8;
    max_blocks=std::max(max_blocks,need);
   }
   const auto outer_bytes=2*ow*sizeof(double)+1;
   const auto inner_bytes=2*gw*sizeof(double)+1;
   if(max_blocks && max_blocks<=step_radial_budget_/outer_bytes &&
      step_radial_budget_-max_blocks*outer_bytes>=inner_bytes){
    // Budget both reservations together. Block offsets in the LAMMPS
    // neighbor list need not follow the ordering of the center indices.
    const auto max_gate=(step_radial_budget_-max_blocks*outer_bytes)/inner_bytes;
    gc=std::min(total_edge_blks_,max_gate);
    gc_limit=std::min(max_gate,((gc+255)/256)*256);
    oc_limit=(step_radial_budget_-gc_limit*inner_bytes)/outer_bytes;
    step_mix_window_=max_blocks;
    // An expensive shared warp (tanh + logcosh) is worth keeping in
    // the prefix. A symmetric warp favors the smaller working set.
    if(blocked_mix_->expensive_shared_warp() && gc==total_edge_blks_)
     step_mix_prefix_=std::min(gc,oc_limit-max_blocks);
    oc=step_mix_prefix_+max_blocks;
   }
  }
  try{
   step_buffers(step_mix_gate_v_,step_mix_gate_d_,step_mix_gate_blk_rdy_,gc,gc_limit,gw);
   step_buffers(step_mix_outer_v_,step_mix_outer_d_,step_mix_outer_blk_rdy_,oc,oc_limit,ow);
   step_mix_aoa8_blks_ = gc;
  }catch(const std::bad_alloc&){
   step_mix_window_=step_mix_prefix_=0;
   step_mix_aoa8_blks_ = 0;
   step_mix_gate_blk_rdy_.clear();
   step_mix_outer_blk_rdy_.clear();
  }
 } else {
  step_mix_aoa8_blks_ = 0;
  step_mix_gate_blk_rdy_.clear();
  step_mix_outer_blk_rdy_.clear();
 }

 // outer() initializes each complete adjoint row before seeding/backpropagation.
 if(adaptive_projected_comm_){
  const std::size_t width=adaptive_->projection_width();
  adaptive_projected_.assign(std::size_t(all)*width,0);
  adaptive_projected_adj_.assign(std::size_t(all)*width,0);
 }
 outer_energy_fused_ = (can_fused_outer_graph_ && n >= 2 && (fast_legacy || fast_mix));
 gate_graph_fused_active_ = (can_fused_gate_graph_ && n >= 2 && (fast_legacy || fast_mix));
 ensure_zero_dbl(gate_, std::size_t(all)*W);
 ensure_zero_dbl(gate_adj_, std::size_t(all)*W);
 const int outer_stride = outer_energy_fused_ ? primitive_width(m,outer_rank_) : M;
 const int gate_stride = gate_graph_fused_active_ ? primitive_width(m,gate_rank_) : M;
 if(outer_energy_fused_) ensure_size(outer_moments_, std::size_t(n)*outer_stride);
 else ensure_zero_dbl(outer_moments_, std::size_t(n)*M);
 ensure_size(outer_adj_, std::size_t(n)*outer_stride);
 ensure_zero_dbl(local_gate_adj_, joint_?std::size_t(n)*M:0);
 ensure_zero_dbl(extra_energy_, std::size_t(n));
 // finish() assigns every owned site energy before gate-readout/ZBL additions.
 partial_.energy=0;partial_.virial.fill(0);
 if(std::size_t(all)>partial_.force.capacity()) partial_.force.reserve(std::size_t(all)+(std::size_t(all)>>2)+128);
 partial_.force.assign(all,std::array<double,3>{{0,0,0}});
 ensure_size(partial_.site_energy, std::size_t(n));
 if(!gated_)return;
 if(gate_graph_fused_active_) ensure_size(gate_moments_, std::size_t(n)*gate_stride);
 else ensure_zero_dbl(gate_moments_, std::size_t(n)*M);
 if(mix_tanh_)mix_hidden_.resize(static_cast<std::size_t>(n)*m.kmax);
 bool used_fused_gate = false;
 if(mix_){
  if(fast_mix) { mix_edges_fast<true,false>(); used_fused_gate = true; }
  else mix_edges<true,false>();
 } else if(fast_basic_ready_ && fast_cheb_sss_ && edges_atom_grouped_){
  forward_moments_fast<Frozen,true>(gate_moments_);
  used_fused_gate = rank_fused_gate_;
 } else if(effect_forward_stream_)forward_moments<Frozen,true,true>(gate_moments_);
 else forward_moments<Frozen,true,false>(gate_moments_);
 if(gate_graph_fused_active_){
  graph_batch8_gate_fwd_proj(gate_stride, n);
  return;
 }
 if(!used_fused_gate) for(int i=0;i<n;++i)contract(gate_moments_.data()+i*M,true);
 if(!fast_products_.empty() && (gate_product_end_-gate_product_begin_)>=150 && n>=2 && M<=4096) graph_batch8_fwd(gate_moments_.data(), M, n, true);
 else for(int i=0;i<n;++i) graph_fast(gate_moments_.data()+i*M,true);
 const bool use_omp_gate_proj = (n_threads_ > 1 && n >= 16 && !adaptive_mode_ && !mix_tanh_);
 if(use_omp_gate_proj){
  const std::size_t Q=gate_nodes_.size();
  const double* __restrict gw=gate_weights_flat_.data();
  const int* __restrict gn=gate_nodes_.data();
  const double* __restrict gm_base=gate_moments_.data();
  double* __restrict g_base=gate_.data();
  #pragma omp parallel num_threads(n_threads_)
  {
   std::vector<double> gnv_vec(Q > 512 ? Q : 0);
   double gnv_stk[512];
   double* __restrict gnv = (Q > 512) ? gnv_vec.data() : gnv_stk;
   #pragma omp for schedule(static)
   for(int i=0;i<n;++i){
    const double* a=gm_base+std::size_t(i)*M;
    for(std::size_t q=0;q<Q;++q) gnv[q]=a[gn[q]];
    double* __restrict go=g_base+std::size_t(i)*F;
    for(int mu=0;mu<F;++mu){
     const double* __restrict wrow=gw+std::size_t(mu)*Q;
     double acc=0.0;
     #pragma omp simd reduction(+:acc)
     for(std::size_t q=0;q<Q;++q) acc+=wrow[q]*gnv[q];
     go[mu]+=acc;
    }
   }
  }
 } else {
  for(int i=0;i<n;++i){
   double*a=gate_moments_.data()+i*M;
   if(adaptive_mode_)for(int q=0;q<W;++q)gate_[i*W+q]=a[feature_nodes_[q]];
   else if(mix_tanh_)project_mix_tanh<false>(i,a);
   else {
    const std::size_t Q=gate_nodes_.size();
    double* __restrict gnv=gate_node_vals_.data();
    for(std::size_t q=0;q<Q;++q) gnv[q]=a[gate_nodes_[q]];
    const double* __restrict gw=gate_weights_flat_.data();
    double* __restrict go=gate_.data()+std::size_t(i)*F;
    for(int mu=0;mu<F;++mu){
     const double* __restrict wrow=gw+std::size_t(mu)*Q;
     double acc=0.0;
     #pragma omp simd reduction(+:acc)
     for(std::size_t q=0;q<Q;++q) acc+=wrow[q]*gnv[q];
     go[mu]+=acc;
    }
   }
  }
 }
 if(adaptive_projected_comm_){
  const std::size_t width=adaptive_->projection_width();
  for(int i=0;i<n;++i){
   double* projected=adaptive_projected_.data()+std::size_t(i)*width;
   adaptive_->project(gate_.data()+i*W,projected);
   adaptive_->prepare_coefficients(projected,types_[i]);
  }
 }
}
template<bool Frozen>
void Kernel::outer_blocked(double* descriptors){const Model&m=model_;int M=m.moments,F=m.radial_funcs;
 typedef std::chrono::steady_clock Clock;Clock::time_point stamp;
 if(profile_enabled_){outer_profile_.fill(0);stamp=Clock::now();}
 const auto stage=[&](int index){if(profile_enabled_){const auto now=Clock::now();outer_profile_[index]=std::chrono::duration<double>(now-stamp).count();stamp=now;}};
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
  for(std::size_t i=0;i<types_.size();++i){
   if(active[i]){adaptive_->project(gate_.data()+i*feature_width_,projected.data()+i*PW);adaptive_->prepare_coefficients(projected.data()+i*PW,types_[i]);}
  }
 }
 if(effect_source_cache_){
  const double* __restrict ot = effect_outer_type_.data();
  const double* __restrict ga = effect_gate_add_.data();
  const double* __restrict gt = gate_.data();
  double* __restrict sig = effect_source_signal_.data();
  unsigned char* __restrict rdy = effect_source_ready_.data();
  const int* __restrict tdata = types_.data();
  const int nall = all_;
  const bool use_omp_sig = (n_threads_ > 1 && nall >= 64);
  if(use_omp_sig){
   #pragma omp parallel for num_threads(n_threads_) schedule(static)
   for(int j=0;j<nall;++j){
    const std::size_t row=std::size_t(j)*F, type=std::size_t(tdata[j])*F;
    #pragma omp simd
    for(int mu=0;mu<F;++mu) sig[row+mu]=ot[type+mu]+ga[type+mu]*gt[row+mu];
    rdy[j]=1;
   }
  } else {
   for(int j=0;j<nall;++j){
    const std::size_t row=std::size_t(j)*F, type=std::size_t(tdata[j])*F;
    #pragma omp simd
    for(int mu=0;mu<F;++mu) sig[row+mu]=ot[type+mu]+ga[type+mu]*gt[row+mu];
    rdy[j]=1;
   }
  }
 }
 bool used_fused_outer = false;
 if(!pure_&&!adaptive_mode_){
  if(fast_basic_ready_ && fast_cheb_sss_ && edges_atom_grouped_){
   forward_moments_fast<Frozen,false>(outer_moments_);
   used_fused_outer = rank_fused_outer_;
  }
  else if(effect_forward_stream_)forward_moments<Frozen,false,true>(outer_moments_);
  else forward_moments<Frozen,false,false>(outer_moments_);
 }
 auto&v=v_scratch_;auto&d=d_scratch_;auto&s=s_scratch_;
 const auto&species=species_;bool sp=species_readout_;
 if(!used_fused_outer && outer_rank_ && !mix_) for(int i=0;i<owned_;++i)contract(outer_moments_.data()+i*M,false);
 stage(0);
 if(step_mix_window_){
  mix_outer_windowed(primitive_width(m,outer_rank_),descriptors);
  return;
 }
 if(mix_){if(m.lmax<=4 && edges_atom_grouped_){mix_edges_fast<false,false>();}else mix_edges<false,false>();}
 else if(mixing_)for(const auto&e:edges_){edge_mixer<Frozen,false>(e,v,d,s);for(std::size_t b=0;b<v.size();++b)outer_moments_[e.i*M+outer_begin_+b]+=v[b];}
 if(adaptive_)for(const auto&e:edges_){adaptive_->edge(radial_,e.d,types_[e.i],types_[e.j],gate_.data()+e.j*feature_width_,v,d,s,false,nullptr,nullptr,PW?projected.data()+e.j*PW:nullptr,nullptr,
      std::size_t(&e-edges_.data())<step_fixed_ready_.size()/2?step_adaptive_radial_.data()+std::size_t(&e-edges_.data())*step_adaptive_width_:nullptr,false);for(std::size_t b=0;b<v.size();++b)outer_moments_[e.i*M+outer_begin_+b]+=v[b];}
 stage(1);
 const int outer_nprod = int(fast_products_.size()) - outer_product_;
 if(descriptors){
  if(outer_energy_fused_)
   graph_batch8_outer_fwd_rev_range(0,(owned_+7)/8,primitive_width(m,outer_rank_),owned_,nullptr,descriptors);
  else descriptor_rows(0,owned_,descriptors);
  return;
 }
 if(site_)outer_rows(0,owned_);
 else if(outer_energy_fused_){
  graph_batch8_outer_fwd_rev(primitive_width(m,outer_rank_), owned_);
 } else {
  if(!fast_products_.empty() && outer_nprod>=150 && owned_>=2 && M<=4096) graph_batch8_fwd(outer_moments_.data(), M, owned_, false);
  else for(int i=0;i<owned_;++i) graph_fast(outer_moments_.data()+i*M,false);
  const bool use_omp_seed = (n_threads_ > 1 && owned_ >= 32 && !joint_);
  if(use_omp_seed){
   const int nown = owned_;
   const int sc = m.scalar_count;
   const int* __restrict smap = m.scalar_mapping.data();
   const int* __restrict tdata = types_.data();
   const double* __restrict ldata = linear_.data();
   const double* __restrict sdata = species_.data();
   const int ssz = static_cast<int>(species_.size());
   double* __restrict adj_all = outer_adj_.data();
   #pragma omp parallel for num_threads(n_threads_) schedule(static)
   for(int i=0;i<nown;++i){
    double* a = adj_all + std::size_t(i)*M;
    std::memset(a, 0, std::size_t(M)*sizeof(double));
    const int ti = tdata[i];
    const double sp_fac = sp ? 1.0 : ((ti >= 0 && ti < ssz) ? sdata[ti] : 0.0);
    const double* __restrict lrow = ldata + (sp ? std::size_t(ti)*sc : 0);
    for(int q=0;q<sc;++q) a[smap[q]] += sp_fac * lrow[q];
   }
  } else {
   for(int i=0;i<owned_;++i){
    double*row=outer_moments_.data()+std::size_t(i)*M; double*a=outer_adj_.data()+std::size_t(i)*M;
    std::fill(a,a+M,0.0);
    const double sp_fac = sp ? 1.0 : at(species, types_[i]);
    const double* __restrict lrow = linear_.data() + (sp ? std::size_t(types_[i])*m.scalar_count : 0);
    for(int q=0;q<m.scalar_count;++q) a[m.scalar_mapping[q]] += sp_fac * lrow[q];
    if(joint_) extra_energy_[i]=joint_->evaluate(types_[i],at(species,types_[i]),row,gate_moments_.data()+std::size_t(i)*M,a,local_gate_adj_.data()+std::size_t(i)*M);
   }
  }
  if(!fast_products_.empty() && outer_nprod>=150 && owned_>=2 && M<=4096) graph_batch8_rev(outer_adj_.data(), outer_moments_.data(), M, owned_, false);
  else for(int i=0;i<owned_;++i) graph_fast(outer_adj_.data()+i*M,false,true,outer_moments_.data()+i*M);
  if(!used_fused_outer) for(int i=0;i<owned_;++i) contract(outer_adj_.data()+i*M,false,true);
 }
 stage(2);
 // Outer coordinate and gate adjoints; coordinates are accumulated in finish.
 if(!pure_&&!adaptive_mode_){
  if(fast_basic_ready_ && fast_cheb_sss_ && edges_atom_grouped_) coordinate_reverse_fast<Frozen,false>(outer_adj_,partial_);
  else if(reverse_stream_)coordinate_reverse<Frozen,true,false>(outer_adj_,partial_);
  else coordinate_reverse<Frozen,false,false>(outer_adj_,partial_);
 }
 stage(3);
 if(mix_){if(m.lmax<=4 && edges_atom_grouped_)mix_edges_fast<false,true>();else mix_edges<false,true>();}
 else if(mixing_)for(const auto&e:edges_){edge_mixer<Frozen,true>(e,v,d,s);std::array<double,3>g{{0,0,0}};for(std::size_t b=0;b<v.size();++b){double adj=outer_adj_[e.i*M+outer_begin_+b];if(gated_)for(int mu=0;mu<F;++mu)gate_adj_[e.j*F+mu]+=adj*s[b*F+mu];for(int q=0;q<3;++q)g[q]+=adj*d[3*b+q];}add_force(partial_,e,g);}
 if(adaptive_)for(const auto&e:edges_){adaptive_->edge(radial_,e.d,types_[e.i],types_[e.j],gate_.data()+e.j*feature_width_,v,d,s,true,outer_adj_.data()+e.i*M+outer_begin_,gate_adj_.data()+e.j*feature_width_,PW?projected.data()+e.j*PW:nullptr,PW?projected_adj.data()+e.j*PW:nullptr,
      std::size_t(&e-edges_.data())<step_fixed_ready_.size()/2?step_adaptive_radial_.data()+std::size_t(&e-edges_.data())*step_adaptive_width_:nullptr,true);std::array<double,3>g{{0,0,0}};for(std::size_t b=0;b<v.size();++b){double adj=outer_adj_[e.i*M+outer_begin_+b];for(int q=0;q<3;++q)g[q]+=adj*d[3*b+q];}add_force(partial_,e,g);}
 // Reduce to the original q-width signal before the existing reverse MPI exchange.
 if(PW && !adaptive_projected_comm_){
  for(std::size_t i=0;i<types_.size();++i){
   if(active[i])adaptive_->project_reverse(projected_adj.data()+i*PW,gate_adj_.data()+i*feature_width_);
  }
 }
 stage(4);
}
template<bool Frozen,bool Moment>
const Result& Kernel::finish_blocked(){const Model&m=model_;int M=m.moments,F=m.radial_funcs;Result&out=partial_;
 if(adaptive_projected_comm_){
  const std::size_t width=adaptive_->projection_width();
  for(int i=0;i<owned_;++i)
   adaptive_->project_reverse(adaptive_projected_adj_.data()+i*width,gate_adj_.data()+i*feature_width_);
 }
 const auto&species=species_;const auto&bias=bias_;bool sp=species_readout_;
 const bool use_omp_fin = (n_threads_ > 1 && owned_ >= 16);
 const auto& gate_readout=gate_readout_;
 if(!Moment){
  if(outer_energy_fused_){
   const int nown = owned_;
   const int* __restrict tdata = types_.data();
   const double* __restrict sdata = species_.data();
   const int ssz = static_cast<int>(species_.size());
   const double* __restrict bdata = bias_.data();
   const int bsz = static_cast<int>(bias_.size());
   const double* __restrict exdata = extra_energy_.data();
   const double* __restrict odot = outer_site_dot_.data();
   double* __restrict se_out = out.site_energy.data();
   for(int i=0;i<nown;++i){
    const int ti = tdata[i];
    const double sv = (ti >= 0 && ti < ssz) ? sdata[ti] : 0.0;
    const double bv = (ti >= 0 && ti < bsz) ? bdata[ti] : 0.0;
    se_out[i] = sv + bv + exdata[i] + odot[i];
   }
  } else if(use_omp_fin){
   const int nown = owned_;
   const int sc = m.scalar_count;
   const int* __restrict smap = m.scalar_mapping.data();
   const int* __restrict tdata = types_.data();
   const double* __restrict sdata = species_.data();
   const int ssz = static_cast<int>(species_.size());
   const double* __restrict bdata = bias_.data();
   const int bsz = static_cast<int>(bias_.size());
   const double* __restrict exdata = extra_energy_.data();
   const double* __restrict ldata = linear_.data();
   const double* __restrict omdata = outer_moments_.data();
   double* __restrict se_out = out.site_energy.data();
   #pragma omp parallel for num_threads(n_threads_) schedule(static)
   for(int i=0;i<nown;++i){
    const int ti = tdata[i];
    const double sv = (ti >= 0 && ti < ssz) ? sdata[ti] : 0.0;
    const double bv = (ti >= 0 && ti < bsz) ? bdata[ti] : 0.0;
    double E = sv + bv + exdata[i];
    const double sp_fac = sp ? 1.0 : sv;
    const double* __restrict lrow = ldata + (sp ? std::size_t(ti)*sc : 0);
    const double* __restrict om = omdata + std::size_t(i)*M;
    for(int q=0;q<sc;++q) E += sp_fac * lrow[q] * om[smap[q]];
    se_out[i] = E;
   }
  } else {
   for(int i=0;i<owned_;++i){double E=at(species,types_[i])+at(bias,types_[i])+extra_energy_[i];for(int q=0;q<m.scalar_count;++q)E+=(sp?1:at(species,types_[i]))*linear_[(sp?types_[i]*m.scalar_count:0)+q]*outer_moments_[std::size_t(i)*M+m.scalar_mapping[q]];out.site_energy[i]=E;}
  }
  for(int i=0;i<owned_;++i) out.energy+=out.site_energy[i];
  if(gate_readout_enabled_)for(int i=0;i<owned_;++i){double E=0;for(std::size_t q=0;q<gate_nodes_.size();++q)E+=(sp?1:at(species,types_[i]))*gate_readout.at(q)*gate_moments_[i*M+gate_nodes_[q]];out.site_energy[i]+=E;out.energy+=E;}
 }
 if(gated_){
  if(gate_graph_fused_active_){
   const int gate_stride = primitive_width(m,gate_rank_);
   const std::size_t need = std::size_t(owned_)*gate_stride;
   if(need > gate_moment_adj_.capacity()) gate_moment_adj_.reserve(need + (need >> 2) + 1024);
   if(need > gate_moment_adj_.size()) gate_moment_adj_.resize(need);
   graph_batch8_gate_rev_proj(gate_stride, owned_);
   if(mix_) mix_edges_fast<true,true>();
   else coordinate_reverse_fast<Frozen,true>(gate_moment_adj_, out);
  } else {
   if(std::size_t(owned_)*M > gate_moment_adj_.capacity()) gate_moment_adj_.reserve(std::size_t(owned_)*M + ((std::size_t(owned_)*M)>>2) + 1024);
   gate_moment_adj_.assign(std::size_t(owned_)*M,0.0);
   auto& adj=gate_moment_adj_;
   const bool use_omp_ga = (use_omp_fin && !adaptive_mode_ && !mix_tanh_ && !joint_);
   if(use_omp_ga){
    const std::size_t Q=gate_nodes_.size();
    const int nown = owned_;
    const double* __restrict gw=gate_weights_flat_.data();
    const int* __restrict gn=gate_nodes_.data();
    const double* __restrict ga_base=gate_adj_.data();
    double* __restrict adj_base=adj.data();
    const int* __restrict tdata=types_.data();
    const double* __restrict sdata=species_.data();
    const int ssz=static_cast<int>(species_.size());
    const double* __restrict grdata=gate_readout_.data();
    const bool gr_en=!Moment && gate_readout_enabled_;
    #pragma omp parallel num_threads(n_threads_)
    {
     std::vector<double> gnv_vec(Q > 512 ? Q : 0);
     double gnv_stk[512];
     double* __restrict gnv = (Q > 512) ? gnv_vec.data() : gnv_stk;
     #pragma omp for schedule(static)
     for(int i=0;i<nown;++i){
      double* a=adj_base+std::size_t(i)*M;
      const double* __restrict ga=ga_base+std::size_t(i)*F;
      std::fill(gnv, gnv+Q, 0.0);
      for(int mu=0;mu<F;++mu){
       const double gval=ga[mu];
       const double* __restrict wrow=gw+std::size_t(mu)*Q;
       #pragma omp simd
       for(std::size_t q=0;q<Q;++q) gnv[q]+=gval*wrow[q];
      }
      for(std::size_t q=0;q<Q;++q) a[gn[q]]+=gnv[q];
      if(gr_en){
       const int ti=tdata[i];
       const double sp_fac = sp ? 1.0 : ((ti >= 0 && ti < ssz) ? sdata[ti] : 0.0);
       for(std::size_t q=0;q<Q;++q) a[gn[q]]+=sp_fac*grdata[q];
      }
     }
    }
   } else {
    for(int i=0;i<owned_;++i){
     double*a=adj.data()+i*M;
     if(!Moment && joint_)std::copy(local_gate_adj_.begin()+i*M,local_gate_adj_.begin()+(i+1)*M,a);
     if(adaptive_mode_)for(int q=0;q<feature_width_;++q)a[feature_nodes_[q]]+=gate_adj_[i*feature_width_+q];
     else if(mix_tanh_)project_mix_tanh<true>(i,a);
     else {
      const std::size_t Q=gate_nodes_.size();
      const double* __restrict gw=gate_weights_flat_.data();
      const double* __restrict ga=gate_adj_.data()+std::size_t(i)*F;
      double* __restrict gnv=gate_node_vals_.data();
      std::fill(gnv, gnv+Q, 0.0);
      for(int mu=0;mu<F;++mu){
       const double gval=ga[mu];
       const double* __restrict wrow=gw+std::size_t(mu)*Q;
       #pragma omp simd
       for(std::size_t q=0;q<Q;++q) gnv[q]+=gval*wrow[q];
      }
      for(std::size_t q=0;q<Q;++q) a[gate_nodes_[q]]+=gnv[q];
     }
     if(!Moment && gate_readout_enabled_)for(std::size_t q=0;q<gate_nodes_.size();++q)a[gate_nodes_[q]]+=(sp?1:at(species,types_[i]))*gate_readout.at(q);
    }
   }
   if(!fast_products_.empty() && (gate_product_end_-gate_product_begin_)>=150 && owned_>=2 && M<=4096) graph_batch8_rev(adj.data(), gate_moments_.data(), M, owned_, true);
   else for(int i=0;i<owned_;++i) graph_fast(adj.data()+i*M,true,true,gate_moments_.data()+i*M);
   const bool used_fused_gate = (!mix_ && fast_basic_ready_ && fast_cheb_sss_ && edges_atom_grouped_ && rank_fused_gate_);
   if(!used_fused_gate) for(int i=0;i<owned_;++i) contract(adj.data()+i*M,true,true);
   if(mix_){
    if(m.lmax<=4 && edges_atom_grouped_) mix_edges_fast<true,true>();
    else mix_edges<true,true>();
   } else if(fast_basic_ready_ && fast_cheb_sss_ && edges_atom_grouped_) {
    coordinate_reverse_fast<Frozen,true>(adj,out);
   } else if(reverse_stream_&&!pure_&&!adaptive_mode_) coordinate_reverse<Frozen,true,true>(adj,out);
   else coordinate_reverse<Frozen,false,true>(adj,out);
  }
 }
 if(!Moment && zbl_)add_zbl(out);
 return out;
}
void Kernel::graph_fast(double* __restrict v, bool gate, bool reverse, const double* __restrict values) const {
  if (fast_products_.empty()) { graph(v, gate, reverse, values); return; }
  const int lo = gate ? gate_product_begin_ : outer_product_;
  const int hi = gate ? gate_product_end_ : static_cast<int>(fast_products_.size());
  const FastProd* __restrict prods = fast_products_.data();
  if (reverse) {
    for (int q = hi - 1; q >= lo; --q) {
      const auto& p = prods[q];
      const double z = p.c * v[p.out];
      v[p.a] += z * values[p.b];
      v[p.b] += z * values[p.a];
    }
  } else {
    for (int q = lo; q < hi; ++q) {
      const auto& p = prods[q];
      v[p.out] += p.c * v[p.a] * v[p.b];
    }
  }
}

namespace {
inline double* aligned64_base(std::vector<double>& v) {
  double* p = v.data();
  const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
  const std::size_t off = (8 - ((addr >> 3) & 7)) & 7;
  return p + off;
}
inline const double* aligned64_base(const std::vector<double>& v) {
  const double* p = v.data();
  const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
  const std::size_t off = (8 - ((addr >> 3) & 7)) & 7;
  return p + off;
}
}

void Kernel::graph_batch8_fwd_range(int bi_beg, int bi_end, double* base, int M, int count, bool gate) const {
  const int m_min = gate ? gate_graph_min_m_ : outer_graph_min_m_;
  const int m_max = gate ? gate_graph_max_m_ : outer_graph_max_m_;
  const int m_span = m_max - m_min + 1;
  const auto& prel = gate ? gate_prods_rel_ : outer_prods_rel_;
  const FastProd* __restrict prods = prel.data();
  const int nprod = static_cast<int>(prel.size());
  std::vector<double> buf_vec(m_span > 2048 ? static_cast<std::size_t>(m_span) * 8 + 8 : 0);
  alignas(64) double buf_stk[2048][8];
  double (*buf)[8] = (m_span > 2048)
      ? reinterpret_cast<double (*)[8]>(aligned64_base(buf_vec))
      : buf_stk;
  for (int bi = bi_beg; bi < bi_end; ++bi) {
    const int i = bi * 8;
    const int cnt = std::min(8, count - i);
    const double* in_rows[8];
    double* out_rows[8];
    for (int p = 0; p < cnt; ++p) {
      double* rp = base + static_cast<std::size_t>(i + p) * M + m_min;
      in_rows[p] = rp; out_rows[p] = rp;
    }
    for (int p = cnt; p < 8; ++p) { in_rows[p] = in_rows[0]; out_rows[p] = out_rows[0]; }
    fast_ops::transpose_8xN_to_Nx8_pad0(in_rows, cnt, m_span, buf);
    for (int q = 0; q < nprod; ++q) {
      const auto& pr = prods[q];
      const double c = pr.c;
      const double* __restrict pa = buf[pr.a];
      const double* __restrict pb = buf[pr.b];
      double* __restrict po = buf[pr.out];
      #pragma omp simd
      for (int p = 0; p < 8; ++p) po[p] += c * pa[p] * pb[p];
    }
    fast_ops::transpose_Nx8_to_8xN<false>(buf, cnt, m_span, out_rows);
  }
}

void Kernel::graph_batch8_fwd(double* base, int M, int count, bool gate) const {
  const int nbatches = (count + 7) >> 3;
  if (n_threads_ > 1 && nbatches >= 2) {
    const int nthr = n_threads_;
    #pragma omp parallel num_threads(nthr)
    {
      const int tid = sus2_omp_tid();
      const int nt = sus2_omp_nt();
      const int b0 = (nbatches * tid) / nt;
      const int b1 = (nbatches * (tid + 1)) / nt;
      if (b0 < b1) graph_batch8_fwd_range(b0, b1, base, M, count, gate);
    }
  } else {
    graph_batch8_fwd_range(0, nbatches, base, M, count, gate);
  }
}

void Kernel::graph_batch8_rev_range(int bi_beg, int bi_end, double* adj_base, const double* val_base, int M, int count, bool gate) const {
  const int m_min = gate ? gate_graph_min_m_ : outer_graph_min_m_;
  const int m_max = gate ? gate_graph_max_m_ : outer_graph_max_m_;
  const int m_span = m_max - m_min + 1;
  const auto& prel = gate ? gate_prods_rel_ : outer_prods_rel_;
  const FastProd* __restrict prods = prel.data();
  const int nprod = static_cast<int>(prel.size());
  std::vector<double> abuf_vec(m_span > 2048 ? static_cast<std::size_t>(m_span) * 8 + 8 : 0);
  std::vector<double> vbuf_vec(m_span > 2048 ? static_cast<std::size_t>(m_span) * 8 + 8 : 0);
  alignas(64) double abuf_stk[2048][8];
  alignas(64) double vbuf_stk[2048][8];
  double (*abuf)[8] = (m_span > 2048) ? reinterpret_cast<double (*)[8]>(aligned64_base(abuf_vec)) : abuf_stk;
  double (*vbuf)[8] = (m_span > 2048) ? reinterpret_cast<double (*)[8]>(aligned64_base(vbuf_vec)) : vbuf_stk;
  for (int bi = bi_beg; bi < bi_end; ++bi) {
    const int i = bi * 8;
    const int cnt = std::min(8, count - i);
    const double* a_in[8];
    const double* v_in[8];
    double* a_out[8];
    for (int p = 0; p < cnt; ++p) {
      const std::size_t off = static_cast<std::size_t>(i + p) * M + m_min;
      a_in[p] = adj_base + off; a_out[p] = adj_base + off;
      v_in[p] = val_base + off;
    }
    for (int p = cnt; p < 8; ++p) { a_in[p] = a_in[0]; a_out[p] = a_out[0]; v_in[p] = v_in[0]; }
    fast_ops::transpose_8xN_to_Nx8_pad0(a_in, cnt, m_span, abuf);
    fast_ops::transpose_8xN_to_Nx8_pad0(v_in, cnt, m_span, vbuf);
    for (int q = nprod - 1; q >= 0; --q) {
      const auto& pr = prods[q];
      const double c = pr.c;
      const double* __restrict po = abuf[pr.out];
      if (pr.a == pr.b) {
        const double* __restrict va = vbuf[pr.a];
        double* __restrict aa = abuf[pr.a];
        const double c2 = 2.0 * c;
        #pragma omp simd
        for (int p = 0; p < 8; ++p) aa[p] += c2 * po[p] * va[p];
      } else {
        const double* __restrict va = vbuf[pr.a];
        const double* __restrict vb = vbuf[pr.b];
        double* __restrict aa = abuf[pr.a];
        double* __restrict ab = abuf[pr.b];
        #pragma omp simd
        for (int p = 0; p < 8; ++p) {
          const double z = c * po[p];
          aa[p] += z * vb[p];
          ab[p] += z * va[p];
        }
      }
    }
    fast_ops::transpose_Nx8_to_8xN<false>(abuf, cnt, m_span, a_out);
  }
}

void Kernel::graph_batch8_rev(double* adj_base, const double* val_base, int M, int count, bool gate) const {
  const int nbatches = (count + 7) >> 3;
  if (n_threads_ > 1 && nbatches >= 2) {
    const int nthr = n_threads_;
    #pragma omp parallel num_threads(nthr)
    {
      const int tid = sus2_omp_tid();
      const int nt = sus2_omp_nt();
      const int b0 = (nbatches * tid) / nt;
      const int b1 = (nbatches * (tid + 1)) / nt;
      if (b0 < b1) graph_batch8_rev_range(b0, b1, adj_base, val_base, M, count, gate);
    }
  } else {
    graph_batch8_rev_range(0, nbatches, adj_base, val_base, M, count, gate);
  }
}

// Fused outer forward graph + site readout energy + reverse graph in L1/L2 cache.
// Only the input primitives and their adjoints go through per-atom storage.
void Kernel::graph_batch8_outer_fwd_rev_range(int bi_beg, int bi_end, int M, int count,
                                              double* workspace,double* descriptors) {
  const int m_min = outer_graph_min_m_;
  const int m_max = outer_graph_max_m_;
  const int m_span = m_max - m_min + 1;
  const int in_cnt = M;  // packed primitive stride
  const int in_rel = (outer_rank_ ? outer_begin_ : 0) - m_min;
  const FastProd* __restrict prods = outer_prods_rel_.data();
  const int nprod = static_cast<int>(outer_prods_rel_.size());
  const int sc = model_.scalar_count;
  const int* __restrict smap_rel = outer_smap_rel_.data();
  const int* __restrict tdata = types_.data();
  const double* __restrict ldata = linear_.data();
  const double* __restrict sdata = species_.data();
  const int ssz = static_cast<int>(species_.size());
  const bool sp = species_readout_;
  const double* __restrict om_base = outer_moments_.data();
  double* __restrict oa_base = outer_adj_.data();
  double* __restrict odot = outer_site_dot_.data();

  std::vector<double> heap;
  if(m_span>2048 && !workspace){
    heap.resize(std::size_t(m_span)*16+8);
    workspace=aligned64_base(heap);
  }
  alignas(64) double vbuf_stk[2048][8];
  alignas(64) double abuf_stk[2048][8];
  auto* vbuf=(m_span>2048) ? reinterpret_cast<double (*)[8]>(workspace) : vbuf_stk;
  auto* abuf=(m_span>2048) ? vbuf+m_span : abuf_stk;

  for (int bi = bi_beg; bi < bi_end; ++bi) {
    const int i = bi * 8;
    const int cnt = std::min(8, count - i);
    std::memset(vbuf, 0, static_cast<std::size_t>(m_span) * 8 * sizeof(double));
    const double* in_rows[8];
    double* out_rows[8];
    for (int p = 0; p < cnt; ++p) {
      const std::size_t off = static_cast<std::size_t>(i + p) * M;
      in_rows[p] = om_base + off;
      out_rows[p] = oa_base + off;
    }
    for (int p = cnt; p < 8; ++p) { in_rows[p] = in_rows[0]; out_rows[p] = out_rows[0]; }
    fast_ops::transpose_8xN_to_Nx8_pad0(in_rows, cnt, in_cnt, vbuf + in_rel);

    for (int q = 0; q < nprod; ++q) {
      const auto& pr = prods[q];
      const double c = pr.c;
      const double* __restrict pa = vbuf[pr.a];
      const double* __restrict pb = vbuf[pr.b];
      double* __restrict po = vbuf[pr.out];
      #pragma omp simd
      for (int p = 0; p < 8; ++p) po[p] += c * pa[p] * pb[p];
    }

    // Keep the compact primitive stride even for descriptor-only evaluation.
    // Copy live lanes before the next group of centers overwrites the tile.
    auto* output=descriptors;
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
    if (!output) output=descriptor_sink_;
#endif
    if (output) {
      for (int p = 0; p < cnt; ++p)
        for (int q = 0; q < sc; ++q)
          output[std::size_t(i+p)*sc+q] = vbuf[smap_rel[q]][p];
      if (descriptors) continue;
    }
    std::memset(abuf, 0, static_cast<std::size_t>(m_span) * 8 * sizeof(double));
    if (!sp) {
      alignas(64) double sp8[8], edot8[8] = {0,0,0,0,0,0,0,0};
      for (int p = 0; p < cnt; ++p) {
        const int ti = tdata[i + p];
        sp8[p] = (ti >= 0 && ti < ssz) ? sdata[ti] : 0.0;
      }
      for (int p = cnt; p < 8; ++p) sp8[p] = sp8[0];
      for (int q = 0; q < sc; ++q) {
        const double lq = ldata[q];
        const int idx = smap_rel[q];
        double* __restrict ao = abuf[idx];
        const double* __restrict vo = vbuf[idx];
        #pragma omp simd
        for (int p = 0; p < 8; ++p) {
          const double w = sp8[p] * lq;
          ao[p] += w;
          edot8[p] += w * vo[p];
        }
      }
      for (int p = 0; p < cnt; ++p) odot[i + p] = edot8[p];
    } else {
      for (int p = 0; p < cnt; ++p) {
        const double* __restrict lrow = ldata + static_cast<std::size_t>(tdata[i + p]) * sc;
        double ed = 0.0;
        for (int q = 0; q < sc; ++q) {
          const double w = lrow[q];
          const int idx = smap_rel[q];
          abuf[idx][p] += w;
          ed += w * vbuf[idx][p];
        }
        odot[i + p] = ed;
      }
      if (cnt < 8) {
        for (int q = 0; q < sc; ++q) {
          const int idx = smap_rel[q];
          const double pad = abuf[idx][0];
          for (int p = cnt; p < 8; ++p) abuf[idx][p] = pad;
        }
      }
    }

    for (int q = nprod - 1; q >= 0; --q) {
      const auto& pr = prods[q];
      const double c = pr.c;
      const double* __restrict po = abuf[pr.out];
      if (pr.a == pr.b) {
        const double* __restrict va = vbuf[pr.a];
        double* __restrict aa = abuf[pr.a];
        const double c2 = 2.0 * c;
        #pragma omp simd
        for (int p = 0; p < 8; ++p) aa[p] += c2 * po[p] * va[p];
      } else {
        const double* __restrict va = vbuf[pr.a];
        const double* __restrict vb = vbuf[pr.b];
        double* __restrict aa = abuf[pr.a];
        double* __restrict ab = abuf[pr.b];
        #pragma omp simd
        for (int p = 0; p < 8; ++p) {
          const double z = c * po[p];
          aa[p] += z * vb[p];
          ab[p] += z * va[p];
        }
      }
    }
    fast_ops::transpose_Nx8_to_8xN<false>(abuf + in_rel, cnt, in_cnt, out_rows);
  }
}

void Kernel::graph_batch8_outer_fwd_rev(int M, int count) {
  if (static_cast<std::size_t>(count) > outer_site_dot_.size()) outer_site_dot_.resize(count);
  const int nbatches = (count + 7) >> 3;
  if (n_threads_ > 1 && nbatches >= 2) {
    const int nthr = n_threads_;
    #pragma omp parallel num_threads(nthr)
    {
      const int tid = sus2_omp_tid();
      const int nt = sus2_omp_nt();
      const int b0 = (nbatches * tid) / nt;
      const int b1 = (nbatches * (tid + 1)) / nt;
      if (b0 < b1) graph_batch8_outer_fwd_rev_range(b0, b1, M, count);
    }
  } else {
    graph_batch8_outer_fwd_rev_range(0, nbatches, M, count);
  }
}

// Fused gate forward graph + AoSoA-8 value cache save + 8-atom batched gate projection.
void Kernel::graph_batch8_gate_fwd_proj_range(int bi_beg, int bi_end, int M, int count) {
  const int m_min = gate_graph_min_m_;
  const int m_max = gate_graph_max_m_;
  const int m_span = m_max - m_min + 1;
  const int F = model_.radial_funcs;
  const int in_cnt = M;  // packed primitive stride
  const int in_rel = (gate_rank_ ? gate_begin_ : 0) - m_min;
  const int v_save = gate_rev_v_cnt_;
  const int Q = static_cast<int>(gate_nodes_rel_.size());
  const FastProd* __restrict prods = gate_prods_rel_.data();
  const int nprod = static_cast<int>(gate_prods_rel_.size());
  const int* __restrict gn_rel = gate_nodes_rel_.data();
  const double* __restrict gw = gate_weights_flat_.data();
  const double* __restrict gm_base = gate_moments_.data();
  double* __restrict g_base = gate_.data();
  double* __restrict vc_base = aligned64_base(gate_val_cache_);

  std::vector<double> vbuf_vec(m_span > 2048 ? static_cast<std::size_t>(m_span) * 8 + 8 : 0);
  alignas(64) double vbuf_stk[2048][8];
  double (*vbuf)[8] = (m_span > 2048) ? reinterpret_cast<double (*)[8]>(aligned64_base(vbuf_vec)) : vbuf_stk;
  std::vector<double> gnv_vec(Q > 512 ? static_cast<std::size_t>(Q) * 8 + 8 : 0);
  alignas(64) double gnv_stk[512][8];
  double (*gnv8)[8] = (Q > 512) ? reinterpret_cast<double (*)[8]>(aligned64_base(gnv_vec)) : gnv_stk;
  alignas(64) double gate8[fast_ops::kMaxFastF][8];

  for (int bi = bi_beg; bi < bi_end; ++bi) {
    const int i = bi * 8;
    const int cnt = std::min(8, count - i);
    std::memset(vbuf, 0, static_cast<std::size_t>(m_span) * 8 * sizeof(double));
    const double* in_rows[8];
    double* g_rows[8];
    for (int p = 0; p < cnt; ++p) {
      in_rows[p] = gm_base + static_cast<std::size_t>(i + p) * M;
      g_rows[p] = g_base + static_cast<std::size_t>(i + p) * F;
    }
    for (int p = cnt; p < 8; ++p) { in_rows[p] = in_rows[0]; g_rows[p] = g_rows[0]; }
    fast_ops::transpose_8xN_to_Nx8_pad0(in_rows, cnt, in_cnt, vbuf + in_rel);

    for (int q = 0; q < nprod; ++q) {
      const auto& pr = prods[q];
      const double c = pr.c;
      const double* __restrict pa = vbuf[pr.a];
      const double* __restrict pb = vbuf[pr.b];
      double* __restrict po = vbuf[pr.out];
      #pragma omp simd
      for (int p = 0; p < 8; ++p) po[p] += c * pa[p] * pb[p];
    }

    std::memcpy(vc_base + static_cast<std::size_t>(bi) * v_save * 8, vbuf,
                static_cast<std::size_t>(v_save) * 8 * sizeof(double));

    for (int q = 0; q < Q; ++q) {
      const double* __restrict src = vbuf[gn_rel[q]];
      double* __restrict dst = gnv8[q];
      #pragma omp simd
      for (int p = 0; p < 8; ++p) dst[p] = src[p];
    }
    int mu = 0;
    for (; mu + 3 < F; mu += 4) {
      const double* __restrict w0 = gw + static_cast<std::size_t>(mu + 0) * Q;
      const double* __restrict w1 = gw + static_cast<std::size_t>(mu + 1) * Q;
      const double* __restrict w2 = gw + static_cast<std::size_t>(mu + 2) * Q;
      const double* __restrict w3 = gw + static_cast<std::size_t>(mu + 3) * Q;
      alignas(64) double a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
      alignas(64) double a2[8] = {0,0,0,0,0,0,0,0}, a3[8] = {0,0,0,0,0,0,0,0};
      for (int q = 0; q < Q; ++q) {
        const double c0 = w0[q], c1 = w1[q], c2 = w2[q], c3 = w3[q];
        const double* __restrict gv = gnv8[q];
        #pragma omp simd
        for (int p = 0; p < 8; ++p) {
          const double g = gv[p];
          a0[p] += c0 * g; a1[p] += c1 * g; a2[p] += c2 * g; a3[p] += c3 * g;
        }
      }
      #pragma omp simd
      for (int p = 0; p < 8; ++p) {
        gate8[mu + 0][p] = a0[p]; gate8[mu + 1][p] = a1[p];
        gate8[mu + 2][p] = a2[p]; gate8[mu + 3][p] = a3[p];
      }
    }
    for (; mu < F; ++mu) {
      const double* __restrict w0 = gw + static_cast<std::size_t>(mu) * Q;
      alignas(64) double a0[8] = {0,0,0,0,0,0,0,0};
      for (int q = 0; q < Q; ++q) {
        const double c0 = w0[q];
        const double* __restrict gv = gnv8[q];
        #pragma omp simd
        for (int p = 0; p < 8; ++p) a0[p] += c0 * gv[p];
      }
      #pragma omp simd
      for (int p = 0; p < 8; ++p) gate8[mu][p] = a0[p];
    }
    fast_ops::transpose_Nx8_to_8xN<false>(gate8, cnt, F, g_rows);
  }
}

void Kernel::graph_batch8_gate_fwd_proj(int M, int count) {
  const int nbatches = (count + 7) >> 3;
  const std::size_t vc_need = static_cast<std::size_t>(nbatches) * static_cast<std::size_t>(gate_rev_v_cnt_) * 8 + 8;
  if (vc_need > gate_val_cache_.size()) gate_val_cache_.resize(vc_need + (vc_need >> 2) + 256);
  if (n_threads_ > 1 && nbatches >= 2) {
    const int nthr = n_threads_;
    #pragma omp parallel num_threads(nthr)
    {
      const int tid = sus2_omp_tid();
      const int nt = sus2_omp_nt();
      const int b0 = (nbatches * tid) / nt;
      const int b1 = (nbatches * (tid + 1)) / nt;
      if (b0 < b1) graph_batch8_gate_fwd_proj_range(b0, b1, M, count);
    }
  } else {
    graph_batch8_gate_fwd_proj_range(0, nbatches, M, count);
  }
}

// Fused 8-atom batched reverse gate projection + gate reverse graph reading zero-copy AoSoA-8 cache!
void Kernel::graph_batch8_gate_rev_proj_range(int bi_beg, int bi_end, int M, int count) {
  const int m_min = gate_graph_min_m_;
  const int m_max = gate_graph_max_m_;
  const int m_span = m_max - m_min + 1;
  const int F = model_.radial_funcs;
  const int in_cnt = M;  // packed primitive stride
  const int in_rel = (gate_rank_ ? gate_begin_ : 0) - m_min;
  const int v_save = gate_rev_v_cnt_;
  const int Q = static_cast<int>(gate_nodes_rel_.size());
  const FastProd* __restrict prods = gate_prods_rel_.data();
  const int nprod = static_cast<int>(gate_prods_rel_.size());
  const int* __restrict gn_rel = gate_nodes_rel_.data();
  const double* __restrict gwt = gate_weights_T_.data();
  const double* __restrict ga_base = gate_adj_.data();
  double* __restrict gma_base = gate_moment_adj_.data();
  const double* __restrict vc_base = aligned64_base(gate_val_cache_);

  std::vector<double> abuf_vec(m_span > 2048 ? static_cast<std::size_t>(m_span) * 8 + 8 : 0);
  alignas(64) double abuf_stk[2048][8];
  double (*abuf)[8] = (m_span > 2048) ? reinterpret_cast<double (*)[8]>(aligned64_base(abuf_vec)) : abuf_stk;
  alignas(64) double ga8[fast_ops::kMaxFastF][8];

  for (int bi = bi_beg; bi < bi_end; ++bi) {
    const int i = bi * 8;
    const int cnt = std::min(8, count - i);
    const double* ga_rows[8];
    double* out_rows[8];
    for (int p = 0; p < cnt; ++p) {
      ga_rows[p] = ga_base + static_cast<std::size_t>(i + p) * F;
      out_rows[p] = gma_base + static_cast<std::size_t>(i + p) * M;
    }
    for (int p = cnt; p < 8; ++p) { ga_rows[p] = ga_rows[0]; out_rows[p] = out_rows[0]; }
    fast_ops::transpose_8xN_to_Nx8_pad0(ga_rows, cnt, F, ga8);

    std::memset(abuf, 0, static_cast<std::size_t>(m_span) * 8 * sizeof(double));
    int q = 0;
    for (; q + 3 < Q; q += 4) {
      const double* __restrict w0 = gwt + static_cast<std::size_t>(q + 0) * F;
      const double* __restrict w1 = gwt + static_cast<std::size_t>(q + 1) * F;
      const double* __restrict w2 = gwt + static_cast<std::size_t>(q + 2) * F;
      const double* __restrict w3 = gwt + static_cast<std::size_t>(q + 3) * F;
      alignas(64) double a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
      alignas(64) double a2[8] = {0,0,0,0,0,0,0,0}, a3[8] = {0,0,0,0,0,0,0,0};
      for (int mu = 0; mu < F; ++mu) {
        const double c0 = w0[mu], c1 = w1[mu], c2 = w2[mu], c3 = w3[mu];
        const double* __restrict gp = ga8[mu];
        #pragma omp simd
        for (int p = 0; p < 8; ++p) {
          const double g = gp[p];
          a0[p] += c0 * g; a1[p] += c1 * g; a2[p] += c2 * g; a3[p] += c3 * g;
        }
      }
      double* __restrict d0 = abuf[gn_rel[q + 0]];
      double* __restrict d1 = abuf[gn_rel[q + 1]];
      double* __restrict d2 = abuf[gn_rel[q + 2]];
      double* __restrict d3 = abuf[gn_rel[q + 3]];
      #pragma omp simd
      for (int p = 0; p < 8; ++p) d0[p] += a0[p];
      #pragma omp simd
      for (int p = 0; p < 8; ++p) d1[p] += a1[p];
      #pragma omp simd
      for (int p = 0; p < 8; ++p) d2[p] += a2[p];
      #pragma omp simd
      for (int p = 0; p < 8; ++p) d3[p] += a3[p];
    }
    for (; q < Q; ++q) {
      const double* __restrict w0 = gwt + static_cast<std::size_t>(q) * F;
      alignas(64) double a0[8] = {0,0,0,0,0,0,0,0};
      for (int mu = 0; mu < F; ++mu) {
        const double c0 = w0[mu];
        const double* __restrict gp = ga8[mu];
        #pragma omp simd
        for (int p = 0; p < 8; ++p) a0[p] += c0 * gp[p];
      }
      double* __restrict d0 = abuf[gn_rel[q]];
      #pragma omp simd
      for (int p = 0; p < 8; ++p) d0[p] += a0[p];
    }

    const double (*vbuf)[8] = reinterpret_cast<const double (*)[8]>(vc_base + static_cast<std::size_t>(bi) * v_save * 8);
    for (int qp = nprod - 1; qp >= 0; --qp) {
      const auto& pr = prods[qp];
      const double c = pr.c;
      const double* __restrict po = abuf[pr.out];
      if (pr.a == pr.b) {
        const double* __restrict va = vbuf[pr.a];
        double* __restrict aa = abuf[pr.a];
        const double c2 = 2.0 * c;
        #pragma omp simd
        for (int p = 0; p < 8; ++p) aa[p] += c2 * po[p] * va[p];
      } else {
        const double* __restrict va = vbuf[pr.a];
        const double* __restrict vb = vbuf[pr.b];
        double* __restrict aa = abuf[pr.a];
        double* __restrict ab = abuf[pr.b];
        #pragma omp simd
        for (int p = 0; p < 8; ++p) {
          const double z = c * po[p];
          aa[p] += z * vb[p];
          ab[p] += z * va[p];
        }
      }
    }
    fast_ops::transpose_Nx8_to_8xN<false>(abuf + in_rel, cnt, in_cnt, out_rows);
  }
}

void Kernel::graph_batch8_gate_rev_proj(int M, int count) {
  const int nbatches = (count + 7) >> 3;
  if (n_threads_ > 1 && nbatches >= 2) {
    const int nthr = n_threads_;
    #pragma omp parallel num_threads(nthr)
    {
      const int tid = sus2_omp_tid();
      const int nt = sus2_omp_nt();
      const int b0 = (nbatches * tid) / nt;
      const int b1 = (nbatches * (tid + 1)) / nt;
      if (b0 < b1) graph_batch8_gate_rev_proj_range(b0, b1, M, count);
    }
  } else {
    graph_batch8_gate_rev_proj_range(0, nbatches, M, count);
  }
}

template<bool Frozen, bool Gate>
void Kernel::forward_moments_range(int i_beg, int i_end, double* moments_ptr, unsigned long long* hits_out) {
  const Model& m = model_;
  const int M = m.moments, F = m.radial_funcs, R = m.radial_size, C = m.species_count;
  const int L = m.lmax + 1, K = m.kmax, H = L * L;
  const int nb = static_cast<int>(m.basic.size());
  const std::size_t C2 = static_cast<std::size_t>(C) * C;
  const double rc = m.max_dist;
  const double sc_val = m.scaling;
  const auto& scale_vec = (Gate && !gate_scal_.empty()) ? gate_scal_ : scal_;
  const double* __restrict scale_ptr = scale_vec.data();
  const std::size_t scale_sz = scale_vec.size();
  const double* __restrict rad_c = (Gate && !gate_rad_coeff_flat_.empty())
                                   ? gate_rad_coeff_flat_.data()
                                   : outer_rad_coeff_flat_.data();
  const double* __restrict c_type = Gate ? effect_gate_type_.data() : effect_outer_type_.data();
  const double* __restrict s_type = Gate ? effect_gate_type_.data() : effect_outer_type_.data();
  const bool use_eff_sig = (!Gate && gated_ && effect_source_cache_);
  const bool need_manual_gate = (!Gate && gated_ && !effect_source_cache_);
  const std::int16_t* __restrict klm_map = mu_m_to_basic_.data();

  const bool use_fused = Gate ? rank_fused_gate_ : rank_fused_outer_;
  const int rank = Gate ? gate_rank_ : outer_rank_;
  const bool packed = Gate ? gate_graph_fused_active_ : outer_energy_fused_;
  const int stride_m = packed ? primitive_width(m,rank) : M;
  const int begin = packed ? 0 : (Gate ? gate_begin_ : outer_begin_);
  const double* __restrict rank_w = Gate ? gate_rank_w_flat_.data() : outer_rank_w_flat_.data();
  const bool gate_pre_contract = (Gate && rank_fused_gate_);
  const bool gate_pre_fused_rad = (gate_pre_contract && gate_type_all_ones_);
  const bool static_pre_fused_rad = (!Gate && single_species_static_ && rank_fused_outer_);
  const bool cache_is_contracted = (gate_pre_contract || static_pre_fused_rad);
  const int eff_w = cache_is_contracted ? (L * rank) : F;
  const int out_count = use_fused ? (rank * H) : nb;

  const std::size_t cblks = step_aoa8_blks_;
  double* __restrict cache_base_v = (cblks > 0) ? aligned64_base(Gate ? step_aoa8_gate_v_ : step_aoa8_outer_v_) : nullptr;
  double* __restrict cache_base_d = (cblks > 0) ? aligned64_base(Gate ? step_aoa8_gate_d_ : step_aoa8_outer_d_) : nullptr;
  unsigned char* __restrict cache_rdy = (cblks > 0) ? (Gate ? step_aoa8_gate_rdy_.data() : step_aoa8_outer_rdy_.data()) : nullptr;
  const int cache_w = Gate ? step_aoa8_gate_w_ : step_aoa8_outer_w_;
  const bool can_dual_cheb = (Gate && gated_ && !Frozen && fast_cheb_sss_ && gate_scal_.empty() && cblks > 0);
  double* __restrict outer_cache_base_v = can_dual_cheb ? aligned64_base(step_aoa8_outer_v_) : nullptr;
  double* __restrict outer_cache_base_d = can_dual_cheb ? aligned64_base(step_aoa8_outer_d_) : nullptr;
  unsigned char* __restrict outer_cache_rdy = can_dual_cheb ? step_aoa8_outer_rdy_.data() : nullptr;
  const int outer_cache_w = step_aoa8_outer_w_;

  const int* __restrict ej = edge_j_.data();
  const double* __restrict er = edge_r_.data();
  const double* __restrict eir = edge_inv_r_.data();
  const double* __restrict eux = edge_ux_.data();
  const double* __restrict euy = edge_uy_.data();
  const double* __restrict euz = edge_uz_.data();
  const int* __restrict etj = edge_tj_.data();

  alignas(64) double y8[fast_ops::kMaxFastH][8];
  alignas(64) double rv8_stk[fast_ops::kMaxFastF][8];
  alignas(64) double rd8_stk[fast_ops::kMaxFastF][8];
  alignas(64) double rv_tmp[fast_ops::kMaxFastF][8];
  alignas(64) double rd_tmp[fast_ops::kMaxFastF][8];
  alignas(64) double rb8[fast_ops::kMaxFastR][8];
  alignas(64) double dr8[fast_ops::kMaxFastR][8];
  alignas(64) double m_loc8[fast_ops::kMaxFastF * 9][8];
  unsigned long long th_hits = 0;

  for (int i = i_beg; i < i_end; ++i) {
    const int e_beg = atom_edge_start_[i];
    const int e_end = atom_edge_end_[i];
    double* __restrict dst_m = moments_ptr + std::size_t(i) * stride_m + (use_fused ? begin : 0);
    if (e_beg >= e_end) {
      std::memset(dst_m, 0, static_cast<std::size_t>(out_count) * sizeof(double));
      continue;
    }
    const int blk_base = atom_blk_start_[i];
    const int ti = types_[i];
    const double* __restrict ci_row = c_type + std::size_t(ti) * F;
    for (int b = 0; b < out_count; ++b) {
      #pragma omp simd
      for (int p = 0; p < 8; ++p) m_loc8[b][p] = 0.0;
    }

    int b_off = 0;
    for (int e0 = e_beg; e0 < e_end; e0 += 8, ++b_off) {
      const int cnt = std::min(8, e_end - e0);
      const std::size_t blk = static_cast<std::size_t>(blk_base + b_off);
      alignas(64) double r[8], inv_r[8], ux[8], uy[8], uz[8], mask[8];
      int tj[8], j_idx[8];
      bool any_within = false;
      for (int p = 0; p < cnt; ++p) {
        const int ek = e0 + p;
        r[p] = er[ek];
        inv_r[p] = eir[ek];
        ux[p] = eux[ek];
        uy[p] = euy[ek];
        uz[p] = euz[ek];
        tj[p] = etj[ek];
        j_idx[p] = ej[ek];
        const bool in_rc = (r[p] < rc);
        mask[p] = in_rc ? 1.0 : 0.0;
        if (in_rc) any_within = true;
      }
      if (!any_within) continue;
      for (int p = cnt; p < 8; ++p) {
        r[p] = r[0]; inv_r[p] = inv_r[0]; ux[p] = ux[0]; uy[p] = uy[0]; uz[p] = uz[0];
        tj[p] = tj[0]; j_idx[p] = j_idx[0]; mask[p] = 0.0;
      }

      fast_ops::blocked_sh_lane8(m.lmax, ux, uy, uz, y8);

      const bool blk_admitted = (blk < cblks);
      const bool blk_cached = (blk_admitted && cache_rdy[blk]);
      const double (*rv_ptr)[8] = nullptr;

      if (blk_cached) {
        rv_ptr = reinterpret_cast<const double (*)[8]>(cache_base_v + blk * static_cast<std::size_t>(cache_w) * 8);
      } else {
        double (*dst_v)[8] = blk_admitted
            ? reinterpret_cast<double (*)[8]>(cache_base_v + blk * static_cast<std::size_t>(cache_w) * 8)
            : rv8_stk;
        double (*dst_d)[8] = blk_admitted
            ? reinterpret_cast<double (*)[8]>(cache_base_d + blk * static_cast<std::size_t>(cache_w) * 8)
            : rd8_stk;
        const bool need_d = blk_admitted;

        auto contract_tmp_to_dst = [&]() {
          if (gate_pre_contract && !gate_type_all_ones_) {
            alignas(64) double st_blk[fast_ops::kMaxFastF][8];
            const double* st_rows[8];
            for (int p = 0; p < cnt; ++p) st_rows[p] = s_type + std::size_t(tj[p]) * F;
            for (int p = cnt; p < 8; ++p) st_rows[p] = st_rows[0];
            fast_ops::load_mul_transpose_8xN_to_Nx8<false>(st_rows, ci_row, nullptr, cnt, F, st_blk);
            if (rank == 3) {
              for (int l = 0; l < L; ++l) {
                const double* __restrict rw0 = rank_w + (l * 3 + 0) * K;
                const double* __restrict rw1 = rank_w + (l * 3 + 1) * K;
                const double* __restrict rw2 = rank_w + (l * 3 + 2) * K;
                alignas(64) double av0[8]={0,0,0,0,0,0,0,0}, av1[8]={0,0,0,0,0,0,0,0}, av2[8]={0,0,0,0,0,0,0,0};
                alignas(64) double ad0[8]={0,0,0,0,0,0,0,0}, ad1[8]={0,0,0,0,0,0,0,0}, ad2[8]={0,0,0,0,0,0,0,0};
                for (int k = 0; k < K; ++k) {
                  const int mu = k * L + l;
                  const double w0 = rw0[k], w1 = rw1[k], w2 = rw2[k];
                  const double* __restrict sp = st_blk[mu];
                  const double* __restrict vp = rv_tmp[mu];
                  const double* __restrict dp = rd_tmp[mu];
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) {
                    const double cs = sp[p];
                    const double wv = cs * vp[p];
                    av0[p] += w0 * wv; av1[p] += w1 * wv; av2[p] += w2 * wv;
                    if (need_d) {
                      const double wd = cs * dp[p];
                      ad0[p] += w0 * wd; ad1[p] += w1 * wd; ad2[p] += w2 * wd;
                    }
                  }
                }
                const int ch0 = l * 3;
                #pragma omp simd
                for (int p = 0; p < 8; ++p) {
                  dst_v[ch0+0][p] = av0[p]; dst_v[ch0+1][p] = av1[p]; dst_v[ch0+2][p] = av2[p];
                  if (need_d) { dst_d[ch0+0][p] = ad0[p]; dst_d[ch0+1][p] = ad1[p]; dst_d[ch0+2][p] = ad2[p]; }
                }
              }
            } else {
              for (int l = 0; l < L; ++l) {
                alignas(64) double av[8][8], ad[8][8];
                for (int a = 0; a < rank; ++a) {
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) { av[a][p] = 0.0; if (need_d) ad[a][p] = 0.0; }
                }
                for (int k = 0; k < K; ++k) {
                  const int mu = k * L + l;
                  const double* __restrict sp = st_blk[mu];
                  const double* __restrict vp = rv_tmp[mu];
                  const double* __restrict dp = rd_tmp[mu];
                  alignas(64) double wv[8], wd[8];
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) {
                    wv[p] = sp[p] * vp[p];
                    if (need_d) wd[p] = sp[p] * dp[p];
                  }
                  for (int a = 0; a < rank; ++a) {
                    const double wr = rank_w[(l * rank + a) * K + k];
                    double* __restrict avp = av[a];
                    double* __restrict adp = ad[a];
                    #pragma omp simd
                    for (int p = 0; p < 8; ++p) {
                      avp[p] += wr * wv[p];
                      if (need_d) adp[p] += wr * wd[p];
                    }
                  }
                }
                for (int a = 0; a < rank; ++a) {
                  const int ch = l * rank + a;
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) {
                    dst_v[ch][p] = av[a][p];
                    if (need_d) dst_d[ch][p] = ad[a][p];
                  }
                }
              }
            }
          } else {
            for (int l = 0; l < L; ++l) {
              for (int a = 0; a < rank; ++a) {
                const int ch = l * rank + a;
                double av[8] = {0,0,0,0,0,0,0,0};
                double ad[8] = {0,0,0,0,0,0,0,0};
                for (int k = 0; k < K; ++k) {
                  const int mu = k * L + l;
                  const double wk = rank_w[(l * rank + a) * K + k] * (static_pre_fused_rad ? single_static_c0s0_[mu] : 1.0);
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) {
                    av[p] += wk * rv_tmp[mu][p];
                    if (need_d) ad[p] += wk * rd_tmp[mu][p];
                  }
                }
                #pragma omp simd
                for (int p = 0; p < 8; ++p) {
                  dst_v[ch][p] = av[p];
                  if (need_d) dst_d[ch][p] = ad[p];
                }
              }
            }
          }
        };

        if (!Frozen && fast_cheb_sss_) {
          // Distinguish coordinate k from the warp parameter block.
          const int grouping = blocked_asym_ ? (scaling_mode_ | 2) : scaling_mode_;
          const int nblocks = (grouping == 0) ? 1 : (grouping == 1 ? L : (grouping == 2 ? K : F));
          const bool do_dual = (can_dual_cheb && blk_admitted && !outer_cache_rdy[blk]);
          double (*odst_v)[8] = do_dual
              ? reinterpret_cast<double (*)[8]>(outer_cache_base_v + blk * static_cast<std::size_t>(outer_cache_w) * 8)
              : nullptr;
          double (*odst_d)[8] = do_dual
              ? reinterpret_cast<double (*)[8]>(outer_cache_base_d + blk * static_cast<std::size_t>(outer_cache_w) * 8)
              : nullptr;
          const bool need_tmp_mix = cache_is_contracted && !(gate_pre_fused_rad && grouping == 0 && !gate_fused_rad_c_.empty());
          double (*g_out_v)[8] = need_tmp_mix ? rv_tmp : dst_v;
          double (*g_out_d)[8] = need_tmp_mix ? rd_tmp : dst_d;

          for (int sb = 0; sb < nblocks; ++sb) {
            alignas(64) double slope[8], shift[8];
            const int channel = grouping==2 ? sb : sb/L;
            const int block = scaling_mode_==0 ? 0 : (scaling_mode_==1 ? sb%L : sb);
            const std::size_t base_sc = 2 * static_cast<std::size_t>(block) * C2;
            if (C == 1) {
              const double sl0 = (base_sc < scale_sz) ? scale_ptr[base_sc] : 1.0;
              const double sh0 = (base_sc + 1 < scale_sz) ? scale_ptr[base_sc + 1] : 0.0;
              #pragma omp simd
              for (int p = 0; p < 8; ++p) { slope[p] = sl0; shift[p] = sh0; }
            } else {
              const std::size_t row_off = base_sc + std::size_t(ti) * C;
              for (int p = 0; p < cnt; ++p) {
                const std::size_t idx = row_off + std::size_t(tj[p]);
                slope[p] = (idx < scale_sz) ? scale_ptr[idx] : 1.0;
                shift[p] = (idx + C2 < scale_sz) ? scale_ptr[idx + C2] : 0.0;
              }
              for (int p = cnt; p < 8; ++p) { slope[p] = slope[0]; shift[p] = shift[0]; }
            }

            if (!fast_single_cutoff_) {
              if (need_d) fast_ops::eval_channel_lane8<true,true>(blocked_asym_,channel,K,r,slope,shift,rc,sc_val,R,rb8,dr8);
              else fast_ops::eval_channel_lane8<false,true>(blocked_asym_,channel,K,r,slope,shift,rc,sc_val,R,rb8,dr8);
            } else if (need_d || do_dual) fast_ops::eval_channel_lane8<true>(blocked_asym_,channel,K,r, slope, shift, rc, sc_val, R, rb8, dr8);
            else fast_ops::eval_channel_lane8<false>(blocked_asym_,channel,K,r, slope, shift, rc, sc_val, R, rb8, dr8);

            if (grouping == 0) {
              if (do_dual) {
                const double* __restrict oc = outer_rad_coeff_flat_.data();
                fast_ops::rad_dot_batch_lane8(R, F, oc, rb8, mask, odst_v);
                fast_ops::rad_dot_batch_lane8(R, F, oc, dr8, mask, odst_d);
              }
              if (gate_pre_fused_rad && !gate_fused_rad_c_.empty()) {
                const int n_ch = L * rank;
                fast_ops::rad_dot_batch_lane8(R, n_ch, gate_fused_rad_c_.data(), rb8, mask, dst_v);
                if (need_d) fast_ops::rad_dot_batch_lane8(R, n_ch, gate_fused_rad_c_.data(), dr8, mask, dst_d);
              } else {
                fast_ops::rad_dot_batch_lane8(R, F, rad_c, rb8, mask, g_out_v);
                if (need_d) fast_ops::rad_dot_batch_lane8(R, F, rad_c, dr8, mask, g_out_d);
              }
            } else if (grouping == 2) {
              const int mu0 = sb * L;
              if (do_dual) {
                const double* __restrict oc = outer_rad_coeff_flat_.data() + std::size_t(mu0) * R;
                fast_ops::rad_dot_batch_lane8(R, L, oc, rb8, mask, odst_v + mu0);
                fast_ops::rad_dot_batch_lane8(R, L, oc, dr8, mask, odst_d + mu0);
              }
              const double* __restrict rc_row = rad_c + std::size_t(mu0) * R;
              fast_ops::rad_dot_batch_lane8(R, L, rc_row, rb8, mask, g_out_v + mu0);
              if (need_d) fast_ops::rad_dot_batch_lane8(R, L, rc_row, dr8, mask, g_out_d + mu0);
            } else {
              if (do_dual) {
                const double* __restrict oc = outer_rad_coeff_flat_.data();
                for (int mu = sb; mu < F; mu += (grouping == 1 ? L : F)) {
                  fast_ops::rad_dot_lane8<true>(R, oc + std::size_t(mu) * R, rb8, dr8, mask, odst_v[mu], odst_d[mu]);
                }
              }
              for (int mu = sb; mu < F; mu += (grouping == 1 ? L : F)) {
                const double* __restrict crow = rad_c + std::size_t(mu) * R;
                if (need_d) fast_ops::rad_dot_lane8<true>(R, crow, rb8, dr8, mask, g_out_v[mu], g_out_d[mu]);
                else fast_ops::rad_dot_lane8<false>(R, crow, rb8, dr8, mask, g_out_v[mu], g_out_d[mu]);
              }
            }
          }
          if (need_tmp_mix) contract_tmp_to_dst();
          if (!fast_single_cutoff_) {
            fast_ops::split_envelope_lane8(r,rc,m.angular_max_dist,L,K,cache_is_contracted ? rank : 0,need_d,dst_v,dst_d);
            if (do_dual) fast_ops::split_envelope_lane8(r,rc,m.angular_max_dist,L,K,0,true,odst_v,odst_d);
          }
          if (do_dual) outer_cache_rdy[blk] = 1;
        } else {
          // Table mode (prefetched 8-lane node-shared contiguous SIMD table!) or non-Chebyshev fallback
          double (*t_out_v)[8] = cache_is_contracted ? rv_tmp : dst_v;
          double (*t_out_d)[8] = cache_is_contracted ? rd_tmp : dst_d;
          if (Frozen && radial_.eval_frozen_fast_lane8(r, ti, tj, cnt, Gate, need_d, t_out_v, t_out_d, &th_hits)) {
            if (cache_is_contracted) contract_tmp_to_dst();
          } else {
            #pragma omp critical(sus2_rad_fb)
            {
            double rvt[fast_ops::kMaxFastF], rdt[fast_ops::kMaxFastF];
            for (int p = 0; p < cnt; ++p) {
              if (r[p] >= rc) {
                for (int ch = 0; ch < eff_w; ++ch) { dst_v[ch][p] = 0.0; if (need_d) dst_d[ch][p] = 0.0; }
                continue;
              }
              bool ok = Frozen && radial_.eval_frozen_fast(r[p], ti, tj[p], Gate, rvt, rdt, need_d);
              if (!ok) {
                rv_scratch_.resize(F); rd_scratch_.resize(F);
                if (!Frozen || !radial_.eval_frozen(r[p], ti * C + tj[p], Gate, rv_scratch_, rd_scratch_, nullptr, need_d)) {
                  for (int k = 0; k < K; ++k) for (int l = 0; l < L; ++l) {
                    const int mu = k * L + l;
                    const int sb = scaling_mode_ == 2 ? k : (scaling_mode_ == 1 ? l : (scaling_mode_ == 0 ? 0 : mu));
                    const int sc = 2 * sb * int(C2) + ti * C + tj[p];
                    if (l == 0 || (l == 1 && !fast_single_cutoff_) || scaling_mode_ == 1 || scaling_mode_ == 3)
                      radial_.eval(r[p], at(scale_vec, sc, 1), at(scale_vec, sc + int(C2), 0), k, rb_scratch_, dr_scratch_, need_d, l > 0);
                    const double* __restrict crow = rad_c + std::size_t(mu) * R;
                    double a = 0, da = 0;
                    for (int q = 0; q < R; ++q) { a += crow[q] * rb_scratch_[q]; if (need_d) da += crow[q] * dr_scratch_[q]; }
                    rv_scratch_[mu] = a; rd_scratch_[mu] = da;
                  }
                }
                for (int mu = 0; mu < F; ++mu) { rvt[mu] = rv_scratch_[mu]; if (need_d) rdt[mu] = rd_scratch_[mu]; }
              }
              if (cache_is_contracted) {
                const bool mul_gate_cs = (gate_pre_contract && !gate_type_all_ones_);
                for (int l = 0; l < L; ++l) {
                  for (int a = 0; a < rank; ++a) {
                    double av = 0.0, ad = 0.0;
                    for (int k = 0; k < K; ++k) {
                      const int mu = k * L + l;
                      double wk = rank_w[(l * rank + a) * K + k];
                      if (static_pre_fused_rad) wk *= single_static_c0s0_[mu];
                      else if (mul_gate_cs) wk *= ci_row[mu] * s_type[std::size_t(tj[p]) * F + mu];
                      av += wk * rvt[mu];
                      if (need_d) ad += wk * rdt[mu];
                    }
                    const int ch = l * rank + a;
                    dst_v[ch][p] = av;
                    if (need_d) dst_d[ch][p] = ad;
                  }
                }
              } else {
                for (int mu = 0; mu < F; ++mu) { dst_v[mu][p] = rvt[mu]; if (need_d) dst_d[mu][p] = rdt[mu]; }
              }
            }
            for (int p = cnt; p < 8; ++p)
              for (int ch = 0; ch < eff_w; ++ch) { dst_v[ch][p] = 0.0; if (need_d) dst_d[ch][p] = 0.0; }
            }
          }
        }
        if (blk_admitted) cache_rdy[blk] = 1;
        rv_ptr = dst_v;
      }

      // Moment accumulation (rank-fused or basic)
      if (cache_is_contracted) {
        for (int l = 0; l < L; ++l) {
          const int h0 = l * l;
          const int n_m = 2 * l + 1;
          for (int a = 0; a < rank; ++a) {
            const double* __restrict wp = rv_ptr[l * rank + a];
            const int off = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * n_m;
            for (int jm = 0; jm < n_m; ++jm) {
              double* __restrict ml = m_loc8[off + jm];
              const double* __restrict yp = y8[h0 + jm];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) ml[p] += wp[p] * yp[p];
            }
          }
        }
      } else if (use_fused) {
        alignas(64) double sig_blk[fast_ops::kMaxFastF][8];
        if (use_eff_sig) {
          const double* __restrict sbase = effect_source_signal_.data();
          const double* s_rows[8];
          for (int p = 0; p < cnt; ++p) {
            s_rows[p] = sbase + std::size_t(j_idx[p]) * F;
            fast_ops::prefetch_t0(s_rows[p]);
          }
          for (int p = cnt; p < 8; ++p) s_rows[p] = s_rows[0];
          fast_ops::load_mul_transpose_8xN_to_Nx8<false>(s_rows, ci_row, nullptr, cnt, F, sig_blk);
        }
        if (use_eff_sig && rank == 3) {
          for (int l = 0; l < L; ++l) {
            const int h0 = l * l;
            const int n_m = 2 * l + 1;
            const double* __restrict rw0 = rank_w + (l * 3 + 0) * K;
            const double* __restrict rw1 = rank_w + (l * 3 + 1) * K;
            const double* __restrict rw2 = rank_w + (l * 3 + 2) * K;
            alignas(64) double wa0[8]={0,0,0,0,0,0,0,0}, wa1[8]={0,0,0,0,0,0,0,0}, wa2[8]={0,0,0,0,0,0,0,0};
            for (int k = 0; k < K; ++k) {
              const int mu = k * L + l;
              const double w0 = rw0[k], w1 = rw1[k], w2 = rw2[k];
              const double* __restrict rvp = rv_ptr[mu];
              const double* __restrict sp = sig_blk[mu];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) {
                const double wk = sp[p] * rvp[p];
                wa0[p] += w0 * wk; wa1[p] += w1 * wk; wa2[p] += w2 * wk;
              }
            }
            const int base_off = 3 * (H - (l + 1) * (l + 1));
            const int off0 = base_off + 2 * n_m;
            const int off1 = base_off + 1 * n_m;
            const int off2 = base_off;
            for (int jm = 0; jm < n_m; ++jm) {
              const double* __restrict yp = y8[h0 + jm];
              double* __restrict m0 = m_loc8[off0 + jm];
              double* __restrict m1 = m_loc8[off1 + jm];
              double* __restrict m2 = m_loc8[off2 + jm];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) {
                const double yv = yp[p];
                m0[p] += wa0[p] * yv; m1[p] += wa1[p] * yv; m2[p] += wa2[p] * yv;
              }
            }
          }
        } else {
          for (int l = 0; l < L; ++l) {
            const int h0 = l * l;
            const int n_m = 2 * l + 1;
            alignas(64) double wa8[8][8];
            for (int a = 0; a < rank; ++a) {
              #pragma omp simd
              for (int p = 0; p < 8; ++p) wa8[a][p] = 0.0;
            }
            for (int k = 0; k < K; ++k) {
              const int mu = k * L + l;
              const double* __restrict rvp = rv_ptr[mu];
              alignas(64) double wk8[8];
              if (use_eff_sig) {
                const double* __restrict sp = sig_blk[mu];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) wk8[p] = sp[p] * rvp[p];
              } else {
                const double c0 = ci_row[mu];
                for (int p = 0; p < cnt; ++p) {
                  double sig = need_manual_gate
                      ? (s_type[std::size_t(tj[p]) * F + mu] + effect_gate_add_[std::size_t(tj[p]) * F + mu] * gate_[std::size_t(j_idx[p]) * F + mu])
                      : s_type[std::size_t(tj[p]) * F + mu];
                  wk8[p] = (c0 * sig) * rvp[p];
                }
                for (int p = cnt; p < 8; ++p) wk8[p] = 0.0;
              }
              for (int a = 0; a < rank; ++a) {
                const double wr = rank_w[(l * rank + a) * K + k];
                double* __restrict wap = wa8[a];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) wap[p] += wr * wk8[p];
              }
            }
            for (int a = 0; a < rank; ++a) {
              const double* __restrict wap = wa8[a];
              const int off = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * n_m;
              for (int jm = 0; jm < n_m; ++jm) {
                double* __restrict ml = m_loc8[off + jm];
                const double* __restrict yp = y8[h0 + jm];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) ml[p] += wap[p] * yp[p];
              }
            }
          }
        }
      } else {
        alignas(64) double sig_blk[fast_ops::kMaxFastF][8];
        if (use_eff_sig) {
          const double* __restrict sbase = effect_source_signal_.data();
          const double* s_rows[8];
          for (int p = 0; p < cnt; ++p) s_rows[p] = sbase + std::size_t(j_idx[p]) * F;
          for (int p = cnt; p < 8; ++p) s_rows[p] = s_rows[0];
          fast_ops::load_mul_transpose_8xN_to_Nx8<false>(s_rows, ci_row, nullptr, cnt, F, sig_blk);
        }
        for (int k = 0; k < K; ++k) {
          for (int l = 0; l < L; ++l) {
            const int mu = k * L + l;
            const double* __restrict rvp = rv_ptr[mu];
            alignas(64) double w8[8];
            if (use_eff_sig) {
              const double* __restrict sp = sig_blk[mu];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) w8[p] = sp[p] * rvp[p];
            } else {
              const double c0 = ci_row[mu];
              for (int p = 0; p < cnt; ++p) {
                double sig = need_manual_gate
                    ? (s_type[std::size_t(tj[p]) * F + mu] + effect_gate_add_[std::size_t(tj[p]) * F + mu] * gate_[std::size_t(j_idx[p]) * F + mu])
                    : s_type[std::size_t(tj[p]) * F + mu];
                w8[p] = (c0 * sig) * rvp[p];
              }
              for (int p = cnt; p < 8; ++p) w8[p] = 0.0;
            }
            const int h0 = l * l;
            const int n_m = 2 * l + 1;
            const std::int16_t* __restrict bmap = klm_map + std::size_t(mu) * 9;
            for (int jm = 0; jm < n_m; ++jm) {
              double* __restrict ml = m_loc8[bmap[jm]];
              const double* __restrict yp = y8[h0 + jm];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) ml[p] += w8[p] * yp[p];
            }
          }
        }
      }
    }

    for (int b = 0; b < out_count; ++b) {
      const double* __restrict ml = m_loc8[b];
      dst_m[b] = (ml[0] + ml[1] + ml[2] + ml[3]) + (ml[4] + ml[5] + ml[6] + ml[7]);
    }
  }
  if (hits_out) *hits_out = th_hits;
}

template<bool Frozen, bool Gate>
void Kernel::forward_moments_fast(std::vector<double>& moments) {
  unsigned long long total_hits = 0;
  double* mptr = moments.data();
  if (n_threads_ > 1 && owned_ >= 16) {
    const int nown = owned_;
    const int nthr = n_threads_;
    #pragma omp parallel num_threads(nthr)
    {
      const int tid = sus2_omp_tid();
      const int nt = sus2_omp_nt();
      const int i0 = (nown * tid) / nt;
      const int i1 = (nown * (tid + 1)) / nt;
      unsigned long long th_hits = 0;
      if (i0 < i1) forward_moments_range<Frozen, Gate>(i0, i1, mptr, &th_hits);
      if (th_hits) {
        #pragma omp atomic
        total_hits += th_hits;
      }
    }
  } else {
    forward_moments_range<Frozen, Gate>(0, owned_, mptr, &total_hits);
  }
  if (total_hits) radial_.add_frozen_hits(total_hits);
}

template<bool Frozen, bool Gate, bool Tally>
void Kernel::coordinate_reverse_range(int i_beg, int i_end, const double* adj_ptr,
                                      std::array<double, 3>* f_dst, double* ga_dst,
                                      double vir_out[6], unsigned long long* hits_out) {
  auto* site=Tally ? &tally_->slice(sus2_omp_tid()) : nullptr;
  const Model& m = model_;
  const int M = m.moments, F = m.radial_funcs, R = m.radial_size, C = m.species_count;
  const int L = m.lmax + 1, K = m.kmax, H = L * L;
  const std::size_t C2 = static_cast<std::size_t>(C) * C;
  const double rc = m.max_dist;
  const double sc_val = m.scaling;
  const auto& scale_vec = (Gate && !gate_scal_.empty()) ? gate_scal_ : scal_;
  const double* __restrict scale_ptr = scale_vec.data();
  const std::size_t scale_sz = scale_vec.size();
  const double* __restrict rad_c = (Gate && !gate_rad_coeff_flat_.empty())
                                   ? gate_rad_coeff_flat_.data()
                                   : outer_rad_coeff_flat_.data();
  const double* __restrict c_type = Gate ? effect_gate_type_.data() : effect_outer_type_.data();
  const double* __restrict s_type = Gate ? effect_gate_type_.data() : effect_outer_type_.data();
  const bool use_eff_sig = (!Gate && gated_ && effect_source_cache_);
  const bool need_manual_gate = (!Gate && gated_ && !effect_source_cache_);
  const bool emit_gate_adj = (!Gate && gated_);
  const std::int16_t* __restrict klm_map = mu_m_to_basic_.data();

  const bool use_fused = Gate ? rank_fused_gate_ : rank_fused_outer_;
  const int rank = Gate ? gate_rank_ : outer_rank_;
  const bool packed = Gate ? gate_graph_fused_active_ : outer_energy_fused_;
  const int stride_m = packed ? primitive_width(m,rank) : M;
  const int begin = packed ? 0 : (Gate ? gate_begin_ : outer_begin_);
  const double* __restrict rank_w = Gate ? gate_rank_w_flat_.data() : outer_rank_w_flat_.data();
  const bool gate_pre_contract = (Gate && rank_fused_gate_);
  const bool gate_pre_fused_rad = (gate_pre_contract && gate_type_all_ones_);
  const bool static_pre_fused_rad = (!Gate && single_species_static_ && rank_fused_outer_);
  const bool cache_is_contracted = (gate_pre_contract || static_pre_fused_rad);
  const int eff_w = cache_is_contracted ? (L * rank) : F;

  const std::size_t cblks = step_aoa8_blks_;
  double* __restrict cache_base_v = (cblks > 0) ? aligned64_base(Gate ? step_aoa8_gate_v_ : step_aoa8_outer_v_) : nullptr;
  double* __restrict cache_base_d = (cblks > 0) ? aligned64_base(Gate ? step_aoa8_gate_d_ : step_aoa8_outer_d_) : nullptr;
  const unsigned char* __restrict cache_rdy = (cblks > 0) ? (Gate ? step_aoa8_gate_rdy_.data() : step_aoa8_outer_rdy_.data()) : nullptr;
  const int cache_w = Gate ? step_aoa8_gate_w_ : step_aoa8_outer_w_;

  const int* __restrict ej = edge_j_.data();
  const double* __restrict edx = edge_dx_.data();
  const double* __restrict edy = edge_dy_.data();
  const double* __restrict edz = edge_dz_.data();
  const double* __restrict er = edge_r_.data();
  const double* __restrict eir = edge_inv_r_.data();
  const double* __restrict eux = edge_ux_.data();
  const double* __restrict euy = edge_uy_.data();
  const double* __restrict euz = edge_uz_.data();
  const int* __restrict etj = edge_tj_.data();

  alignas(64) double y8[fast_ops::kMaxFastH][8];
  alignas(64) double y_adj8[fast_ops::kMaxFastH][8];
  alignas(64) double rv8_stk[fast_ops::kMaxFastF][8];
  alignas(64) double rd8_stk[fast_ops::kMaxFastF][8];
  alignas(64) double rv_tmp[fast_ops::kMaxFastF][8];
  alignas(64) double rd_tmp[fast_ops::kMaxFastF][8];
  alignas(64) double rb8[fast_ops::kMaxFastR][8];
  alignas(64) double dr8[fast_ops::kMaxFastR][8];
  unsigned long long th_hits = 0;
  double v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0;

  for (int i = i_beg; i < i_end; ++i) {
    const int e_beg = atom_edge_start_[i];
    const int e_end = atom_edge_end_[i];
    if (e_beg >= e_end) continue;
    const int blk_base = atom_blk_start_[i];
    const int ti = types_[i];
    const double* __restrict ci_row = c_type + std::size_t(ti) * F;
    const double* __restrict adj_i = adj_ptr + std::size_t(i) * stride_m + (use_fused ? begin : 0);
    double fix = 0.0, fiy = 0.0, fiz = 0.0;

    int b_off = 0;
    for (int e0 = e_beg; e0 < e_end; e0 += 8, ++b_off) {
      const int cnt = std::min(8, e_end - e0);
      const std::size_t blk = static_cast<std::size_t>(blk_base + b_off);
      alignas(64) double r[8], inv_r[8], ux[8], uy[8], uz[8], mask[8];
      int tj[8], j_idx[8];
      bool any_within = false;
      for (int p = 0; p < cnt; ++p) {
        const int ek = e0 + p;
        r[p] = er[ek];
        inv_r[p] = eir[ek];
        ux[p] = eux[ek];
        uy[p] = euy[ek];
        uz[p] = euz[ek];
        tj[p] = etj[ek];
        j_idx[p] = ej[ek];
        const bool in_rc = (r[p] < rc);
        mask[p] = in_rc ? 1.0 : 0.0;
        if (in_rc) any_within = true;
      }
      if (!any_within) continue;
      for (int p = cnt; p < 8; ++p) {
        r[p] = r[0]; inv_r[p] = inv_r[0]; ux[p] = ux[0]; uy[p] = uy[0]; uz[p] = uz[0];
        tj[p] = tj[0]; j_idx[p] = j_idx[0]; mask[p] = 0.0;
      }

      fast_ops::blocked_sh_lane8(m.lmax, ux, uy, uz, y8);

      const bool blk_cached = (blk < cblks && cache_rdy[blk]);
      const double (*rv_ptr)[8] = nullptr;
      const double (*rd_ptr)[8] = nullptr;

      if (blk_cached) {
        rv_ptr = reinterpret_cast<const double (*)[8]>(cache_base_v + blk * static_cast<std::size_t>(cache_w) * 8);
        rd_ptr = reinterpret_cast<const double (*)[8]>(cache_base_d + blk * static_cast<std::size_t>(cache_w) * 8);
      } else {
        auto contract_tmp_to_stk = [&]() {
          if (gate_pre_contract && !gate_type_all_ones_) {
            alignas(64) double st_blk[fast_ops::kMaxFastF][8];
            const double* st_rows[8];
            for (int p = 0; p < cnt; ++p) st_rows[p] = s_type + std::size_t(tj[p]) * F;
            for (int p = cnt; p < 8; ++p) st_rows[p] = st_rows[0];
            fast_ops::load_mul_transpose_8xN_to_Nx8<false>(st_rows, ci_row, nullptr, cnt, F, st_blk);
            for (int l = 0; l < L; ++l) {
              alignas(64) double av[8][8], ad[8][8];
              for (int a = 0; a < rank; ++a) {
                #pragma omp simd
                for (int p = 0; p < 8; ++p) { av[a][p] = 0.0; ad[a][p] = 0.0; }
              }
              for (int k = 0; k < K; ++k) {
                const int mu = k * L + l;
                const double* __restrict sp = st_blk[mu];
                const double* __restrict vp = rv_tmp[mu];
                const double* __restrict dp = rd_tmp[mu];
                alignas(64) double wv[8], wd[8];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) { wv[p] = sp[p] * vp[p]; wd[p] = sp[p] * dp[p]; }
                for (int a = 0; a < rank; ++a) {
                  const double wr = rank_w[(l * rank + a) * K + k];
                  double* __restrict avp = av[a];
                  double* __restrict adp = ad[a];
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) { avp[p] += wr * wv[p]; adp[p] += wr * wd[p]; }
                }
              }
              for (int a = 0; a < rank; ++a) {
                const int ch = l * rank + a;
                #pragma omp simd
                for (int p = 0; p < 8; ++p) { rv8_stk[ch][p] = av[a][p]; rd8_stk[ch][p] = ad[a][p]; }
              }
            }
          } else {
            for (int l = 0; l < L; ++l) {
              for (int a = 0; a < rank; ++a) {
                const int ch = l * rank + a;
                double av[8] = {0,0,0,0,0,0,0,0}, ad[8] = {0,0,0,0,0,0,0,0};
                for (int k = 0; k < K; ++k) {
                  const int mu = k * L + l;
                  const double wk = rank_w[(l * rank + a) * K + k] * (static_pre_fused_rad ? single_static_c0s0_[mu] : 1.0);
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) { av[p] += wk * rv_tmp[mu][p]; ad[p] += wk * rd_tmp[mu][p]; }
                }
                #pragma omp simd
                for (int p = 0; p < 8; ++p) { rv8_stk[ch][p] = av[p]; rd8_stk[ch][p] = ad[p]; }
              }
            }
          }
        };

        if (!Frozen && fast_cheb_sss_) {
          // Distinguish coordinate k from the warp parameter block.
          const int grouping = blocked_asym_ ? (scaling_mode_ | 2) : scaling_mode_;
          const int nblocks = (grouping == 0) ? 1 : (grouping == 1 ? L : (grouping == 2 ? K : F));
          const bool need_tmp_mix = cache_is_contracted && !(gate_pre_fused_rad && grouping == 0 && !gate_fused_rad_c_.empty());
          double (*g_out_v)[8] = need_tmp_mix ? rv_tmp : rv8_stk;
          double (*g_out_d)[8] = need_tmp_mix ? rd_tmp : rd8_stk;
          for (int sb = 0; sb < nblocks; ++sb) {
            alignas(64) double slope[8], shift[8];
            const int channel = grouping==2 ? sb : sb/L;
            const int block = scaling_mode_==0 ? 0 : (scaling_mode_==1 ? sb%L : sb);
            const std::size_t base_sc = 2 * static_cast<std::size_t>(block) * C2;
            if (C == 1) {
              const double sl0 = (base_sc < scale_sz) ? scale_ptr[base_sc] : 1.0;
              const double sh0 = (base_sc + 1 < scale_sz) ? scale_ptr[base_sc + 1] : 0.0;
              #pragma omp simd
              for (int p = 0; p < 8; ++p) { slope[p] = sl0; shift[p] = sh0; }
            } else {
              const std::size_t row_off = base_sc + std::size_t(ti) * C;
              for (int p = 0; p < cnt; ++p) {
                const std::size_t idx = row_off + std::size_t(tj[p]);
                slope[p] = (idx < scale_sz) ? scale_ptr[idx] : 1.0;
                shift[p] = (idx + C2 < scale_sz) ? scale_ptr[idx + C2] : 0.0;
              }
              for (int p = cnt; p < 8; ++p) { slope[p] = slope[0]; shift[p] = shift[0]; }
            }
            if (fast_single_cutoff_) fast_ops::eval_channel_lane8<true>(blocked_asym_,channel,K,r,slope,shift,rc,sc_val,R,rb8,dr8);
            else fast_ops::eval_channel_lane8<true,true>(blocked_asym_,channel,K,r,slope,shift,rc,sc_val,R,rb8,dr8);
            if (grouping == 0) {
              if (gate_pre_fused_rad && !gate_fused_rad_c_.empty()) {
                const int n_ch = L * rank;
                fast_ops::rad_dot_batch_lane8(R, n_ch, gate_fused_rad_c_.data(), rb8, mask, rv8_stk);
                fast_ops::rad_dot_batch_lane8(R, n_ch, gate_fused_rad_c_.data(), dr8, mask, rd8_stk);
              } else {
                fast_ops::rad_dot_batch_lane8(R, F, rad_c, rb8, mask, g_out_v);
                fast_ops::rad_dot_batch_lane8(R, F, rad_c, dr8, mask, g_out_d);
              }
            } else if (grouping == 2) {
              const int mu0 = sb * L;
              const double* __restrict rc_row = rad_c + std::size_t(mu0) * R;
              fast_ops::rad_dot_batch_lane8(R, L, rc_row, rb8, mask, g_out_v + mu0);
              fast_ops::rad_dot_batch_lane8(R, L, rc_row, dr8, mask, g_out_d + mu0);
            } else {
              for (int mu = sb; mu < F; mu += (grouping == 1 ? L : F)) {
                fast_ops::rad_dot_lane8<true>(R, rad_c + std::size_t(mu) * R, rb8, dr8, mask, g_out_v[mu], g_out_d[mu]);
              }
            }
          }
          if (need_tmp_mix) contract_tmp_to_stk();
          if (!fast_single_cutoff_)
            fast_ops::split_envelope_lane8(r,rc,m.angular_max_dist,L,K,cache_is_contracted ? rank : 0,true,rv8_stk,rd8_stk);
        } else {
          double (*t_out_v)[8] = cache_is_contracted ? rv_tmp : rv8_stk;
          double (*t_out_d)[8] = cache_is_contracted ? rd_tmp : rd8_stk;
          if (Frozen && radial_.eval_frozen_fast_lane8(r, ti, tj, cnt, Gate, true, t_out_v, t_out_d, &th_hits)) {
            if (cache_is_contracted) contract_tmp_to_stk();
          } else {
            #pragma omp critical(sus2_rad_fb)
            {
            double rvt[fast_ops::kMaxFastF], rdt[fast_ops::kMaxFastF];
            for (int p = 0; p < cnt; ++p) {
              if (r[p] >= rc) {
                for (int ch = 0; ch < eff_w; ++ch) { rv8_stk[ch][p] = 0.0; rd8_stk[ch][p] = 0.0; }
                continue;
              }
              bool ok = Frozen && radial_.eval_frozen_fast(r[p], ti, tj[p], Gate, rvt, rdt, true);
              if (!ok) {
                rv_scratch_.resize(F); rd_scratch_.resize(F);
                if (!Frozen || !radial_.eval_frozen(r[p], ti * C + tj[p], Gate, rv_scratch_, rd_scratch_, nullptr, true)) {
                  for (int k = 0; k < K; ++k) for (int l = 0; l < L; ++l) {
                    const int mu = k * L + l;
                    const int sb = scaling_mode_ == 2 ? k : (scaling_mode_ == 1 ? l : (scaling_mode_ == 0 ? 0 : mu));
                    const int sc = 2 * sb * int(C2) + ti * C + tj[p];
                    if (l == 0 || (l == 1 && !fast_single_cutoff_) || scaling_mode_ == 1 || scaling_mode_ == 3)
                      radial_.eval(r[p], at(scale_vec, sc, 1), at(scale_vec, sc + int(C2), 0), k, rb_scratch_, dr_scratch_, true, l > 0);
                    const double* __restrict crow = rad_c + std::size_t(mu) * R;
                    double a = 0, da = 0;
                    for (int q = 0; q < R; ++q) { a += crow[q] * rb_scratch_[q]; da += crow[q] * dr_scratch_[q]; }
                    rv_scratch_[mu] = a; rd_scratch_[mu] = da;
                  }
                }
                for (int mu = 0; mu < F; ++mu) { rvt[mu] = rv_scratch_[mu]; rdt[mu] = rd_scratch_[mu]; }
              }
              if (cache_is_contracted) {
                const bool mul_gate_cs = (gate_pre_contract && !gate_type_all_ones_);
                for (int l = 0; l < L; ++l) {
                  for (int a = 0; a < rank; ++a) {
                    double av = 0.0, ad = 0.0;
                    for (int k = 0; k < K; ++k) {
                      const int mu = k * L + l;
                      double wk = rank_w[(l * rank + a) * K + k];
                      if (static_pre_fused_rad) wk *= single_static_c0s0_[mu];
                      else if (mul_gate_cs) wk *= ci_row[mu] * s_type[std::size_t(tj[p]) * F + mu];
                      av += wk * rvt[mu];
                      ad += wk * rdt[mu];
                    }
                    const int ch = l * rank + a;
                    rv8_stk[ch][p] = av; rd8_stk[ch][p] = ad;
                  }
                }
              } else {
                for (int mu = 0; mu < F; ++mu) { rv8_stk[mu][p] = rvt[mu]; rd8_stk[mu][p] = rdt[mu]; }
              }
            }
            for (int p = cnt; p < 8; ++p)
              for (int ch = 0; ch < eff_w; ++ch) { rv8_stk[ch][p] = 0.0; rd8_stk[ch][p] = 0.0; }
            }
          }
        }
        rv_ptr = rv8_stk;
        rd_ptr = rd8_stk;
      }

      alignas(64) double dE_dr8[8] = {0,0,0,0,0,0,0,0};

      if (cache_is_contracted) {
        // l = 0: y8[0] is constant, dy[0] == 0 so y_adj8[0] is unused
        {
          const double y0 = y8[0][0];
          for (int a = 0; a < rank; ++a) {
            const int off = rank * (H - 1) + (rank - 1 - a);
            const double ab = adj_i[off];
            const double aby = ab * y0;
            const double* __restrict rdp = rd_ptr[a];
            #pragma omp simd
            for (int p = 0; p < 8; ++p) dE_dr8[p] += rdp[p] * aby;
          }
        }
        for (int l = 1; l < L; ++l) {
          const int h0 = l * l;
          const int n_m = 2 * l + 1;
          for (int a = 0; a < rank; ++a) {
            const int off = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * n_m;
            alignas(64) double s_dot8[8] = {0,0,0,0,0,0,0,0};
            for (int jm = 0; jm < n_m; ++jm) {
              const double ab = adj_i[off + jm];
              const double* __restrict yp = y8[h0 + jm];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) s_dot8[p] += ab * yp[p];
            }
            const int ch = l * rank + a;
            const double* __restrict rvp = rv_ptr[ch];
            const double* __restrict rdp = rd_ptr[ch];
            #pragma omp simd
            for (int p = 0; p < 8; ++p) dE_dr8[p] += rdp[p] * s_dot8[p];
            if (a == 0) {
              for (int jm = 0; jm < n_m; ++jm) {
                const double ab = adj_i[off + jm];
                double* __restrict ya = y_adj8[h0 + jm];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) ya[p] = rvp[p] * ab;
              }
            } else {
              for (int jm = 0; jm < n_m; ++jm) {
                const double ab = adj_i[off + jm];
                double* __restrict ya = y_adj8[h0 + jm];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) ya[p] += rvp[p] * ab;
              }
            }
          }
        }
      } else if (use_fused) {
        alignas(64) double sig_blk[fast_ops::kMaxFastF][8];
        alignas(64) double ga_blk[fast_ops::kMaxFastF][8];
        if (use_eff_sig) {
          const double* __restrict sbase = effect_source_signal_.data();
          const double* s_rows[8];
          for (int p = 0; p < cnt; ++p) {
            s_rows[p] = sbase + std::size_t(j_idx[p]) * F;
            fast_ops::prefetch_t0(s_rows[p]);
          }
          for (int p = cnt; p < 8; ++p) s_rows[p] = s_rows[0];
          fast_ops::load_mul_transpose_8xN_to_Nx8<false>(s_rows, ci_row, nullptr, cnt, F, sig_blk);
        }
        if (use_eff_sig && rank == 3) {
          for (int l = 0; l < L; ++l) {
            const int h0 = l * l;
            const int n_m = 2 * l + 1;
            const int base_off = 3 * (H - (l + 1) * (l + 1));
            const int off0 = base_off + 2 * n_m;
            const int off1 = base_off + 1 * n_m;
            const int off2 = base_off;
            alignas(64) double sd0[8]={0,0,0,0,0,0,0,0}, sd1[8]={0,0,0,0,0,0,0,0}, sd2[8]={0,0,0,0,0,0,0,0};
            for (int jm = 0; jm < n_m; ++jm) {
              const double a0 = adj_i[off0 + jm], a1 = adj_i[off1 + jm], a2 = adj_i[off2 + jm];
              const double* __restrict yp = y8[h0 + jm];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) {
                const double yv = yp[p];
                sd0[p] += a0 * yv; sd1[p] += a1 * yv; sd2[p] += a2 * yv;
              }
            }
            const double* __restrict rw0 = rank_w + (l * 3 + 0) * K;
            const double* __restrict rw1 = rank_w + (l * 3 + 1) * K;
            const double* __restrict rw2 = rank_w + (l * 3 + 2) * K;
            alignas(64) double wa0[8]={0,0,0,0,0,0,0,0}, wa1[8]={0,0,0,0,0,0,0,0}, wa2[8]={0,0,0,0,0,0,0,0};
            for (int k = 0; k < K; ++k) {
              const int mu = k * L + l;
              const double w0 = rw0[k], w1 = rw1[k], w2 = rw2[k];
              const double* __restrict rvp = rv_ptr[mu];
              const double* __restrict rdp = rd_ptr[mu];
              const double* __restrict csp = sig_blk[mu];
              double* __restrict gap = ga_blk[mu];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) {
                const double sdk = w0 * sd0[p] + w1 * sd1[p] + w2 * sd2[p];
                const double rv = rvp[p];
                const double cs = csp[p];
                if (emit_gate_adj) gap[p] = rv * sdk;
                dE_dr8[p] += (cs * rdp[p]) * sdk;
                const double wrk = cs * rv;
                wa0[p] += w0 * wrk; wa1[p] += w1 * wrk; wa2[p] += w2 * wrk;
              }
            }
            if (l > 0) {
              for (int jm = 0; jm < n_m; ++jm) {
                const double a0 = adj_i[off0 + jm], a1 = adj_i[off1 + jm], a2 = adj_i[off2 + jm];
                double* __restrict ya = y_adj8[h0 + jm];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) ya[p] = wa0[p] * a0 + wa1[p] * a1 + wa2[p] * a2;
              }
            }
          }
        } else {
          for (int h_i = 1; h_i < H; ++h_i) {
            #pragma omp simd
            for (int p = 0; p < 8; ++p) y_adj8[h_i][p] = 0.0;
          }
          for (int l = 0; l < L; ++l) {
            const int h0 = l * l;
            const int n_m = 2 * l + 1;
            alignas(64) double s_dot_a[8][8];
            alignas(64) double wa8[8][8];
            for (int a = 0; a < rank; ++a) {
              const int off = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * n_m;
              #pragma omp simd
              for (int p = 0; p < 8; ++p) { s_dot_a[a][p] = 0.0; wa8[a][p] = 0.0; }
              for (int jm = 0; jm < n_m; ++jm) {
                const double ab = adj_i[off + jm];
                const double* __restrict yp = y8[h0 + jm];
                double* __restrict sd = s_dot_a[a];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) sd[p] += ab * yp[p];
              }
            }
            for (int k = 0; k < K; ++k) {
              const int mu = k * L + l;
              alignas(64) double s_dot_k[8] = {0,0,0,0,0,0,0,0};
              for (int a = 0; a < rank; ++a) {
                const double wr = rank_w[(l * rank + a) * K + k];
                const double* __restrict sd = s_dot_a[a];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) s_dot_k[p] += wr * sd[p];
              }
              const double* __restrict rvp = rv_ptr[mu];
              const double* __restrict rdp = rd_ptr[mu];
              if (emit_gate_adj) {
                double* __restrict gap = ga_blk[mu];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) gap[p] = rvp[p] * s_dot_k[p];
              }
              alignas(64) double wrk[8];
              if (use_eff_sig) {
                const double* __restrict csp = sig_blk[mu];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) {
                  const double cs = csp[p];
                  dE_dr8[p] += cs * rdp[p] * s_dot_k[p];
                  wrk[p] = cs * rvp[p];
                }
              } else {
                const double c0 = ci_row[mu];
                alignas(64) double sig8[8];
                for (int p = 0; p < cnt; ++p) {
                  sig8[p] = need_manual_gate
                      ? (s_type[std::size_t(tj[p]) * F + mu] + effect_gate_add_[std::size_t(tj[p]) * F + mu] * gate_[std::size_t(j_idx[p]) * F + mu])
                      : s_type[std::size_t(tj[p]) * F + mu];
                }
                for (int p = cnt; p < 8; ++p) sig8[p] = 0.0;
                #pragma omp simd
                for (int p = 0; p < 8; ++p) {
                  const double cs = c0 * sig8[p];
                  dE_dr8[p] += cs * rdp[p] * s_dot_k[p];
                  wrk[p] = cs * rvp[p];
                }
              }
              for (int a = 0; a < rank; ++a) {
                const double wr = rank_w[(l * rank + a) * K + k];
                double* __restrict wap = wa8[a];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) wap[p] += wr * wrk[p];
              }
            }
            if (l > 0) {
              for (int a = 0; a < rank; ++a) {
                const int off = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * n_m;
                const double* __restrict wap = wa8[a];
                for (int jm = 0; jm < n_m; ++jm) {
                  const double ab = adj_i[off + jm];
                  double* __restrict ya = y_adj8[h0 + jm];
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) ya[p] += wap[p] * ab;
                }
              }
            }
          }
        }
        if (emit_gate_adj) {
          const double* gadd_rows[8];
          double* gd_rows[8];
          unsigned char act[8];
          const double* __restrict gadd_base = effect_gate_add_.data();
          for (int p = 0; p < cnt; ++p) {
            act[p] = (r[p] < rc) ? 1 : 0;
            gadd_rows[p] = gadd_base + std::size_t(tj[p]) * F;
            gd_rows[p] = ga_dst + std::size_t(j_idx[p]) * F;
            if (act[p]) { fast_ops::prefetch_t0(gd_rows[p]); fast_ops::prefetch_t0(gadd_rows[p]); }
          }
          for (int p = cnt; p < 8; ++p) { act[p] = 0; gadd_rows[p] = gadd_rows[0]; gd_rows[p] = gd_rows[0]; }
          fast_ops::transpose_Nx8_fma_scatter(ga_blk, ci_row, gadd_rows, gd_rows, act, cnt, F);
          if(Tally)site->packed(e0,cnt,F,j_idx,act,edx,edy,edz,ga_blk,ci_row,gadd_rows);
        }
      } else {
        for (int h_i = 0; h_i < H; ++h_i) {
          #pragma omp simd
          for (int p = 0; p < 8; ++p) y_adj8[h_i][p] = 0.0;
        }
        alignas(64) double sig_blk[fast_ops::kMaxFastF][8];
        alignas(64) double ga_blk[fast_ops::kMaxFastF][8];
        if (use_eff_sig) {
          const double* __restrict sbase = effect_source_signal_.data();
          const double* s_rows[8];
          for (int p = 0; p < cnt; ++p) s_rows[p] = sbase + std::size_t(j_idx[p]) * F;
          for (int p = cnt; p < 8; ++p) s_rows[p] = s_rows[0];
          fast_ops::load_mul_transpose_8xN_to_Nx8<false>(s_rows, ci_row, nullptr, cnt, F, sig_blk);
        }
        for (int k = 0; k < K; ++k) {
          for (int l = 0; l < L; ++l) {
            const int mu = k * L + l;
            const int h0 = l * l;
            const int n_m = 2 * l + 1;
            const std::int16_t* __restrict bmap = klm_map + std::size_t(mu) * 9;
            alignas(64) double s_dot8[8] = {0,0,0,0,0,0,0,0};
            for (int jm = 0; jm < n_m; ++jm) {
              const double ab = adj_i[bmap[jm]];
              const double* __restrict yp = y8[h0 + jm];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) s_dot8[p] += ab * yp[p];
            }
            const double* __restrict rvp = rv_ptr[mu];
            const double* __restrict rdp = rd_ptr[mu];
            if (emit_gate_adj) {
              double* __restrict gap = ga_blk[mu];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) gap[p] = rvp[p] * s_dot8[p];
            }
            alignas(64) double wr8[8];
            if (use_eff_sig) {
              const double* __restrict csp = sig_blk[mu];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) {
                const double cs = csp[p];
                dE_dr8[p] += cs * rdp[p] * s_dot8[p];
                wr8[p] = cs * rvp[p];
              }
            } else {
              const double c0 = ci_row[mu];
              alignas(64) double sig8[8];
              for (int p = 0; p < cnt; ++p) {
                sig8[p] = need_manual_gate
                    ? (s_type[std::size_t(tj[p]) * F + mu] + effect_gate_add_[std::size_t(tj[p]) * F + mu] * gate_[std::size_t(j_idx[p]) * F + mu])
                    : s_type[std::size_t(tj[p]) * F + mu];
              }
              for (int p = cnt; p < 8; ++p) sig8[p] = 0.0;
              #pragma omp simd
              for (int p = 0; p < 8; ++p) {
                const double cs = c0 * sig8[p];
                dE_dr8[p] += cs * rdp[p] * s_dot8[p];
                wr8[p] = cs * rvp[p];
              }
            }
            for (int jm = 0; jm < n_m; ++jm) {
              const double ab = adj_i[bmap[jm]];
              double* __restrict ya = y_adj8[h0 + jm];
              #pragma omp simd
              for (int p = 0; p < 8; ++p) ya[p] += wr8[p] * ab;
            }
          }
        }
        if (emit_gate_adj) {
          const double* gadd_rows[8];
          double* gd_rows[8];
          unsigned char act[8];
          const double* __restrict gadd_base = effect_gate_add_.data();
          for (int p = 0; p < cnt; ++p) {
            act[p] = (r[p] < rc) ? 1 : 0;
            gadd_rows[p] = gadd_base + std::size_t(tj[p]) * F;
            gd_rows[p] = ga_dst + std::size_t(j_idx[p]) * F;
          }
          for (int p = cnt; p < 8; ++p) { act[p] = 0; gadd_rows[p] = gadd_rows[0]; gd_rows[p] = gd_rows[0]; }
          fast_ops::transpose_Nx8_fma_scatter(ga_blk, ci_row, gadd_rows, gd_rows, act, cnt, F);
          if(Tally)site->packed(e0,cnt,F,j_idx,act,edx,edy,edz,ga_blk,ci_row,gadd_rows);
        }
      }

      alignas(64) double gx8[8], gy8[8], gz8[8];
      fast_ops::blocked_sh_reverse_lane8(m.lmax, ux, uy, uz, inv_r, dE_dr8, y8, y_adj8, gx8, gy8, gz8);

      for (int p = 0; p < cnt; ++p) {
        if (r[p] >= rc) continue;
        const int ek = e0 + p;
        const int j = j_idx[p];
        const double gx = gx8[p], gy = gy8[p], gz = gz8[p];
        fix += gx; fiy += gy; fiz += gz;
        f_dst[j][0] -= gx;
        f_dst[j][1] -= gy;
        f_dst[j][2] -= gz;
        const double d0 = edx[ek], d1 = edy[ek], d2 = edz[ek];
        if(Tally)site->endpoint(j,d0,d1,d2,gx,gy,gz);
        v0 -= d0 * gx; v1 -= d1 * gy; v2 -= d2 * gz;
        v3 -= d0 * gy; v4 -= d0 * gz; v5 -= d1 * gz;
      }
    }
    f_dst[i][0] += fix;
    f_dst[i][1] += fiy;
    f_dst[i][2] += fiz;
  }
  vir_out[0] = v0; vir_out[1] = v1; vir_out[2] = v2;
  vir_out[3] = v3; vir_out[4] = v4; vir_out[5] = v5;
  if (hits_out) *hits_out = th_hits;
}

template<bool Frozen, bool Gate>
void Kernel::coordinate_reverse_fast(const std::vector<double>& moment_adj, Result& result) {
  const int F = model_.radial_funcs;
  const bool emit_gate_adj = (!Gate && gated_);
  const double* adj_ptr = moment_adj.data();
  unsigned long long total_hits = 0;

  if (n_threads_ > 1 && owned_ >= 16) {
    const int nown = owned_;
    const int nall = all_;
    const int nthr = n_threads_;
    const std::size_t f_need = static_cast<std::size_t>(nthr) * static_cast<std::size_t>(nall);
    if (omp_force_buf_.size() < f_need) omp_force_buf_.resize(f_need + (f_need >> 2) + 256);
    if (emit_gate_adj) {
      const std::size_t g_need = f_need * static_cast<std::size_t>(F);
      if (omp_gate_adj_buf_.size() < g_need) omp_gate_adj_buf_.resize(g_need + (g_need >> 2) + 1024);
    }
    if (omp_virial_buf_.size() < static_cast<std::size_t>(nthr) * 6)
      omp_virial_buf_.resize(static_cast<std::size_t>(nthr) * 6);

    std::array<double, 3>* force_buf_all = omp_force_buf_.data();
    double* ga_buf_all = emit_gate_adj ? omp_gate_adj_buf_.data() : nullptr;
    double* vir_buf_all = omp_virial_buf_.data();
    std::array<double, 3>* res_force = result.force.data();
    double* ga_out = gate_adj_.data();
    int active_nt = 1;

    #pragma omp parallel num_threads(nthr)
    {
      const int tid = sus2_omp_tid();
      const int nt = sus2_omp_nt();
      if (tid == 0) active_nt = nt;
      std::array<double, 3>* f_dst = force_buf_all + static_cast<std::size_t>(tid) * nall;
      double* ga_dst = emit_gate_adj ? (ga_buf_all + static_cast<std::size_t>(tid) * nall * F) : nullptr;
      double* vp = vir_buf_all + static_cast<std::size_t>(tid) * 6;
      std::memset(f_dst, 0, static_cast<std::size_t>(nall) * sizeof(std::array<double, 3>));
      if (emit_gate_adj) std::memset(ga_dst, 0, static_cast<std::size_t>(nall) * F * sizeof(double));
      for (int q = 0; q < 6; ++q) vp[q] = 0.0;

      const int i0 = (nown * tid) / nt;
      const int i1 = (nown * (tid + 1)) / nt;
      unsigned long long th_hits = 0;
      if (i0 < i1) {
        if(tally_)coordinate_reverse_range<Frozen, Gate,true>(i0, i1, adj_ptr, f_dst, ga_dst, vp, &th_hits);
        else coordinate_reverse_range<Frozen, Gate,false>(i0, i1, adj_ptr, f_dst, ga_dst, vp, &th_hits);
      }
      if (th_hits) {
        #pragma omp atomic
        total_hits += th_hits;
      }
      #pragma omp barrier
      // Deterministic fixed-order reduction t = 0 .. nt-1
      #pragma omp for schedule(static)
      for (int j = 0; j < nall; ++j) {
        double fx = res_force[j][0], fy = res_force[j][1], fz = res_force[j][2];
        for (int t = 0; t < nt; ++t) {
          const auto& ft = force_buf_all[static_cast<std::size_t>(t) * nall + j];
          fx += ft[0]; fy += ft[1]; fz += ft[2];
        }
        res_force[j][0] = fx; res_force[j][1] = fy; res_force[j][2] = fz;
        if (emit_gate_adj) {
          double* gd = ga_out + static_cast<std::size_t>(j) * F;
          for (int t = 0; t < nt; ++t) {
            const double* gs = ga_buf_all + (static_cast<std::size_t>(t) * nall + j) * F;
            #pragma omp simd
            for (int mu = 0; mu < F; ++mu) gd[mu] += gs[mu];
          }
        }
      }
    }
    for (int t = 0; t < active_nt; ++t) {
      const double* vp = vir_buf_all + static_cast<std::size_t>(t) * 6;
      for (int q = 0; q < 6; ++q) result.virial[q] += vp[q];
    }
  } else {
    double vir[6] = {0, 0, 0, 0, 0, 0};
    if(tally_)coordinate_reverse_range<Frozen, Gate,true>(0, owned_, adj_ptr, result.force.data(), gate_adj_.data(), vir, &total_hits);
    else coordinate_reverse_range<Frozen, Gate,false>(0, owned_, adj_ptr, result.force.data(), gate_adj_.data(), vir, &total_hits);
    for (int q = 0; q < 6; ++q) result.virial[q] += vir[q];
  }
  if (total_hits) radial_.add_frozen_hits(total_hits);
}

// Contract contiguous output rows first. The main kernel still owns the
// harmonic pullback, source scatter and the force and virial summation.
template<int A,bool Rev>
static inline void fold_output_rows(
 int cnt,int l,int K,int L,const double (*__restrict sig)[8],const double* __restrict mv,
 const double* __restrict md,double (*__restrict v)[8],double (*__restrict d)[8],
 const double (*__restrict seed)[8],double (*__restrict ga)[8]){
 alignas(64) double rv[8][A],rd[8][A],rs[8][A];
 const double* vr[8],*dr[8];
 double* sr[8];
 for(int p=0;p<8;++p){vr[p]=rv[p];dr[p]=rd[p];sr[p]=rs[p];}
 if(Rev)fast_ops::transpose_Nx8_to_8xN(seed,cnt,A,sr);
 for(int p=0;p<cnt;++p) {
  for(int a=0;a<A;++a){rv[p][a]=0.;if(Rev)rd[p][a]=0.;}
  for(int k=0;k<K;++k){
   const int mu=k*L+l;
   const auto off=((p*L+l)*K+k)*A;
   const auto* t=mv+off;
   const auto* u=md+off;
   const double f=sig[mu][p];
   double g=0.;
   #pragma omp simd reduction(+:g)
   for(int a=0;a<A;++a){
    rv[p][a]+=t[a]*f;
    if(Rev){rd[p][a]+=u[a]*f;g+=t[a]*rs[p][a];}
   }
   if(Rev)ga[mu][p]=g;
  }
 }
 fast_ops::transpose_8xN_to_Nx8(vr,cnt,A,v);
 if(Rev){
  fast_ops::transpose_8xN_to_Nx8(dr,cnt,A,d);
  for(int k=0;k<K;++k)for(int p=cnt;p<8;++p)ga[k*L+l][p]=0.;
 }
}
template<bool Gate, bool Reverse, bool Tally>
void Kernel::mix_edges_range(int i_beg, int i_end, double* array_ptr,
                             double* mv8_stk, double* md8_stk,
                             std::array<double, 3>* f_dst, double* ga_dst,
                             double vir_out[6], unsigned long long* hits_out) {
  auto* site=Tally ? &tally_->slice(sus2_omp_tid()) : nullptr;
  const auto& m = model_;
  const int L = m.lmax + 1, H = L * L, K = m.kmax, F = m.radial_funcs, M = m.moments;
  const int rank = Gate ? gate_rank_ : outer_rank_;
  const bool packed = Gate ? gate_graph_fused_active_ : outer_energy_fused_;
  const int stride_m = packed ? primitive_width(m,rank) : M;
  const int begin = packed ? 0 : (Gate ? gate_begin_ : outer_begin_);
  const int stride = Gate ? 1 : K;
  const double rc = m.max_dist;
  const bool merged_direct = blocked_mix_->can_fast_direct_merged();
  const std::size_t fused_limit=step_mix_window_ ? step_mix_prefix_ : step_mix_aoa8_blks_;
  const bool can_dual_direct = Gate && !Reverse && fused_limit && blocked_mix_->can_fast_direct_both();
  const int tot_w = blocked_mix_->total_rows(Gate);
  const int w0 = blocked_mix_->rows(Gate, 0);
  const int w1 = (L > 1) ? blocked_mix_->rows(Gate, 1) : 0;
  // The outer table is contiguous in output channels. For SIMD-sized
  // channels, retain that layout and transpose the much narrower result.
  // All other blocks keep the existing neighbor-major SIMD contraction.
  constexpr unsigned char cached_lanes=1, cached_rows=2;
  const bool rows_allowed = !Gate && mix_tiles_allowed_ && blocked_mix_->is_table_mode() &&
      effect_source_cache_ && F<=fast_ops::kMaxFastF && (rank==8 || rank==4 || rank==16);
  const bool windowed = !Gate && step_mix_window_;
  const std::size_t cblks = windowed ? step_mix_prefix_+step_mix_window_ : step_mix_aoa8_blks_;
  std::size_t tile_base=0;
  double* __restrict cache_base_v = (cblks > 0) ? aligned64_base(Gate ? step_mix_gate_v_ : step_mix_outer_v_) : nullptr;
  double* __restrict cache_base_d = (cblks > 0) ? aligned64_base(Gate ? step_mix_gate_d_ : step_mix_outer_d_) : nullptr;
  unsigned char* __restrict cache_rdy = (cblks > 0) ? (Gate ? step_mix_gate_blk_rdy_.data() : step_mix_outer_blk_rdy_.data()) : nullptr;
  double* __restrict outer_cache_base_v = can_dual_direct ? aligned64_base(step_mix_outer_v_) : nullptr;
  double* __restrict outer_cache_base_d = can_dual_direct ? aligned64_base(step_mix_outer_d_) : nullptr;
  unsigned char* __restrict outer_cache_rdy = can_dual_direct ? step_mix_outer_blk_rdy_.data() : nullptr;
  const int outer_tot_w = blocked_mix_->total_rows(false);
  double* __restrict tmp_v = mix_tmp_v_.data();
  double* __restrict tmp_d = mix_tmp_d_.data();

  const int* __restrict ej = edge_j_.data();
  const double* __restrict edx = edge_dx_.data();
  const double* __restrict edy = edge_dy_.data();
  const double* __restrict edz = edge_dz_.data();
  const double* __restrict er = edge_r_.data();
  const double* __restrict eir = edge_inv_r_.data();
  const double* __restrict eux = edge_ux_.data();
  const double* __restrict euy = edge_uy_.data();
  const double* __restrict euz = edge_uz_.data();
  const int* __restrict etj = edge_tj_.data();

  alignas(64) double y8[fast_ops::kMaxFastH][8];
  alignas(64) double y_adj8[fast_ops::kMaxFastH][8];
  // O and G are independent of K. The SIMD width is eight neighbors,
  // not a bound on the fitted rank. Reserve spill space once per range.
  using Lanes = double[8];
  alignas(64) Lanes small[8*25+3*8];
  const std::size_t moments=Reverse ? 0 : std::size_t(rank)*H;
  const std::size_t rows=moments+(Gate ? 0 : 3*std::size_t(rank));
  std::unique_ptr<Lanes[]> spill;
  if(rows>sizeof(small)/sizeof(small[0])) spill.reset(new Lanes[rows]);
  Lanes* m_loc8=spill ? spill.get() : small;
  unsigned long long th_hits = 0;
  double vir0 = 0, vir1 = 0, vir2 = 0, vir3 = 0, vir4 = 0, vir5 = 0;

  for (int i = i_beg; i < i_end; ++i) {
    const int e_beg = atom_edge_start_[i];
    const int e_end = atom_edge_end_[i];
    double* __restrict row = array_ptr + std::size_t(i) * stride_m + begin;
    if (e_beg >= e_end) {
      if (!Reverse) std::memset(row, 0, static_cast<std::size_t>(rank * H) * sizeof(double));
      continue;
    }
    const std::size_t blk_base = atom_blk_start_[i];
    const int ti = types_[i];
    const double* __restrict ci_row = effect_outer_type_.data() + std::size_t(ti) * F;
    double fix = 0.0, fiy = 0.0, fiz = 0.0;

    if (!Reverse) {
      const int n_out = rank * H;
      for (int b = 0; b < n_out; ++b) {
        #pragma omp simd
        for (int p = 0; p < 8; ++p) m_loc8[b][p] = 0.0;
      }
    }

    int b_off = 0;
    for (int e0 = e_beg; e0 < e_end; e0 += 8, ++b_off) {
      const int cnt = std::min(8, e_end - e0);
      const std::size_t global_blk=blk_base+b_off;
      const std::size_t blk=windowed && global_blk>=step_mix_prefix_
            ? step_mix_prefix_+tile_base++ : global_blk;
      alignas(64) double r[8], inv_r[8], ux[8], uy[8], uz[8], mask[8];
      int ti_arr[8], tj_arr[8], j_idx[8];
      bool any_within = false;
      for (int p = 0; p < cnt; ++p) {
        const int ek = e0 + p;
        r[p] = er[ek];
        inv_r[p] = eir[ek];
        ux[p] = eux[ek];
        uy[p] = euy[ek];
        uz[p] = euz[ek];
        ti_arr[p] = ti;
        tj_arr[p] = etj[ek];
        j_idx[p] = ej[ek];
        const bool in_rc = (r[p] < rc);
        mask[p] = in_rc ? 1.0 : 0.0;
        if (in_rc) any_within = true;
      }
      if (!any_within) continue;
      for (int p = cnt; p < 8; ++p) {
        r[p] = r[0]; inv_r[p] = inv_r[0]; ux[p] = ux[0]; uy[p] = uy[0]; uz[p] = uz[0];
        ti_arr[p] = ti; tj_arr[p] = tj_arr[0]; j_idx[p] = j_idx[0]; mask[p] = 0.0;
      }

      fast_ops::blocked_sh_lane8(m.lmax, ux, uy, uz, y8);

      const bool blk_admitted = (blk < cblks);
      if(windowed && !blk_admitted)
        throw std::logic_error("SUS2 outer window did not cover an admitted batch");
      const bool blk_cached = (blk_admitted && cache_rdy[blk]);
      const double* __restrict mv_ptr = nullptr;
      const double* __restrict md_ptr = nullptr;

      bool row_layout = blk_cached && cache_rdy[blk]==cached_rows;
      if (blk_cached) {
        mv_ptr = cache_base_v + blk * static_cast<std::size_t>(tot_w) * 8;
        md_ptr = cache_base_d + blk * static_cast<std::size_t>(tot_w) * 8;
      } else {
        double* __restrict dst_v = blk_admitted ? (cache_base_v + blk * static_cast<std::size_t>(tot_w) * 8) : mv8_stk;
        double* __restrict dst_d = blk_admitted ? (cache_base_d + blk * static_cast<std::size_t>(tot_w) * 8) : md8_stk;
        const bool need_d = Reverse || blk_admitted;

        if (can_dual_direct && blk<fused_limit && !outer_cache_rdy[blk]) {
          double* __restrict odst_v = outer_cache_base_v + blk * static_cast<std::size_t>(outer_tot_w) * 8;
          double* __restrict odst_d = outer_cache_base_d + blk * static_cast<std::size_t>(outer_tot_w) * 8;
          blocked_mix_->evaluate_direct_both_lane8(r, ti_arr, tj_arr, cnt, dst_v, dst_d, odst_v, odst_d);
          cache_rdy[blk] = 1;
          outer_cache_rdy[blk] = 1;
        } else if (merged_direct) {
          if (need_d) blocked_mix_->evaluate_direct_merged_lane8<Gate, true>(r, ti_arr, tj_arr, cnt, dst_v, dst_d);
          else blocked_mix_->evaluate_direct_merged_lane8<Gate, false>(r, ti_arr, tj_arr, cnt, dst_v, dst_d);
          if (blk_admitted) cache_rdy[blk] = 1;
        } else {
          if (rows_allowed && blk_admitted && blocked_mix_->evaluate_outer_rows(
              r,ti_arr,tj_arr,cnt,dst_v,dst_d,th_hits)) {
            row_layout=true;
          } else if (!blocked_mix_->evaluate_table_lane8<Gate>(r, ti_arr, tj_arr, cnt, need_d, dst_v, dst_d, th_hits)) {
            #pragma omp critical(sus2_mix_fb)
            {
            for (int p = 0; p < cnt; ++p) {
              if (r[p] >= rc) {
                for (int idx = 0; idx < tot_w; ++idx) { dst_v[idx * 8 + p] = 0.0; if (need_d) dst_d[idx * 8 + p] = 0.0; }
                continue;
              }
              if (blocked_mix_->eval_shared_merged_fast(r[p], ti, tj_arr[p], Gate, need_d, tmp_v, tmp_d)) {
                for (int idx = 0; idx < tot_w; ++idx) {
                  dst_v[idx * 8 + p] = tmp_v[idx];
                  if (need_d) dst_d[idx * 8 + p] = tmp_d[idx];
                }
              } else {
                blocked_mix_->evaluate(r[p], ti, tj_arr[p], Gate, 0, need_d, tmp_v, tmp_d);
                for (int idx = 0; idx < w0; ++idx) {
                  dst_v[idx * 8 + p] = tmp_v[idx];
                  if (need_d) dst_d[idx * 8 + p] = tmp_d[idx];
                }
                if (w1 > 0) {
                  blocked_mix_->evaluate(r[p], ti, tj_arr[p], Gate, 1, need_d, tmp_v, tmp_d);
                  for (int idx = 0; idx < w1; ++idx) {
                    dst_v[(w0 + idx) * 8 + p] = tmp_v[idx];
                    if (need_d) dst_d[(w0 + idx) * 8 + p] = tmp_d[idx];
                  }
                }
              }
            }
            for (int p = cnt; p < 8; ++p)
              for (int idx = 0; idx < tot_w; ++idx) { dst_v[idx * 8 + p] = 0.0; if (need_d) dst_d[idx * 8 + p] = 0.0; }
            }
          }
          if (blk_admitted) cache_rdy[blk] = row_layout ? cached_rows : cached_lanes;
        }
        mv_ptr = dst_v;
        md_ptr = dst_d;
      }

      alignas(64) double dE_dr8[8] = {0,0,0,0,0,0,0,0};

      if (Gate) {
        for (int l = 0; l < L; ++l) {
          const int h0 = l * l;
          const int n_m = 2 * l + 1;
          for (int a = 0; a < rank; ++a) {
            const int offset = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * n_m;
            const int idx = l * rank + a;
            const double* __restrict vp = mv_ptr + idx * 8;
            alignas(64) double v8[8];
            #pragma omp simd
            for (int p = 0; p < 8; ++p) v8[p] = mask[p] * vp[p];
            if (Reverse) {
              const double* __restrict dp = md_ptr + idx * 8;
              alignas(64) double aseed8[8] = {0,0,0,0,0,0,0,0};
              for (int jm = 0; jm < n_m; ++jm) {
                const double rval = row[offset + jm];
                const double* __restrict yp = y8[h0 + jm];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) aseed8[p] += rval * yp[p];
              }
              #pragma omp simd
              for (int p = 0; p < 8; ++p) dE_dr8[p] += aseed8[p] * (mask[p] * dp[p]);
              if (l > 0) {
                if (a == 0) {
                  for (int jm = 0; jm < n_m; ++jm) {
                    const double rval = row[offset + jm];
                    double* __restrict ya = y_adj8[h0 + jm];
                    #pragma omp simd
                    for (int p = 0; p < 8; ++p) ya[p] = rval * v8[p];
                  }
                } else {
                  for (int jm = 0; jm < n_m; ++jm) {
                    const double rval = row[offset + jm];
                    double* __restrict ya = y_adj8[h0 + jm];
                    #pragma omp simd
                    for (int p = 0; p < 8; ++p) ya[p] += rval * v8[p];
                  }
                }
              }
            } else {
              for (int jm = 0; jm < n_m; ++jm) {
                double* __restrict ml = m_loc8[offset + jm];
                const double* __restrict yp = y8[h0 + jm];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) ml[p] += v8[p] * yp[p];
              }
            }
          }
        }
      } else {
        // Zero-scatter per-neighbor signal transpose + register-fused (l, k, rank=3) + zero-gather gate_adj FMA scatter
        alignas(64) double sig_blk[fast_ops::kMaxFastF][8];
        alignas(64) double ga_blk[fast_ops::kMaxFastF][8];
        const bool use_sig_blk = (effect_source_cache_ && F <= fast_ops::kMaxFastF);
        const bool use_ga_blk = (Reverse && F <= fast_ops::kMaxFastF);
        if (use_sig_blk) {
          const double* __restrict sbase = effect_source_signal_.data();
          const double* s_rows[8];
          for (int p = 0; p < cnt; ++p) {
            s_rows[p] = sbase + std::size_t(j_idx[p]) * F;
            fast_ops::prefetch_t0(s_rows[p]);
          }
          for (int p = cnt; p < 8; ++p) s_rows[p] = s_rows[0];
          fast_ops::load_mul_transpose_8xN_to_Nx8<true>(s_rows, ci_row, mask, cnt, F, sig_blk);
        }
        if (use_sig_blk && rank == 3) {
          for (int l = 0; l < L; ++l) {
            const int h0 = l * l;
            const int n_m = 2 * l + 1;
            const int base_off = 3 * (H - (l + 1) * (l + 1));
            const int off0 = base_off + 2 * n_m;
            const int off1 = base_off + 1 * n_m;
            const int off2 = base_off;
            alignas(64) double v0[8]={0,0,0,0,0,0,0,0}, v1[8]={0,0,0,0,0,0,0,0}, v2[8]={0,0,0,0,0,0,0,0};
            alignas(64) double d0[8]={0,0,0,0,0,0,0,0}, d1[8]={0,0,0,0,0,0,0,0}, d2[8]={0,0,0,0,0,0,0,0};
            alignas(64) double as0[8]={0,0,0,0,0,0,0,0}, as1[8]={0,0,0,0,0,0,0,0}, as2[8]={0,0,0,0,0,0,0,0};
            if (Reverse) {
              for (int jm = 0; jm < n_m; ++jm) {
                const double r0 = row[off0 + jm], r1 = row[off1 + jm], r2 = row[off2 + jm];
                const double* __restrict yp = y8[h0 + jm];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) {
                  const double yv = yp[p];
                  as0[p] += r0 * yv; as1[p] += r1 * yv; as2[p] += r2 * yv;
                }
              }
            }
            for (int k = 0; k < stride; ++k) {
              const int mu = k * L + l;
              const double* __restrict sig8 = sig_blk[mu];
              const int idx0 = (l * stride + k) * 3;
              const double* __restrict cp0 = mv_ptr + (idx0 + 0) * 8;
              const double* __restrict cp1 = mv_ptr + (idx0 + 1) * 8;
              const double* __restrict cp2 = mv_ptr + (idx0 + 2) * 8;
              if (Reverse) {
                const double* __restrict dcp0 = md_ptr + (idx0 + 0) * 8;
                const double* __restrict dcp1 = md_ptr + (idx0 + 1) * 8;
                const double* __restrict dcp2 = md_ptr + (idx0 + 2) * 8;
                double* __restrict gap = ga_blk[mu];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) {
                  const double s = sig8[p];
                  const double c0 = cp0[p], c1 = cp1[p], c2 = cp2[p];
                  v0[p] += s * c0; v1[p] += s * c1; v2[p] += s * c2;
                  d0[p] += s * dcp0[p]; d1[p] += s * dcp1[p]; d2[p] += s * dcp2[p];
                  gap[p] = as0[p] * c0 + as1[p] * c1 + as2[p] * c2;
                }
              } else {
                #pragma omp simd
                for (int p = 0; p < 8; ++p) {
                  const double s = sig8[p];
                  v0[p] += s * cp0[p]; v1[p] += s * cp1[p]; v2[p] += s * cp2[p];
                }
              }
            }
            if (Reverse) {
              #pragma omp simd
              for (int p = 0; p < 8; ++p) dE_dr8[p] += as0[p] * d0[p] + as1[p] * d1[p] + as2[p] * d2[p];
              if (l > 0) {
                for (int jm = 0; jm < n_m; ++jm) {
                  const double r0 = row[off0 + jm], r1 = row[off1 + jm], r2 = row[off2 + jm];
                  double* __restrict ya = y_adj8[h0 + jm];
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) ya[p] = r0 * v0[p] + r1 * v1[p] + r2 * v2[p];
                }
              }
            } else {
              for (int jm = 0; jm < n_m; ++jm) {
                const double* __restrict yp = y8[h0 + jm];
                double* __restrict m0 = m_loc8[off0 + jm];
                double* __restrict m1 = m_loc8[off1 + jm];
                double* __restrict m2 = m_loc8[off2 + jm];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) {
                  const double yv = yp[p];
                  m0[p] += v0[p] * yv; m1[p] += v1[p] * yv; m2[p] += v2[p] * yv;
                }
              }
            }
          }
        } else {
          for (int l = 0; l < L; ++l) {
            const int h0 = l * l;
            const int n_m = 2 * l + 1;
            Lanes* v8=m_loc8+moments;
            Lanes* d8=v8+rank;
            Lanes* aseed8=d8+rank;
            for (int a = 0; a < rank; ++a) {
              #pragma omp simd
              for (int p = 0; p < 8; ++p) { v8[a][p] = 0.0; if (Reverse) d8[a][p] = 0.0; }
              if (Reverse) {
                const int offset = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * n_m;
                #pragma omp simd
                for (int p = 0; p < 8; ++p) aseed8[a][p] = 0.0;
                for (int jm = 0; jm < n_m; ++jm) {
                  const double rval = row[offset + jm];
                  const double* __restrict yp = y8[h0 + jm];
                  double* __restrict asp = aseed8[a];
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) asp[p] += rval * yp[p];
                }
              }
            }

            if(row_layout) {
              if(rank==8)fold_output_rows<8,Reverse>(cnt,l,K,L,sig_blk,mv_ptr,md_ptr,v8,d8,aseed8,ga_blk);
              else if(rank==4)fold_output_rows<4,Reverse>(cnt,l,K,L,sig_blk,mv_ptr,md_ptr,v8,d8,aseed8,ga_blk);
              else fold_output_rows<16,Reverse>(cnt,l,K,L,sig_blk,mv_ptr,md_ptr,v8,d8,aseed8,ga_blk);
            } else for (int k = 0; k < stride; ++k) {
              const int mu = k * L + l;
              alignas(64) double sig8_loc[8];
              const double* __restrict sig8 = nullptr;
              if (use_sig_blk) {
                sig8 = sig_blk[mu];
              } else {
                const double c0 = ci_row[mu];
                for (int p = 0; p < cnt; ++p) {
                  const double sig = effect_source_cache_
                      ? effect_source_signal_[std::size_t(j_idx[p]) * F + mu]
                      : (effect_outer_type_[std::size_t(tj_arr[p]) * F + mu]
                         + (gated_ ? effect_gate_add_[std::size_t(tj_arr[p]) * F + mu] * gate_[std::size_t(j_idx[p]) * F + mu] : 0.0));
                  sig8_loc[p] = mask[p] * c0 * sig;
                }
                for (int p = cnt; p < 8; ++p) sig8_loc[p] = 0.0;
                sig8 = sig8_loc;
              }

              alignas(64) double ga_k[8] = {0,0,0,0,0,0,0,0};
              for (int a = 0; a < rank; ++a) {
                const int idx = (l * stride + k) * rank + a;
                const double* __restrict cp = mv_ptr + idx * 8;
                double* __restrict vp = v8[a];
                if (Reverse) {
                  const double* __restrict dcp = md_ptr + idx * 8;
                  double* __restrict dp = d8[a];
                  const double* __restrict asp = aseed8[a];
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) {
                    vp[p] += sig8[p] * cp[p];
                    dp[p] += sig8[p] * dcp[p];
                    ga_k[p] += asp[p] * cp[p];
                  }
                } else {
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) vp[p] += sig8[p] * cp[p];
                }
              }
              if (Reverse) {
                if (use_ga_blk) {
                  double* __restrict gap = ga_blk[mu];
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) gap[p] = ga_k[p];
                } else {
                  const double c0 = ci_row[mu];
                  for (int p = 0; p < cnt; ++p) {
                    if (r[p] < rc) {
                      const auto k=std::size_t(j_idx[p])*F+mu;
                      const double seed=(c0*effect_gate_add_[std::size_t(tj_arr[p])*F+mu])*ga_k[p];
                      ga_dst[k]+=seed;
                      if(Tally) {
                        site->gate[0][k]+=edx[e0+p]*seed;
                        site->gate[1][k]+=edy[e0+p]*seed;
                        site->gate[2][k]+=edz[e0+p]*seed;
                      }
                    }
                  }
                }
              }
            }

            for (int a = 0; a < rank; ++a) {
              const int offset = rank * (H - (l + 1) * (l + 1)) + (rank - 1 - a) * n_m;
              const double* __restrict vp = v8[a];
              if (Reverse) {
                const double* __restrict asp = aseed8[a];
                const double* __restrict dp = d8[a];
                #pragma omp simd
                for (int p = 0; p < 8; ++p) dE_dr8[p] += asp[p] * dp[p];
                if (l > 0) {
                  if (a == 0) {
                    for (int jm = 0; jm < n_m; ++jm) {
                      const double rval = row[offset + jm];
                      double* __restrict ya = y_adj8[h0 + jm];
                      #pragma omp simd
                      for (int p = 0; p < 8; ++p) ya[p] = rval * vp[p];
                    }
                  } else {
                    for (int jm = 0; jm < n_m; ++jm) {
                      const double rval = row[offset + jm];
                      double* __restrict ya = y_adj8[h0 + jm];
                      #pragma omp simd
                      for (int p = 0; p < 8; ++p) ya[p] += rval * vp[p];
                    }
                  }
                }
              } else {
                for (int jm = 0; jm < n_m; ++jm) {
                  double* __restrict ml = m_loc8[offset + jm];
                  const double* __restrict yp = y8[h0 + jm];
                  #pragma omp simd
                  for (int p = 0; p < 8; ++p) ml[p] += vp[p] * yp[p];
                }
              }
            }
          }
        }
        if (use_ga_blk) {
          const double* gadd_rows[8];
          double* gd_rows[8];
          unsigned char act[8];
          const double* __restrict gadd_base = effect_gate_add_.data();
          for (int p = 0; p < cnt; ++p) {
            act[p] = (r[p] < rc) ? 1 : 0;
            gadd_rows[p] = gadd_base + std::size_t(tj_arr[p]) * F;
            gd_rows[p] = ga_dst + std::size_t(j_idx[p]) * F;
            if (act[p]) { fast_ops::prefetch_t0(gd_rows[p]); fast_ops::prefetch_t0(gadd_rows[p]); }
          }
          for (int p = cnt; p < 8; ++p) { act[p] = 0; gadd_rows[p] = gadd_rows[0]; gd_rows[p] = gd_rows[0]; }
          fast_ops::transpose_Nx8_fma_scatter(ga_blk, ci_row, gadd_rows, gd_rows, act, cnt, F);
          if(Tally)site->packed(e0,cnt,F,j_idx,act,edx,edy,edz,ga_blk,ci_row,gadd_rows);
        }
      }

      if (Reverse) {
        alignas(64) double gx8[8], gy8[8], gz8[8];
        fast_ops::blocked_sh_reverse_lane8(m.lmax, ux, uy, uz, inv_r, dE_dr8, y8, y_adj8, gx8, gy8, gz8);
        for (int p = 0; p < cnt; ++p) {
          if (r[p] >= rc) continue;
          const int ek = e0 + p;
          const int j = j_idx[p];
          const double gx = gx8[p], gy = gy8[p], gz = gz8[p];
          fix += gx; fiy += gy; fiz += gz;
          f_dst[j][0] -= gx;
          f_dst[j][1] -= gy;
          f_dst[j][2] -= gz;
          const double d0 = edx[ek], d1 = edy[ek], d2 = edz[ek];
          if(Tally)site->endpoint(j,d0,d1,d2,gx,gy,gz);
          vir0 -= d0 * gx; vir1 -= d1 * gy; vir2 -= d2 * gz;
          vir3 -= d0 * gy; vir4 -= d0 * gz; vir5 -= d1 * gz;
        }
      }
    }

    if (Reverse) {
      f_dst[i][0] += fix;
      f_dst[i][1] += fiy;
      f_dst[i][2] += fiz;
    } else {
      const int n_out = rank * H;
      for (int b = 0; b < n_out; ++b) {
        const double* __restrict ml = m_loc8[b];
        row[b] = (ml[0] + ml[1] + ml[2] + ml[3]) + (ml[4] + ml[5] + ml[6] + ml[7]);
      }
    }
  }
  if (Reverse && vir_out) {
    vir_out[0] = vir0; vir_out[1] = vir1; vir_out[2] = vir2;
    vir_out[3] = vir3; vir_out[4] = vir4; vir_out[5] = vir5;
  }
  if (hits_out) *hits_out = th_hits;
}

template<bool Gate, bool Reverse>
void Kernel::mix_edges_fast() {
  const int L = model_.lmax + 1, F = model_.radial_funcs;
  auto& array = Gate ? (Reverse ? gate_moment_adj_ : gate_moments_)
                     : (Reverse ? outer_adj_ : outer_moments_);
  const int tot_w = blocked_mix_->total_rows(Gate);
  const int w0 = blocked_mix_->rows(Gate, 0);
  const int w1 = (L > 1) ? blocked_mix_->rows(Gate, 1) : 0;

  const bool use_omp = (n_threads_ > 1 && owned_ >= 16);
  const std::size_t per_th_mv = (static_cast<std::size_t>(tot_w) * 8 + 15) & ~std::size_t(7);
  const std::size_t need_mv = per_th_mv * static_cast<std::size_t>(use_omp ? n_threads_ : 1) + 8;
  if (mix_mv8_scratch_.size() < need_mv) mix_mv8_scratch_.resize(need_mv);
  if (mix_md8_scratch_.size() < need_mv) mix_md8_scratch_.resize(need_mv);
  const std::size_t need_tmp = static_cast<std::size_t>(std::max(tot_w, std::max(w0, w1)));
  if (mix_tmp_v_.size() < need_tmp) mix_tmp_v_.resize(need_tmp);
  if (mix_tmp_d_.size() < need_tmp) mix_tmp_d_.resize(need_tmp);
  double* mv8_all = aligned64_base(mix_mv8_scratch_);
  double* md8_all = aligned64_base(mix_md8_scratch_);
  double* array_ptr = array.data();

  const bool emit_ga = (Reverse && !Gate);
  unsigned long long total_hits = 0;

  if (use_omp) {
    const int nown = owned_;
    const int nall = all_;
    const int nthr = n_threads_;
    if (Reverse) {
      const std::size_t f_need = static_cast<std::size_t>(nthr) * static_cast<std::size_t>(nall);
      if (omp_force_buf_.size() < f_need) omp_force_buf_.resize(f_need + (f_need >> 2) + 256);
      if (emit_ga) {
        const std::size_t g_need = f_need * static_cast<std::size_t>(F);
        if (omp_gate_adj_buf_.size() < g_need) omp_gate_adj_buf_.resize(g_need + (g_need >> 2) + 1024);
      }
      if (omp_virial_buf_.size() < static_cast<std::size_t>(nthr) * 6)
        omp_virial_buf_.resize(static_cast<std::size_t>(nthr) * 6);
    }
    std::array<double, 3>* force_buf_all = Reverse ? omp_force_buf_.data() : nullptr;
    double* ga_buf_all = emit_ga ? omp_gate_adj_buf_.data() : nullptr;
    double* vir_buf_all = Reverse ? omp_virial_buf_.data() : nullptr;
    std::array<double, 3>* res_force = partial_.force.data();
    double* ga_out = gate_adj_.data();
    int active_nt = 1;

    #pragma omp parallel num_threads(nthr)
    {
      const int tid = sus2_omp_tid();
      const int nt = sus2_omp_nt();
      if (tid == 0) active_nt = nt;
      double* mv8_stk = mv8_all + static_cast<std::size_t>(tid) * per_th_mv;
      double* md8_stk = md8_all + static_cast<std::size_t>(tid) * per_th_mv;
      std::array<double, 3>* f_dst = Reverse ? (force_buf_all + static_cast<std::size_t>(tid) * nall) : nullptr;
      double* ga_dst = emit_ga ? (ga_buf_all + static_cast<std::size_t>(tid) * nall * F) : nullptr;
      double* vp = Reverse ? (vir_buf_all + static_cast<std::size_t>(tid) * 6) : nullptr;
      if (Reverse) {
        std::memset(f_dst, 0, static_cast<std::size_t>(nall) * sizeof(std::array<double, 3>));
        if (emit_ga) std::memset(ga_dst, 0, static_cast<std::size_t>(nall) * F * sizeof(double));
        for (int q = 0; q < 6; ++q) vp[q] = 0.0;
      }

      const int i0 = (nown * tid) / nt;
      const int i1 = (nown * (tid + 1)) / nt;
      unsigned long long th_hits = 0;
      if (i0 < i1) {
        if(Reverse && tally_)mix_edges_range<Gate, Reverse,true>(i0, i1, array_ptr, mv8_stk, md8_stk, f_dst, ga_dst, vp, &th_hits);
        else mix_edges_range<Gate, Reverse,false>(i0, i1, array_ptr, mv8_stk, md8_stk, f_dst, ga_dst, vp, &th_hits);
      }
      if (th_hits) {
        #pragma omp atomic
        total_hits += th_hits;
      }
      if (Reverse) {
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (int j = 0; j < nall; ++j) {
          double fx = res_force[j][0], fy = res_force[j][1], fz = res_force[j][2];
          for (int t = 0; t < nt; ++t) {
            const auto& ft = force_buf_all[static_cast<std::size_t>(t) * nall + j];
            fx += ft[0]; fy += ft[1]; fz += ft[2];
          }
          res_force[j][0] = fx; res_force[j][1] = fy; res_force[j][2] = fz;
          if (emit_ga) {
            double* gd = ga_out + static_cast<std::size_t>(j) * F;
            for (int t = 0; t < nt; ++t) {
              const double* gs = ga_buf_all + (static_cast<std::size_t>(t) * nall + j) * F;
              #pragma omp simd
              for (int mu = 0; mu < F; ++mu) gd[mu] += gs[mu];
            }
          }
        }
      }
    }
    if (Reverse) {
      for (int t = 0; t < active_nt; ++t) {
        const double* vp = vir_buf_all + static_cast<std::size_t>(t) * 6;
        for (int q = 0; q < 6; ++q) partial_.virial[q] += vp[q];
      }
    }
  } else {
    double vir[6] = {0, 0, 0, 0, 0, 0};
    if(Reverse && tally_)mix_edges_range<Gate, Reverse,true>(0, owned_, array_ptr, mv8_all, md8_all,
                                   Reverse ? partial_.force.data() : nullptr,
                                   emit_ga ? gate_adj_.data() : nullptr,
                                   Reverse ? vir : nullptr, &total_hits);
    else mix_edges_range<Gate, Reverse,false>(0, owned_, array_ptr, mv8_all, md8_all,
                                   Reverse ? partial_.force.data() : nullptr,
                                   emit_ga ? gate_adj_.data() : nullptr,
                                   Reverse ? vir : nullptr, &total_hits);
    if (Reverse) {
      for (int q = 0; q < 6; ++q) partial_.virial[q] += vir[q];
    }
  }
  if (total_hits) blocked_mix_->add_shared_hits(total_hits);
}

// The readout and product graph are center-local. Source gate adjoints
// still accumulate in global edge order before reverse communication.
void Kernel::mix_outer_windowed(int stride,double* descriptors) {
 // Each window covers its entire group. No table fallback or
 // uncached radial evaluation needs temporary rows on this route.
 if(outer_site_dot_.size()<std::size_t(owned_))outer_site_dot_.resize(owned_);
 const int span=site_?0:outer_graph_max_m_-outer_graph_min_m_+1;
 std::vector<double> heap(span>2048 ? std::size_t(span)*16+8 : 0);
 double* work=heap.empty() ? nullptr : aligned64_base(heap);
 using Clock=std::chrono::steady_clock;
 Clock::time_point stamp;
 const auto stage=[&](int ix){
  if(profile_enabled_){
   const auto now=Clock::now();
   outer_profile_[ix]+=std::chrono::duration<double>(now-stamp).count();
   stamp=now;
  }
 };
 if(profile_enabled_)stamp=Clock::now();
 for(int i=0;i<owned_;i+=8){
  const int stop=std::min(i+8,owned_);
  std::fill_n(step_mix_outer_blk_rdy_.begin()+step_mix_prefix_,step_mix_window_,0);
  unsigned long long hits=0;
  mix_edges_range<false,false,false>(i,stop,outer_moments_.data(),nullptr,nullptr,
                               nullptr,nullptr,nullptr,&hits);
  if(hits)blocked_mix_->add_shared_hits(hits);
  stage(1);
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
  if(site_){
    if(descriptors)descriptor_rows(i,stop,descriptors);
    else outer_rows(i,stop);
  }else
#endif
  graph_batch8_outer_fwd_rev_range(i/8,i/8+1,stride,owned_,work,descriptors);
  if(descriptors)continue;
  stage(2);
  double vir[6]={};
  if(tally_)mix_edges_range<false,true,true>(i,stop,outer_adj_.data(),nullptr,nullptr,partial_.force.data(),
                              gate_adj_.data(),vir,nullptr);
  else mix_edges_range<false,true,false>(i,stop,outer_adj_.data(),nullptr,nullptr,partial_.force.data(),
                              gate_adj_.data(),vir,nullptr);
  for(int q=0;q<6;++q)partial_.virial[q]+=vir[q];
  stage(4);
 }
}
