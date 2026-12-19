// Included in sus2_sl_kernel.cpp, in LAMMPS_NS::SUS2SL.
//
// For each energy center i, in the unfolded neighbor graph, the site virial
// at q is -(x_q-x_i) (x) dU_i/dx_q. A path i -> j -> k has displacement
// d_ij+d_jk. The ordinary inner pullback accounts for -d_jk (x) g at k,
// g = (dh_j/dd_jk)^T (dU_i/dh_j). The missing contributions are
// -d_ij (x) g at k and +d_ij (x) g at j. They sum to zero but their heat
// current does not. For each Cartesian component a, seed the *same* inner
// pullback with sum_i d_ij[a] dU_i/dh_j. Its forces are precisely row a of
// this correction. Form the moment on images BEFORE reducing to the owner.
// No second neighbor halo, replicated edge graph or global positions needed.

void Kernel::request_atom_virial(bool enabled,int n,int all) {
  tally_=nullptr;
  if(!enabled)return;
  if(n<0 || all<n)throw std::invalid_argument("SUS2 embedded: invalid virial layout");
  if(!virial_store_)virial_store_.reset(new AtomicVirial);
  const int nt=blocked_ && n>=16 ? n_threads_ : 1;
  virial_store_->reset(all,feature_width_,adaptive_?adaptive_->projection_width():0,dir_width_,nt);
  tally_=virial_store_.get();
}

// Called just after the ordinary finish. Site energies, forces, and the
// global virial are complete. Only adjoint scratch will be reused below.
bool Kernel::start_atom_virial() {
  tally_->reduce();
  bool panel=gated_ && (!blocked_ || sparse_table_) && effect_option("SUS2_SL_CPU_FAST");
#ifdef SUS2_SL_ENABLE_BATCH_BLAS
  if(batch_active_)panel=false;
#endif
  const int L=model_.lmax+1;
  const int width=mix_ ? gate_rank_*L*L : int(basic_mu_.size());
  tally_->plan_panel(owned_,panel ? width : 0);
  tally_=nullptr; // the extra passes do not tally ordinary edge terms
  return gated_;
}

void Kernel::seed_atom_virial(int axis) {
  auto& a=*virial_store_;
  gate_adj_.swap(a.gate[axis]);
  if(adaptive_projected_comm_)adaptive_projected_adj_.swap(a.projected[axis]);
  if(dir_lmax_)dir_z_adj_.swap(a.direction[axis]);
}

template<bool Frozen>
void Kernel::pull_primitive_virial() {
  auto& a=*virial_store_;
  auto& v=v_scratch_;
  auto& d=d_scratch_;
  const auto end=adaptive_pull_lanes_ ? step_fixed_ready_.size()/2 : 0;
  for(std::size_t id=0;id<edges_.size();) {
    if(id+8<=end && edges_[id].i==edges_[id+7].i &&
       pull_adaptive_gate<true>(id,nullptr,partial_)){id+=8;continue;}
    const auto& e=edges_[id++];
    edge_basis<Frozen,true,true>(e,true,v,d);
    prepare_edge_coefficients<true>(e);
    const auto *row=a.panel.data()+std::size_t(e.i)*a.columns;
    AtomicVirial::Gradient g{};
    for(int b:*active_basic_) {
      const auto& c=edge_coeff_scratch_[basic_mu_[b]];
      const double w=c[0]*c[1];
      AtomicVirial::add_gradient(g,row[b],w*d[3*b],w*d[3*b+1],w*d[3*b+2]);
    }
    a.edge_correction(e.i,e.j,g);
  }
}

void Kernel::pull_atom_virial(int axis) {
  auto& a=*virial_store_;
  // Reverse communication has returned the image-correct seeds to owners.
  // Do not include the bias, center-only readouts or the ZBL pair again.
  const auto saved=partial_.virial;
  if(!a.columns) {
    partial_.force.swap(a.force);
    partial_.force.assign(all_,std::array<double,3>{});
  }
  if(blocked_ && !sparse_table_) {
    if(frozen_enabled_)finish_blocked<true,true>();else finish_blocked<false,true>();
  } else {
    if(frozen_enabled_)finish_impl<true,true>();else finish_impl<false,true>();
  }
  if(a.columns) {
    a.save_row(axis,owned_,gate_moment_adj_.data(),model_.moments,mix_ ? gate_begin_ : 0);
    if(axis==2) {
      if(mix_)mix_edges<true,true,false,true>();
      else if(frozen_enabled_)pull_primitive_virial<true>();
      else pull_primitive_virial<false>();
    }
  } else {
    for(int i=0;i<all_;++i)
      for(int q=0;q<3;++q)a.w[i][3*axis+q]+=partial_.force[i][q];
    partial_.force.swap(a.force);
  }
  partial_.virial=saved;
  // Return the ordinary buffers and their capacities to the kernel.
  gate_adj_.swap(a.gate[axis]);
  if(adaptive_projected_comm_)adaptive_projected_adj_.swap(a.projected[axis]);
  if(dir_lmax_)dir_z_adj_.swap(a.direction[axis]);
}

void Kernel::emit_atom_virial(double** v,double** cv) const {
  virial_store_->emit(v,cv);
}
