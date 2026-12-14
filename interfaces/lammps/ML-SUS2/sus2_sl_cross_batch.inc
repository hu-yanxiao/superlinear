// A row holds the coupled features of one orientation per local image
// pair, or of one independent edge. Paired rows exclude the short,
// one-sided part. On the pullback only the common columns see the sum
// of both seeds. The edge cache is reused from projection to pullback.
template<bool Reverse>
void Kernel::batch_cross_signals(std::size_t end,int tile) {
  const int width=static_cast<int>(dir_features_.size()),ns=static_cast<int>(dir_signal_.size());
  const int one=channel_response_->plan.one,nf=dir_lmax_*gate_rank_;
  const int H=(model_.lmax+1)*(model_.lmax+1);
  const auto tail=mix_cache_stride_-ns-nf-dir_polar_.size();
  auto* x=projection_batch_.data();
  auto* y=x+tile*width;
  const auto record=[&](std::size_t ei){return mix_edge_cache_.data()+ei*mix_cache_stride_;};
  for(std::size_t start=0;start<end;) {
    std::size_t indices[128];
    double radius[128],*others[128];
    int n=0;
    while(start<end && n<tile) {
      const auto ei=start++;
      const int partner=ei<dir_partner_.size()?dir_partner_[ei]:0;
      if(partner<0)continue;
      const auto& e=edges_[ei];
      const double r=std::sqrt(e.d[0]*e.d[0]+e.d[1]*e.d[1]+e.d[2]*e.d[2]);
      if(r>=model_.max_dist)continue;
      indices[n]=ei;
      radius[n]=r;
      double* cache=record(ei);
      double* saved=cache+tail;
      double* other=partner?record(partner-1):nullptr;
      double* mirrored=other?other+tail:nullptr;
      others[n]=mirrored;
      if(!Reverse) {
        directional_forward(e,r,cache,true,
            r<model_.angular_max_dist?cache+4*H+2*gate_rank_:nullptr,
            other?other+4*H+2*gate_rank_:nullptr,mirrored,true);
        std::copy_n(dir_self_dr_.data(),nf,saved+ns);
        std::copy(dir_polar_.begin(),dir_polar_.end(),saved+ns+nf);
        if(mirrored)std::fill_n(dir_features_.data(),one,0.);
        std::copy_n(dir_features_.data(),width,x+n*width);
      } else {
        if(!mirrored)std::copy_n(saved,ns,y+n*ns);
        else for(int a=0;a<ns;++a)y[n*ns+a]=saved[a]+mirrored[a];
      }
      ++n;
    }
    if(!n)continue;
    dense::apply(n,width,ns,dir_weights_.data(),x,y,Reverse);
    for(int t=0;t<n;++t){
      double* cache=record(indices[t]);
      double* saved=cache+tail;
      double* mirrored=others[t];
      if(!Reverse){
        if(!mirrored)std::copy_n(y+t*ns,ns,saved);
        else for(int a=0;a<ns;++a) {
          const auto* w=dir_weights_.data()+std::size_t(a)*width;
          const double* polar=saved+ns+nf;
          saved[a]=y[t*ns+a]+directional_gate::project_row(w,polar,one);
          mirrored[a]=y[t*ns+a]+directional_gate::project_row(w,polar+nf,one);
        }
      } else {
        const auto& e=edges_[indices[t]];
        std::array<double,3> gradient{};
        if(mirrored)std::copy_n(saved,ns,dir_seed_.data());
        std::copy_n(saved+ns,nf,dir_self_dr_.data());
        std::copy_n(saved+ns+nf,dir_polar_.size(),dir_polar_.data());
        directional_reverse(e,radius[t],cache,cache+H,gradient,mirrored,x+t*width);
        add_force(partial_,e,gradient);
      }
    }
  }
}

// Keep the shared basis B[e,k,n] and the projected (l,o) rows instead of
// storing a value and a slope for every l,k,o on every edge. The inner
// forward pass has already stored Y, dY, the two gate curves and B,dB.
// Edges past this prefix use the independent, scratch-only implementation.
template<bool Reverse>
void Kernel::batch_cross_outer(std::size_t end,bool projected_signals) {
  const int L=model_.lmax+1, H=L*L, K=model_.kmax, B=model_.radial_size;
  const int F=L*K, O=outer_rank_, W=K*B;
  const int nf=dir_lmax_*gate_rank_;
  const std::size_t bank=4*H+2*L*gate_rank_, projected=bank+mix_->cross_basis_width();
  const std::size_t tail=projected+std::size_t(L)*O;
  const auto record=[&](std::size_t ei) {return mix_edge_cache_.data()+ei*mix_cache_stride_;};
  auto& moments=Reverse ? outer_adj_ : outer_moments_;
  const int tile=mix_->cross_tile();
  double *x=mix_->cross_buffer(),*out=x+tile*W,*factor=out+tile*O,*coupling=factor+tile*F;
  for(std::size_t start=0;start<end;start+=tile) {
    const int n=std::min<std::size_t>(tile,end-start);
    std::array<std::array<double,3>,128> gradients{};
    double radius[128];
    int orders[128];
    for(int t=0;t<n;++t) {
      const auto index=start+t;
      const Edge& e=edges_[index];
      const auto& d=e.d;
      const double r=radius[t]=std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
      orders[t]=r>=model_.max_dist ? 0 : (r>=model_.angular_max_dist ? 1 : L);
      if(!orders[t])continue;
      double* cache=record(index);
      double* signal=cache+tail;
      const int partner=index<dir_partner_.size()?dir_partner_[index]:0;
      if(!Reverse && !projected_signals && partner>=0) {
        double* other=partner?record(partner-1):nullptr;
        directional_forward(e,r,cache,true,
            orders[t]>1 ? cache+4*H+2*gate_rank_:nullptr,
            other?other+4*H+2*gate_rank_:nullptr,other?other+tail:nullptr);
        std::copy_n(dir_signal_.data(),F,signal);
        std::copy_n(dir_self_dr_.data(),nf,signal+F);
        std::copy(dir_polar_.begin(),dir_polar_.end(),signal+F+nf);
      }
      prepare_edge_coefficients<false>(e);
      for(int l=0;l<L;++l)for(int k=0;k<K;++k){
        const auto& c=edge_coeff_scratch_[k*L+l];
        const int u=l*K+k;
        factor[t*F+u]=c[0]*(c[3]+c[2]*signal[u]);
        if(Reverse)coupling[t*F+u]=c[0]*c[2];
      }
      if(Reverse)std::fill_n(signal,F,0.);
    }
    for(int l=0;l<L;++l) {
      const int nm=2*l+1;
      const auto offset=outer_begin_+O*(H-(l+1)*(l+1));
      const auto shell=bank+2*std::size_t(W)*mix_->cross_shell(l);
      for(int t=0;t<n;++t) {
        if(l>=orders[t]) {
          if(Reverse)std::fill_n(out+t*O,O,0.);
          else std::fill_n(x+t*W,W,0.);
          continue;
        }
        const Edge& e=edges_[start+t];
        const auto* cache=record(start+t);
        if(Reverse) {
          const auto* row=moments.data()+std::size_t(e.i)*model_.moments+offset;
          for(int o=0;o<O;++o) {
            double a=0.;
            for(int m=0;m<nm;++m)a+=row[(O-o-1)*nm+m]*cache[l*l+m];
            out[t*O+o]=a;
          }
        } else {
          for(int k=0;k<K;++k) {
            const auto* raw=cache+shell+2*k*B;
            const double a=factor[t*F+l*K+k];
            for(int b=0;b<B;++b)x[t*W+k*B+b]=raw[b]*a;
          }
        }
      }
      // V = (factor * B) W^T. For the adjoint U = dV W, both the
      // signal derivative and the radial derivative need just one dot.
      dense::apply(n,W,O,mix_->cross_weights(l),x,out,Reverse);
      for(int t=0;t<n;++t) {
        if(l>=orders[t])continue;
        const Edge& e=edges_[start+t];
        auto* row=moments.data()+std::size_t(e.i)*model_.moments+offset;
        auto* cache=record(start+t);
        auto* saved=cache+projected+l*O;
        for(int o=0;o<O;++o) {
          auto* moment=row+(O-o-1)*nm;
          if(Reverse) {
            for(int m=0;m<nm;++m)for(int q=0;q<3;++q)
              gradients[t][q]+=moment[m]*saved[o]*cache[H+3*(l*l+m)+q];
          } else {
            saved[o]=out[t*O+o];
            for(int m=0;m<nm;++m)moment[m]+=saved[o]*cache[l*l+m];
          }
        }
        if(!Reverse)continue;
        double dr=0.;
        for(int k=0;k<K;++k) {
          const auto* raw=cache+shell+2*k*B;
          const auto* u=x+t*W+k*B;
          double dv=0.,ds=0.;
          for(int b=0;b<B;++b){dv+=raw[b]*u[b];ds+=raw[b+B]*u[b];}
          const int a=l*K+k;
          dr+=ds*factor[t*F+a];
          const double g=dv*coupling[t*F+a];
          gate_adj_[std::size_t(e.j)*F+k*L+l]+=g;
          cache[tail+a]=g;
        }
        for(int q=0;q<3;++q)gradients[t][q]+=dr*e.d[q]/radius[t];
      }
    }
    if(Reverse)for(int t=0;t<n;++t) {
      if(!orders[t])continue;
      const auto index=start+t;
      const auto& e=edges_[index];
      const int partner=index<dir_partner_.size()?dir_partner_[index]:0;
      if(!projected_signals && partner<=0) {
        const auto* cache=record(index);
        const auto* saved=cache+tail;
        std::copy_n(saved,F,dir_seed_.data());
        std::copy_n(saved+F,nf,dir_self_dr_.data());
        std::copy_n(saved+F+nf,dir_polar_.size(),dir_polar_.data());
        directional_reverse(e,radius[t],cache,cache+H,gradients[t],
                            partner?record(-partner-1)+tail:nullptr);
      }
      add_force(partial_,e,gradients[t]);
    }
  }
}
