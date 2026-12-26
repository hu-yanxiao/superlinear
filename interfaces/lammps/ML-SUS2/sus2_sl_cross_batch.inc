// Four independent image pairs per arithmetic operation. The portable
// path also uses plain doubles. AVX loads do not require aligned storage.
// The scalar CoupledChannels contraction defines the lambda ordering,
// exchange phases and the triangular channel blocks for both paths.
namespace cross_tile {
struct Lane {
  double v[4];
  Lane& operator+=(const Lane& b) {
    for(int p=0;p<4;++p)v[p]+=b.v[p];
    return *this;
  }
};
inline Lane operator+(Lane a,const Lane& b){return a+=b;}
inline Lane operator-(Lane a,const Lane& b){
  for(int p=0;p<4;++p)a.v[p]-=b.v[p];
  return a;
}
inline Lane operator*(Lane a,const Lane& b){
  for(int p=0;p<4;++p)a.v[p]*=b.v[p];
  return a;
}
inline Lane operator*(double x,Lane b){
  for(int p=0;p<4;++p)b.v[p]*=x;
  return b;
}

struct Image {
  const double *y,*center,*source;
  double *saved,*other,*dc,*ds;
};

// Batched version of sus2_azimuth::BondFrame. Keep the scalar chart
// choice (including the pole and exact ties) and generator tables.
struct Frame {
  Lane ex[3],ey[3],r[25][9];
  explicit Frame(const Image* edge) {
    for(int p=0;p<4;++p) {
      const sus2_azimuth::BondFrame axis(edge[p].y);
      for(int d=0;d<3;++d){ex[d].v[p]=axis.ex[d];ey[d].v[p]=axis.ey[d];}
    }
  }
  template<int J>
  void degree(const Image* edge) {
    constexpr int k=J*(J+1),n=2*J+1;
    const double scale=4.*std::acos(-1.)/n;
    for(int p=0;p<4;++p)for(int t=0;t<n;++t)r[k][t].v[p]=scale*edge[p].y[J*J+t];
    const auto& terms=sus2_azimuth::table(J);
    double previous=0.;
    for(int m=1;m<=J;++m) {
      const double a=.5*std::sqrt(double((J+m)*(J-m+1))*(m==1?2.:1.))/J;
      Lane* c=r[k+m],*s=r[k-m];
#if defined(__AVX__)
      const auto prev=_mm256_set1_pd(previous);
      for(int t=0;t<n;++t) {
        const auto cx=m>1?_mm256_mul_pd(prev,_mm256_loadu_pd(r[k+m-2][t].v)):_mm256_setzero_pd();
        const auto sx=m>2?_mm256_mul_pd(prev,_mm256_loadu_pd(r[k-m+2][t].v)):_mm256_setzero_pd();
        _mm256_storeu_pd(c[t].v,cx);
        _mm256_storeu_pd(s[t].v,sx);
      }
      for(int t=0;t<terms.count;++t) {
        const auto& q=terms.terms[t];
        const auto wc=_mm256_mul_pd(_mm256_set1_pd(q.weight),_mm256_loadu_pd(ey[q.axis].v));
        const auto ws=m==1?_mm256_mul_pd(_mm256_set1_pd(-q.weight),_mm256_loadu_pd(ex[q.axis].v)):wc;
        const auto cx=_mm256_mul_pd(wc,_mm256_loadu_pd(r[k+m-1][q.to].v));
        const auto sx=_mm256_mul_pd(ws,_mm256_loadu_pd(r[k-m+1][q.to].v));
        _mm256_storeu_pd(c[q.from].v,_mm256_add_pd(_mm256_loadu_pd(c[q.from].v),cx));
        _mm256_storeu_pd(s[q.from].v,_mm256_add_pd(_mm256_loadu_pd(s[q.from].v),sx));
      }
      const auto inv=_mm256_set1_pd(1./a);
      for(int t=0;t<n;++t) {
        _mm256_storeu_pd(c[t].v,_mm256_mul_pd(inv,_mm256_loadu_pd(c[t].v)));
        _mm256_storeu_pd(s[t].v,_mm256_mul_pd(inv,_mm256_loadu_pd(s[t].v)));
      }
#else
      for(int t=0;t<n;++t) {
        c[t]=m>1 ? previous*r[k+m-2][t] : Lane{};
        s[t]=m>2 ? previous*r[k-m+2][t] : Lane{};
      }
      for(int t=0;t<terms.count;++t) {
        const auto& q=terms.terms[t];
        c[q.from]+=q.weight*ey[q.axis]*r[k+m-1][q.to];
        s[q.from]+=(m==1?-q.weight*ex[q.axis]:q.weight*ey[q.axis])*r[k-m+1][q.to];
      }
      for(int t=0;t<n;++t){c[t]=(1./a)*c[t];s[t]=(1./a)*s[t];}
#endif
      previous=a;
    }
  }
#if defined(__AVX__)
  // Columns of the same rotation are shared by the two endpoints.
  // Preserve the scalar reduction order along the harmonic dimension.
  template<int J,bool Transpose>
#if defined(__INTEL_COMPILER)
  __attribute__((noinline))
#endif
  void apply(const Lane* a,const Lane* b,Lane* dst_a,Lane* dst_b) const {
    constexpr int n=2*J+1;
    for(int row=0;row<n;++row) {
      __m256d u=_mm256_setzero_pd(),v=_mm256_setzero_pd();
      for(int col=0;col<n;++col) {
        const auto& entry=Transpose ? r[J*J+col][row] : r[J*J+row][col];
        const __m256d w=_mm256_loadu_pd(entry.v);
        u=_mm256_add_pd(u,_mm256_mul_pd(w,_mm256_loadu_pd(a[col].v)));
        v=_mm256_add_pd(v,_mm256_mul_pd(w,_mm256_loadu_pd(b[col].v)));
      }
      _mm256_storeu_pd(dst_a[row].v,u);
      _mm256_storeu_pd(dst_b[row].v,v);
    }
  }
#endif
  template<int J>
  void rotate(const Image* edge,int off,Lane* u,Lane* v) const {
    constexpr int n=2*J+1;
    Lane a[n],b[n];
    for(int p=0;p<4;++p)for(int t=0;t<n;++t) {
      a[t].v[p]=edge[p].center[off+t];
      b[t].v[p]=edge[p].source[off+t];
    }
#if defined(__AVX__)
    apply<J,false>(a,b,u+J*J,v+J*J);
#else
    for(int m=J*J;m<(J+1)*(J+1);++m) {
      Lane x{},y{};
      for(int t=0;t<n;++t){x+=r[m][t]*a[t];y+=r[m][t]*b[t];}
      u[m]=x;v[m]=y;
    }
#endif
  }
  template<int J>
  void back(const Image* edge,int count,int off,const Lane* u,const Lane* v,
            const Lane* du,const Lane* dv,Lane* torque) const {
    constexpr int k=J*(J+1),n=2*J+1;
#if defined(__AVX__)
    Lane a[n],b[n];
    apply<J,true>(du+J*J,dv+J*J,a,b);
#else
    Lane a[n]{},b[n]{};
    for(int m=k-J;m<=k+J;++m)for(int t=0;t<n;++t) {
      a[t]+=du[m]*r[m][t];b[t]+=dv[m]*r[m][t];
    }
#endif
    // Multiple lanes may refer to the same atom, also dc==ds for a
    // periodic self image. Scatter in lane order after the local sum.
    for(int p=0;p<count;++p)for(int t=0;t<n;++t) {
      edge[p].dc[off+t]+=a[t].v[p];
      edge[p].ds[off+t]+=b[t].v[p];
    }
    const auto pair=[&](int m,int h){
      return (u[k+m]*du[k+h]-u[k+h]*du[k+m])+(v[k+m]*dv[k+h]-v[k+h]*dv[k+m]);
    };
    Lane tx=-std::sqrt(.5*J*(J+1))*pair(-1,0);
    Lane ty= std::sqrt(.5*J*(J+1))*pair( 1,0);
    for(int m=1;m<J;++m) {
      const double w=.5*std::sqrt(double((J-m)*(J+m+1)));
      tx+=w*(pair(m+1,-m)-pair(-m-1,m));
      ty+=w*(pair(m+1,m)+pair(-m-1,-m));
    }
    torque[0]+=tx;torque[1]+=ty;
  }
};

// One scratch block per forward/reverse sweep, independent of the
// number of atoms. CoupledChannels works directly on the lane values.
struct Scratch : directional_gate::CoupledChannels<Lane> {
  std::vector<Lane> f,recv,send;
  Scratch(const directional_gate::CrossPlan& layout,int width,int nf)
    : directional_gate::CoupledChannels<Lane>("",layout.rank),f(width),recv(nf),send(nf) {
    plan=layout;
    i.resize(plan.rank);j.resize(plan.rank);di.resize(plan.rank);dj.resize(plan.rank);
  }
  template<int J,bool Back>
  void transform(const Image* edge,int count,int order,Frame& frame,Lane* torque) {
    if(order<J)return;
    if(!Back)frame.degree<J>(edge);
    for(int g=0;g<plan.rank;++g) {
      const int off=plan.rank*((order+1)*(order+1)-(J+1)*(J+1))+(plan.rank-1-g)*(2*J+1);
      if(Back)frame.back<J>(edge,count,off,i[g].data(),j[g].data(),di[g].data(),dj[g].data(),torque);
      else frame.rotate<J>(edge,off,i[g].data(),j[g].data());
    }
  }
  // J=0 leaves only directed axial rows. Their Cartesian derivatives
  // are immediately available in the harmonic cache. No bond frame,
  // opposite-end rotation or transverse torque is needed.
  template<bool Reverse>
  void axial(const Image* edge,int count,int order,int ns,int H,double* rows,
             std::array<double,3>* gradient,double* radial) const {
    const int G=plan.rank,nf=order*G;
    for(int p=0;p<count;++p) {
      const auto& e=edge[p];
      auto* slope=e.saved+ns;
      for(int t=0;t<plan.one;++t) {
        const int j=t/G+1,g=t%G,n=2*j+1;
        const int off=G*((order+1)*(order+1)-(j+1)*(j+1))+(G-1-g)*n;
        const double scale=4.*std::acos(-1.)/n,sign=j%2?-1.:1.;
        auto& a=rows[p*plan.one+t];
        const double w_rev=sign*scale;
        if(Reverse) {
          const double b=e.other?e.other[t]:0.;
          radial[p]-=b*slope[3*nf+t]+a*slope[t];
          for(int q=0;q<n;++q) {
            const int k=j*j+q;
            const double w=w_rev*a;
            e.ds[off+q]+=w*e.y[k];
            if(e.other)e.dc[off+q]+=scale*b*e.y[k];
            const double v=w*e.source[off+q]+scale*b*e.center[off+q];
            for(int d=0;d<3;++d)gradient[p][d]+=v*e.y[H+3*k+d];
          }
        } else {
          double u=0.,v=0.;
          for(int q=0;q<n;++q) {
            const double w=scale*e.y[j*j+q];
            u+=w*e.source[off+q];
            if(e.other)v+=w*e.center[off+q];
          }
          a=sign*u-slope[nf+t];
          if(e.other)slope[2*nf+t]=v-slope[2*nf+t];
        }
      }
    }
  }

  template<bool Reverse>
  void geometry(const Image* edge,int count,int order,int ns,int H,double* rows,
                std::array<double,3>* gradient,double* radial) {
    const int G=plan.rank,nf=order*G,width=static_cast<int>(f.size());
    if(width==plan.one){
      axial<Reverse>(edge,count,order,ns,H,rows,gradient,radial);
      return;
    }
    Lane torque[2]{};
    Frame frame(edge);
    transform<1,false>(edge,count,order,frame,torque);
    transform<2,false>(edge,count,order,frame,torque);
    transform<3,false>(edge,count,order,frame,torque);
    transform<4,false>(edge,count,order,frame,torque);
    if(Reverse) {
      for(int g=0;g<G;++g){di[g].fill(Lane{});dj[g].fill(Lane{});}
      for(int t=0;t<width;++t)for(int p=0;p<4;++p)f[t].v[p]=rows[(p<count?p:0)*width+t];
    }
    for(int l=1;l<=order;++l)for(int g=0;g<G;++g) {
      const int t=(l-1)*G+g,k=l*(l+1);
      for(int p=0;p<4;++p) {
        double* polar=edge[p].saved+ns+nf;
        // Forward starts with both ordered self curves in the axial
        // slots. Reverse reads the strict, already-subtracted values.
        if(!Reverse && p<count) {
          polar[t]=(l%2?-j[g][k].v[p]:j[g][k].v[p])-polar[t];
          polar[t+nf]=i[g][k].v[p]-polar[t+nf];
        }
        send[t].v[p]=polar[t];recv[t].v[p]=polar[t+nf];
        if(t<plan.one) {
          if(Reverse) {
            dj[g][k].v[p]=f[t].v[p];
            if(edge[p].other)di[g][k].v[p]=edge[p].other[t];
          } else f[t].v[p]=polar[t];
        }
      }
    }
    couple<Reverse>(recv.data(),send.data(),f.data());
    if(!Reverse) {
      for(int t=0;t<width;++t)for(int p=0;p<count;++p)rows[p*width+t]=f[t].v[p];
      return;
    }
    for(int g=0;g<G;++g)for(int l=1;l<=order;++l) {
      const int t=(l-1)*G+g,k=l*(l+1);
      for(int p=0;p<count;++p) {
        const double* slope=edge[p].saved+ns;
        radial[p]-=di[g][k].v[p]*slope[3*nf+t]+dj[g][k].v[p]*slope[t];
      }
      if(l%2)dj[g][k]=-1.*dj[g][k];
    }
    transform<1,true>(edge,count,order,frame,torque);
    transform<2,true>(edge,count,order,frame,torque);
    transform<3,true>(edge,count,order,frame,torque);
    transform<4,true>(edge,count,order,frame,torque);
    for(int p=0;p<count;++p) {
      const sus2_azimuth::BondFrame axis(edge[p].y);
      const double seed[]={torque[0].v[p],torque[1].v[p]};
      axis.pull_axis(seed,edge[p].y+H,gradient[p]);
    }
  }
};
} // namespace cross_tile

// A row holds the coupled features of one orientation per local image
// pair, or of one independent edge. Paired rows exclude the short,
// one-sided part. On the pullback only the common columns see the sum
// of both seeds. The edge cache is reused from projection to pullback.
template<bool Reverse>
void Kernel::batch_cross_signals(const Edge* edges,std::size_t end,int tile) {
  const int width=static_cast<int>(dir_features_.size()),ns=static_cast<int>(dir_signal_.size());
  const int one=channel_response_->plan.one,nf=dir_lmax_*gate_rank_;
  const int H=(model_.lmax+1)*(model_.lmax+1);
  const auto tail=mix_cache_stride_-ns-nf-dir_polar_.size();
  auto* x=projection_batch_.data();
  auto* y=x+tile*width;
  const auto record=[&](std::size_t ei){return mix_edge_cache_.data()+ei*mix_cache_stride_;};
#if defined(SUS2_SL_MKL_ILP64) || defined(SUS2_SL_CBLAS)
  const auto* simd=std::getenv("SUS2_SL_CROSS_SIMD");
  if(simd && std::strcmp(simd,"0") && std::strcmp(simd,"1"))
    throw std::runtime_error("SUS2_SL_CROSS_SIMD must be 0 or 1");
  std::unique_ptr<cross_tile::Scratch> work;
  std::vector<double> direct;
  // The usual dense tile already bounds width+ns. Limit the additional
  // working set to 1 MiB too, with the old scalar path on allocation failure.
  const std::size_t packed=4u*(width+2*std::size_t(nf)+100u*std::size_t(gate_rank_));
  const std::size_t extra=2u*tile*(one+ns);
  if((!simd || *simd=='1') && packed+extra<=1024u*1024u/sizeof(double)) {
    try {
      direct.resize(extra);
      work.reset(new cross_tile::Scratch(channel_response_->plan,width,nf));
    } catch(const std::bad_alloc&) {}
  }
  if(work) {
    const auto* w=dir_weights_.data();
    const int G=gate_rank_,shell=mix_->rows(true,1);
    const bool opposite=mix_lanes_ && dir_lmax_<=model_.lmax;
    for(std::size_t start=0;start<end;) {
      int n=0,np=0,second[128];
      std::size_t index[128];
      double radius[128];
      cross_tile::Image img[128];
      int need=0,ti[8],tj[8];
      double rs[8],*dest[8];
      while(start<end && n<tile) {
        const auto ei=start++;
        const int partner=ei<dir_partner_.size()?dir_partner_[ei]:0;
        if(partner<0)continue;
        const auto& e=edges[ei];
        const auto& d=e.d;
        const double r=std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
        if(r>=model_.max_dist)continue;
        index[n]=ei;
        radius[n]=r;
        const auto i=std::size_t(e.i)*dir_width_,j=std::size_t(e.j)*dir_width_;
        auto* cache=record(ei);
        auto* other=partner?record(partner-1):nullptr;
        auto* saved=cache+tail;
        img[n]={cache,dir_z_.data()+i,dir_z_.data()+j,saved,other?other+tail:nullptr,
                Reverse?dir_z_adj_.data()+i:nullptr,Reverse?dir_z_adj_.data()+j:nullptr};
        if(other)second[n]=np++;
        if(!Reverse) {
          double* slope=saved+ns,*polar=slope+nf;
          // Past the angular cutoff the ordered self term and its
          // derivative are zero. Still query both endpoint environments.
          if(r>=model_.angular_max_dist)std::fill_n(slope,4*nf,0.);
          else {
            const double* a=cache+4*H+2*G;
            std::copy_n(a,nf,polar+nf);
            std::copy_n(a+shell,nf,slope+3*nf);
            const auto* b=!other && types_[e.i]==types_[e.j] ? a : opposite_inner(&e,other);
            if(b) {
              std::copy_n(b,nf,polar);
              std::copy_n(b+shell,nf,slope);
            } else if(opposite) {
              rs[need]=r;ti[need]=types_[e.j];tj[need]=types_[e.i];dest[need]=slope;
              if(++need==8){
                mix_->opposite_lanes(rs,ti,tj,dest,dir_lmax_,8);
                need=0;
              }
            } else {
              mix_->evaluate(r,types_[e.j],types_[e.i],true,1,true,dir_self_.data(),dir_self_dr_.data());
              std::copy_n(dir_self_.data(),nf,polar);
              std::copy_n(dir_self_dr_.data(),nf,slope);
            }
          }
        }
        ++n;
      }
      if(!Reverse && need){
        for(int p=need;p<8;++p){rs[p]=rs[0];ti[p]=ti[0];tj[p]=tj[0];dest[p]=dest[0];}
        mix_->opposite_lanes(rs,ti,tj,dest,dir_lmax_,need);
      }
      if(!n)continue;
      auto geometry=[&](){
        for(int t=0;t<n;t+=4) {
          const int count=std::min(4,n-t);
          for(int p=count;p<4;++p)img[t+p]=img[t];
          std::array<double,3> gradient[4]{};
          double dr[4]{};
          // Keep each lane distinct until its own displacement is applied.
          if(Reverse && tally_)for(int p=0;p<count;++p)
            img[t+p].ds=tally_->clear_source(dir_width_,p);
          work->geometry<Reverse>(img+t,count,dir_lmax_,ns,H,x+t*width,gradient,dr);
          if(Reverse)for(int p=0;p<count;++p) {
            const auto& e=edges[index[t+p]];
            if(tally_)AtomicVirial::scatter(tally_->direction,e.d,e.j,dir_width_,
                                             img[t+p].ds,dir_z_adj_.data());
            for(int q=0;q<3;++q)gradient[p][q]+=dr[p]*e.d[q]/radius[t+p];
            add_force(partial_,e,gradient[p]);
          }
        }
      };
      if(!Reverse)geometry();
      // When paired, batch both orientations of the short prefix in
      // a separate product. Only the common suffix sees summed seeds.
      const int split=np?one:0;
      auto* dx=direct.data(),*dy=dx+(n+np)*split;
      for(int t=0;t<n;++t) {
        auto* saved=img[t].saved;
        auto* other=img[t].other;
        if(Reverse) {
          if(other)for(int a=0;a<ns;++a)y[t*ns+a]=saved[a]+other[a];
          else std::copy_n(saved,ns,y+t*ns);
        }
        if(!split)continue;
        if(Reverse) {
          std::copy_n(saved,ns,dy+t*ns);
          if(other)std::copy_n(other,ns,dy+(n+second[t])*ns);
        } else {
          std::copy_n(x+t*width,split,dx+t*split);
          if(other)std::copy_n(saved+ns+2*nf,split,dx+(n+second[t])*split);
        }
      }
      auto product=[&](int count,int columns,const double* weights,double* a,int ld,double* b) {
        if(Reverse)cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,count,columns,ns,
                               1.,b,ns,weights,width,0.,a,ld);
        else cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,count,ns,columns,
                         1.,a,ld,weights,width,0.,b,ns);
      };
      if(split)product(n+np,split,w,dx,split,dy);
      if(split<width)product(n,width-split,w+split,x+split,width,y);
      else if(!Reverse)std::fill_n(y,n*ns,0.);
      for(int t=0;t<n;++t) {
        auto* other=img[t].other;
        if(Reverse) {
          if(split) {
            std::copy_n(dx+t*split,split,x+t*width);
            if(other)img[t].other=dx+(n+second[t])*split;
          }
        } else {
          auto* saved=img[t].saved;
          if(!split) {
            std::copy_n(y+t*ns,ns,saved);
            if(other)std::copy_n(y+t*ns,ns,other);
          } else for(int a=0;a<ns;++a) {
            saved[a]=y[t*ns+a]+dy[t*ns+a];
            if(other)other[a]=y[t*ns+a]+dy[(n+second[t])*ns+a];
          }
        }
      }
      if(Reverse)geometry();
    }
    return;
  }
#endif
  for(std::size_t start=0;start<end;) {
    std::size_t indices[128];
    double radius[128],*others[128];
    int n=0;
    while(start<end && n<tile) {
      const auto ei=start++;
      const int partner=ei<dir_partner_.size()?dir_partner_[ei]:0;
      if(partner<0)continue;
      const auto& e=edges[ei];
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
            opposite_inner(&e,other),mirrored,true);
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
        const auto& e=edges[indices[t]];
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
void Kernel::batch_cross_outer(const Edge* edges,std::size_t end,bool projected_signals) {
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
      const Edge& e=edges[index];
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
            opposite_inner(&e,other),other?other+tail:nullptr);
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
      // All active orders are overwritten below. Only the inactive tail
      // of a scalar-only edge needs explicit zero adjoints.
      if(Reverse && orders[t]<L)std::fill(signal+orders[t]*K,signal+F,0.);
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
      // All l>0 amplitudes are resident from the forward projection. Once
      // the bond pullback is done, their slots can hold dE/d(amplitude).
      if(Reverse && transport_ && orders[t]>1){
        const auto* seed=moments.data()+std::size_t(e.i)*model_.moments+outer_begin_;
        const auto* da=transport_->reverse(e.i,e.j,index,cache,cache+H,cache+projected,seed,gradients[t]);
        std::copy_n(da+O,(L-1)*O,cache+projected+O);
      }
#endif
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
        const Edge& e=edges[start+t];
        const auto* cache=record(start+t);
        if(Reverse) {
          const auto* row=moments.data()+std::size_t(e.i)*model_.moments+offset;
          // The same outer adjoint drives both the radial and angular
          // derivatives. Accumulate dY over the channels here, before the
          // matrix product, instead of fetching the moment rows again.
          const auto* saved=cache+projected+l*O;
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
          if(l && transport_){std::copy_n(saved,O,out+t*O);continue;}
#endif
          const auto pull=[&](auto width) {
            constexpr int M=decltype(width)::value;
            double dy[9]={};
            for(int o=0;o<O;++o) {
              const auto* a=row+(O-o-1)*M;
              double dv=0.;
              for(int m=0;m<M;++m) {
                dv+=a[m]*cache[l*l+m];
                dy[m]+=a[m]*saved[o];
              }
              out[t*O+o]=dv;
            }
            for(int m=0;m<M;++m)for(int q=0;q<3;++q)
              gradients[t][q]+=dy[m]*cache[H+3*(l*l+m)+q];
          };
          switch(nm) {
          case 1: pull(std::integral_constant<int,1>{}); break;
          case 3: pull(std::integral_constant<int,3>{}); break;
          case 5: pull(std::integral_constant<int,5>{}); break;
          case 7: pull(std::integral_constant<int,7>{}); break;
          case 9: pull(std::integral_constant<int,9>{}); break;
          default: throw std::runtime_error("Unsupported spherical harmonic width");
          }
        } else {
          const auto fill=[&](auto size) {
            const int nb=decltype(size)::value?decltype(size)::value:B;
            for(int k=0;k<K;++k) {
              const auto* raw=cache+shell+2*k*nb;
              const double a=factor[t*F+l*K+k];
              for(int b=0;b<nb;++b)x[t*W+k*nb+b]=raw[b]*a;
            }
          };
          if(B==8)fill(std::integral_constant<int,8>{});
          else if(B==10)fill(std::integral_constant<int,10>{});
          else fill(std::integral_constant<int,0>{});
        }
      }
      // V = (factor * B) W^T. For the adjoint U = dV W, both the
      // signal derivative and the radial derivative need just one dot.
      dense::apply(n,W,O,mix_->cross_weights(l),x,out,Reverse);
      for(int t=0;t<n;++t) {
        if(l>=orders[t])continue;
        const Edge& e=edges[start+t];
        auto* row=moments.data()+std::size_t(e.i)*model_.moments+offset;
        auto* cache=record(start+t);
        if(!Reverse) {
          auto* saved=cache+projected+l*O;
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
          if(l && transport_){
            std::copy_n(out+t*O,O,saved);
            if(l==L-1)transport_->forward(e.i,e.j,start+t,cache,cache+projected,
                moments.data()+std::size_t(e.i)*model_.moments+outer_begin_);
            continue;
          }
#endif
          for(int o=0;o<O;++o){
            auto* moment=row+(O-o-1)*nm;
            saved[o]=out[t*O+o];
            for(int m=0;m<nm;++m)moment[m]+=saved[o]*cache[l*l+m];
          }
          continue;
        }
        double dr=0.;
        const auto radial=[&](auto size) {
          const int nb=decltype(size)::value?decltype(size)::value:B;
          for(int k=0;k<K;++k) {
            const auto* raw=cache+shell+2*k*nb;
            const auto* u=x+t*W+k*nb;
            double dv=0.,ds=0.;
            for(int b=0;b<nb;++b){dv+=raw[b]*u[b];ds+=raw[b+nb]*u[b];}
            const int a=l*K+k;
            dr+=ds*factor[t*F+a];
            const double g=dv*coupling[t*F+a];
            gate_adj_[std::size_t(e.j)*F+k*L+l]+=g;
            if(tally_)tally_->feature(std::size_t(e.j)*F+k*L+l,e.d,g);
            cache[tail+a]=g;
          }
        };
        if(B==8)radial(std::integral_constant<int,8>{});
        else if(B==10)radial(std::integral_constant<int,10>{});
        else radial(std::integral_constant<int,0>{});
        for(int q=0;q<3;++q)gradients[t][q]+=dr*e.d[q]/radius[t];
      }
    }
    if(Reverse)for(int t=0;t<n;++t) {
      if(!orders[t])continue;
      const auto index=start+t;
      const auto& e=edges[index];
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
