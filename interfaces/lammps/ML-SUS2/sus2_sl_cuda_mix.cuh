// Extended mix-basis path. One warp streams a center's neighbors. Shared
// workspace is sized by the actual ranks, never by the number of edges.
// Called inside LAMMPS_NS::SUS2SL, after the ordinary CUDA definitions.
namespace {
__host__ __device__ inline int mix_workspace(const DevModel& m,bool gate,bool back,bool include_panel=true) {
  const int rank=gate ? m.gate_rank : m.outer_rank;
  int size=50+rank*m.H+4*m.bank_width;
  if (!gate) {
    if (back) size+=m.mix.outputs;
    if (m.mix.j) {
      size+=m.mix.outputs+225+6+(back?4:2)*25*m.gate_rank
             +(back?4:2)*m.mix.j*m.gate_rank+m.mix.columns;
    }
  }
  if(back && m.mix.gather) {
    size+=rank*m.L;
    if(!gate && !m.mix.adaptive && m.gated) size+=rank*m.F;
  }
  if(include_panel && !gate && m.mix.panel)
    size+=(back?2:1)*(m.F+m.L*m.outer_rank)*m.R+(back?m.L*m.outer_rank:0);
  return (size+3)&~3;
}

// MPI transfers the physical projection and (if required) the positive-rank
// gate primitives in the same buffer. The reverse map is an additive scatter.
template<bool Back>
__global__ void k_mix_communicate(int start,int stop,std::size_t ns,
                                   double* moments,double* gate) {
  const int i=start+blockIdx.x;
  if (i>=stop) return;
  const auto& x=c_dm.mix;
  const int width=x.comm-x.outputs;
  const int base=c_dm.gate_begin+c_dm.gate_rank*(c_dm.H-(x.j+1)*(x.j+1));
  double* row=gate+std::size_t(i)*x.comm+x.outputs;
  for(int a=threadIdx.x;a<width;a+=blockDim.x) {
    double& z=moments[std::size_t(base+a)*ns+i];
    if (Back) z+=row[a]; else row[a]=z;
  }
}

template<bool Back>
__global__ void k_cooperative_project(int start,int stop,std::size_t ns,int lo,int hi,
                                     const int* types,const double* gate_moments,
                                     double* gate,const double* adj,double* dmom) {
  const int i=start+blockIdx.x;
  if(i>=stop) return;
  const auto& x=c_dm.mix;
  const int P=x.outputs;
  const double* w=c_dm.gate_weights_T;
  double* out=gate+std::size_t(i)*x.comm;
  if constexpr(!Back) {
    for(int p=threadIdx.x;p<P;p+=blockDim.x) {
      double v=0.;
      for(int q=0;q<c_dm.Q;++q)
        v+=w[std::size_t(q)*P+p]*gate_moments[std::size_t(c_dm.gate_nodes[q])*ns+i];
      out[p]=x.tanh_activation ? tanh(v) : v;
    }
  } else {
    for(int m=lo+threadIdx.x;m<=hi;m+=blockDim.x) dmom[std::size_t(m)*ns+i]=0.;
    __syncthreads();
    const double* a=adj+std::size_t(i)*x.comm;
    const int lane=threadIdx.x&31;
    for(int q=threadIdx.x/32;q<c_dm.Q;q+=blockDim.x/32) {
      double v=0.;
      for(int p=lane;p<P;p+=32)
        v+=w[std::size_t(q)*P+p]*a[p]*(x.tanh_activation ? 1.-out[p]*out[p] : 1.);
      v=warp_sum(v);
      if(!lane) {
        if(c_dm.gate_readout_enabled)
          v+=(c_dm.species_readout ? 1. : c_dm.species_coeffs[types[i]])*c_dm.gate_readout[q];
        atomicAdd(dmom+std::size_t(c_dm.gate_nodes[q])*ns+i,v);
      }
    }
  }
}

// A tile of 32 neighboring atoms shares 32 rows of the scalar projection.
// The forward product reads moment-major x[q,i] and W[q,p] in the same
// order. For the pullback both inputs are transposed in shared memory.
// A reused scalar node can receive several rows, so add its seeds.
template<bool Back>
__global__ void k_project_tile(int start,int stop,std::size_t stride,const int* type,
    const double* moments,double* gate,const double* adj,double* dmom) {
  constexpr int tile=32,step=8;
  __shared__ double left[tile][step+1],right[tile][step+1];
  const auto& m=c_dm;
  const int P=m.mix.outputs,Q=m.Q;
  const int col=threadIdx.x,row=threadIdx.y;
  const int first=start+blockIdx.y*tile,base=blockIdx.x*tile;
  const int end=Back?P:Q;
  double v[4]={};
  for(int k=0;k<end;k+=step) {
    const int index=Back ? row*4+col/step : col;
    const int kk=Back ? col%step : row;
    const int i=first+index,u=base+index,b=k+kk;
    double a=0.,w=0.;
    if(b<end) {
      if(Back) {
        if(i<stop) {
          const auto h=std::size_t(i)*m.mix.comm+b;
          a=adj[h];
          if(m.mix.tanh_activation)a*=1.-gate[h]*gate[h];
        }
        if(u<Q)w=m.gate_weights_T[std::size_t(u)*P+b];
      } else {
        if(i<stop)a=moments[std::size_t(m.gate_nodes[b])*stride+i];
        if(u<P)w=m.gate_weights_T[std::size_t(b)*P+u];
      }
    }
    left[index][kk]=a;
    right[index][kk]=w;
    __syncthreads();
    #pragma unroll
    for(int t=0;t<step;++t) {
      const double z=Back?left[col][t]:right[col][t];
      #pragma unroll
      for(int j=0;j<4;++j)
        v[j]+=z*(Back?right[row+j*step][t]:left[row+j*step][t]);
    }
    __syncthreads();
  }
  #pragma unroll
  for(int j=0;j<4;++j) {
    const int i=first+(Back?col:row+j*step);
    const int u=base+(Back?row+j*step:col);
    if(i>=stop || u>=(Back?Q:P))continue;
    if(Back) {
      double a=v[j];
      if(m.gate_readout_enabled)
        a+=(m.species_readout ? 1. : m.species_coeffs[type[i]])*m.gate_readout[u];
      atomicAdd(dmom+std::size_t(m.gate_nodes[u])*stride+i,a);
    } else {
      gate[std::size_t(i)*m.mix.comm+u]=m.mix.tanh_activation ? tanh(v[j]) : v[j];
    }
  }
}

template<bool Back>
void project_gate(CudaContext* c,int first,int stop) {
  const auto& m=c->dm;
  if(c->tile_projection && (stop-first>=16 || c->force_tile)) {
    if(Back)product_clear(first,stop,c->N_stride,c->gate_adj_zero_min,c->gate_adj_zero_max,
                          c->d_gate_moment_adj,c->stream);
    const dim3 grid(((Back?m.Q:m.mix.outputs)+31)/32,(stop-first+31)/32);
    k_project_tile<Back><<<grid,dim3(32,8),0,c->stream>>>(first,stop,c->N_stride,c->d_type,
        c->d_gate_moments,c->d_gate,c->d_gate_adj,c->d_gate_moment_adj);
  } else {
    k_cooperative_project<Back><<<stop-first,128,0,c->stream>>>(first,stop,c->N_stride,
        c->gate_adj_zero_min,c->gate_adj_zero_max,c->d_type,c->d_gate_moments,
        c->d_gate,c->d_gate_adj,c->d_gate_moment_adj);
  }
}

// Form x, dx/dr, envelope and envelope slope once per shared k or (l,k). All rows
// read the same bank. An angular cutoff never truncates the l=0 graph.
template<bool Back>
__device__ inline void mix_bank(double r,int ti,int tj,bool inner,double* bank) {
  const auto& m=c_dm;
  const bool separate=inner && m.gate_scal_size;
  const int width=m.bank_width;
  const bool shared=width==m.K;
  for(int mu=threadIdx.x;mu<width;mu+=32) {
    const int k=shared?mu:mu/m.L,l=shared?0:mu%m.L;
    const int block=m.scaling_mode==0 ? 0 : m.scaling_mode==1 ? l : m.scaling_mode==2 ? k : mu;
    const double rc=l ? m.mix.rc_angular : m.rc;
    double slope,shift,cf=0.,cd=0.;
    load_scale_dev(separate?m.gate_scal:m.scal,separate?m.gate_scal_size:m.scal_size,
                   m.C,block,ti,tj,slope,shift);
    const double z=slope*(r-shift)*.5;
    double x,dx;
    if(m.rb_type==1) {
      const double v=1./sqrt(1.+z*z);
      x=z*v; dx=v*v*v;
    } else {
      const double eta=m.rb_type==2 ? sus2_sl_warp::channel_eta(k,m.K) : 0.;
      const auto w=sus2_sl_warp::evaluate<Back?1:0>(z,eta);
      x=w.x; dx=w.first;
    }
    if(r<rc) eval_cutoff_dev(r,rc,m.cutoff_type,m.cutoff_p,cf,cd);
    bank[mu]=x; bank[mu+width]=Back ? .5*dx*slope : 0.;
    bank[mu+2*width]=cf*m.scaling; bank[mu+3*width]=Back ? cd*m.scaling : 0.;
  }
  __syncwarp();
}

struct MixRecurrence {
  double x,dx,b,d,last,prev;
  __device__ MixRecurrence(const double* bank,int mu,int k) {
    const int n=c_dm.bank_width;
    if (n==c_dm.K) mu=k;
    x=bank[mu]; dx=bank[mu+n];
    b=bank[mu+2*n]; d=bank[mu+3*n];
    last=prev=0.;
  }
  template<bool Back>
  __device__ void next(int n) {
    const double a=n==0?1.:2.;
    const double t=a*x*b-last;
    if(Back) {
      const double u=a*(x*d+dx*b)-prev;
      prev=d; d=u;
    }
    last=b; b=t;
  }
};

// Prefetch short runs of adjacent basis orders before the polynomial
// recurrence consumes them. There is no restriction on R or on k, l,
// and the final partial group follows exactly the same recurrence.
template<bool Back>
__device__ __forceinline__ void mix_weighted(MixRecurrence& b,
    const double* w,int pitch,double& v,double& d) {
  int n=0;
  const int R=c_dm.R;
  for(;n<=R-8;n+=8) {
    double c[8];
    #pragma unroll
    for(int a=0;a<8;++a)c[a]=w[(n+a)*pitch];
    #pragma unroll
    for(int a=0;a<8;++a) {
      v+=c[a]*b.b;
      if(Back)d+=c[a]*b.d;
      b.next<Back>(n+a);
    }
  }
  for(;n<R;++n) {
    v+=w[n*pitch]*b.b;
    if(Back)d+=w[n*pitch]*b.d;
    b.next<Back>(n);
  }
}

template<bool Back>
__device__ inline void mix_inner(int l,int g,int ti,int tj,const double* bank,double& v,double& d) {
  const auto& m=c_dm;
  v=d=0.;
  for(int k=0;k<m.K;++k) {
    const int mu=k*m.L+l;
    const double factor=m.effect_gate_type[ti*m.F+mu]*m.effect_gate_type[tj*m.F+mu];
    const int pitch=m.L*m.gate_rank;
    const double* w=m.mix_inner_c+l*m.gate_rank+g+std::size_t(k)*m.R*pitch;
    MixRecurrence b(bank,mu,k);
    double r=0.,dr=0.;
    mix_weighted<Back>(b,w,pitch,r,dr);
    v+=factor*r;
    if(Back) d+=factor*dr;
  }
}

template<bool Back,bool Adaptive>
__device__ inline void mix_outer(int l,int o,int ti,int tj,const double* bank,
                                 const double* message,const double* delta,double seed,
                                 double* dsignal,double* partial,double& v,double& d) {
  const auto& m=c_dm;
  const auto& x=m.mix;
  const int base=(l*(x.shared_o?1:m.outer_rank)+(x.shared_o?0:o))*x.lanes;
  v=d=0.;
  const int count=x.diagonal ? 1 : m.K;
  for(int p=0;p<count;++p) {
    const int k=x.diagonal ? o : p;
    const int mu=k*m.L+l;
    const int pitch=m.L*m.outer_rank;
    const int row=l*m.outer_rank+o;
    const double* w=m.mix_outer_c+std::size_t(p)*m.R*pitch+row;
    const double a=m.effect_outer_type[ti*m.F+mu],b=m.effect_outer_type[tj*m.F+mu];
    const double add=(Adaptive || !m.gated) ? 0. : m.effect_gate_add[tj*m.F+mu];
    const double fac=(Adaptive || !m.gated) ? a*b : a*(b+add*(message[mu]+(delta?delta[l*m.K+k]:0.)));
    MixRecurrence poly(bank,mu,k);
    const int T=x.shared_n?x.lanes:1;
    const std::size_t bias=x.source_species?std::size_t(tj)*count:0;
    double value=0.,slope=0.;
    if constexpr(!Adaptive) {
      mix_weighted<Back>(poly,w,pitch,value,slope);
    } else {
      for(int n=0;n<m.R;++n) {
        double c=w[n*pitch];
        const double* amp=x.amp+((bias+p)*m.R+n)*T*pitch+row;
        for(int t=0;t<T;++t) {
          const int idx=base+(x.shared_n?t:n);
          const double gain=amp[t*pitch];
          c+=gain*(message[idx]+(delta?delta[idx]:0.));
          if(Back) {
            const double z=seed*fac*gain*poly.b;
            // Only shared-o has multiple threads writing a latent.
            if(x.shared_o)atomicAdd(dsignal+idx,z);
            else dsignal[idx]+=z;
          }
        }
        value+=c*poly.b;
        if(Back) slope+=c*poly.d;
        poly.next<Back>(n);
      }
    }
    v+=fac*value;
    if(Back) {
      d+=fac*slope;
      if(m.gated && !Adaptive) {
        const double z=seed*a*add*value;
        if(partial) partial[mu*m.outer_rank+o]=z;
        else atomicAdd(dsignal+mu,z);
      }
    }
  }
}

// Full and shared-o Adaptive. Form a type-weighted [k,n,l] basis once
// per edge. Adjacent lanes then read adjacent (l,o) coefficients for
// each n. The gradient of a signal is reduced across k before writing it.
template<bool Back>
__device__ inline void adaptive_panel(const double* bank,int ti,int tj,
    const double* message,const double* delta,const double* local,const double* y,
    double* seed,double* buf) {
  const auto& m=c_dm;
  const auto& x=m.mix;
  const int K=m.K,L=m.L,O=m.outer_rank,R=m.R,F=m.F,rows=L*O;
  const int bwidth=F*R;
  double* val=buf+(Back?2:1)*bwidth;
  double* adj=Back ? val+2*rows*R : nullptr;
  for(int mu=threadIdx.x;mu<F;mu+=32) {
    const int k=mu/L,l=mu%L;
    const double scale=m.effect_outer_type[ti*F+mu]*m.effect_outer_type[tj*F+mu];
    MixRecurrence poly(bank,mu,k);
    for(int n=0;n<R;++n) {
      const int index=(k*R+n)*L+l;
      buf[index]=scale*poly.b;
      if(Back)buf[index+bwidth]=scale*poly.d;
      poly.next<Back>(n);
    }
  }
  if(Back) for(int q=threadIdx.x;q<rows;q+=32) {
    const int l=q/O,o=q%O;
    const int start=O*(m.H-(l+1)*(l+1))+(O-1-o)*(2*l+1);
    double s=0.;
    for(int h=0;h<=2*l;++h)s+=local[start+h]*y[l*l+h];
    adj[q]=s;
  }
  __syncwarp();
  const std::size_t bias=x.source_species?std::size_t(tj)*K*R*rows:0;
  for(int u=threadIdx.x;u<R*rows;u+=32) {
    const int n=u/rows,q=u%rows,l=q/O;
    const int idx=(x.shared_o?l:q)*R+n;
    const double h=message[idx]+(delta?delta[idx]:0.);
    double v=0.,d=0.,dh=0.;
    for(int k=0;k<K;++k) {
      const int src=(k*R+n)*L+l;
      const int off=k*R*rows+u;
      const double a=x.amp[bias+off],c=m.mix_outer_c[off]+a*h;
      const double b=buf[src];
      v+=c*b;
      if(Back){d+=c*buf[src+bwidth];dh+=a*b;}
    }
    val[u]=v;
    if(Back) {
      val[u+rows*R]=d;
      if(x.shared_o)atomicAdd(seed+idx,adj[q]*dh);
      else seed[idx]=adj[q]*dh;
    }
  }
  __syncwarp();
}

// Rotate both endpoint environments in the same frame. Each lane owns
// one laboratory harmonic, so every ladder step has a single writer.
__device__ inline void mix_frame(const double* y,double* r,double* ex,double* ey) {
  const double c=sqrt(4.*kPi/3.),x=c*y[3],b=c*y[1],z=c*y[2];
  if(!threadIdx.x) {
    if(fabs(x)>=fabs(b)) {
      const double inv=1./sqrt(x*x+z*z);
      ex[0]=z*inv; ex[1]=0.; ex[2]=-x*inv;
    } else {
      const double inv=1./sqrt(b*b+z*z);
      ex[0]=0.; ex[1]=z*inv; ex[2]=-b*inv;
    }
    ey[0]=b*ex[2]-z*ex[1]; ey[1]=z*ex[0]-x*ex[2]; ey[2]=x*ex[1]-b*ex[0];
  }
  const int h=threadIdx.x,j=int(sqrt(double(h))),i=h-j*j,k=j*(j+1);
  if(j>0 && j<=c_dm.mix.j) r[k*9+i]=4.*kPi/(2*j+1)*y[h];
  __syncwarp();
  double previous=0.;
  for(int m=1;m<=c_dm.mix.j;++m) {
    if(j>=m && j<=c_dm.mix.j) {
      const auto& row=c_dm.mix.rot[h];
      const double w=.5*sqrt(double((j+m)*(j-m+1))*(m==1?2.:1.))/j;
      double a=m>1 ? previous*r[(k+m-2)*9+i] : 0.;
      double s=m>2 ? previous*r[(k-m+2)*9+i] : 0.;
      for(int u=0;u<row.count;++u) {
        const int q=row.axis[u],to=row.to[u];
        a+=row.weight[u]*ey[q]*r[(k+m-1)*9+to];
        s+=row.weight[u]*(m==1?-ex[q]:ey[q])*r[(k-m+1)*9+to];
      }
      r[(k+m)*9+i]=a/w;
      r[(k-m)*9+i]=s/w;
      previous=w;
    }
    __syncwarp();
  }
}

__device__ inline int mix_z_offset(int j,int g) {
  const int J=c_dm.mix.j,G=c_dm.gate_rank;
  return G*((J+1)*(J+1)-(j+1)*(j+1))+(G-1-g)*(2*j+1);
}

__device__ inline double mix_product(const CudaPairColumn& c,const double* u,const double* v,
                                      const double* recv,const double* send) {
  const int G=c_dm.gate_rank;
  const int b=(c.h-1)*G+c.b;
  if(!c.j) return send[b];
  const int a=(c.j-1)*G+c.a;
  if(!c.m) return .5*(recv[a]*send[b]+recv[b]*send[a]);
  const int p=c.a*25+c.j*(c.j+1),q=c.b*25+c.h*(c.h+1),m=c.m;
  const double sign=(c.h-c.j)%2?-1.:1.;
  return .5*(u[p-m]*v[q-m]+u[p+m]*v[q+m]+sign*(u[q-m]*v[p-m]+u[q+m]*v[p+m]));
}

__device__ inline void mix_product_adj(const CudaPairColumn& c,double w,const double* u,
                                        const double* v,const double* recv,const double* send,
                                        double* du,double* dv) {
  const int G=c_dm.gate_rank;
  const int b=(c.h-1)*G+c.b,q=c.b*25+c.h*(c.h+1);
  if(!c.j) { atomicAdd(dv+q,w); return; }
  const int a=(c.j-1)*G+c.a,p=c.a*25+c.j*(c.j+1);
  w*=.5;
  if(!c.m) {
    if(p==q) {
      atomicAdd(du+p,2.*w*send[a]); atomicAdd(dv+p,2.*w*recv[a]);
    } else {
      atomicAdd(du+p,w*send[b]); atomicAdd(dv+q,w*recv[a]);
      atomicAdd(du+q,w*send[a]); atomicAdd(dv+p,w*recv[b]);
    }
  } else {
    const double t=(c.h-c.j)%2?-w:w;
    for(int sign=-1;sign<=1;sign+=2) {
      const int r=p+sign*c.m,s=q+sign*c.m;
      if(r==s) {
        atomicAdd(du+r,2.*w*v[r]); atomicAdd(dv+r,2.*w*u[r]);
      } else {
        atomicAdd(du+r,w*v[s]); atomicAdd(dv+s,w*u[r]);
        atomicAdd(du+s,t*v[r]); atomicAdd(dv+r,t*u[s]);
      }
    }
  }
}

struct MixDirection {
  double *rotation,*ex,*ey,*u,*v,*du,*dv,*recv,*send,*dc,*ds,*features;
  __device__ MixDirection(double* buf,bool back) {
    const int G=c_dm.gate_rank,A=c_dm.mix.j*G;
    rotation=buf; ex=rotation+225; ey=ex+3; u=ey+3; v=u+25*G;
    du=v+25*G; dv=back?du+25*G:du;
    recv=back?dv+25*G:du; send=recv+A;
    dc=send+A; ds=back?dc+A:dc;
    features=back?ds+A:dc;
  }
  template<bool Back>
  __device__ void forward(int ti,int tj,double r,const double* y,const double* zi,const double* zj,
                           double* bank,double* delta,double* saved) {
    const auto& x=c_dm.mix;
    const int G=c_dm.gate_rank,J=x.j,H=(J+1)*(J+1)-1;
    mix_frame(y,rotation,ex,ey);
    for(int i=threadIdx.x;i<H*G;i+=32) {
      const int g=i/H,h=1+i%H,l=int(sqrt(double(h))),off=mix_z_offset(l,g);
      double a=0.,b=0.;
      for(int m=0;m<=2*l;++m) {
        const double w=rotation[h*9+m];
        a+=w*zi[off+m]; b+=w*zj[off+m];
      }
      u[25*g+h]=a; v[25*g+h]=b;
      if(Back && !x.endpoints) du[25*g+h]=dv[25*g+h]=0.;
    }
    __syncwarp();
    // The gate pass has already evaluated the current orientation.
    // Reuse it for the exclusion and for the gate pullback. Opposite
    // species keep a distinct bank even for equal geometric distances.
    const int n=c_dm.L*G;
    if(saved) {
      double* opposite=saved+2*n;
      double* prior=opposite+2*J*G;
      if(!Back && ti!=tj) mix_bank<true>(r,tj,ti,true,bank);
      for(int i=threadIdx.x;i<G*J;i+=32) {
        const int j=1+i/G,g=i%G,k=25*g+j*(j+1);
        const double a=saved[i+G],da=saved[n+i+G];
        double b=a,db=da;
        if(ti!=tj) {
          if(Back) {
            b=opposite[i]; db=opposite[J*G+i];
          } else {
            mix_inner<true>(j,g,tj,ti,bank,b,db);
            opposite[i]=b; opposite[J*G+i]=db;
          }
        }
        recv[i]=u[k]-a; send[i]=(j%2?-v[k]:v[k])-b;
        if(Back) { dc[i]=da; ds[i]=db; }
      }
      if(Back) for(int p=threadIdx.x;p<x.outputs;p+=32) delta[p]=prior[p];
      __syncwarp();
      if(Back) return;
    } else {
      // Exclusion is ordered by (center,source). Only identical species
      // make the two scale blocks equal by construction.
      for(int pass=0;pass<(ti==tj?1:2);++pass) {
        const int a=pass?tj:ti,b=pass?ti:tj;
        mix_bank<Back>(r,a,b,true,bank);
        for(int i=threadIdx.x;i<G*J;i+=32) {
          const int j=1+i/G,g=i%G,k=25*g+j*(j+1);
          double value,slope;
          mix_inner<Back>(j,g,a,b,bank,value,slope);
          if(!pass) {
            recv[i]=u[k]-value;
            if(Back) dc[i]=slope;
          }
          if(pass || ti==tj) {
            send[i]=(j%2?-v[k]:v[k])-value;
            if(Back) ds[i]=slope;
          }
        }
        __syncwarp();
      }
    }
    for(int a=threadIdx.x;a<x.columns;a+=32)
      features[a]=mix_product(x.keys[a],u,v,recv,send);
    __syncwarp();
    // Two output tiles consume the same feature vector. Four independent
    // accumulators shorten the dependency chain for large angular bases.
    for(int p=threadIdx.x;p<x.outputs;p+=64) {
      const double* w=x.w+p;
      double s[4]={},t[4]={};
      int a=0;
      for(;a+3<x.columns;a+=4) {
        #pragma unroll
        for(int k=0;k<4;++k) {
          const double f=features[a+k];
          s[k]+=w[std::size_t(a+k)*x.outputs]*f;
          if(p+32<x.outputs)t[k]+=w[std::size_t(a+k)*x.outputs+32]*f;
        }
      }
      for(;a<x.columns;++a) {
        s[0]+=w[std::size_t(a)*x.outputs]*features[a];
        if(p+32<x.outputs)t[0]+=w[std::size_t(a)*x.outputs+32]*features[a];
      }
      delta[p]=(s[0]+s[1])+(s[2]+s[3]);
      if(p+32<x.outputs)delta[p+32]=(t[0]+t[1])+(t[2]+t[3]);
    }
    __syncwarp();
    if(!Back && saved) {
      double* prior=saved+2*n+2*J*G;
      for(int p=threadIdx.x;p<x.outputs;p+=32) prior[p]=delta[p];
      __syncwarp();
    }
  }

  // Torque for a moving axis. The longitudinal rotation cancels exactly
  // between +/-m, so the derivative does not differentiate a chart switch.
  __device__ double skew(int k,int a,int b) const {
    return u[k+a]*du[k+b]-u[k+b]*du[k+a]+v[k+a]*dv[k+b]-v[k+b]*dv[k+a];
  }
  __device__ void reverse(double ir,const double* seed,double* dzi,double* dzj,
                          double& dr,double& gx,double& gy,double& gz) {
    const auto& x=c_dm.mix;
    const int G=c_dm.gate_rank,J=x.j,H=(J+1)*(J+1)-1;
    for(int a=threadIdx.x;a<x.columns;a+=32) {
      const double* w=x.w+std::size_t(x.outputs)*x.columns+a;
      double z[4]={};
      int p=0;
      for(;p+3<x.outputs;p+=4) {
        #pragma unroll
        for(int t=0;t<4;++t)z[t]+=seed[p+t]*w[std::size_t(p+t)*x.columns];
      }
      for(;p<x.outputs;++p)z[0]+=seed[p]*w[std::size_t(p)*x.columns];
      const double s=(z[0]+z[1])+(z[2]+z[3]);
      if(x.endpoints)features[a]=s;
      else mix_product_adj(x.keys[a],s,u,v,recv,send,du,dv);
    }
    __syncwarp();
    // No atomic read/modify/write when multiple columns share a moment.
    if(x.endpoints) {
      for(int k=threadIdx.x;k<G*H;k+=32) {
        const auto row=x.endpoints[k];
        double left=0.,right=row.direct<0 ? 0. : features[row.direct];
        for(int t=row.first;t<row.end;++t) {
          const auto& term=x.pull[t];
          const int h=term.source;
          const double w=.5*features[term.feature];
          left+=term.recv*w*(h<0 ? send[-1-h] : v[h]);
          right+=term.send*w*(h<0 ? recv[-1-h] : u[h]);
        }
        du[row.dest]=left;
        dv[row.dest]=right;
      }
      __syncwarp();
    }
    for(int i=threadIdx.x;i<J*G;i+=32) {
      const int j=i/G+1,g=i%G,k=25*g+j*(j+1);
      dr-=du[k]*dc[i]+dv[k]*ds[i];
      if(j%2) dv[k]=-dv[k];
      double tx=-skew(k,-1,0)*sqrt(.5*j*(j+1)),ty=skew(k,1,0)*sqrt(.5*j*(j+1));
      for(int m=1;m<j;++m) {
        const double w=.5*sqrt(double((j-m)*(j+m+1)));
        tx+=w*(skew(k,m+1,-m)-skew(k,-m-1,m));
        ty+=w*(skew(k,m+1,m)+skew(k,-m-1,-m));
      }
      gx+=ir*(ex[0]*ty-ey[0]*tx);
      gy+=ir*(ex[1]*ty-ey[1]*tx);
      gz+=ir*(ex[2]*ty-ey[2]*tx);
    }
    __syncwarp();
    for(int i=threadIdx.x;i<G*H;i+=32) {
      const int g=i/H,h=1+i%H,j=int(sqrt(double(h))),k=h-j*j;
      double a=0.,b=0.;
      for(int p=j*j;p<(j+1)*(j+1);++p) {
        const double w=rotation[p*9+k];
        a+=w*du[g*25+p]; b+=w*dv[g*25+p];
      }
      const int off=mix_z_offset(j,g)+k;
      atomicAdd(dzi+off,a);
      atomicAdd(dzj+off,b);
    }
    __syncwarp();
  }
};

// The same kernel covers all K and rank loops admitted by the descriptor.
// No per-edge coefficient matrix or per-edge parameter gradient is stored.
template<bool Gate,bool Back,bool Directional,bool Adaptive,bool Panel>
__global__ void k_cooperative_mix(int nlocal,std::size_t ns,const int* type,const int* row,
    const int* end,const int* nbr,const double* rx,const double* ry,const double* rz,
    const double* dist,const double* gate,double* dgate,double* out,const double* dout,
    double* f,double* ev,double* cache,std::size_t cached,std::size_t stride) {
  const int i=blockIdx.x,lane=threadIdx.x;
  if(i>=nlocal) return;
  const auto& m=c_dm;
  const auto& x=m.mix;
  const int rank=Gate?m.gate_rank:m.outer_rank;
  const int begin=Gate?m.gate_begin:m.outer_begin;
  const int width=rank*m.H;
  const int ti=type[i];
  constexpr bool directional=Directional;
  extern __shared__ double work[];
  double *y=work,*dy=y+25,*local=dy+25,*bank=local+width;
  double *seed=bank+4*m.bank_width,*delta=seed+(Back && !Gate ? x.outputs:0);
  const bool gather=Back && x.gather;
  double* radial=gather ? delta+(directional?x.outputs:0) : nullptr;
  double* partial=gather && !Gate && !Adaptive && m.gated ? radial+rank*m.L : nullptr;
  double* angular=directional ? delta+x.outputs+
    (gather?rank*m.L:0)+(partial?rank*m.F:0) : nullptr;
  for(int a=lane;a<width;a+=32) local[a]=Back?dout[std::size_t(begin+a)*ns+i]:0.;
  __syncwarp();
  double fix=0.,fiy=0.,fiz=0.,xx=0.,yy=0.,zz=0.,xy=0.,xz=0.,yz=0.;
  for(int e=row[i];e<end[i];++e) {
    const int j=nbr[e],tj=type[j];
    const double dx=rx[e],dy0=ry[e],dz=rz[e],r=dist[e],ir=1./r;
    const std::size_t ii=std::size_t(i)*x.comm,jj=std::size_t(j)*x.comm;
    if(!lane) eval_real_sh_Lmax_dev(dx*ir,dy0*ir,dz*ir,m.lmax,y);
    if(Back && lane<m.H) dy[lane]=0.;
    if(Back && !Gate) for(int p=lane;p<x.outputs;p+=32) seed[p]=0.;
    __syncwarp();
    double* saved=(directional || Gate) && std::size_t(e)<cached
                     ? cache+std::size_t(e)*stride : nullptr;
    if(directional) {
      MixDirection a(angular,Back);
      a.forward<Back>(ti,tj,r,y,gate+ii+x.outputs,gate+jj+x.outputs,bank,delta,saved);
    }
    if(Gate && saved) {
      if(!Back) mix_bank<true>(r,ti,tj,true,bank);
    } else mix_bank<Back>(r,ti,tj,Gate,bank);
    double* values=nullptr;
    if constexpr (Panel) {
      double* panel=work+mix_workspace(m,false,Back,false);
      adaptive_panel<Back>(bank,ti,tj,gate+jj,directional?delta:nullptr,
                           local,y,seed,panel);
      values=panel+(Back?2:1)*m.F*m.R;
    }
    double dr=0.,tx=0.,ty=0.,tz=0.;
    for(int q=lane;q<rank*m.L;q+=32) {
      const int l=q/rank,a=q%rank,n=2*l+1;
      const int off=rank*(m.H-(l+1)*(l+1))+(rank-1-a)*n;
      double v,d,s=0.;
      if(Back && !Panel) for(int h=0;h<n;++h) s+=local[off+h]*y[l*l+h];
      if constexpr (Panel) {
        v=d=0.;
        const int rows=rank*m.L;
        for(int z=0;z<m.R;++z) {
          v+=values[z*rows+q];
          if(Back)d+=values[(z+m.R)*rows+q];
        }
        if(Back)s=values[2*m.R*rows+q];
      } else if(Gate && saved) {
        if(Back) {
          v=saved[q]; d=saved[q+rank*m.L];
        } else {
          mix_inner<true>(l,a,ti,tj,bank,v,d);
          saved[q]=v; saved[q+rank*m.L]=d;
        }
      } else if(Gate) mix_inner<Back>(l,a,ti,tj,bank,v,d);
      else mix_outer<Back,Adaptive>(l,a,ti,tj,bank,m.gated?gate+jj:nullptr,directional?delta:nullptr,s,seed,partial,v,d);
      if(Back) {
        dr+=s*d;
        if(gather) radial[q]=v;
        else for(int h=0;h<n;++h) atomicAdd(dy+l*l+h,v*local[off+h]);
      } else for(int h=0;h<n;++h) local[off+h]+=v*y[l*l+h];
    }
    __syncwarp();
    if(Back) {
      if(gather && lane<m.H) {
        const int l=int(sqrt(double(lane))),n=2*l+1;
        const int off=rank*(m.H-(l+1)*(l+1))+lane-l*l;
        double s=0.;
        for(int a=0;a<rank;++a) s+=radial[l*rank+a]*local[off+(rank-1-a)*n];
        dy[lane]=s;
      }
      if(!Gate && m.gated) {
        for(int p=lane;p<x.outputs;p+=32) {
          if(partial) {
            double s=0.;
            for(int o=0;o<rank;++o) s+=partial[p*rank+o];
            seed[p]=s;
          }
          atomicAdd(dgate+jj+p,seed[p]);
        }
        __syncwarp();
        if(directional) {
          MixDirection a(angular,true);
          a.reverse(ir,seed,dgate+ii+x.outputs,dgate+jj+x.outputs,dr,tx,ty,tz);
        }
      }
      __syncwarp();
      dr=warp_sum(dr);
      if(directional) {tx=warp_sum(tx); ty=warp_sum(ty); tz=warp_sum(tz);}
      if(!lane) {
        double gx,gy,gz;
        backprop_real_sh_Lmax_dev(dx*ir,dy0*ir,dz*ir,ir,m.lmax,dr,y,dy,gx,gy,gz);
        gx+=tx; gy+=ty; gz+=tz;
        fix+=gx; fiy+=gy; fiz+=gz;
        atomicAdd(f+3*j,-gx); atomicAdd(f+3*j+1,-gy); atomicAdd(f+3*j+2,-gz);
        xx-=dx*gx; yy-=dy0*gy; zz-=dz*gz;
        xy-=dx*gy; xz-=dx*gz; yz-=dy0*gz;
      }
    }
    __syncwarp();
  }
  if(!Back) {
    for(int a=lane;a<width;a+=32) out[std::size_t(begin+a)*ns+i]=local[a];
  } else if(!lane) {
    atomicAdd(f+3*i,fix); atomicAdd(f+3*i+1,fiy); atomicAdd(f+3*i+2,fiz);
    atomicAdd(ev+1,xx); atomicAdd(ev+2,yy); atomicAdd(ev+3,zz);
    atomicAdd(ev+4,xy); atomicAdd(ev+5,xz); atomicAdd(ev+6,yz);
  }
}

template<bool Gate,bool Back,bool Directional,bool Adaptive,bool Panel=false>
void run_cooperative_mix(CudaContext* c,double* out,const double* dout) {
  const std::size_t bytes=sizeof(double)*mix_workspace(c->dm,Gate,Back);
  k_cooperative_mix<Gate,Back,Directional,Adaptive,Panel><<<c->nlocal,32,bytes,c->stream>>>(c->nlocal,c->N_stride,
    c->d_type,c->d_row_ptr,c->d_act_end,c->d_act_j,c->d_act_dx,c->d_act_dy,c->d_act_dz,
    c->d_act_r,c->d_gate,c->d_gate_adj,out,dout,c->d_f,c->d_ev_scalar,
    c->d_mix_step,c->mix_cached,c->mix_stride);
}
template<bool Gate,bool Back>
void launch_cooperative_mix(CudaContext* c,double* out,const double* dout) {
  // Dispatch by mathematical mode. Dimensions remain runtime quantities.
  if constexpr(Gate) run_cooperative_mix<true,Back,false,false>(c,out,dout);
  else if(c->dm.mix.panel) {
    if(c->dm.mix.j)run_cooperative_mix<false,Back,true,true,true>(c,out,dout);
    else run_cooperative_mix<false,Back,false,true,true>(c,out,dout);
  } else if(c->dm.mix.j) {
    if(c->dm.mix.adaptive) run_cooperative_mix<false,Back,true,true>(c,out,dout);
    else run_cooperative_mix<false,Back,true,false>(c,out,dout);
  } else {
    if(c->dm.mix.adaptive) run_cooperative_mix<false,Back,false,true>(c,out,dout);
    else run_cooperative_mix<false,Back,false,false>(c,out,dout);
  }
}
} // anonymous namespace
