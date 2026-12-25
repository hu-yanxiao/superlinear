// One CTA per owned site. Role-specific CSR lists give each adjoint a single
// writer, including repeated factors. No ghost traffic or host-side evaluation.
template<bool Reverse>
__global__ void k_site_bilinear(CudaWBN p,std::size_t stride,double* x,
                                double* scratch,bool shared) {
  extern __shared__ double workspace[];
  const int N=p.n, O=c_dm.outer_rank, L=c_dm.L;
  const int i=blockIdx.x, tx=threadIdx.x;
  const std::size_t pitch=4ULL*N+L;
  double* tape=scratch+pitch*i;
  double* u=shared ? workspace : tape;
  double* z=u+N;
  double* db=z+N;
  double* du=db+N;
  double* inv=du+N;
  x+=std::size_t(c_dm.outer_begin)*stride+i;
  // Snapshot before changing the O physical slots into 2O graph slots or
  // compressing the direct and bilinear adjoints back into O physical slots.
  for(int k=tx;k<N;k+=blockDim.x){
    const auto r=p.rows[k];
    if(Reverse){
      z[k]=x[std::size_t(r.z)*stride];
      db[k]=x[std::size_t(r.b)*stride];
      if(shared)u[k]=tape[k];
    }else z[k]=x[std::size_t(r.physical)*stride];
  }
  __syncthreads();
  if(!Reverse){
    if(tx<L){
      double sum=.25;
      const double fac=1./((2*tx+1)*O);
      for(int k=tx*tx*O;k<(tx+1)*(tx+1)*O;++k)sum+=fac*z[k]*z[k];
      inv[tx]=1./sqrt(sum);
      if(shared)tape[4ULL*N+tx]=inv[tx];
    }
    __syncthreads();
    for(int k=tx;k<N;k+=blockDim.x){
      u[k]=z[k]*inv[p.rows[k].l];
      if(shared)tape[k]=u[k];
    }
    __syncthreads();
    for(int k=tx;k<N;k+=blockDim.x){
      const int m=k/O, o=k%O;
      double b=0.;
      for(int t=p.offset[m];t<p.offset[m+1];++t){
        const auto term=p.terms[t];
        b+=(term.c*u[term.a]*u[term.b])*p.weights[term.w+o];
      }
      const auto r=p.rows[k];
      if(p.cross)x[std::size_t(r.z)*stride]=z[k];
      x[std::size_t(r.b)*stride]=p.cross?b:z[k]+b;
    }
  }else{
    for(int k=tx;k<N;k+=blockDim.x){
      double v=0.;
      const int row=c_dm.H+k;
      for(int t=p.offset[row];t<p.offset[row+1];++t){
        const auto term=p.terms[t];
        double seed=0.;
        for(int o=0;o<O;++o)seed+=p.weights[term.w+o]*db[term.b+o];
        v+=term.c*u[term.a]*seed;
      }
      du[k]=v;
    }
    __syncthreads();
    if(tx<L){
      double dot=0.;
      for(int k=tx*tx*O;k<(tx+1)*(tx+1)*O;++k)dot+=du[k]*u[k];
      db[tx]=dot/((2*tx+1)*O);
      if(shared)inv[tx]=tape[4ULL*N+tx];
    }
    __syncthreads();
    for(int k=tx;k<N;k+=blockDim.x){
      const auto r=p.rows[k];
      x[std::size_t(r.physical)*stride]=z[k]+inv[r.l]*(du[k]-u[k]*db[r.l]);
    }
  }
}
