// Inside SiteBilinear. Vectorize CG over independent centers. The channel
// projection and its transpose are two GEMMs on the same weight matrix.
// Only one angular path is materialized at a time; the workspace never
// scales with the number of neighbors or the size of the input structure.
 private:
  static constexpr int lanes=8;
  std::vector<double> batch_u_,batch_du_,batch_b_,batch_cg_;
  void configure_batch() {
    const char* flag=std::getenv("SUS2_SL_PYTHON_CG_BATCH");
    if(O<4 || (flag && std::strcmp(flag,"0")==0))return;
    std::size_t largest=0;
    for(const auto& p:blocks)largest=std::max(largest,p.pairs.size()*(2*p.d+1));
    if((largest+3*std::size_t(N))*lanes>(8u<<20)/sizeof(double))return;
    reserve(lanes);
    batch_u_.resize(std::size_t(N)*lanes);
    batch_du_.resize(batch_u_.size());
    batch_b_.resize(batch_u_.size());
    batch_cg_.resize(largest*lanes);
  }
  std::size_t batch_bytes() const {
    return sizeof(double)*(batch_u_.capacity()+batch_du_.capacity()+batch_b_.capacity()+batch_cg_.capacity());
  }

  template<bool Back> void contract_group() {
    double* __restrict adj=batch_du_.data();
    const double* __restrict u=batch_u_.data();
    if(Back)std::fill(batch_du_.begin(),batch_du_.end(),0.);
    else std::fill(batch_b_.begin(),batch_b_.end(),0.);
    for(const auto& p:blocks) {
      const int P=int(p.pairs.size()),cols=(2*p.d+1)*lanes;
      const double* w=weights.data()+p.pairs.front().weight;
      double* __restrict mat=batch_cg_.data();
      double* __restrict out=batch_b_.data()+p.d*p.d*lanes*O;
      if(Back){
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,P,cols,O,1.,w,O,out,O,0.,mat,cols);
      }else std::fill_n(mat,P*cols,0.);
      for(int r=0;r<P;++r){
        const auto& pair=p.pairs[r];
        const int a=pair.a*lanes,b=pair.b*lanes;
        for(const auto& t:p.terms){
          const int i=a+t.a*lanes,j=b+t.b*lanes;
          auto* z=mat+r*cols+t.m*lanes;
          if(!Back){
            for(int k=0;k<lanes;++k)z[k]+=t.c*u[i+k]*u[j+k];
          }else{
            // i==j contributes twice. Separate loops also permit vectorization
            // when the compiler cannot disprove overlap of the adjoint rows.
            for(int k=0;k<lanes;++k)adj[i+k]+=t.c*z[k]*u[j+k];
            for(int k=0;k<lanes;++k)adj[j+k]+=t.c*z[k]*u[i+k];
          }
        }
      }
      if(!Back)cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,cols,O,P,1.,mat,cols,w,O,1.,out,O);
    }
  }

 public:
  bool batched() const {return !batch_cg_.empty();}
  int group_width() const {return lanes;}
  void forward_group(double* row,int stride) {
    for(int k=0;k<lanes;++k) {
      auto& s=work[k];
      snapshot(row+k*stride,s);
      for(int i=0;i<N;++i)batch_u_[i*lanes+k]=s.u[i];
    }
    contract_group<false>();
    for(int k=0;k<lanes;++k) {
      auto& s=work[k];
      for(int q=0;q<L*L;++q)
        std::copy_n(batch_b_.data()+(q*lanes+k)*O,O,s.b.data()+q*O);
      add_residual(row+k*stride,s);
    }
  }
  void reverse_group(double* seed,int stride) {
    for(int k=0;k<lanes;++k) {
      auto& s=work[k];
      gather_seed(seed+k*stride,s);
      for(int q=0;q<L*L;++q)
        std::copy_n(s.b.data()+q*O,O,batch_b_.data()+(q*lanes+k)*O);
    }
    contract_group<true>();
    for(int k=0;k<lanes;++k) {
      auto& s=work[k];
      for(int i=0;i<N;++i)s.du[i]=batch_du_[i*lanes+k];
      scatter_seed(seed+k*stride,s);
    }
  }
