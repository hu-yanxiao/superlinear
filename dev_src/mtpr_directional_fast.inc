// Shared angular primitives and prediction. All model-dependent views are built from the current
// regression vector. No shadow model or persistent edge/parameter cache.
#include "../src/sus2_sl_warp.h"
namespace directional_gate {
// The same ordered map supplies the prediction and the mixed derivative
// pass. Pack warp arguments by evaluation block to keep the common tanh
// loop contiguous. The asymmetric eta still belongs to k, not to a
// shared pair of scaling coefficients.
struct RadialMap {
    bool active=false;
    bool batched_asym=false;
    std::vector<double> argument,eta;
    std::vector<sus2_sl_warp::Warp> values;
    RadialMap(AnyRadialBasis* rb,const std::vector<int>& channels) {
        const char* flag=std::getenv("SUS2_SL_WARP_BATCH");
        if((flag && !std::strcmp(flag,"0")) || rb->rb_size<1 ||
           rb->radial_cutoff_type!="legacy") return;
        const auto name=rb->GetRBTypeString();
        if(name=="RBChebyshev_sss_asym") {
            const auto* basis=dynamic_cast<const RadialBasis_Chebyshev_sss_asym*>(rb);
            if(!basis)return;
            for(int k:channels) {
                if(k<0 || k>=basis->ChannelCount())return;
                eta.push_back(sus2_sl_warp::channel_eta(k,basis->ChannelCount()));
            }
#if defined(__INTEL_COMPILER) && defined(__AVX2__)
            const char* flag_v=std::getenv("SUS2_SL_SO2_WARP4");
            batched_asym=(!flag_v || std::strcmp(flag_v,"0")) && eta.size()>=4;
#endif
        } else if(name!="RBChebyshev_sss")return;
        active=true;
        argument.resize(channels.size());
        values.resize(channels.size());
    }
    template<int Order>
    void evaluate(const std::vector<int>& offsets,const double* pair,int span,double r) {
        const int rows=int(argument.size());
        for(int t=0;t<rows;++t) {
            const int s=offsets[t];
            argument[t]=.5*pair[s]*(r-pair[s+span]);
        }
        if(!eta.empty()) {
            int t=0;
#if defined(__INTEL_COMPILER) && defined(__AVX2__)
            if(batched_asym) for(;t+4<=rows;t+=4) {
                // One independent coordinate per lane. With a=|z| and b=1-exp(-2a),
                // log(cosh z) = a + log1p(-b/2), tanh(z) = sign(z)*b/(2-b).
                // expm1 keeps the second expression accurate close to the origin.
                const __m256d z=_mm256_loadu_pd(argument.data()+t);
                const __m256d eta4=_mm256_loadu_pd(eta.data()+t);
                const __m256d sign=_mm256_set1_pd(-0.);
                const __m256d a=_mm256_andnot_pd(sign,z);
                const __m256d one=_mm256_set1_pd(1.);
                const __m256d em=_mm256_expm1_pd(_mm256_mul_pd(_mm256_set1_pd(-2.),a));
                const __m256d lc=_mm256_add_pd(a,_mm256_log1p_pd(_mm256_mul_pd(_mm256_set1_pd(.5),em)));
                const __m256d tv=_mm256_div_pd(_mm256_or_pd(_mm256_and_pd(sign,z),_mm256_andnot_pd(sign,em)),
                                                _mm256_add_pd(_mm256_set1_pd(2.),em));
                const __m256d x=_mm256_tanh_pd(_mm256_add_pd(z,_mm256_mul_pd(eta4,lc)));
                const __m256d du=_mm256_add_pd(one,_mm256_mul_pd(eta4,tv));
                const __m256d g=_mm256_sub_pd(one,_mm256_mul_pd(x,x));
                const __m256d dx=_mm256_mul_pd(g,du);
                __m256d dd=_mm256_setzero_pd();
                if(Order==2) {
                    const __m256d ddu=_mm256_mul_pd(eta4,_mm256_sub_pd(one,_mm256_mul_pd(tv,tv)));
                    dd=_mm256_mul_pd(g,_mm256_sub_pd(ddu,_mm256_mul_pd(_mm256_add_pd(x,x),_mm256_mul_pd(du,du))));
                }
                double a0[4],a1[4],a2[4];
                _mm256_storeu_pd(a0,x);_mm256_storeu_pd(a1,dx);_mm256_storeu_pd(a2,dd);
                for(int p=0;p<4;++p)values[t+p]={a0[p],a1[p],a2[p]};
            }
#endif
            for(;t<rows;++t)
                values[t]=sus2_sl_warp::evaluate<Order>(argument[t],eta[t]);
        } else {
            for(int t=0;t<rows;++t)argument[t]=std::tanh(argument[t]);
            for(int t=0;t<rows;++t) {
                const double x=argument[t],d=1.-x*x;
                values[t]={x,d,Order>1 ? -2.*x*d : 0.};
            }
        }
    }
    template<bool Derive>
    void predict(const std::vector<int>& offsets,const double* pair,int span,double r,
                 const std::vector<double>& cutoff,int n,double scale,double* raw,double* draw) {
        evaluate<1>(offsets,pair,span,r);
        for(int t=0;t<int(values.size());++t) {
            const double delta=std::min(0.,r-cutoff[t]);
            const double x=values[t].x,xr=.5*pair[offsets[t]]*values[t].first;
            double* b=raw+t*n;
            double* d=Derive ? draw+t*n : nullptr;
            b[0]=scale*(delta*delta);
            if(Derive)d[0]=scale*(2.*delta);
            if(n>1) {
                b[1]=x*b[0];
                if(Derive)d[1]=xr*b[0]+x*d[0];
            }
            for(int j=2;j<n;++j) {
                b[j]=2.*x*b[j-1]-b[j-2];
                if(Derive)d[j]=2.*(xr*b[j-1]+x*d[j-1])-d[j-2];
            }
        }
    }
};
template<class Term,class Scalar>
void evaluate_graph(const std::vector<Term>& terms,int first,int end,Scalar* x)
{
    for (int k=first;k<end;++k) {
        const auto& t=terms[k];
        x[t.target]+=t.coeff*x[t.left]*x[t.right];
    }
}
template<class Term,class Scalar>
void reverse_graph(const std::vector<Term>& terms,int first,int end,const Scalar* x,Scalar* d)
{
    for (int k=end;k-->first;) {
        const auto& t=terms[k];
        d[t.right]+=d[t.target]*(t.coeff*x[t.left]);
        d[t.left]+=d[t.target]*(t.coeff*x[t.right]);
    }
}
// Loader verifies equal products, coefficients, scalar order and disjoint
// groups in every WBN-Cross graph. Reuse group zero's native node ids.
// This workspace lives only within one EFS or mixed-derivative call.
template<class S>
struct CrossPack {
    int O=0,lanes=0,L=0,stride=0,nq=0;
    const int *outer=nullptr,*ids=nullptr;
    // Packed channels use adjacent contiguous rows for primals and tangents.
    // Each SIMD lane follows one channel's original reduction order.
    enum { T=std::is_same<S,Dual>::value, D=1+T };
    std::vector<double> data;
    static void set(double* p,int, double v) { *p=v; }
    static void set(double* p,int w,Dual v) { *p=v.value; p[w]=v.dot; }
    static void get(double& v,const double* p,int) { v=*p; }
    static void get(Dual& v,const double* p,int w) { v={*p,p[w]}; }
    CrossPack(bool cross,int channels,int levels,int end,int nodes,
              int count,const int* mapping,const int* offsets,int products,bool derive) {
        if (!cross || channels%2 || channels<2 || nodes<=end || (nodes-end)%channels ||
            count%channels || products%channels || products/channels<64) return;
        const char* opt=std::getenv("SUS2_SL_WBNCROSS_PACK");
        // Small graphs rarely amortize a gather/scatter. Keep those and
        // two-lane kernels opt-in. The explicit zero always bypasses packing.
        if (opt ? std::strcmp(opt,"1")!=0 : channels%4 || products/channels<4096) return;
        const int W=channels%4 ? 2 : 4;
        const int slots=end+(nodes-end)/channels;
        if(size_t(slots)>(8u<<20)/(sizeof(double)*D*(1+derive)*size_t(channels)))return;
        O=channels; lanes=W; L=levels; stride=slots; nq=count/O; ids=mapping; outer=offsets;
        data.resize(size_t(stride)*O*D*(1+derive));
    }
    template<int W,bool Back>
    void run(const std::vector<SHProduct>& terms,int first,S* x) {
        const int last=first+(int(terms.size())-first)/O;
        const int B=W*D;
        for(int g=0;g<O;g+=W) {
            double* p=data.data()+size_t(stride)*g*D;
            double* d=Back ? p+size_t(stride)*O*D : p;
            std::fill_n(d,stride*B,0.);
            if(Back) {
                for(int j=0;j<nq;++j)for(int k=0;k<W;++k)
                    set(d+ids[j]*B+k,W,x[ids[(g+k)*nq+j]]);
                for(int t=last;t-->first;) {
                    const auto& v=terms[t];
                    // Both updates belong to the same lane, in right-then-left
                    // order even when the two operands coincide.
                    const double *a=p+v.left*B,*b=p+v.right*B,*r=d+v.target*B;
                    double *da=d+v.left*B,*db=d+v.right*B;
#if defined(__INTEL_COMPILER) || defined(_OPENMP)
#pragma omp simd
#endif
                    for(int k=0;k<W;++k) {
                        const double ax=v.coeff*a[k],bx=v.coeff*b[k];
                        db[k]+=r[k]*ax;
                        if(T) db[k+W]+=r[k]*(v.coeff*a[k+W])+r[k+W]*ax;
                        da[k]+=r[k]*bx;
                        if(T) da[k+W]+=r[k]*(v.coeff*b[k+W])+r[k+W]*bx;
                    }
                }
            }
            for(int l=0;l<L;++l)for(int m=-(2*l+1);m<=2*l;++m)
                for(int k=0;k<W;++k) {
                    const int at=(outer[l*O]+m)*B+k,id=outer[l*O+g+k]+m;
                    if(Back)get(x[id],d+at,W); else set(p+at,W,x[id]);
                }
            if(!Back) {
                for(int t=first;t<last;++t) {
                    const auto& v=terms[t];
                    const double *a=p+v.left*B,*b=p+v.right*B;
                    double* r=p+v.target*B;
#if defined(__INTEL_COMPILER) || defined(_OPENMP)
#pragma omp simd
#endif
                    for(int k=0;k<W;++k) {
                        const double ax=v.coeff*a[k];
                        r[k]+=ax*b[k];
                        if(T) r[k+W]+=ax*b[k+W]+(v.coeff*a[k+W])*b[k];
                    }
                }
                for(int j=0;j<nq;++j)for(int k=0;k<W;++k)
                    get(x[ids[(g+k)*nq+j]],p+ids[j]*B+k,W);
            }
        }
    }
    template<bool Back> void apply(const std::vector<SHProduct>& terms,int first,S* x) {
        if(lanes==4)run<4,Back>(terms,first,x);
        else run<2,Back>(terms,first,x);
    }
};
// Only exactly opposite images with transposed ordered types can share
// a bilateral calculation. Positive keys are visited before negative keys.
// Incomplete lists, periodic self images and unmatched duplicates work
// independently. Bound temporary storage before allocating either array.
struct ReverseIndex {
    std::vector<size_t> start;
    std::vector<int> index;
    int count=0;
    ReverseIndex(const Neighborhoods& nb,size_t bytes,size_t limit,bool partial=false) {
        if (!bytes || limit<bytes) return;
        const size_t capacity=limit/bytes;
        const int n=nb.size();
        size_t edges=0;
        for (int i=0;i<n;++i) edges+=nb[i].count;
        if ((!partial && edges/2>capacity) || !edges) return;
        start.resize(size_t(n)+1);
        index.assign(edges,0);
        for (int i=0;i<n;++i) start[i+1]=start[i]+nb[i].count;
        for (int i=0;i<n;++i) for (int e=0;e<nb[i].count;++e) {
            const int j=nb[i].inds[e];
            if (j<=i || j>=n || nb[i].types[e]!=nb[j].my_type) continue;
            const auto& u=nb[i].vecs[e];
            for (int b=0;b<nb[j].count;++b) {
                int& reverse=index[start[j]+b];
                if (reverse || nb[j].inds[b]!=i || nb[j].types[b]!=nb[i].my_type ||
                    nb[j].dists[b]!=nb[i].dists[e]) continue;
                const auto& v=nb[j].vecs[b];
                if (v[0]!=-u[0] || v[1]!=-u[1] || v[2]!=-u[2]) continue;
                index[start[i]+e]=++count;
                reverse=-count;
                if (size_t(count)==capacity) return;
                break;
            }
        }
    }
    int key(int i,int e) const { return index.empty()?0:index[start[i]+e]; }
    size_t bytes() const { return index.size()*sizeof(int)+start.size()*sizeof(size_t); }
};

inline size_t cache_bytes(const char* name,size_t mb) {
    if (const char* value=std::getenv(name)) {
        char* end=nullptr;
        const unsigned long long limit=std::strtoull(value,&end,10);
        if (*value && !*end && limit<mb) mb=size_t(limit);
    }
    return mb*1024*1024;
}
inline size_t radial_cache_budget() {
    const char* cache=std::getenv("SUS2_SL_STEP_RADIAL_CACHE");
    return cache && !std::strcmp(cache,"0") ? 0 : cache_bytes("SUS2_SL_STEP_RADIAL_CACHE_MB",64);
}
inline size_t pair_cache_budget() { return cache_bytes("SUS2_SL_CROSS_PAIR_CACHE_MB",32); }

// Bound by bytes, not a per-atom or per-neighborhood assumption. The
// inner pass initializes the prefix; every other pass is read-only. Nothing
// survives a parameter update, a change in the loss seed or an MD step.
template<class T> struct AngularRows {
    const size_t width;
    std::vector<size_t> offset;
    std::vector<T> data;
    AngularRows(const Neighborhoods& nb,size_t n)
        : width(n),offset(size_t(nb.size())+1) {
        const size_t cap=cache_bytes("SUS2_SL_STEP_ANGULAR_CACHE_MB",16)/(n*sizeof(T));
        for (int i=0;i<nb.size();++i) offset[i+1]=std::min(cap,offset[i]+nb[i].count);
        data.resize(offset.back()*n);
    }
    T* row(int i,int e) {
        const size_t a=offset[i]+e;
        return a<offset[i+1] ? data.data()+width*a : nullptr;
    }
};

// Dense projections over many short environments. Values and tangents
// occupy separate rows of the same matrix, so prediction, the training
// forward and its pullback use the same BLAS interface. Never keep a
// buffer across calls. Small or very large cases use the streamed path.
struct ProjectionBatch {
    const int rows,cols,stride;
    const double* w;
    int count=0,step=0;
    std::vector<double> x,y;
    static bool enabled(int outputs,int inputs) {
        const char* flag=std::getenv("SUS2_SL_CROSS_BATCH");
        return inputs>0 && outputs>0 && size_t(outputs)*inputs>=512 &&
               (!flag || std::strcmp(flag,"0"));
    }
    ProjectionBatch(size_t n,int outputs,int inputs,const double* weights,int leading=0,
                    size_t bytes=16u*1024*1024,size_t tile=0)
        : rows(outputs),cols(inputs),stride(leading ? leading : inputs),w(weights) {
        const size_t values=bytes/sizeof(double),chunk=tile ? std::min(n,tile) : n;
        if (n<4 || n>INT_MAX || !enabled(rows,cols) || n>values/cols ||
            chunk>(values-n*cols)/rows) return;
        count=int(n);
        step=int(chunk);
        x.resize(n*cols); y.resize(chunk*rows);
    }
    size_t bytes() const { return (x.size()+y.size())*sizeof(double); }
    double* input(int i)  { return x.data()+size_t(i)*cols; }
    double* output(int i) { return y.data()+size_t(i)*rows; }
    void forward(int first=0) {
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,std::min(step,count-first),rows,cols,1.,
                    input(first),cols,w,stride,0.,y.data(),rows);
    }
    // Output seeds replace the primal output. Recycle the input only
    // after its contribution to dW has been accumulated.
    void reverse(double* dw=nullptr,int first=0) {
        const int n=std::min(step,count-first);
        if (dw)
            cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,rows,cols,n,1.,
                        y.data(),rows,input(first),cols,1.,dw,stride);
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,cols,rows,1.,
                    y.data(),rows,w,stride,0.,input(first),cols);
    }
};

// Transform each immutable W[l,a,k,n] into adjacent output lanes.
// Both the primal and radial derivative consume a single load of W.
// The Jacobian is still indexed by the physical (l,a,k), with no
// padding visible outside this short-lived execution plan.
struct PackedEffect {
    const int K,N,A,tiles;
    std::vector<double> w;
    PackedEffect(bool use,int shells,int inputs,int basis,int outputs,const double* weight)
        : K(inputs), N(basis), A(outputs), tiles((A+3)/4) {
        if (!use || A<3 || A*K<12) return;
        const size_t size=size_t(shells)*K*tiles*N*4;
        if (size>8*1024*1024/sizeof(double)) return;
        w.resize(size);
        for (int l=0;l<shells;++l) for (int a=0;a<A;++a)
            for (int k=0;k<K;++k) for (int n=0;n<N;++n)
                w[(((size_t(l)*K+k)*tiles+a/4)*N+n)*4+a%4]=weight[((size_t(l)*A+a)*K+k)*N+n];
    }
    template<bool Derive,bool Outer>
    void apply(int begin,int end,const int* offsets,const double* factors,
               const double* b,const double* db,double* v,double* dv,
               const double* coupling=nullptr,double* jac=nullptr) const {
        for (int l=begin;l<end;++l) for (int u=0;u<tiles;++u) {
            double result[4]={},deriv[4]={};
            for (int k=0;k<K;++k) {
                const int id=l*K+k, offset=offsets[id];
                const double* row=w.data()+(size_t(id)*tiles+u)*N*4;
                double value[4]={},slope[4]={};
                for (int n=0;n<N;++n,row+=4) {
                    const double r=b[offset+n], d=Derive ? db[offset+n] : 0.;
                    for (int t=0;t<4;++t) {
                        value[t]+=r*row[t];
                        if (Derive) slope[t]+=d*row[t];
                    }
                }
                const double f=factors[id];
                for (int t=0;t<4;++t) {
                    result[t]+=f*value[t];
                    if (Derive) deriv[t]+=f*slope[t];
                }
                if (Outer && Derive) for (int t=0;t<4 && u*4+t<A;++t)
                    jac[(l*A+u*4+t)*K+k]=value[t]*coupling[id];
            }
            for (int t=0;t<4 && u*4+t<A;++t) {
                const int index=(l-begin)*A+u*4+t;
                v[index]=result[t];
                if (Derive) dv[index]=deriv[t];
            }
        }
    }
};

} // namespace directional_gate

template<bool Component, bool Pairs>
void MLMTPR::PredictDirectionalGate(Configuration& cfg,const Neighborhoods& neighborhoods,
                                   bool forces,bool stress,DirectionalGateX* gate_x,
                                   int column,bool fixed_center,PairProjection* ep)
{
    using namespace directional_gate;
    const bool derive=!Pairs && (forces || stress);
    const bool adaptive=AdaptiveUsesMixBasis(), bottleneck=EffectGateTanhProjection();
    const bool tanh_projection=adaptive && AdaptiveRadialTanh();
    const bool species=UsesSpeciesReadout(), inner_readout=TwoLayerGateReadoutEnabled();
    const int atoms=cfg.size(), L=sh_l_max_+1, H=L*L, J=DirectionalGateLMax();
    const int K=sh_k_max_, G=two_layer_gate_k_rank_, O=outer_k_rank_, N=p_RadialBasis->rb_size;
    const int Q=TwoLayerGateScalarCount(), P=adaptive ? AdaptiveRadialProjectionRowCount() : L*K;
    const int T=adaptive ? AdaptiveRadialLatentCount() : 0;
    const int blocks=int(radial_eval_to_scaling_block_.size());
    const int inner_start=two_layer_gate_k_rank_basic_begin_;
    const int outer_start=OuterKRank1ProductStart(), linear=LinearCoeffOffset();
    const double* coeff=regression_coeffs.data();
    const double* in_mix=coeff+EffectInnerMixCoeffOffset();
    const double* out_mix=coeff+TwoLayerGateRadialMixingCoeffOffset();
    const double* projection=coeff+(adaptive ? AdaptiveRadialWeightOffset() : TwoLayerGateWeightOffset());
    const double* amplitude=adaptive ? coeff+AdaptiveRadialAmplitudeOffset() : nullptr;

    for (int i=0;i<atoms;++i)
        if (neighborhoods[i].my_type<0 || neighborhoods[i].my_type>=species_count)
            ERROR("Directional gate atom type out of range");

    // Use graph-native descending l, descending channel, ascending m blocks.
    // The response sees the subrange J..1, but messages can use higher orders.
    const int dir_begin=G*(H-(J+1)*(J+1));
    std::vector<double> pole(L),norm(L),cutoff(blocks);
    std::vector<int> inner(L*G),outer(L*O),scalar(Q),mu(L*K),basis_offset(L*K),slot(P);
    std::vector<double> tensor(tensor_message_lmax_ ? L*O*size_t(G) : 0);
    for (int l=0;l<L;++l) {
        pole[l]=RDM0Angular::PoleValue(l);
        norm[l]=1.0/(pole[l]*pole[l]);
        for (int g=0;g<G;++g) inner[l*G+g]=TwoLayerGateKRankBasicIndex(g,l,-l)-inner_start;
        for (int o=0;o<O;++o) {
            outer[l*O+o]=OuterKRank1OuterBasicIndex(o,l,-l);
            if (l && l<=tensor_message_lmax_) for (int g=0;g<G;++g)
                tensor[(l*O+o)*G+g]=coeff[TensorMessageCoeffIndex(l,o,g)];
        }
        for (int k=0;k<K;++k) {
            mu[l*K+k]=k*L+l;
            basis_offset[l*K+k]=mu_to_radial_eval_block_[k*L+l]*N;
        }
    }
    for (int q=0;q<Q;++q) scalar[q]=TwoLayerGateScalarMomentIndexUnchecked(q);
    for (int a=0;a<P;++a) slot[a]=adaptive ? a : mu[a];
    for (int b=0;b<blocks;++b) cutoff[b]=RadialCutoffForEval(b);
    const bool cross_channels=DirectionalChannelsCross();
    ChannelResponse cross_response(DirectionalGateLimits(),G);
    const size_t F=cross_channels ? size_t(DirectionalChannelWidth()) : size_t(G)*(DirectionalGateAzimuth() ? sus2_azimuth::blocks(J,DirectionalGateCross(),DirectionalGateJoint())
                                       : J*(DirectionalGateTransverse() ? 2 : 1));
    const sus2_azimuth::Response response{J,G,DirectionalGateTransverse(),DirectionalGateAzimuth(),
        DirectionalGateCross(),DirectionalGateJoint(),
        size_t(P),F,coeff+DirectionalGateWeightOffset(),norm.data(),
        DirectionalGateAzimuth() && J>1 && sus2_azimuth::use_frame()};

    // Each (l,o) depends on only K, N or T adjacent projected entries.
    const bool shared_n=adaptive && AdaptiveRadialSharedN();
    const int C=adaptive ? (shared_n ? T : N) : K;
    std::vector<int> first(L*O),amp_base(species_count);
    for (int b=0;b<L*O;++b)
        first[b]=adaptive ? AdaptiveRadialProjectionRow(b*K*N,0) : (b/O)*K;
    std::vector<double> gate_type(size_t(species_count)*L*K),outer_type(gate_type.size()),
                        additive(gate_type.size());
    for (int z=0;z<species_count;++z) {
        if (adaptive) amp_base[z]=AdaptiveRadialAmplitudeLocal(z,0,0);
        for (int a=0;a<L*K;++a) {
            const int index=z*L*K+a;
            gate_type[index]=coeff[TwoLayerGateTypeCoeffIndex(z,mu[a])];
            outer_type[index]=coeff[OuterTypeCoeffIndex(z,mu[a])];
            if (!adaptive) additive[index]=coeff[TwoLayerGateAdditiveCoeffIndex(z,mu[a])];
        }
    }
    // Reuse each ordered type factor for every output channel. In the
    // Effect case its derivative is independent of the current signal.
    std::vector<double> factors(L*K),couplings(L*K);
    const size_t bank_width=size_t(blocks)*N;
    std::vector<double> bank_scratch(2*bank_width);
    double* raw=bank_scratch.data();
    double* draw=raw+bank_width;
    std::vector<int> inner_warp(blocks),outer_warp(blocks);
    for (int t=0;t<blocks;++t) {
        const int w=radial_eval_to_scaling_block_[t];
        inner_warp[t]=TwoLayerGateScalingSlopeOffset(w,0,0);
        outer_warp[t]=ScalingSlopeOffset(w,0,0);
    }
    RadialMap map(p_RadialBasis,radial_eval_to_basis_k_);
    const double scale=scaling*p_RadialBasis->scaling;
    auto basis = [&](int a,int b,bool gate,double r,bool derivatives,double* shared) {
        raw=shared ? shared : bank_scratch.data();
        draw=raw+bank_width;
        if(map.active) {
            const auto& offsets=gate?inner_warp:outer_warp;
            const double* pair=coeff+a*species_count+b;
            const int span=species_count*species_count;
            if(derivatives)map.predict<true>(offsets,pair,span,r,cutoff,N,scale,raw,draw);
            else map.predict<false>(offsets,pair,span,r,cutoff,N,scale,raw,draw);
            return;
        }
        for (int block=0;block<blocks;++block) {
            const int slope=(gate ? inner_warp : outer_warp)[block]+a*species_count+b;
            const int shift=slope+species_count*species_count;
            p_RadialBasis->RB_CalcForCutoff(r,coeff[slope],coeff[shift],radial_eval_to_basis_k_[block],
                                           cutoff[block],derivatives ? 1 : 0);
            for (int n=0;n<N;++n) {
                raw[block*N+n]=scaling*p_RadialBasis->rb_vals[n];
                if (derivatives) draw[block*N+n]=scaling*p_RadialBasis->rb_ders[n];
            }
        }
    };
    const char* packed_env=std::getenv("SUS2_SL_PACK_ROWS");
    const char* batch_env=Pairs ? std::getenv("SUS2_SL_CROSS_BATCH") : nullptr;
    const bool packed=!packed_env || std::strcmp(packed_env,"0");
    PackedEffect inner_rows(packed,L,K,N,G,in_mix),outer_rows(packed && !adaptive,L,K,N,O,out_mix);
    auto inner_radial = [&](int a,int b,double r,int begin,int end,double* v,double* d,double* shared) {
        basis(a,b,true,r,d!=nullptr,shared);
        for (int t=begin*K;t<end*K;++t)
            factors[t]=gate_type[a*L*K+t]*gate_type[b*L*K+t];
        if (!inner_rows.w.empty()) {
            if (d) inner_rows.apply<true,false>(begin,end,basis_offset.data(),factors.data(),raw,draw,v,d);
            else inner_rows.apply<false,false>(begin,end,basis_offset.data(),factors.data(),raw,draw,v,d);
            return;
        }
        for (int l=begin;l<end;++l) for (int g=0;g<G;++g) {
            double value=0,dr=0;
            for (int k=0;k<K;++k) {
                const int index=l*K+k, off=basis_offset[index];
                const double* w=in_mix+((l*G+g)*K+k)*N;
                value+=factors[index]*project_row(w,raw+off,N);
                if (d) dr+=factors[index]*project_row(w,draw+off,N);
            }
            v[(l-begin)*G+g]=value;
            if (d) d[(l-begin)*G+g]=dr;
        }
    };
    AngularRows<double> angles(neighborhoods,H*(derive ? 4 : 1));
    auto harmonics = [&](int i,const Neighborhood& nb,int e,double* y,double* dy,bool first) {
        double* row=angles.row(i,e);
        if (row && !first) {
            std::copy_n(row,H,y);
            if (dy) std::copy_n(row+H,3*H,dy);
            return;
        }
        double* d=row && derive ? row+H : dy;
        RDM0Angular::Eval(&nb.vecs[e][0],nb.dists[e],L-1,y,d);
        for (int l=0;l<L;++l) for (int h=l*l;h<(l+1)*(l+1);++h) {
            y[h]*=pole[l];
            if (d) for (int a=0;a<3;++a) d[3*h+a]*=pole[l];
        }
        if (row) std::copy_n(y,H,row);
    };
    auto scatter = [&](int i,const Neighborhood& nb,int e,double dr,std::array<double,3>& grad) {
        const Vector3& v=nb.vecs[e];
        for (int a=0;a<3;++a) {
            const double d=grad[a]+dr*(v[a]/nb.dists[e]);
            if (forces) {
                cfg.force(i,a)+=d;
                cfg.force(nb.inds[e],a)-=d;
            }
            if (stress) for (int b=0;b<3;++b) cfg.stresses[a][b]-=d*v[b];
        }
    };

    // Bounded, call-local storage for inner radial sums. Reuse a reverse
    // value only for the same ordered types and *exactly* the same r.
    // Image identity is immaterial to this radial function. A partial cache
    // or a rounding discrepancy simply triggers direct evaluation.
    const size_t row_width=size_t(L)*G*(derive ? 2 : 1);
    const size_t budget=radial_cache_budget();
    const size_t capacity=budget/(row_width*sizeof(double)+sizeof(int));
    std::vector<size_t> base(size_t(atoms)+1);
    for (int i=0;i<atoms;++i) base[i+1]=std::min(capacity,base[i]+neighborhoods[i].count);
    const size_t radial_size=base.back()*row_width;
    std::vector<int> by_distance(J ? base.back() : 0);
    // With tied ordered scaling the same directed radial bank feeds both
    // layers. Keep as many complete banks as fit in the remaining budget.
    const size_t bank_row=bank_width*(derive ? 2 : 1);
    const size_t spare=budget-radial_size*sizeof(double)-by_distance.size()*sizeof(int);
    const size_t banks=(cross_channels || !J) && !TwoLayerGateUsesDecoupledScaling() && bank_row
                       ? std::min(base.back(),spare/(sizeof(double)*bank_row)) : 0;
    // Contents never survive the first pass. Reuse modest capacity only,
    // keeping large-frame scratch local and respecting a zero cache budget.
    const size_t need=radial_size+banks*bank_row;
    const size_t keep=std::min(budget/sizeof(double),size_t(1024*1024));
    if (!predict_scratch_.unique()) predict_scratch_.reset(new std::vector<double>());
    if (predict_scratch_->size()>keep) std::vector<double>().swap(*predict_scratch_);
    std::unique_ptr<double[]> temporary;
    if (need>keep) temporary.reset(new double[need]);
    else if (need>predict_scratch_->size()) std::vector<double>(need).swap(*predict_scratch_);
    double* radial=temporary ? temporary.get() : predict_scratch_->data();
    auto cached_bank=[&](int i,int e) -> double* {
        const size_t id=base[i]+e;
        return id<banks ? radial+radial_size+id*bank_row : nullptr;
    };
    auto cached = [&](int i,int e) -> double* {
        return base[i]+e<base[i+1] ? radial+(base[i]+e)*row_width : nullptr;
    };
    auto reverse_radial = [&](int j,int a,int b,double r) -> const double* {
        if (base[j]==base[j+1]) return nullptr;
        const auto& nb=neighborhoods[j];
        auto end=by_distance.begin()+base[j+1];
        auto it=std::lower_bound(by_distance.begin()+base[j],end,r,
            [&](int e,double value) { return nb.dists[e]<value; });
        if (it!=end && nb.dists[*it]==r && nb.my_type==b && nb.types[*it]==a)
            return cached(j,*it)+G; // skip l=0
        return nullptr;
    };

    // Site state is linear in the atom count. Rebuild the local gate
    // products from z for reverse instead of storing per-site graphs.
    const size_t width=size_t(G)*H+P+(bottleneck ? K : 0)+(inner_readout ? Q : 0);
    std::vector<double> state(size_t(atoms)*width),adj(derive ? state.size() : 0);
    const int signal_begin=G*H,hidden_begin=G*H+P,q_begin=hidden_begin+(bottleneck ? K : 0);
    CrossPack<double> packed_outer(!Pairs && WBNCross() && !JointReadoutEnabled(),O,L,
        outer_k_rank1_basic_begin_+outer_k_rank1_basic_count_,alpha_moments_count,
        alpha_scalar_moments,alpha_moment_mapping,outer.data(),int(sh_products_.size())-outer_start,derive);
    std::vector<double> x(alpha_moments_count),dx(x.size()),v(L*G),dv(L*G),y(H),dy(3*H);
    const int g0=two_layer_gate_k_rank_product_begin_, g1=two_layer_gate_k_rank_product_end_;
    ProjectionBatch gate_batch((cross_channels || !J) && !bottleneck && !tanh_projection ? atoms : 0,P,Q,projection);
    for (int i=0;i<atoms;++i) {
        const auto& nb=neighborhoods[i];
        double* local=state.data()+size_t(i)*width;
        std::fill(x.begin(),x.end(),0.);
        for (int e=0;e<nb.count;++e) {
            harmonics(i,nb,e,y.data(),nullptr,true);
            double* saved=cached(i,e);
            if (J && saved) by_distance[base[i]+e]=e;
            double* values=saved ? saved : v.data();
            inner_radial(nb.my_type,nb.types[e],nb.dists[e],0,L,values,
                         derive ? (saved ? saved+L*G : dv.data()) : nullptr,cached_bank(i,e));
            for (int l=0;l<L;++l) for (int g=0;g<G;++g) {
                double* z=x.data()+inner_start+inner[l*G+g];
                for (int m=0;m<=2*l;++m) z[m]+=values[l*G+g]*y[l*l+m];
            }
        }
        if (J && base[i]<base[i+1])
            std::sort(by_distance.begin()+base[i],by_distance.begin()+base[i+1],
                      [&](int a,int b) { return nb.dists[a]<nb.dists[b]; });
        std::copy_n(x.data()+inner_start,G*H,local);
        evaluate_graph(sh_products_,g0,g1,x.data());
        if (inner_readout) for (int q=0;q<Q;++q) local[q_begin+q]=x[scalar[q]];
        if (gate_batch.count) {
            double* row=gate_batch.input(i);
            for (int q=0;q<Q;++q) row[q]=x[scalar[q]];
            continue;
        }
        for (int a=0;a<(bottleneck ? K : P);++a) {
            double s=0;
            for (int q=0;q<Q;++q) s+=projection[a*Q+q]*x[scalar[q]];
            local[(bottleneck ? hidden_begin : signal_begin)+a]=(bottleneck || tanh_projection) ? std::tanh(s) : s;
        }
        if (bottleneck) for (int a=0;a<P;++a) for (int k=0;k<K;++k)
            local[signal_begin+a]+=projection[K*Q+a*K+k]*local[hidden_begin+k];
    }

    if (gate_batch.count) {
        gate_batch.forward();
        for (int i=0;i<atoms;++i)
            std::copy_n(gate_batch.output(i),P,state.data()+size_t(i)*width+signal_begin);
    }

    if (gate_x && !J) for (int i=0;i<atoms;++i) {
        const size_t copies=gate_x->multiplicity[i];
        if (!copies) continue;
        const int a=neighborhoods[i].my_type;
        const double* h=state.data()+size_t(i)*width+signal_begin;
        for (int r=0;r<P;++r) gate_x->Accumulate(a,additive[a*P+r],h[slot[r]],copies);
    }

    // Only one center's edge derivatives are retained. The compact
    // Jacobian maps projected coefficients to the L*O radial sums.
    const size_t polar_width=DirectionalGateJoint() ? size_t(3)*J*G : 0;
    const size_t stride=polar_width+(derive ? 4*H+J*G+size_t(L)*O*(2+C) : H+L*O);
    std::vector<double> forward_value(polar_width ? J*G : 0);
    std::vector<double> scratch,features(F),signal(P),seed(P);
    // Share W_B B_ij on exact pairs, keeping W_D D_j and W_D D_i distinct.
    // The first visit also saves a seed for the later joint pullback.
    const char* pair_option=std::getenv("SUS2_SL_CROSS_PREDICT");
    const bool paired=cross_channels && !cross_response.plan.pairs.empty() &&
                        (!pair_option || std::strcmp(pair_option,"off"));
    const int one=cross_response.plan.one;
    const size_t pair_width=derive ? size_t(2)*(P+J*G) : std::max(P,2*J*G);
    ReverseIndex bonds(neighborhoods,pair_width*sizeof(double),paired ? pair_cache_budget() : 0);
    std::vector<double> pairs(size_t(bonds.count)*pair_width),reverse_direct(one);
    ProjectionBatch bilateral(base.back()==bonds.index.size() ? bonds.count : 0,
                              P,int(F)-one,response.weights+one,int(F));
    auto adjoint=[&](const double* active,const double* opposite,const double* shared) {
        std::fill_n(features.data(),one,0.);
        if (opposite) std::fill(reverse_direct.begin(),reverse_direct.end(),0.);
        if (shared) std::copy_n(shared,F-one,features.data()+one);
        else std::fill(features.begin()+one,features.end(),0.);
        for (int row=0;row<P;++row) {
            const double* w=response.weights+row*F;
            for (int u=0;u<one;++u) features[u]+=active[row]*w[u];
            if (opposite) for (int u=0;u<one;++u) reverse_direct[u]+=opposite[row]*w[u];
            if (!shared) {
                const double s=active[row]+(opposite ? opposite[row] : 0.);
                for (size_t u=one;u<F;++u) features[u]+=s*w[u];
            }
        }
    };
    auto pair_pass=[&](bool back) {
        for (int i=0;i<atoms;++i) {
            const auto& nb=neighborhoods[i];
            const size_t ci=size_t(i)*width+dir_begin;
            for (int e=0;e<nb.count;++e) {
                const int key=bonds.key(i,e);
                if (key<=0) continue;
                const int j=nb.inds[e];
                const size_t sj=size_t(j)*width+dir_begin;
                const double* c=cached(i,e)+G;
                const double* s=reverse_radial(j,nb.my_type,nb.types[e],nb.dists[e]);
                if (!s) {
                    inner_radial(nb.types[e],nb.my_type,nb.dists[e],1,J+1,v.data(),back ? dv.data() : nullptr,nullptr);
                    s=back ? dv.data() : v.data();
                } else if (back) s+=L*G;
                harmonics(i,nb,e,y.data(),back ? dy.data() : nullptr,false);
                double* p=pairs.data()+size_t(key-1)*pair_width;
                double* axial=p+(derive ? 2*P : 0);
                if (!back) {
                    cross_response.evaluate<false>(response,state.data()+ci,state.data()+sj,s,y.data(),
                                                   features.data(),axial,c);
                    std::copy_n(features.data()+one,F-one,bilateral.input(key-1));
                } else {
                    adjoint(p,p+P,bilateral.input(key-1));
                    std::array<double,3> g={};
                    const double dr=cross_response.evaluate<true>(response,state.data()+ci,state.data()+sj,s,
                        y.data(),features.data(),axial,c+L*G,dy.data(),adj.data()+ci,adj.data()+sj,
                        &g,reverse_direct.data());
                    scatter(i,nb,e,dr,g);
                }
            }
        }
    };
    if (bilateral.count) {
        pair_pass(false);
        bilateral.forward();
    }
    const auto lab=AttentionLayout();
    std::vector<double> td(lab.sides ? H : 0);
    const bool attention=lab.heads!=0;
    effect_attention::SoftRMS<double> rms(lab,L,outer,
        lab.rms_size ? coeff+AttentionWeightOffset()+lab.count()-lab.rms_size : nullptr);
    effect_attention::GramGate<double> gram(lab,L,outer,
        lab.gram_heads ? coeff+AttentionWeightOffset()+lab.node_offset() : nullptr);
    effect_attention::Bilinear<double> bilinear(lab,L,outer,
        lab.wbn ? coeff+AttentionWeightOffset()+lab.node_offset() : nullptr);
    effect_attention::Transport<double> transverse(lab,atoms,L,G,inner,outer,state.data(),width,
        lab.sides ? coeff+AttentionWeightOffset() : nullptr,!tensor_message_lmax_);
    effect_attention::Focus<double> focus(lab,L,lab.focus ? coeff+AttentionWeightOffset() : nullptr);
    effect_attention::Coupling<double> cg(lab,inner,outer,
        lab.coupling ? coeff+AttentionWeightOffset()+lab.node_offset() : nullptr);
    effect_attention::Flow<double> att(lab,atoms,G,CutOff(),
        attention ? coeff+AttentionWeightOffset() : nullptr,state,width,inner);
    std::vector<double> joint(joint_readout_graph_.moments_count),djoint(joint.size());
    for (int i=0;i<atoms;++i) {
        const auto& nb=neighborhoods[i];
        const int a=nb.my_type;
        const double* local=state.data()+size_t(i)*width;
        double* local_adj=derive ? adj.data()+size_t(i)*width : nullptr;
        if (Pairs) {
            ep->allocate(nb.count);
            std::fill(ep->gate.begin(),ep->gate.end(),0.);
        }
        const bool batch=Pairs && packed && !adaptive &&
            (!batch_env || std::strcmp(batch_env,"0")) &&
            ep->panel.allocate(nb.count,L,K,N,O,stride);
        scratch.resize(stride*(derive || batch ? nb.count : 1));
        if(lab.sides)transverse.begin(derive ? nb.count : 0);
        if (attention) {
            att.begin(nb.count);
            for(int e=0;e<nb.count;++e) att.radius[e]=nb.dists[e];
            att.compute(i,nb);
        }
        auto add_edge=[&](int e,const double* edge,const double* value) {
            const double* src=state.data()+size_t(nb.inds[e])*width;
            // For EP, direct the exact same transport and angular operations
            // into one local edge row. Only the reduced moments feed the graph.
            double* dest=Pairs ? ep->row(e) : x.data();
            if(lab.sides)transverse.edge<false>(i,nb.inds[e],edge,value,dest,nullptr,nullptr,nullptr,e);
            if (lab.focus) focus.forward(value);
            for (int l=0;l<transverse.ordinary;++l) for (int o=0;o<O;++o) {
                const int u=l*O+o;
                const double total=lab.focus ? focus.v[u] : attention ? value[u]*att.scale[att.index(e,l,o)] : value[u];
                for (int m=0;m<=2*l;++m) {
                    double angle=edge[l*l+m];
                    if (l && l<=tensor_message_lmax_) for (int g=0;g<G;++g)
                        angle+=tensor[u*G+g]*src[inner[l*G+g]+m];
                    dest[outer[u]+m]+=total*angle;
                }
            }
            if (Pairs) {
                double* sum=x.data()+ep->begin;
                const double* row=dest+ep->begin;
                for (int k=0;k<ep->width;++k) sum[k]+=row[k];
            }
        };
        std::fill(x.begin(),x.end(),0.);
        for (int e=0;e<nb.count;++e) {
            const double* src=state.data()+size_t(nb.inds[e])*width;
            const int b=nb.types[e];
            double* edge=scratch.data()+(derive || batch ? stride*e : 0);
            double* value=edge+H;
            double* dvalue=derive ? value+L*O : nullptr;
            double* angular=derive ? dvalue+L*O : nullptr;
            double* dself=derive ? angular+3*H : nullptr;
            double* jac=derive ? dself+J*G : nullptr;
            harmonics(i,nb,e,edge,angular,false);
            const int match=bonds.key(i,e);
            if (!J) std::fill(signal.begin(),signal.end(),0.);
            else if (match && bilateral.count) {
                const int index=std::abs(match)-1;
                const double* shared=bilateral.output(index);
                const double* direct=pairs.data()+size_t(index)*pair_width+(derive ? 2*P : 0)+(match<0 ? J*G : 0);
                for (int row=0;row<P;++row)
                    signal[row]=shared[row]+project_row(response.weights+row*F,direct,one);
            } else {
                // Reverse ordered pair, evaluated even for periodic self images.
                const double* self=reverse_radial(nb.inds[e],a,b,nb.dists[e]);
                if (self) {
                    if (derive) std::copy_n(self+L*G,J*G,dself);
                } else {
                    inner_radial(b,a,nb.dists[e],1,J+1,v.data(),dself,nullptr);
                    self=v.data();
                }
                double* polar=edge+stride-polar_width;
                const double* forward_self=nullptr;
                if (polar_width) {
                    const double* saved=cached(i,e);
                    if (saved) {
                        forward_self=saved+G;
                        if (derive) std::copy_n(forward_self+L*G,J*G,polar+2*J*G);
                    } else {
                        inner_radial(a,b,nb.dists[e],1,J+1,forward_value.data(),derive ? polar+2*J*G : nullptr,nullptr);
                        forward_self=forward_value.data();
                    }
                }
                if (cross_channels) {
                    const int key=match;
                    if (key<0) {
                        const double* prior=pairs.data()+size_t(-key-1)*pair_width;
                        std::copy_n(prior,P,signal.data());
                        if (derive) std::copy_n(prior+2*P,2*J*G,polar);
                    } else {
                        cross_response.evaluate<false>(response,local+dir_begin,src+dir_begin,self,edge,
                                                       features.data(),polar,forward_self);
                        double* saved=key ? pairs.data()+size_t(key-1)*pair_width : nullptr;
                        if (saved && derive) {
                            std::copy_n(polar+J*G,J*G,saved+2*P);
                            std::copy_n(polar,J*G,saved+2*P+J*G);
                        }
                        for (int row=0;row<P;++row) {
                            const double* w=response.weights+row*F;
                            const double shared=project_row(w+one,features.data()+one,int(F)-one);
                            signal[row]=project_row(w,features.data(),one)+shared;
                            if (saved) saved[row]=project_row(w,polar+J*G,one)+shared;
                        }
                    }
                } else response.forward(local+dir_begin,src+dir_begin,self,edge,features.data(),signal.data(),
                                        forward_self,polar);
            }
            for (int row=0;row<P;++row) signal[row]+=src[signal_begin+slot[row]];
            // X is defined on directed edges, before the outer distance
            // mixer. Its loss is not part of the physical energy or force.
            if (gate_x && J) for (int row=0;row<P;++row)
                gate_x->Accumulate(b,additive[b*P+row],signal[row]);
            if (double* bank=cached_bank(i,e)) {
                raw=bank;
                draw=raw+bank_width;
            } else basis(a,b,false,nb.dists[e],derive,nullptr);
            if (derive && adaptive) std::fill_n(jac,size_t(L)*O*C,0.);
            for (int t=0;t<L*K;++t) {
                const double center=outer_type[a*L*K+t];
                double neighbor=outer_type[b*L*K+t];
                if (!adaptive) {
                    neighbor+=additive[b*L*K+t]*signal[t];
                    if (derive) couplings[t]=center*additive[b*L*K+t];
                }
                factors[t]=center*neighbor;
            }
            if (batch) {
                ep->panel.add(e,nb.count,L,K,N,basis_offset.data(),factors.data(),raw);
                continue;
            }
            if (!outer_rows.w.empty()) {
                if (derive) outer_rows.apply<true,true>(0,L,basis_offset.data(),factors.data(),raw,draw,
                                                        value,dvalue,couplings.data(),jac);
                else outer_rows.apply<false,true>(0,L,basis_offset.data(),factors.data(),raw,draw,value,dvalue);
            } else for (int l=0;l<L;++l) for (int o=0;o<O;++o) {
                const int u=l*O+o;
                double total=0,dr=0;
                for (int k=0;k<K;++k) {
                    const int index=l*K+k, off=basis_offset[index], start=(u*K+k)*N;
                    const double type=factors[index];
                    double row=0,drow=0;
                    if (!adaptive) {
                        row=project_row(out_mix+start,raw+off,N);
                        if (derive) {
                            drow=project_row(out_mix+start,draw+off,N);
                            jac[u*C+k]=row*couplings[index];
                        }
                    } else {
                        for (int n=0;n<N;++n) {
                            double w=out_mix[start+n];
                            const double* amp=amplitude+amp_base[b]+(start+n)*T;
                            for (int t=0;t<T;++t) {
                                const int c=shared_n ? t : n;
                                w+=amp[t]*signal[first[u]+c];
                                if (derive) jac[u*C+c]+=type*raw[off+n]*amp[t];
                            }
                            row+=raw[off+n]*w;
                            if (derive) drow+=draw[off+n]*w;
                        }
                    }
                    total+=row*type;
                    dr+=drow*type;
                }
                value[u]=total;
                if (derive) dvalue[u]=dr;
            }
            add_edge(e,edge,value);
        }

        if (batch) {
            ep->panel.project(nb.count,L,K,N,O,out_mix,scratch.data()+H,stride);
            for (int e=0;e<nb.count;++e) {
                const double* edge=scratch.data()+stride*e;
                add_edge(e,edge,edge+H);
            }
        }
        if (lab.coupling) cg.forward(local,x.data());
        if (lab.wbn) bilinear.forward(x.data());
        if (lab.gram_heads) gram.forward(x.data());
        if (lab.rms_size) rms.forward(x.data());
        if (packed_outer.lanes) packed_outer.apply<false>(sh_products_,outer_start,x.data());
        else evaluate_graph(sh_products_,outer_start,int(sh_products_.size()),x.data());
        if (derive || Pairs) std::fill(dx.begin(),dx.end(),0.);
        const double center=coeff[linear+a],factor=species ? 1. : center;
        double head=0;
        if (Component) {
            // The linear solve works on unscaled features. Its fixed-center
            // option includes the center factor only for the shared readout.
            const int q=column-species_count-(species ? a*alpha_scalar_moments : 0);
            if (q>=0 && q<alpha_scalar_moments) {
                const int id=alpha_moment_mapping[q];
                const double scale=fixed_center ? factor : 1.;
                head=scale*x[id];
                if (derive) dx[id]=scale;
            }
        } else for (int q=0;q<alpha_scalar_moments;++q) {
            const int id=alpha_moment_mapping[q];
            const double w=coeff[linear+species_count+(species ? a*alpha_scalar_moments : 0)+q];
            if (!Pairs) max_linear[q]=std::max(max_linear[q],std::abs(w*x[id]));
            head+=factor*(linear_mults[q]*w*x[id]);
            if (derive || Pairs) dx[id]+=factor*(linear_mults[q]*w);
        }
        if (JointReadoutEnabled()) {
            const auto& graph=joint_readout_graph_;
            std::fill(joint.begin(),joint.end(),0.);
            std::fill(djoint.begin(),djoint.end(),0.);
            for (size_t s=0;s<graph.basic.size();++s) {
                const auto& spec=graph.basic[s];
                const int l=spec[1],m=l+spec[2];
                double sum=0;
                if (!spec[0]) for (int o=0;o<O;++o) sum+=x[outer[l*O+o]+m];
                else for (int g=0;g<G;++g) sum+=local[inner[l*G+g]+m];
                joint[s]=sum*(1./(spec[0] ? G : O));
            }
            evaluate_graph(graph.products,0,int(graph.products.size()),joint.data());
            for (int q=0;q<JointReadoutScalarCount();++q) {
                const int id=graph.scalar_mapping[q];
                const double w=coeff[JointReadoutCoeffIndex(a,q)];
                head+=factor*(w*joint[id]);
                if (derive || Pairs) djoint[id]+=factor*w;
            }
            if (derive || Pairs) {
                if (Pairs) ep->joint.apply(joint.data(),djoint.data());
                else reverse_graph(graph.products,0,int(graph.products.size()),joint.data(),djoint.data());
                for (size_t s=0;s<graph.basic.size();++s) {
                    const auto& spec=graph.basic[s];
                    const int l=spec[1],m=l+spec[2];
                    const double seed_value=djoint[s]*(1./(spec[0] ? G : O));
                    if (!spec[0]) for (int o=0;o<O;++o) dx[outer[l*O+o]+m]+=seed_value;
                    else for (int g=0;g<G;++g) {
                        const int b=inner[l*G+g]+m;
                        if (Pairs) ep->gate[inner_start+b]+=seed_value;
                        else local_adj[b]+=seed_value;
                    }
                }
            }
        }
        if (inner_readout) {
            const int start=InnerReadoutScalarOffset(),offset=TwoLayerGateReadoutCoeffOffset();
            for (int q=0;q<Q+start;++q) {
                head+=center*(coeff[offset+q]*(q<start ? 1. : local[q_begin+q-start]));
                if (derive && q>=start) local_adj[q_begin+q-start]+=center*coeff[offset+q];
            }
        }
        if (Pairs) {
            ep->site[i]=center+coeff[a]+head;
            ep->outer.apply(x.data(),dx.data());
            if (lab.rms_size) rms.project_pairs(dx.data());
            if (lab.gram_heads) gram.project_pairs(dx.data());
            if (lab.wbn) bilinear.project_pairs(dx.data());
            if (lab.coupling) cg.project_pairs(dx.data());
            ep->reduce(i,nb,dx.data());
            if (!ep->gate.empty()) {
                if (inner_readout) {
                    std::fill(x.begin(),x.end(),0.);
                    std::copy_n(local,G*H,x.data()+inner_start);
                    evaluate_graph(sh_products_,g0,g1,x.data());
                    const int off=TwoLayerGateReadoutCoeffOffset()+InnerReadoutScalarOffset();
                    for (int q=0;q<Q;++q) ep->gate[scalar[q]]+=center*coeff[off+q];
                    ep->inner.apply(x.data(),ep->gate.data());
                }
                for (int e=0;e<nb.count;++e) {
                    harmonics(i,nb,e,y.data(),nullptr,false);
                    const double* values=cached(i,e);
                    if (!values) {
                        inner_radial(a,nb.types[e],nb.dists[e],0,L,v.data(),nullptr,nullptr);
                        values=v.data();
                    }
                    double sum=0.;
                    for (int l=0;l<L;++l) for (int g=0;g<G;++g) {
                        const int u=l*G+g;
                        sum+=values[u]*effective_pair_detail::contract(
                            y.data()+l*l,ep->gate.data()+inner_start+inner[u],2*l+1);
                    }
                    ep->directed[ep->start[i]+e]+=sum;
                }
            }
            continue;
        }
        cfg.cal_se0[i]=head;
        cfg.cal_se[i]=Component ? head : center+coeff[a]+head;
        cfg.energy+=cfg.cal_se[i];
        if (!derive) continue;

        if (packed_outer.lanes) packed_outer.apply<true>(sh_products_,outer_start,dx.data());
        else reverse_graph(sh_products_,outer_start,int(sh_products_.size()),x.data(),dx.data());
        if (lab.rms_size) rms.reverse(dx.data(),nullptr);
        if (lab.coupling) cg.reverse(local_adj,dx.data(),nullptr);
        if (lab.wbn) bilinear.reverse(dx.data(),nullptr);
        if (lab.gram_heads) gram.reverse(dx.data(),nullptr);
        for (int e=0;e<nb.count;++e) {
            const double* src=state.data()+size_t(nb.inds[e])*width;
            double* src_adj=adj.data()+size_t(nb.inds[e])*width;
            const double* edge=scratch.data()+stride*e;
            const double* value=edge+H;
            const double* dvalue=value+L*O;
            const double* angular=dvalue+L*O;
            const double* dself=angular+3*H;
            const double* jac=dself+J*G;
            std::array<double,3> grad={};
            double dr=0;
            std::fill(seed.begin(),seed.end(),0.);
            if(lab.sides) {
                transverse.edge<true>(i,nb.inds[e],edge,value,nullptr,dx.data(),td.data(),nullptr,e);
                for(int h=1;h<transverse.angle_count();++h) for(int a=0;a<3;++a)grad[a]+=td[h]*angular[3*h+a];
            }
            if(lab.focus) focus.forward(value);
            for (int l=0;l<L;++l) for (int o=0;o<O;++o) {
                const int u=l*O+o;
                double weight=0;
                const double factor=attention ? att.scale[att.index(e,l,o)] : 1.;
                if(l<transverse.ordinary)for (int m=0;m<=2*l;++m) {
                    const double d=dx[outer[u]+m], angle_adj=d*(lab.focus ? focus.v[u] : value[u]*factor);
                    double angle=edge[l*l+m];
                    if (l && l<=tensor_message_lmax_) for (int g=0;g<G;++g) {
                        const int id=inner[l*G+g]+m;
                        angle+=tensor[u*G+g]*src[id];
                        src_adj[id]+=angle_adj*tensor[u*G+g];
                    }
                    weight+=d*angle;
                    for (int p=0;p<3;++p) grad[p]+=angle_adj*angular[3*(l*l+m)+p];
                }
                if (attention) {
                    att.dscale[att.index(e,l,o)]+=weight*value[u];
                    weight*=factor;
                }
                if(lab.sides) weight+=transverse.dv[u];
                if(lab.focus) {focus.dv[u]=weight;continue;}
                dr+=weight*dvalue[u];
                for (int c=0;c<C;++c) seed[first[u]+c]+=weight*jac[u*C+c];
            }
            if(lab.focus) {
                focus.reverse(value,nullptr);
                for(int u=0;u<L*O;++u) {
                    dr+=focus.dv[u]*dvalue[u];
                    for(int c=0;c<C;++c) seed[first[u]+c]+=focus.dv[u]*jac[u*C+c];
                }
            }
            for (int row=0;row<P;++row) src_adj[signal_begin+slot[row]]+=seed[row];
            if (cross_channels) {
                const int key=bonds.key(i,e);
                if (key && bilateral.count) {
                    double* p=pairs.data()+size_t(std::abs(key)-1)*pair_width;
                    std::copy_n(seed.data(),P,p+(key>0 ? 0 : P));
                } else if (key>0) {
                    std::copy_n(seed.data(),P,pairs.data()+size_t(key-1)*pair_width+P);
                } else {
                    const double* prior=key ? pairs.data()+size_t(-key-1)*pair_width+P : nullptr;
                    adjoint(seed.data(),prior,nullptr);
                    double* polar=scratch.data()+stride*(e+1)-polar_width;
                    dr+=cross_response.evaluate<true>(response,local+dir_begin,src+dir_begin,dself,edge,
                        features.data(),polar,polar+2*J*G,angular,
                        local_adj+dir_begin,src_adj+dir_begin,&grad,prior ? reverse_direct.data() : nullptr);
                }
            } else if (J) dr+=response.reverse(local+dir_begin,src+dir_begin,dself,edge,angular,seed.data(),
                                 features.data(),local_adj+dir_begin,src_adj+dir_begin,grad,edge+stride-polar_width);
            scatter(i,nb,e,dr,grad);
        }
        if (attention) {
            att.reverse(i,nb,nullptr);
            for(int e=0;e<nb.count;++e) {
                std::array<double,3> zero={};
                if (att.angular) zero=att.axis.angle_grad[e];
                scatter(i,nb,e,att.dr[e],zero);
            }
        }
    }
    if (!derive) return;
    if (attention) att.finish(adj);
    if (lab.sides) transverse.finish(atoms,adj.data(),width);

    if (bilateral.count) {
        for (int k=0;k<bonds.count;++k) {
            const double* p=pairs.data()+size_t(k)*pair_width;
            double* output=bilateral.output(k);
            for (int r=0;r<P;++r) output[r]=p[r]+p[P+r];
        }
        bilateral.reverse();
        pair_pass(true);
    }
    if (gate_batch.count) {
        for (int i=0;i<atoms;++i)
            std::copy_n(adj.data()+size_t(i)*width+signal_begin,P,gate_batch.output(i));
        gate_batch.reverse();
    }
    // Only after all outer centers have contributed can the gate adjoints
    // be propagated. This includes both endpoints on a periodic self edge.
    for (int i=0;i<atoms;++i) {
        const auto& nb=neighborhoods[i];
        const double* local=state.data()+size_t(i)*width;
        double* d=adj.data()+size_t(i)*width;
        std::fill(x.begin(),x.end(),0.);
        std::fill(dx.begin(),dx.end(),0.);
        std::copy_n(local,G*H,x.data()+inner_start);
        evaluate_graph(sh_products_,g0,g1,x.data());
        if (inner_readout) for (int q=0;q<Q;++q) dx[scalar[q]]+=d[q_begin+q];
        if (bottleneck) for (int a=0;a<P;++a) for (int k=0;k<K;++k)
            d[hidden_begin+k]+=projection[K*Q+a*K+k]*d[signal_begin+a];
        if (gate_batch.count) {
            const double* row=gate_batch.input(i);
            for (int q=0;q<Q;++q) dx[scalar[q]]+=row[q];
        } else for (int a=0;a<(bottleneck ? K : P);++a) {
            const int idx=(bottleneck ? hidden_begin : signal_begin)+a;
            double weight=d[idx];
            if (bottleneck || tanh_projection) weight*=1.-local[idx]*local[idx];
            for (int q=0;q<Q;++q) dx[scalar[q]]+=weight*projection[a*Q+q];
        }
        reverse_graph(sh_products_,g0,g1,x.data(),dx.data());
        for (int h=0;h<G*H;++h) d[h]+=dx[inner_start+h];
        for (int e=0;e<nb.count;++e) {
            harmonics(i,nb,e,y.data(),dy.data(),false);
            const double* saved=cached(i,e);
            if (!saved) inner_radial(nb.my_type,nb.types[e],nb.dists[e],0,L,v.data(),dv.data(),nullptr);
            const double* values=saved ? saved : v.data();
            const double* deriv=saved ? saved+L*G : dv.data();
            std::array<double,3> grad={};
            double dr=0;
            for (int l=0;l<L;++l) for (int g=0;g<G;++g) {
                const int u=l*G+g;
                double weight=0;
                for (int m=0;m<=2*l;++m) {
                    const double s=d[inner[u]+m];
                    weight+=s*y[l*l+m];
                    for (int p=0;p<3;++p) grad[p]+=s*values[u]*dy[3*(l*l+m)+p];
                }
                dr+=weight*deriv[u];
            }
            scatter(i,nb,e,dr,grad);
        }
    }
}
