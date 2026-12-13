// Shared angular primitives and prediction. All model-dependent views are built from the current
// regression vector. No shadow model or persistent edge/parameter cache.
namespace directional_gate {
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
// The 1.24 bank stores [l,k,column]. Each pair starts a lambda-major
// group of channel pairs. Exchange always swaps rank AND radial channel.
struct CrossPlan {
    struct Pair {
        int j,h,begin,stride;
        sus2::directional::CoupledBlock block;
        Pair(int s,int a,int b,int cap,int offset,int span)
            : j(a),h(b),begin(offset),stride(span),block(s,a,b,cap) {}
    };
    std::vector<Pair> pairs;
    int rank,one=0;
    CrossPlan(const std::string& text,int G) : rank(G) {
        if (text.empty()) return;
        const auto limits=sus2::directional::Limits::Parse(text);
        int index=one=limits.one_sided()*G;
        for (int j=1;j<=limits.smaller();++j)
            for (int h=j;h<=limits.order() && h-j<=limits.lambda;++h) {
                int span=j==h ? int(1LL*G*(G+1LL)/2) : G*G;
                pairs.emplace_back(limits.order(),j,h,limits.lambda,index,span);
                index+=span*pairs.back().block.width;
            }
        if (index!=limits.CrossWidth(G)) ERROR("Inconsistent directional channel width");
    }
    template<class Fn>
    void visit(const Fn& f) const {
        for (const auto& d:pairs) {
            int idx=d.begin;
            for (int a=0;a<rank;++a)
                for (int b=d.j==d.h ? a : 0;b<rank;++b) f(d,a,b,idx++);
        }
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
    ReverseIndex(const Neighborhoods& nb,size_t bytes,size_t limit) {
        if (!limit) return;
        const int n=nb.size();
        size_t edges=0;
        for (int i=0;i<n;++i) edges+=nb[i].count;
        if (edges/2>limit/bytes || !edges) return;
        start.resize(n+1);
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
                break;
            }
        }
    }
    int key(int i,int e) const { return index.empty()?0:index[start[i]+e]; }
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

// Dense projections over many short environments. Values and tangents
// occupy separate rows of the same matrix, so prediction, the training
// forward and its pullback use the same BLAS interface. Never keep a
// buffer across calls. Small or very large cases use the streamed path.
struct ProjectionBatch {
    const int rows,cols,stride;
    const double* w;
    int count=0;
    std::vector<double> x,y;
    ProjectionBatch(size_t n,int outputs,int inputs,const double* weights,int leading=0)
        : rows(outputs),cols(inputs),stride(leading ? leading : inputs),w(weights) {
        const size_t max_values=16u*1024*1024/sizeof(double);
        if (n<4 || size_t(rows)*cols<512 || n>max_values/(size_t(rows)+cols)) return;
        const char* flag=std::getenv("SUS2_SL_CROSS_BATCH");
        if (flag && !std::strcmp(flag,"0")) return;
        count=int(n);
        x.resize(n*cols); y.resize(n*rows);
    }
    double* input(int i)  { return x.data()+size_t(i)*cols; }
    double* output(int i) { return y.data()+size_t(i)*rows; }
    void forward() {
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,count,rows,cols,1.,
                    x.data(),cols,w,stride,0.,y.data(),rows);
    }
    // Output seeds replace the primal output. Recycle the input only
    // after its contribution to dW has been accumulated.
    void reverse(double* dw=nullptr) {
        if (dw)
            cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,rows,cols,count,1.,
                        y.data(),rows,x.data(),cols,1.,dw,stride);
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,count,cols,rows,1.,
                    y.data(),rows,w,stride,0.,x.data(),cols);
    }
};

// Four independent partial sums avoid a long scalar FMA chain and do
// not assume any alignment, rank multiple or vector instruction set.
inline double project_row(const double* w,const double* x,int count) {
    int t=0;
    double p=0.,q=0.,r=0.,s=0.;
    for (;t+3<count;t+=4) {
        p+=w[t]*x[t]; q+=w[t+1]*x[t+1];
        r+=w[t+2]*x[t+2]; s+=w[t+3]*x[t+3];
    }
    double sum=(p+q)+(r+s);
    for (;t<count;++t) sum+=w[t]*x[t];
    return sum;
}

// This is the single channel/rank/lambda contraction for both prediction
// and tangent training. Axial and transverse terms use the same block.
template<class Scalar>
struct CoupledChannels {
    CrossPlan plan;
    using Row=std::array<Scalar,25>;
    std::vector<Row> i,j,di,dj;
    CoupledChannels(const std::string& text,int G)
        : plan(text,G),i(text.empty()?0:G),j(i.size()),di(i.size()),dj(i.size()) {}
    template<bool Back>
    void couple(const Scalar* recv,const Scalar* send,Scalar* f) {
        const int G=plan.rank;
        plan.visit([&](const CrossPlan::Pair& d,int a,int b,int idx) {
            const int x=d.j*(d.j+1),z=d.h*(d.h+1),u=(d.j-1)*G+a,v=(d.h-1)*G+b;
            const double sign=(d.h-d.j)%2 ? -1. : 1.;
            Scalar q[5]={};
            if (Back) {
                for (int m=0;m<=d.j;++m)
                    for (int t=0;t<d.block.width;++t)
                        q[m]+=d.block.matrix[m][t]*f[idx+t*d.stride];
                di[a][x]+=.5*q[0]*send[v]; dj[b][z]+=.5*q[0]*recv[u];
                di[b][z]+=.5*q[0]*send[u]; dj[a][x]+=.5*q[0]*recv[v];
            } else q[0]=.5*(recv[u]*send[v]+recv[v]*send[u]);
            for (int m=1;m<=d.j;++m) for (int delta=-m;delta<=m;delta+=2*m) {
                const int p=x+delta,r=z+delta;
                if (Back) {
                    di[a][p]+=.5*q[m]*j[b][r]; dj[b][r]+=.5*q[m]*i[a][p];
                    di[b][r]+=.5*sign*q[m]*j[a][p]; dj[a][p]+=.5*sign*q[m]*i[b][r];
                } else q[m]+=.5*(i[a][p]*j[b][r]+sign*i[b][r]*j[a][p]);
            }
            if (!Back) {
                for (int t=0;t<d.block.width;++t) {
                    Scalar value{};
                    for (int m=0;m<=d.j;++m) value+=d.block.matrix[m][t]*q[m];
                    f[idx+t*d.stride]=value;
                }
            }
        });
    }
};

// Independent CPU prediction. Rotate each endpoint once per (j,g).
// The derivative of a change of bond direction is the two endpoint
// torques in the common frame. No derivative of a roll convention.
struct ChannelResponse : CoupledChannels<double> {
    using CoupledChannels<double>::CoupledChannels;

    template<bool Back>
    double evaluate(const sus2_azimuth::Response& view,const double* center,const double* source,
                    const double* self,const double* y,double* f,double* polar,
                    const double* forward=nullptr,const double* dy=nullptr,
                    double* dc=nullptr,double* ds=nullptr,std::array<double,3>* grad=nullptr,
                    const double* reverse_direct=nullptr) {
        const int s=view.dir_lmax_,G=plan.rank,N=s*G;
        double* send=polar;
        double* recv=polar+N;
        sus2_azimuth::BondFrame frame(y);
        for (int l=1;l<=s;++l) frame.degree(l,y,view.factor(l));
        for (int g=0;g<G;++g) {
            auto a=i[g].data(), b=j[g].data();
            const int p=view.offset(1,g);
            frame.rotate<1>(center+p,source+p,a,b);
            if (s>=2) frame.rotate<2>(center+view.offset(2,g),source+view.offset(2,g),a,b);
            if (s>=3) frame.rotate<3>(center+view.offset(3,g),source+view.offset(3,g),a,b);
            if (s>=4) frame.rotate<4>(center+view.offset(4,g),source+view.offset(4,g),a,b);
            if (Back) { di[g].fill(0.); dj[g].fill(0.); }
            for (int l=1;l<=s;++l) {
                const int k=l*(l+1),u=(l-1)*G+g;
                if (!Back) {
                    send[u]=(l%2 ? -b[k] : b[k])-self[u];
                    recv[u]=a[k]-forward[u];
                    if (u<plan.one) f[u]=send[u];
                } else if (u<plan.one) {
                    dj[g][k]=f[u];
                    if (reverse_direct) di[g][k]=reverse_direct[u];
                }
            }
        }
        couple<Back>(recv,send,f);
        if (!Back) return 0.;
        double dr=0.,torque[2]={};
        for (int g=0;g<G;++g) {
            for (int l=1;l<=s;++l) {
                const int k=l*(l+1),u=(l-1)*G+g;
                dr-=di[g][k]*forward[u]+dj[g][k]*self[u];
                if (l%2) dj[g][k]*=-1.;
            }
            const double* a=i[g].data(), *b=j[g].data(), *da=di[g].data(), *db=dj[g].data();
            int p=view.offset(1,g);
            frame.back<1>(a,b,da,db,dc+p,ds+p,torque);
            if (s>=2) {p=view.offset(2,g); frame.back<2>(a,b,da,db,dc+p,ds+p,torque);}
            if (s>=3) {p=view.offset(3,g); frame.back<3>(a,b,da,db,dc+p,ds+p,torque);}
            if (s>=4) {p=view.offset(4,g); frame.back<4>(a,b,da,db,dc+p,ds+p,torque);}
        }
        frame.pull_axis(torque,dy,*grad);
        return dr;
    }
};
} // namespace directional_gate

void MLMTPR::PredictDirectionalGate(Configuration& cfg,const Neighborhoods& neighborhoods,
                                   bool forces,bool stress,DirectionalGateX* gate_x)
{
    using namespace directional_gate;
    const bool derive=forces || stress;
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
    const size_t bank_width=size_t(blocks)*N;
    std::vector<double> bank_scratch(2*bank_width);
    double* raw=bank_scratch.data();
    double* draw=raw+bank_width;
    auto basis = [&](int a,int b,bool gate,double r,bool derivatives,double* shared) {
        raw=shared ? shared : bank_scratch.data();
        draw=raw+bank_width;
        for (int block=0;block<blocks;++block) {
            const int warp=radial_eval_to_scaling_block_[block];
            const int slope=gate ? TwoLayerGateScalingSlopeOffset(warp,a,b) : ScalingSlopeOffset(warp,a,b);
            const int shift=gate ? TwoLayerGateScalingShiftOffset(warp,a,b) : ScalingShiftOffset(warp,a,b);
            p_RadialBasis->RB_CalcForCutoff(r,coeff[slope],coeff[shift],radial_eval_to_basis_k_[block],
                                           cutoff[block],derivatives ? 1 : 0);
            for (int n=0;n<N;++n) {
                raw[block*N+n]=scaling*p_RadialBasis->rb_vals[n];
                if (derivatives) draw[block*N+n]=scaling*p_RadialBasis->rb_ders[n];
            }
        }
    };
    auto inner_radial = [&](int a,int b,double r,int begin,int end,double* v,double* d,double* shared) {
        basis(a,b,true,r,d!=nullptr,shared);
        for (int l=begin;l<end;++l) for (int g=0;g<G;++g) {
            double value=0,dr=0;
            for (int k=0;k<K;++k) {
                const int index=l*K+k, off=basis_offset[index];
                const double* w=in_mix+((l*G+g)*K+k)*N;
                double row=0,drow=0;
                for (int n=0;n<N;++n) {
                    row+=w[n]*raw[off+n];
                    if (d) drow+=w[n]*draw[off+n];
                }
                const double weight=gate_type[a*L*K+index]*gate_type[b*L*K+index];
                value+=weight*row;
                dr+=weight*drow;
            }
            v[(l-begin)*G+g]=value;
            if (d) d[(l-begin)*G+g]=dr;
        }
    };
    auto harmonics = [&](const Neighborhood& nb,int e,double* y,double* dy) {
        RDM0Angular::Eval(&nb.vecs[e][0],nb.dists[e],L-1,y,dy);
        for (int l=0;l<L;++l) for (int h=l*l;h<(l+1)*(l+1);++h) {
            y[h]*=pole[l];
            if (dy) for (int a=0;a<3;++a) dy[3*h+a]*=pole[l];
        }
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
    std::vector<double> radial(base.back()*row_width);
    std::vector<int> by_distance(base.back());
    // With tied ordered scaling the same directed radial bank feeds both
    // layers. Keep as many complete banks as fit in the remaining budget.
    const size_t bank_row=bank_width*(derive ? 2 : 1);
    const size_t spare=budget-radial.size()*sizeof(double)-by_distance.size()*sizeof(int);
    const size_t banks=cross_channels && !TwoLayerGateUsesDecoupledScaling() && bank_row
                       ? std::min(base.back(),spare/(sizeof(double)*bank_row)) : 0;
    std::vector<double> shared_basis(banks*bank_row);
    auto cached_bank=[&](int i,int e) -> double* {
        const size_t id=base[i]+e;
        return id<banks ? shared_basis.data()+id*bank_row : nullptr;
    };
    auto cached = [&](int i,int e) -> double* {
        return base[i]+e<base[i+1] ? radial.data()+(base[i]+e)*row_width : nullptr;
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
    std::vector<double> x(alpha_moments_count),dx(x.size()),v(L*G),dv(L*G),y(H),dy(3*H);
    const int g0=two_layer_gate_k_rank_product_begin_, g1=two_layer_gate_k_rank_product_end_;
    ProjectionBatch gate_batch(cross_channels && !bottleneck ? atoms : 0,P,Q,projection);
    for (int i=0;i<atoms;++i) {
        const auto& nb=neighborhoods[i];
        double* local=state.data()+size_t(i)*width;
        std::fill(x.begin(),x.end(),0.);
        for (int e=0;e<nb.count;++e) {
            harmonics(nb,e,y.data(),nullptr);
            double* saved=cached(i,e);
            if (saved) by_distance[base[i]+e]=e;
            double* values=saved ? saved : v.data();
            inner_radial(nb.my_type,nb.types[e],nb.dists[e],0,L,values,
                         derive ? (saved ? saved+L*G : dv.data()) : nullptr,cached_bank(i,e));
            for (int l=0;l<L;++l) for (int g=0;g<G;++g) {
                double* z=x.data()+inner_start+inner[l*G+g];
                for (int m=0;m<=2*l;++m) z[m]+=values[l*G+g]*y[l*l+m];
            }
        }
        if (base[i]<base[i+1])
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
                harmonics(nb,e,y.data(),back ? dy.data() : nullptr);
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
    std::vector<double> joint(joint_readout_graph_.moments_count),djoint(joint.size());
    for (int i=0;i<atoms;++i) {
        const auto& nb=neighborhoods[i];
        const int a=nb.my_type;
        const double* local=state.data()+size_t(i)*width;
        double* local_adj=derive ? adj.data()+size_t(i)*width : nullptr;
        scratch.resize(stride*(derive ? nb.count : 1));
        std::fill(x.begin(),x.end(),0.);
        for (int e=0;e<nb.count;++e) {
            const double* src=state.data()+size_t(nb.inds[e])*width;
            const int b=nb.types[e];
            double* edge=scratch.data()+(derive ? stride*e : 0);
            double* value=edge+H;
            double* dvalue=derive ? value+L*O : nullptr;
            double* angular=derive ? dvalue+L*O : nullptr;
            double* dself=derive ? angular+3*H : nullptr;
            double* jac=derive ? dself+J*G : nullptr;
            harmonics(nb,e,edge,angular);
            const int match=bonds.key(i,e);
            if (match && bilateral.count) {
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
            if (gate_x) for (int row=0;row<P;++row)
                gate_x->Accumulate(b,additive[b*P+row],signal[row]);
            if (double* bank=cached_bank(i,e)) {
                raw=bank;
                draw=raw+bank_width;
            } else basis(a,b,false,nb.dists[e],derive,nullptr);
            if (derive && adaptive) std::fill_n(jac,size_t(L)*O*C,0.);
            for (int l=0;l<L;++l) for (int o=0;o<O;++o) {
                const int u=l*O+o;
                double total=0,dr=0;
                for (int k=0;k<K;++k) {
                    const int index=l*K+k, off=basis_offset[index], start=(u*K+k)*N;
                    const double center=outer_type[a*L*K+index];
                    double neighbor=outer_type[b*L*K+index];
                    if (!adaptive) neighbor+=additive[b*L*K+index]*signal[index];
                    const double type=center*neighbor;
                    double row=0,drow=0;
                    for (int n=0;n<N;++n) {
                        double w=out_mix[start+n];
                        if (adaptive) {
                            const double* amp=amplitude+amp_base[b]+(start+n)*T;
                            for (int t=0;t<T;++t) {
                                const int c=shared_n ? t : n;
                                w+=amp[t]*signal[first[u]+c];
                                if (derive) jac[u*C+c]+=type*raw[off+n]*amp[t];
                            }
                        }
                        row+=raw[off+n]*w;
                        if (derive) drow+=draw[off+n]*w;
                    }
                    if (derive && !adaptive) jac[u*C+k]=row*center*additive[b*L*K+index];
                    total+=row*type;
                    dr+=drow*type;
                }
                value[u]=total;
                if (derive) dvalue[u]=dr;
                for (int m=0;m<=2*l;++m) {
                    double angle=edge[l*l+m];
                    if (l && l<=tensor_message_lmax_) for (int g=0;g<G;++g)
                        angle+=tensor[u*G+g]*src[inner[l*G+g]+m];
                    x[outer[u]+m]+=total*angle;
                }
            }
        }

        evaluate_graph(sh_products_,outer_start,int(sh_products_.size()),x.data());
        if (derive) std::fill(dx.begin(),dx.end(),0.);
        const double center=coeff[linear+a],factor=species ? 1. : center;
        double head=0;
        for (int q=0;q<alpha_scalar_moments;++q) {
            const int id=alpha_moment_mapping[q];
            const double w=coeff[linear+species_count+(species ? a*alpha_scalar_moments : 0)+q];
            max_linear[q]=std::max(max_linear[q],std::abs(w*x[id]));
            head+=factor*(linear_mults[q]*w*x[id]);
            if (derive) dx[id]+=factor*(linear_mults[q]*w);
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
                if (derive) djoint[id]+=factor*w;
            }
            if (derive) {
                reverse_graph(graph.products,0,int(graph.products.size()),joint.data(),djoint.data());
                for (size_t s=0;s<graph.basic.size();++s) {
                    const auto& spec=graph.basic[s];
                    const int l=spec[1],m=l+spec[2];
                    const double seed_value=djoint[s]*(1./(spec[0] ? G : O));
                    if (!spec[0]) for (int o=0;o<O;++o) dx[outer[l*O+o]+m]+=seed_value;
                    else for (int g=0;g<G;++g) local_adj[inner[l*G+g]+m]+=seed_value;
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
        cfg.cal_se0[i]=head;
        cfg.cal_se[i]=center+coeff[a]+head;
        cfg.energy+=cfg.cal_se[i];
        if (!derive) continue;

        reverse_graph(sh_products_,outer_start,int(sh_products_.size()),x.data(),dx.data());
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
            for (int l=0;l<L;++l) for (int o=0;o<O;++o) {
                const int u=l*O+o;
                double weight=0;
                for (int m=0;m<=2*l;++m) {
                    const double d=dx[outer[u]+m], angle_adj=d*value[u];
                    double angle=edge[l*l+m];
                    if (l && l<=tensor_message_lmax_) for (int g=0;g<G;++g) {
                        const int id=inner[l*G+g]+m;
                        angle+=tensor[u*G+g]*src[id];
                        src_adj[id]+=angle_adj*tensor[u*G+g];
                    }
                    weight+=d*angle;
                    for (int p=0;p<3;++p) grad[p]+=angle_adj*angular[3*(l*l+m)+p];
                }
                dr+=weight*dvalue[u];
                for (int c=0;c<C;++c) seed[first[u]+c]+=weight*jac[u*C+c];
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
            } else dr+=response.reverse(local+dir_begin,src+dir_begin,dself,edge,angular,seed.data(),
                                 features.data(),local_adj+dir_begin,src_adj+dir_begin,grad,edge+stride-polar_width);
            scatter(i,nb,e,dr,grad);
        }
    }
    if (!derive) return;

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
            harmonics(nb,e,y.data(),dy.data());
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
