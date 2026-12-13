// Prediction only. All model-dependent views are built from the current
// regression vector. No shadow model or persistent edge/parameter cache.
namespace directional_gate {
template<class Term>
void evaluate_graph(const std::vector<Term>& terms,int first,int end,double* x)
{
    for (int k=first;k<end;++k) {
        const auto& t=terms[k];
        x[t.target]+=t.coeff*x[t.left]*x[t.right];
    }
}
template<class Term>
void reverse_graph(const std::vector<Term>& terms,int first,int end,const double* x,double* d)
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

// Independent CPU prediction. Rotate each endpoint once per (j,g).
// The derivative of a change of bond direction is the two endpoint
// torques in the common frame. No derivative of a roll convention.
struct ChannelResponse {
    CrossPlan plan;
    using Row=std::array<double,25>;
    std::vector<Row> i,j,di,dj;
    ChannelResponse(const std::string& text,int G)
        : plan(text,G),i(text.empty()?0:G),j(i.size()),di(i.size()),dj(i.size()) {}

    template<bool Back>
    double evaluate(const sus2_azimuth::Response& view,const double* center,const double* source,
                    const double* self,const double* y,double* f,double* polar,
                    const double* forward=nullptr,const double* dy=nullptr,
                    double* dc=nullptr,double* ds=nullptr,std::array<double,3>* grad=nullptr) {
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
                } else if (u<plan.one) dj[g][k]=f[u];
            }
        }
        plan.visit([&](const CrossPlan::Pair& d,int a,int b,int idx) {
            const int x=d.j*(d.j+1),z=d.h*(d.h+1),u=(d.j-1)*G+a,v=(d.h-1)*G+b;
            const double sign=(d.h-d.j)%2 ? -1. : 1.;
            double q[5]={};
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
                double columns[5];
                d.block.reduce(q,columns,false);
                for (int t=0;t<d.block.width;++t) f[idx+t*d.stride]=columns[t];
            }
        });
        if (!Back) return 0.;
        double dr=0.,torque[2]={};
        for (int g=0;g<G;++g) {
            for (int l=1;l<=s;++l) {
                const int k=l*(l+1),u=(l-1)*G+g;
                dr-=di[g][k]*polar[2*N+u]+dj[g][k]*self[u];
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
                                   bool forces,bool stress)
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
    std::vector<double> raw(size_t(blocks)*N),draw(raw.size());
    auto basis = [&](int a,int b,bool gate,double r,bool derivatives) {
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
    auto inner_radial = [&](int a,int b,double r,int begin,int end,double* v,double* d) {
        basis(a,b,true,r,d!=nullptr);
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
    const char* cache=std::getenv("SUS2_SL_STEP_RADIAL_CACHE");
    size_t budget=cache && !std::strcmp(cache,"0") ? 0 : 64u*1024*1024;
    if (const char* mb=std::getenv("SUS2_SL_STEP_RADIAL_CACHE_MB")) {
        char* end=nullptr;
        const unsigned long long limit=std::strtoull(mb,&end,10);
        if (*mb && !*end && limit<64) budget=std::min(budget,size_t(limit)*1024*1024);
    }
    const size_t capacity=budget/(row_width*sizeof(double)+sizeof(int));
    std::vector<size_t> base(size_t(atoms)+1);
    for (int i=0;i<atoms;++i) base[i+1]=std::min(capacity,base[i]+neighborhoods[i].count);
    std::vector<double> radial(base.back()*row_width);
    std::vector<int> by_distance(base.back());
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
                         derive ? (saved ? saved+L*G : dv.data()) : nullptr);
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
        for (int a=0;a<(bottleneck ? K : P);++a) {
            double s=0;
            for (int q=0;q<Q;++q) s+=projection[a*Q+q]*x[scalar[q]];
            local[(bottleneck ? hidden_begin : signal_begin)+a]=(bottleneck || tanh_projection) ? std::tanh(s) : s;
        }
        if (bottleneck) for (int a=0;a<P;++a) for (int k=0;k<K;++k)
            local[signal_begin+a]+=projection[K*Q+a*K+k]*local[hidden_begin+k];
    }

    // Only one center's edge derivatives are retained. The compact
    // Jacobian maps projected coefficients to the L*O radial sums.
    const size_t polar_width=DirectionalGateJoint() ? size_t(3)*J*G : 0;
    const size_t stride=polar_width+(derive ? 4*H+J*G+size_t(L)*O*(2+C) : H+L*O);
    std::vector<double> forward_value(polar_width ? J*G : 0);
    std::vector<double> scratch,features(F),signal(P),seed(P);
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
            // Reverse ordered pair, evaluated even for periodic self images.
            const double* self=reverse_radial(nb.inds[e],a,b,nb.dists[e]);
            if (self) {
                if (derive) std::copy_n(self+L*G,J*G,dself);
            } else {
                inner_radial(b,a,nb.dists[e],1,J+1,v.data(),dself);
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
                    inner_radial(a,b,nb.dists[e],1,J+1,forward_value.data(),derive ? polar+2*J*G : nullptr);
                    forward_self=forward_value.data();
                }
            }
            if (cross_channels) {
                cross_response.evaluate<false>(response,local+dir_begin,src+dir_begin,self,edge,
                                               features.data(),polar,forward_self);
                for (int row=0;row<P;++row) {
                    double v=0.;
                    for (size_t u=0;u<F;++u) v+=response.weights[row*F+u]*features[u];
                    signal[row]=v;
                }
            } else response.forward(local+dir_begin,src+dir_begin,self,edge,features.data(),signal.data(),
                                    forward_self,polar);
            for (int row=0;row<P;++row) signal[row]+=src[signal_begin+slot[row]];
            basis(a,b,false,nb.dists[e],derive);
            if (derive) std::fill_n(jac,size_t(L)*O*C,0.);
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
                std::fill(features.begin(),features.end(),0.);
                for (int row=0;row<P;++row)
                    for (size_t u=0;u<F;++u) features[u]+=seed[row]*response.weights[row*F+u];
                dr+=cross_response.evaluate<true>(response,local+dir_begin,src+dir_begin,dself,edge,
                    features.data(),scratch.data()+stride*(e+1)-polar_width,nullptr,angular,local_adj+dir_begin,src_adj+dir_begin,&grad);
            } else dr+=response.reverse(local+dir_begin,src+dir_begin,dself,edge,angular,seed.data(),
                                 features.data(),local_adj+dir_begin,src_adj+dir_begin,grad,edge+stride-polar_width);
            scatter(i,nb,e,dr,grad);
        }
    }
    if (!derive) return;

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
        for (int a=0;a<(bottleneck ? K : P);++a) {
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
            if (!saved) inner_radial(nb.my_type,nb.types[e],nb.dists[e],0,L,v.data(),dv.data());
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
