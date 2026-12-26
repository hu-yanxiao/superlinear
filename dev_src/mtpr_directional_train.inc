// Exact mixed parameter derivatives for Effect 1.24. A primal is
// (x, D_v x), where v is the fixed force/virial loss direction in the
// neighborhood. An adjoint here is (dL/d(D_v x), dL/dx), the reverse
// order of Program::adj. Consequently a product pulls back by the SAME
// dual multiplication, and a parameter with no tangent reads the dot slot.
// No tape node, coordinate Hessian or parameter-by-coordinate array.
namespace directional_gate {
inline Dual weighted_sum(const double* w,const Dual* x,int n) {
    Dual sum;
    for (int k=0;k<n;++k) sum+=w[k]*x[k];
    return sum;
}
inline void pull_sum(const double* w,double* dw,const Dual* x,Dual* dx,int n,Dual seed) {
    for (int k=0;k<n;++k) {
        dw[k]+=(seed*x[k]).dot;
        dx[k]+=w[k]*seed;
    }
}


// Inner or outer mixer for a complete neighborhood. Each row contains one edge's
// species-modulated radial coefficients followed by a separate tangent row.
// This is the same K*N -> rank projection at each l, regardless of whether a
// directional response has been added. Buffers are reused across centers.
struct MixerBatch {
    const int L,K,N,B;
    int R=0,count=0;
    const size_t limit;
    std::vector<double> x,y;
    MixerBatch(int shells,int inputs,int basis,int outputs)
        :L(shells),K(inputs),N(basis),B(K*N),
         limit(cache_bytes("SUS2_SL_MIX_BATCH_MB",4)/(2*sizeof(double)*L*(size_t(B)+outputs))) {}
    bool start(int edges,int rank,bool tied) {
        R=rank;
        count=tied && edges>=8 && size_t(edges)<=limit && B*R>=192 ? edges : 0;
        if (!count) return false;
        const size_t rows=2*size_t(count)*L;
        if (x.size()<rows*B) std::vector<double>(rows*B).swap(x);
        if (y.size()<rows*R) std::vector<double>(rows*R).swap(y);
        return true;
    }
    double* input(int l,int e) { return x.data()+2*(size_t(l)*count+e)*B; }
    double* output(int l,int e) { return y.data()+2*(size_t(l)*count+e)*R; }
    void forward(const double* weights) {
        for (int l=0;l<L;++l)
            cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,2*count,R,B,1.,
                        input(l,0),B,weights+size_t(l)*R*B,B,0.,output(l,0),R);
    }
    void reverse(const double* weights,double* dw) {
        for (int l=0;l<L;++l) {
            const size_t start=size_t(l)*R*B;
            cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,R,B,2*count,1.,
                        output(l,0),R,input(l,0),B,1.,dw+start,B);
            cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,2*count,B,R,1.,
                        output(l,0),R,weights+start,B,0.,input(l,0),B);
        }
    }
};

struct TangentResponse : CoupledChannels<Dual> {
    const int order,rows,columns;
    const double* weights;
    double* dw;
    const int* offsets;
    const double* norm;
    std::vector<Dual> send,recv,f,df,other;
    TangentResponse(const std::string& text,int J,int G,int P,int F,const double* w,double* grad,
                    const int* inner,const double* factors)
        : CoupledChannels<Dual>(text,G),order(J),rows(P),columns(F),weights(w),dw(grad),
          offsets(inner),norm(factors),send(J*G),recv(J*G),f(F),df(F),other(plan.one) {}

    // If u=R z and the axis moves, du=R dz + S u. In the adjoint this
    // becomes R^T (bar_u + S^T bar_du). S is skew. These are exactly the
    // two transverse generators of BondFrame::back. The common roll drops
    // out in every m sector, including at the axis chart boundary.
    static void tangent(int l,double wx,double wy,Dual* a,Dual* b) {
        const int k=l*(l+1);
        auto rotate=[&](int left,int right,double w) {
            const int u=k+left,v=k+right;
            a[v].dot+=w*a[u].value; a[u].dot-=w*a[v].value;
            b[v].dot+=w*b[u].value; b[u].dot-=w*b[v].value;
        };
        const double w0=std::sqrt(.5*l*(l+1));
        rotate(-1,0,-wx*w0);
        rotate( 1,0, wy*w0);
        for (int m=1;m<l;++m) {
            const double w=.5*std::sqrt(double((l-m)*(l+m+1)));
            rotate(m+1,-m,wx*w); rotate(-m-1,m,-wx*w);
            rotate(m+1,m,wy*w); rotate(-m-1,-m,wy*w);
        }
    }
    template<bool Back>
    void apply(const Dual* center,const Dual* source,const Dual* harmonics,
               const Dual* rc,const Dual* rs,Dual* signal,Dual* reverse,
               Dual* dc=nullptr,Dual* ds=nullptr,Dual* drc=nullptr,Dual* drs=nullptr,
               ProjectionBatch* batch=nullptr,int index=0) {
        const int G=plan.rank,one=plan.one;
        double y[25];
        for (int h=0;h<(order+1)*(order+1);++h) y[h]=harmonics[h].value;
        sus2_azimuth::BondFrame frame(y);
        const double scale=std::sqrt(4.*std::acos(-1.)/3.);
        const int coord[3]={3,1,2};
        double wx=0.,wy=0.;
        for (int a=0;a<3;++a) {
            const double d=scale*harmonics[coord[a]].dot;
            wx-=frame.ey[a]*d;
            wy+=frame.ex[a]*d;
        }
        for (int l=1;l<=order;++l) {
            if(ordered)frame.ordered_degree(l,y,norm[l]);
            else frame.degree(l,y,norm[l]);
            const int k=l*(l+1);
            for (int g=0;g<G;++g) {
                const int off=offsets[l*G+g],u=(l-1)*G+g;
                for (int m=k-l;m<=k+l;++m) {
                    Dual a,b;
                    for (int p=0;p<=2*l;++p) {
                        a+=frame.r[m][p]*center[off+p];
                        b+=frame.r[m][p]*source[off+p];
                    }
                    i[g][m]=a; j[g][m]=b;
                }
                tangent(l,wx,wy,i[g].data(),j[g].data());
                recv[u]=i[g][k]-rc[u];
                send[u]=(l%2 ? -1. : 1.)*j[g][k]-rs[u];
                if (u<one) f[u]=send[u];
            }
        }
        if (!Back || !batch) couple<false>(recv.data(),send.data(),f.data());
        if (!Back) {
            if (batch) {
                double* input=batch->input(index);
                for (int u=one;u<columns;++u) {
                    input[u-one]=f[u].value;
                    input[batch->cols+u-one]=f[u].dot;
                }
            }
            for (int row=0;row<rows;++row) {
                const double* w=weights+size_t(row)*columns;
                const Dual shared=batch ? Dual{} : weighted_sum(w+one,f.data()+one,columns-one);
                signal[row]=weighted_sum(w,send.data(),one)+shared;
                if (reverse) reverse[row]=weighted_sum(w,recv.data(),one)+shared;
            }
            return;
        }

        std::fill(df.begin(),df.end(),Dual{});
        std::fill(other.begin(),other.end(),Dual{});
        for (int row=0;row<rows;++row) {
            const double* w=weights+size_t(row)*columns;
            double* grad=dw+size_t(row)*columns;
            Dual seed=signal[row];
            pull_sum(w,grad,send.data(),df.data(),one,seed);
            if (reverse) {
                pull_sum(w,grad,recv.data(),other.data(),one,reverse[row]);
                seed+=reverse[row];
            }
            if (!batch) pull_sum(w+one,grad+one,f.data()+one,df.data()+one,columns-one,seed);
        }
        if (batch) {
            const double* input=batch->input(index);
            for (int u=one;u<columns;++u) df[u]={input[batch->cols+u-one],input[u-one]};
        }
        for (int g=0;g<G;++g) {
            di[g].fill(Dual{}); dj[g].fill(Dual{});
            for (int l=1;l<=order && (l-1)*G<one;++l) {
                const int u=(l-1)*G+g,k=l*(l+1);
                di[g][k]=other[u]; dj[g][k]=df[u];
            }
        }
        couple<true>(recv.data(),send.data(),df.data());
        for (int l=1;l<=order;++l) for (int g=0;g<G;++g) {
            const int u=(l-1)*G+g,k=l*(l+1),off=offsets[l*G+g];
            drc[u]=-1.*di[g][k];
            drs[u]=-1.*dj[g][k];
            if (l%2) dj[g][k]=-1.*dj[g][k];
            tangent(l,-wx,-wy,di[g].data(),dj[g].data());
            for (int p=0;p<=2*l;++p) {
                Dual a,b;
                for (int m=k-l;m<=k+l;++m) {
                    a+=frame.r[m][p]*di[g][m];
                    b+=frame.r[m][p]*dj[g][m];
                }
                dc[off+p]+=a; ds[off+p]+=b;
            }
        }
    }
};
} // namespace directional_gate

// Capacity is retained across configurations. Values and adjoints are
// initialized by the first forward traversal on every call, even for
// repeated frames or after an optimizer update. Copies detach on write.
struct MLMTPR::DirectionalScratch {
    std::vector<directional_gate::Dual> tied;
};

void MLMTPR::AccumulateDirectionalCrossGrad(const Neighborhoods& neighborhoods,
                                            const DirectionalRequest& request)
{
    using namespace directional_gate;
    const int atoms=neighborhoods.size(),L=sh_l_max_+1,H=L*L,J=DirectionalGateLMax();
    const int K=sh_k_max_,G=two_layer_gate_k_rank_,O=outer_k_rank_,N=p_RadialBasis->rb_size;
    const int Q=TwoLayerGateScalarCount(),P=L*K,F=DirectionalChannelWidth(),A=J*G;
    const bool bottleneck=EffectGateTanhProjection(),species=UsesSpeciesReadout();
    const int blocks=int(radial_eval_to_scaling_block_.size());
    const int inner_start=two_layer_gate_k_rank_basic_begin_,outer_start=OuterKRank1ProductStart();
    const int g0=two_layer_gate_k_rank_product_begin_,g1=two_layer_gate_k_rank_product_end_;
    const int in_mix=EffectInnerMixCoeffOffset(),out_mix=TwoLayerGateRadialMixingCoeffOffset();
    const int projection=TwoLayerGateWeightOffset(),linear=LinearCoeffOffset();
    const int dir=DirectionalGateWeightOffset();
    const double* coeff=regression_coeffs.data();
    double* grad=request.gradient->data();
    const auto* fw=request.force_weights;
    const auto* sw=request.stress_weights;
    for (int i=0;i<atoms;++i)
        if (neighborhoods[i].my_type<0 || neighborhoods[i].my_type>=species_count)
            ERROR("Directional gate atom type out of range");

    // All maps index the serialized physical coefficients. In particular
    // the ordinary gate rows are k-major, the directional ones ell-major.
    std::vector<int> inner(L*G),outer(L*O),scalar(Q),slot(P),basis_offset(P);
    std::vector<double> pole(L),norm(L),cutoff(blocks);
    for (int l=0;l<L;++l) {
        pole[l]=RDM0Angular::PoleValue(l);
        norm[l]=1./(pole[l]*pole[l]);
        for (int g=0;g<G;++g) inner[l*G+g]=TwoLayerGateKRankBasicIndex(g,l,-l)-inner_start;
        for (int o=0;o<O;++o) outer[l*O+o]=OuterKRank1OuterBasicIndex(o,l,-l);
        for (int k=0;k<K;++k) {
            slot[l*K+k]=k*L+l;
            basis_offset[l*K+k]=mu_to_radial_eval_block_[k*L+l]*N;
        }
    }
    for (int q=0;q<Q;++q) scalar[q]=TwoLayerGateScalarMomentIndexUnchecked(q);
    for (int b=0;b<blocks;++b) cutoff[b]=RadialCutoffForEval(b);
    std::vector<int> gate_type(size_t(species_count)*P),outer_type(gate_type.size()),additive(gate_type.size());
    for (int a=0;a<species_count;++a) for (int k=0;k<P;++k) {
        gate_type[a*P+k]=TwoLayerGateTypeCoeffIndex(a,slot[k]);
        outer_type[a*P+k]=OuterTypeCoeffIndex(a,slot[k]);
        additive[a*P+k]=TwoLayerGateAdditiveCoeffIndex(a,slot[k]);
    }
    AngularRows<Dual> angles(neighborhoods,H+1);
    auto geometry=[&](int i,const Neighborhood& nb,int e,Dual* y,bool first) {
        Dual* row=angles.row(i,e);
        if (row && !first) {
            std::copy_n(row+1,H,y);
            return row[0];
        }
        const Vector3& v=nb.vecs[e];
        const double r=nb.dists[e];
        Vector3 dv(0,0,0);
        if (fw && !fw->empty()) dv=(*fw)[i]-(*fw)[nb.inds[e]];
        if (sw) for (int a=0;a<3;++a) for (int b=0;b<3;++b) dv[a]+=(*sw)[a][b]*v[b];
        double dr=0.;
        for (int a=0;a<3;++a) dr+=v[a]*dv[a]/r;
        double values[49],d[147];
        RDM0Angular::Eval(&v[0],r,L-1,values,d);
        for (int l=0;l<L;++l) for (int h=l*l;h<(l+1)*(l+1);++h) {
            double dot=0.;
            for (int a=0;a<3;++a) dot+=dv[a]*(pole[l]*d[3*h+a]);
            y[h]={pole[l]*values[h],dot};
        }
        if (row) {
            row[0]={r,dr};
            std::copy_n(y,H,row+1);
        }
        return Dual{r,dr};
    };

    // Only per-call, per-bank scratch. The slope and shift use the radial
    // basis's existing analytic mixed derivatives, including both cutoffs.
    // Tied scaling is an identity of parameter indices, not a numerical
    // coincidence. One ordered edge can reuse its basis in all four passes.
    // The outer and inner input adjoints add before the warp pullback.
    RadialMap map(p_RadialBasis,radial_eval_to_basis_k_);
    const double scale=scaling*p_RadialBasis->scaling;
    // In the Chebyshev path store dB/dx once and the scalar dx/dz per
    // block. This replaces both full-length parameter derivative rows.
    const size_t bank_size=size_t(blocks)*N;
    const size_t bank_width=3*bank_size+(map.active ? blocks : bank_size);
    const size_t capacity=TwoLayerGateUsesDecoupledScaling() || !bank_width ? 0 :
                          radial_cache_budget()/(bank_width*sizeof(Dual));
    std::vector<size_t> base(size_t(atoms)+1);
    for (int i=0;i<atoms;++i) base[i+1]=std::min(capacity,base[i]+neighborhoods[i].count);
    if (!directional_scratch_.unique()) directional_scratch_=std::make_shared<DirectionalScratch>();
    auto& tied_bank=directional_scratch_->tied;
    const size_t required=base.back()*bank_width;
    if (required>tied_bank.size() || tied_bank.size()>capacity*bank_width)
        std::vector<Dual>(required).swap(tied_bank);
    std::vector<Dual> scratch(bank_width);
    auto bank_for=[&](int i,int e) -> Dual* {
        return base[i]+e<base[i+1] ? tied_bank.data()+(base[i]+e)*bank_width : nullptr;
    };
    std::vector<int> slope(blocks),shift(blocks);
    std::vector<Dual> factor(K),dfactor(K),reduced(N);
    std::vector<int> inner_warp(blocks),outer_warp(blocks);
    for (int t=0;t<blocks;++t) {
        const int w=radial_eval_to_scaling_block_[t];
        inner_warp[t]=TwoLayerGateScalingSlopeOffset(w,0,0);
        outer_warp[t]=ScalingSlopeOffset(w,0,0);
    }
    MixerBatch panel(L,K,N,std::max(G,O));
    const char* inner_env=std::getenv("SUS2_SL_BATCH_INNER");
    const bool batch_inner=!inner_env || std::strcmp(inner_env,"0");
    int panel_edge=0;
    auto radial=[&](int a,int b,bool gate,int begin,int end,Dual radius,
                    const Dual* signal,Dual* dsignal,Dual* value,const Dual* dvalue,Dual* saved) {
        Dual* raw=saved ? saved : scratch.data();
        Dual* dslope=raw+bank_size;
        Dual* dshift=dslope+bank_size;
        Dual* draw=dshift+(map.active ? blocks : bank_size);
        const bool back=dvalue!=nullptr;
        const int R=gate ? G : O,bank=gate ? in_mix : out_mix;
        const int* types=gate ? gate_type.data() : outer_type.data();
        // The inner reverse pass first re-packs only the primal rows,
        // after all force and exclusion adjoints have reached the center.
        const bool reuse=saved && (!gate || back || (!value && !back));
        const bool warp_back=back && (!saved || gate);
        if(!reuse && map.active) {
            const auto& offsets=gate ? inner_warp : outer_warp;
            map.evaluate<2>(offsets,coeff+a*species_count+b,species_count*species_count,radius.value);
            if(back || saved)std::fill_n(draw,bank_size,Dual());
        }
        if (!reuse || warp_back) for (int block=0;block<blocks;++block) {
            const int s=slope[block]=(gate ? inner_warp : outer_warp)[block]+a*species_count+b;
            const int h=shift[block]=s+species_count*species_count;
            if (reuse) continue;
            if(map.active) {
                const auto& w=map.values[block];
                const double dz=.5*coeff[s]*radius.dot;
                const Dual x(w.x,w.first*dz);
                const double delta=std::min(0.,radius.value-cutoff[block]);
                Dual* v=raw+block*N;
                v[0]={scale*(delta*delta),scale*(2.*delta)*radius.dot};
                if(N>1)v[1]=x*v[0];
                if(back || saved) {
                    Dual* u=dslope+block*N;
                    dshift[block]={w.first,w.second*dz};
                    u[0]={};
                    if(N>1)u[1]=v[0];
                    for(int n=2;n<N;++n) {
                        u[n]=2.*(v[n-1]+x*u[n-1])-u[n-2];
                        v[n]=2.*x*v[n-1]-v[n-2];
                    }
                } else {
                    for(int n=2;n<N;++n)v[n]=2.*x*v[n-1]-v[n-2];
                }
                continue;
            }
            p_RadialBasis->RB_CalcForCutoff(radius.value,coeff[s],coeff[h],radial_eval_to_basis_k_[block],
                                           cutoff[block],(saved || back) ? 2 : 1);
            const auto& d=p_RadialBasis->rb_ders;
            for (int n=0;n<N;++n) {
                const int t=block*N+n;
                raw[t]={scaling*p_RadialBasis->rb_vals[n],radius.dot*(scaling*d[n])};
                if (back || saved) {
                    draw[t]={};
                    dslope[t]={scaling*d[N+n],radius.dot*scaling*d[2*N+n]};
                    dshift[t]={scaling*d[3*N+n],radius.dot*scaling*d[4*N+n]};
                }
            }
        }
        for (int l=begin;l<end;++l) {
            for (int k=0;k<K;++k) {
                const int u=l*K+k;
                Dual neighbor=coeff[types[b*P+u]];
                if (!gate) neighbor+=coeff[additive[b*P+u]]*signal[u];
                factor[k]=coeff[types[a*P+u]]*neighbor;
                dfactor[k]={};
            }
            if (panel.count && (!gate || begin==0)) {
                double* values=panel.input(l,panel_edge);
                for (int k=0;k<K;++k) {
                    const int off=basis_offset[l*K+k];
                    double* v=values+k*N;
                    if (!back) {
                        for (int n=0;n<N;++n) {
                            const Dual t=raw[off+n]*factor[k];
                            v[n]=t.value;
                            v[panel.B+n]=t.dot;
                        }
                    } else {
                        // The two physical adjoints leave GEMM in the
                        // opposite order to the pullback Dual convention.
                        Dual sum;
                        for (int n=0;n<N;++n) {
                            const Dual seed{v[panel.B+n],v[n]};
                            sum+=raw[off+n]*seed;
                            draw[off+n]+=factor[k]*seed;
                        }
                        dfactor[k]=sum;
                    }
                }
                if (!back) continue;
            } else if (!back) {
                for (int o=0;o<R;++o) {
                    Dual sum;
                    for (int k=0;k<K;++k) {
                        const int off=basis_offset[l*K+k],row=bank+((l*R+o)*K+k)*N;
                        sum+=factor[k]*weighted_sum(coeff+row,raw+off,N);
                    }
                    value[(l-begin)*R+o]=sum;
                }
                continue;
            } else {
                // Contract the output adjoints with the mixer once. The same
                // transposed row drives the species and warp adjoints, without
                // recomputing all O*K forward dot products in the pullback.
                for (int k=0;k<K;++k) {
                    const int off=basis_offset[l*K+k];
                    std::fill(reduced.begin(),reduced.end(),Dual{});
                    for (int o=0;o<R;++o) {
                        const int row=bank+((l*R+o)*K+k)*N;
                        const Dual seed=dvalue[(l-begin)*R+o],scaled=seed*factor[k];
                        for (int n=0;n<N;++n) {
                            reduced[n]+=coeff[row+n]*seed;
                            grad[row+n]+=(scaled*raw[off+n]).dot;
                        }
                    }
                    Dual sum;
                    for (int n=0;n<N;++n) {
                        sum+=reduced[n]*raw[off+n];
                        draw[off+n]+=factor[k]*reduced[n];
                    }
                    dfactor[k]=sum;
                }
            }
            for (int k=0;k<K;++k) {
                const int u=l*K+k,center=types[a*P+u],source=types[b*P+u];
                const Dual seed=coeff[center]*dfactor[k];
                Dual neighbor=coeff[source];
                grad[source]+=seed.dot;
                if (!gate) {
                    const int add=additive[b*P+u];
                    neighbor+=coeff[add]*signal[u];
                    grad[add]+=(seed*signal[u]).dot;
                    dsignal[u]=coeff[add]*seed;
                }
                grad[center]+=(dfactor[k]*neighbor).dot;
            }
        }
        if (warp_back) for (int block=0;block<blocks;++block) {
            if(map.active) {
                // z = slope*(r-shift)/2. Reduce in x before applying the
                // chain rule. Its tangent includes the force/stress seed.
                Dual dx;
                for(int n=1;n<N;++n) {
                    const int t=block*N+n;
                    dx+=draw[t]*dslope[t];
                }
                const Dual dz=dx*dshift[block];
                const int s=slope[block],h=shift[block];
                grad[s]+=.5*(dz.dot*(radius.value-coeff[h])+dz.value*radius.dot);
                grad[h]-=.5*dz.dot*coeff[s];
                continue;
            }
            double ds=0.,dh=0.;
            for (int n=0;n<N;++n) {
                const int t=block*N+n;
                ds+=(draw[t]*dslope[t]).dot;
                dh+=(draw[t]*dshift[t]).dot;
            }
            grad[slope[block]]+=ds;
            grad[shift[block]]+=dh;
        }
    };

    TangentResponse response(DirectionalGateLimits(),J,G,P,F,coeff+dir,grad+dir,inner.data(),norm.data());
    // Each exact pair holds one reverse signal, the first signal adjoint,
    // both ordered radial exclusions and their adjoints. A missing reverse
    // uses independent evaluations. A frame over budget stays analytic.
    const size_t pair_width=2*size_t(P)+4*size_t(A);
    ReverseIndex bonds(neighborhoods,pair_width*sizeof(Dual),J ? pair_cache_budget() : 0);
    std::vector<Dual> pairs(size_t(bonds.count)*pair_width);
    auto pair_data=[&](int key) {
        return key ? pairs.data()+size_t(std::abs(key)-1)*pair_width : nullptr;
    };
    const int zwidth=G*H,hidden=zwidth+P;
    const size_t width=hidden+(bottleneck ? K : 0);
    std::vector<Dual> state(size_t(atoms)*width),adj(state.size());
    CrossPack<Dual> packed_outer(WBNCross() && !JointReadoutEnabled(),O,L,
        outer_k_rank1_basic_begin_+outer_k_rank1_basic_count_,alpha_moments_count,
        alpha_scalar_moments,alpha_moment_mapping,outer.data(),int(sh_products_.size())-outer_start,true);
    std::vector<Dual> x(alpha_moments_count),dx(x.size()),y(H),v(L*G),dv(L*G);
    std::vector<Dual> qvalue(Q),dq(Q);
    ProjectionBatch gate_batch(bottleneck ? 0 : 2*size_t(atoms),P,Q,coeff+projection);
    auto gate=[&](int i,bool back) {
        const auto& nb=neighborhoods[i];
        Dual* local=state.data()+size_t(i)*width;
        Dual* d=adj.data()+size_t(i)*width;
        std::fill(x.begin(),x.end(),Dual{});
        const bool batched=panel.start(nb.count,G,batch_inner &&
              base[i+1]-base[i]==size_t(nb.count) && angles.offset[i+1]-angles.offset[i]==size_t(nb.count));
        if (!back) {
            for (int e=0;e<nb.count;++e) {
                panel_edge=e;
                const Dual radius=geometry(i,nb,e,y.data(),true);
                radial(nb.my_type,nb.types[e],true,0,L,radius,nullptr,nullptr,v.data(),nullptr,bank_for(i,e));
                if (batched) continue;
                const int key=bonds.key(i,e);
                if (key) std::copy_n(v.data()+G,A,pair_data(key)+2*P+(key>0 ? 0 : A));
                for (int l=0;l<L;++l) for (int g=0;g<G;++g) {
                    const int u=l*G+g,off=inner_start+inner[u];
                    for (int m=0;m<=2*l;++m) x[off+m]+=v[u]*y[l*l+m];
                }
            }
            if (batched) {
                panel.forward(coeff+in_mix);
                for (int e=0;e<nb.count;++e) {
                    const int key=bonds.key(i,e);
                    const Dual* angle=angles.row(i,e)+1;
                    for (int l=0;l<L;++l) {
                        const double* row=panel.output(l,e);
                        for (int g=0;g<G;++g) {
                            const int u=l*G+g,off=inner_start+inner[u];
                            const Dual t{row[g],row[G+g]};
                            if (key && l && l<=J) pair_data(key)[2*P+(key>0 ? 0 : A)+u-G]=t;
                            for (int m=0;m<=2*l;++m) x[off+m]+=t*angle[l*l+m];
                        }
                    }
                }
            }
            std::copy_n(x.data()+inner_start,zwidth,local);
        } else std::copy_n(local,zwidth,x.data()+inner_start);
        evaluate_graph(sh_products_,g0,g1,x.data());
        if (!back || !gate_batch.count) for (int q=0;q<Q;++q) qvalue[q]=x[scalar[q]];
        if (!back) {
            if (gate_batch.count) {
                double* input=gate_batch.input(2*i);
                for (int q=0;q<Q;++q) {
                    input[q]=qvalue[q].value;
                    input[Q+q]=qvalue[q].dot;
                }
                return;
            }
            for (int a=0;a<(bottleneck ? K : P);++a) {
                const Dual t=weighted_sum(coeff+projection+a*Q,qvalue.data(),Q);
                if (bottleneck) {
                    const double b=std::tanh(t.value);
                    local[hidden+a]={b,(1.-b*b)*t.dot};
                } else local[zwidth+a]=t;
            }
            if (bottleneck) for (int a=0;a<P;++a)
                local[zwidth+a]=weighted_sum(coeff+projection+K*Q+a*K,local+hidden,K);
            return;
        }
        // The ordinary scalar gate is differentiated once per atom, after
        // all neighbors' direct and bilateral seeds have been accumulated.
        std::fill(dx.begin(),dx.end(),Dual{});
        std::fill(dq.begin(),dq.end(),Dual{});
        if (bottleneck) for (int a=0;a<P;++a) {
            const int row=projection+K*Q+a*K;
            pull_sum(coeff+row,grad+row,local+hidden,d+hidden,K,d[zwidth+a]);
        }
        if (gate_batch.count) {
            const double* input=gate_batch.input(2*i);
            for (int q=0;q<Q;++q) dq[q]={input[Q+q],input[q]};
        } else for (int a=0;a<(bottleneck ? K : P);++a) {
            const int row=projection+a*Q;
            Dual seed=d[(bottleneck ? hidden : zwidth)+a];
            if (bottleneck) {
                const Dual b=local[hidden+a];
                seed=seed*(Dual(1.)-b*b);
            }
            pull_sum(coeff+row,grad+row,qvalue.data(),dq.data(),Q,seed);
        }
        for (int q=0;q<Q;++q) dx[scalar[q]]+=dq[q];
        reverse_graph(sh_products_,g0,g1,x.data(),dx.data());
        for (int h=0;h<zwidth;++h) d[h]+=dx[inner_start+h];
        for (int e=0;e<nb.count;++e) {
            const Dual radius=geometry(i,nb,e,y.data(),false);
            const int key=bonds.key(i,e);
            const Dual* exclusion=key ? pair_data(key)+2*P+2*A+(key>0 ? 0 : A) : nullptr;
            for (int l=0;l<L;++l) for (int g=0;g<G;++g) {
                const int u=l*G+g;
                Dual seed=(exclusion && l>0 && l<=J) ? exclusion[u-G] : Dual{};
                for (int m=0;m<=2*l;++m) seed+=d[inner[u]+m]*y[l*l+m];
                dv[u]=seed;
            }
            panel_edge=e;
            if (batched) {
                for (int l=0;l<L;++l) {
                    double* row=panel.output(l,e);
                    for (int g=0;g<G;++g) {
                        row[g]=dv[l*G+g].dot;
                        row[G+g]=dv[l*G+g].value;
                    }
                }
                radial(nb.my_type,nb.types[e],true,0,L,radius,nullptr,nullptr,nullptr,nullptr,bank_for(i,e));
            } else radial(nb.my_type,nb.types[e],true,0,L,radius,nullptr,nullptr,nullptr,dv.data(),bank_for(i,e));
        }
        if (batched) {
            panel.reverse(coeff+in_mix,grad+in_mix);
            for (int e=0;e<nb.count;++e) {
                panel_edge=e;
                radial(nb.my_type,nb.types[e],true,0,L,*angles.row(i,e),nullptr,nullptr,nullptr,dv.data(),bank_for(i,e));
            }
        }
    };
    for (int i=0;i<atoms;++i) gate(i,false);
    if (gate_batch.count) {
        gate_batch.forward();
        for (int i=0;i<atoms;++i) {
            const double* output=gate_batch.output(2*i);
            Dual* h=state.data()+size_t(i)*width+zwidth;
            for (int r=0;r<P;++r) h[r]={output[r],output[P+r]};
        }
    }

    // For batches of certified pairs, project the common columns together.
    // The first two P slots store distinct single-end signals, then their
    // distinct adjoints. Only the shared columns receive the sum of seeds.
    const int one=response.plan.one;
    ProjectionBatch bilateral(2*size_t(bonds.count),P,F-one,coeff+dir+one,F);
    auto pair_pass=[&](bool back) {
        for (int i=0;i<atoms;++i) {
            const auto& nb=neighborhoods[i];
            const size_t center=size_t(i)*width;
            for (int e=0;e<nb.count;++e) {
                const int key=bonds.key(i,e);
                if (key<=0) continue;
                const size_t source=size_t(nb.inds[e])*width;
                Dual* p=pair_data(key);
                Dual* r=p+2*P;
                geometry(i,nb,e,y.data(),false);
                if (!back) response.apply<false>(state.data()+center,state.data()+source,y.data(),r,r+A,p,p+P,
                    nullptr,nullptr,nullptr,nullptr,&bilateral,2*(key-1));
                else response.apply<true>(state.data()+center,state.data()+source,y.data(),r,r+A,p,p+P,
                    adj.data()+center,adj.data()+source,r+2*A,r+3*A,&bilateral,2*(key-1));
            }
        }
    };
    if (bilateral.count) {
        pair_pass(false);
        bilateral.forward();
    }

    auto readout=[&](int i,int a) {
        if (packed_outer.lanes) packed_outer.apply<false>(sh_products_,outer_start,x.data());
        else evaluate_graph(sh_products_,outer_start,int(sh_products_.size()),x.data());
        std::fill(dx.begin(),dx.end(),Dual{});
        const int center=linear+a;
        const Dual loss{1.,(*request.energy_weights)[i]};
        grad[a]+=loss.dot;
        grad[center]+=loss.dot;
        for (int q=0;q<alpha_scalar_moments;++q) {
            const int id=alpha_moment_mapping[q];
            const int w=linear+species_count+(species ? a*alpha_scalar_moments : 0)+q;
            const Dual seed=linear_mults[q]*loss;
            const double value=(seed*x[id]).dot;
            const double scale=species ? 1. : coeff[center];
            if (!species) grad[center]+=coeff[w]*value;
            grad[w]+=scale*value;
            dx[id]+=coeff[w]*(scale*seed);
        }
        if (packed_outer.lanes) packed_outer.apply<true>(sh_products_,outer_start,dx.data());
        else reverse_graph(sh_products_,outer_start,int(sh_products_.size()),x.data(),dx.data());
    };

    // Only the current center stores edge primals. Retain the two
    // exclusions locally for unmatched images, including periodic i==j.
    const size_t stride=1+H+P+L*O+2*A;
    const auto lab=AttentionLayout();
    const bool attention=lab.heads!=0;
    effect_attention::SoftRMS<Dual> rms(lab,L,outer,
        lab.rms_size ? coeff+AttentionWeightOffset()+lab.count()-lab.rms_size : nullptr);
    effect_attention::GramGate<Dual> gram(lab,L,outer,
        lab.gram_heads ? coeff+AttentionWeightOffset()+lab.node_offset() : nullptr);
    effect_attention::Bilinear<Dual> bilinear(lab,L,outer,
        lab.wbn ? coeff+AttentionWeightOffset()+lab.node_offset() : nullptr);
    effect_attention::Transport<Dual> transverse(lab,atoms,L,G,inner,outer,state.data(),width,
        lab.sides ? coeff+AttentionWeightOffset() : nullptr);
    effect_attention::Focus<Dual> focus(lab,L,lab.focus ? coeff+AttentionWeightOffset() : nullptr);
    effect_attention::Coupling<Dual> cg(lab,inner,outer,
        lab.coupling ? coeff+AttentionWeightOffset()+lab.node_offset() : nullptr);
    effect_attention::Flow<Dual> att(lab,atoms,G,CutOff(),
        attention ? coeff+AttentionWeightOffset() : nullptr,state,width,inner);
    std::vector<Dual> edge,seed(P),douter(L*O),drc(A),drs(A);
    for (int i=0;i<atoms;++i) {
        const auto& nb=neighborhoods[i];
        const int a=nb.my_type;
        const Dual* local=state.data()+size_t(i)*width;
        Dual* d=adj.data()+size_t(i)*width;
        std::fill(x.begin(),x.end(),Dual{});
        edge.resize(stride*nb.count);
        if(lab.sides)transverse.begin(nb.count);
        if (attention) {
            att.begin(nb.count);
            for (int e=0;e<nb.count;++e) {
                Dual* row=edge.data()+stride*e;
                att.radius[e]=row[0]=geometry(i,nb,e,row+1,false);
            }
            if (att.angular) {
                att.axis.tangent.resize(nb.count);
                for(int e=0;e<nb.count;++e) for(int a=0;a<3;++a) {
                    double v=(fw && !fw->empty()) ? (*fw)[i][a]-(*fw)[nb.inds[e]][a] : 0.;
                    if(sw) for(int b=0;b<3;++b) v+=(*sw)[a][b]*nb.vecs[e][b];
                    att.axis.tangent[e][a]=v;
                }
            }
            att.compute(i,nb);
        }
        const bool batched=panel.start(nb.count,O,base[i+1]-base[i]==size_t(nb.count));
        for (int e=0;e<nb.count;++e) {
            const int b=nb.types[e],key=bonds.key(i,e);
            const Dual* source=state.data()+size_t(nb.inds[e])*width;
            Dual* saved=pair_data(key);
            Dual* row=edge.data()+stride*e;
            Dual* angle=row+1;
            Dual* signal=angle+H;
            Dual* val=signal+P;
            const Dual radius=attention ? row[0] : (row[0]=geometry(i,nb,e,angle,false));
            if (!J) std::fill_n(signal,P,Dual{});
            else if (key && bilateral.count) {
                const double* shared=bilateral.output(2*(std::abs(key)-1));
                const Dual* direct=saved+(key>0 ? 0 : P);
                for (int r=0;r<P;++r) signal[r]=direct[r]+Dual{shared[r],shared[P+r]};
            } else if (key<0) std::copy_n(saved,P,signal);
            else {
                Dual* rc=saved ? saved+2*P : val+L*O;
                Dual* rs=rc+A;
                if (!saved) {
                    radial(a,b,true,1,J+1,radius,nullptr,nullptr,rc,nullptr,nullptr);
                    radial(b,a,true,1,J+1,radius,nullptr,nullptr,rs,nullptr,nullptr);
                }
                response.apply<false>(local,source,angle,rc,rs,signal,saved);
            }
            for (int r=0;r<P;++r) signal[r]+=source[zwidth+slot[r]];
            panel_edge=e;
            radial(a,b,false,0,L,radius,signal,nullptr,val,nullptr,bank_for(i,e));
            if (batched) continue;
            if(lab.focus) focus.forward(val);
            for (int l=0;l<transverse.ordinary;++l) for (int o=0;o<O;++o) {
                const int u=l*O+o;
                const Dual total=lab.focus ? focus.v[u] : attention ? val[u]*att.scale[att.index(e,l,o)] : val[u];
                for (int m=0;m<=2*l;++m) x[outer[u]+m]+=total*angle[l*l+m];
            }
        }
        if (batched) {
            panel.forward(coeff+out_mix);
            if (lab.focus) for (int e=0;e<nb.count;++e) {
                Dual* angle=edge.data()+stride*e+1;
                Dual* val=angle+H+P;
                for(int l=0;l<L;++l) {
                    const double* src=panel.output(l,e);
                    for(int o=0;o<O;++o) val[l*O+o]=Dual(src[o],src[O+o]);
                }
                focus.forward(val);
                for(int l=0;l<L;++l) for(int o=0;o<O;++o)
                    for(int m=0;m<=2*l;++m)
                        x[outer[l*O+o]+m]+=focus.v[l*O+o]*angle[l*l+m];
            } else for (int l=0;l<transverse.ordinary;++l) for (int e=0;e<nb.count;++e) {
                const Dual* angle=edge.data()+stride*e+1+l*l;
                const double* v=panel.output(l,e);
                for (int o=0;o<O;++o) {
                    Dual value{v[o],v[O+o]};
                    if (attention) value=value*att.scale[att.index(e,l,o)];
                    const int id=outer[l*O+o];
                    for (int m=0;m<=2*l;++m) x[id+m]+=value*angle[m];
                }
            }
        }
        if(lab.sides) for(int e=0;e<nb.count;++e) {
            Dual* yy=edge.data()+stride*e+1;
            Dual* raw=yy+H+P;
            if(batched)for(int l=0;l<L;++l) {
                const double* src=panel.output(l,e);
                for(int o=0;o<O;++o)raw[l*O+o]=Dual(src[o],src[O+o]);
            }
            transverse.edge<false>(i,nb.inds[e],yy,raw,x.data(),nullptr,nullptr,nullptr,e);
        }
        if (lab.coupling) cg.forward(local,x.data());
        if (lab.wbn) bilinear.forward(x.data());
        if (lab.gram_heads) gram.forward(x.data());
        if (lab.rms_size) rms.forward(x.data());
        readout(i,a);
        if (lab.rms_size) rms.reverse(dx.data(),grad+AttentionWeightOffset()+lab.count()-lab.rms_size);
        if (lab.coupling) cg.reverse(d,dx.data(),grad+AttentionWeightOffset()+lab.node_offset());
        if (lab.wbn) bilinear.reverse(dx.data(),grad+AttentionWeightOffset()+lab.node_offset());
        if (lab.gram_heads) gram.reverse(dx.data(),grad+AttentionWeightOffset()+lab.node_offset());
        if(lab.sides)for(int e=0;e<nb.count;++e) {
            Dual* yy=edge.data()+stride*e+1;
            Dual* raw=yy+H+P;
            transverse.edge<true>(i,nb.inds[e],yy,raw,nullptr,dx.data(),nullptr,grad+AttentionWeightOffset(),e);
            // Raw edge is dead after this point. Retain its adjoint in place.
            std::copy_n(transverse.dv.data(),L*O,raw);
        }
        if (batched) {
            if (lab.focus) for (int e=0;e<nb.count;++e) {
                const Dual* angle=edge.data()+stride*e+1;
                const Dual* val=angle+H+P;
                focus.forward(val);
                for(int l=0;l<L;++l) for(int o=0;o<O;++o) {
                    Dual sum;
                    for(int m=0;m<=2*l;++m)sum+=dx[outer[l*O+o]+m]*angle[l*l+m];
                    focus.dv[l*O+o]=sum;
                }
                focus.reverse(val,grad+AttentionWeightOffset());
                for(int l=0;l<L;++l) {
                    double* v=panel.output(l,e);
                    for(int o=0;o<O;++o) {
                        const Dual d=focus.dv[l*O+o];
                        v[o]=d.dot;v[O+o]=d.value;
                    }
                }
            } else for (int l=0;l<L;++l) for (int e=0;e<nb.count;++e) {
                const Dual* angle=edge.data()+stride*e+1+l*l;
                double* v=panel.output(l,e);
                for (int o=0;o<O;++o) {
                    const int id=outer[l*O+o];
                    Dual sum;
                    if(l<transverse.ordinary)for (int m=0;m<=2*l;++m) sum+=dx[id+m]*angle[m];
                    if (attention) {
                        const size_t h=att.index(e,l,o);
                        att.dscale[h]+=sum*Dual(v[o],v[O+o]);
                        sum=sum*att.scale[h];
                    }
                    if(lab.sides)sum+=edge[stride*e+1+H+P+l*O+o];
                    v[o]=sum.dot;
                    v[O+o]=sum.value;
                }
            }
            panel.reverse(coeff+out_mix,grad+out_mix);
        }
        for (int e=0;e<nb.count;++e) {
            const int b=nb.types[e],key=bonds.key(i,e);
            const Dual* source=state.data()+size_t(nb.inds[e])*width;
            Dual* ds=adj.data()+size_t(nb.inds[e])*width;
            Dual* saved=pair_data(key);
            const Dual* row=edge.data()+stride*e;
            const Dual* angle=row+1;
            const Dual* signal=angle+H;
            const Dual* val=signal+P;
            panel_edge=e;
            if (!batched) for (int l=0;l<L;++l) for (int o=0;o<O;++o) {
                const int u=l*O+o;
                Dual sum;
                if(l<transverse.ordinary)for (int m=0;m<=2*l;++m) sum+=dx[outer[u]+m]*angle[l*l+m];
                if (attention) {
                    const size_t h=att.index(e,l,o);
                    att.dscale[h]+=sum*val[u];
                    sum=sum*att.scale[h];
                }
                douter[u]=lab.sides ? sum+val[u] : sum;
            }
            if(!batched && lab.focus) {
                focus.forward(val);
                std::copy_n(douter.data(),L*O,focus.dv.data());
                focus.reverse(val,grad+AttentionWeightOffset());
                std::copy_n(focus.dv.data(),L*O,douter.data());
            }
            radial(a,b,false,0,L,row[0],signal,seed.data(),nullptr,douter.data(),bank_for(i,e));
            // Gate-X regularizes the primal x=a*s only. The reverse is
            // ordered (bar_ds, bar_s). Adding to the first slot here would
            // incorrectly differentiate the penalty with respect to geometry.
            if (request.fused_gate_x) for (int r=0;r<P;++r) {
                const int idx=additive[b*P+r];
                const double dx=request.fused_gate_x->Accumulate(b,coeff[idx],signal[r].value);
                grad[idx]+=dx*signal[r].value;
                seed[r].dot+=dx*coeff[idx];
            }
            for (int r=0;r<P;++r) ds[zwidth+slot[r]]+=seed[r];
            if (!J) continue;
            if (key && bilateral.count) std::copy_n(seed.data(),P,saved+(key>0 ? 0 : P));
            else if (key>0) std::copy_n(seed.data(),P,saved+P);
            else if (key<0) {
                // Second visit, so the current center is the second radial.
                Dual* r=saved+2*P;
                response.apply<true>(local,source,angle,r+A,r,seed.data(),saved+P,d,ds,r+3*A,r+2*A);
            } else {
                const Dual* r=val+L*O;
                response.apply<true>(local,source,angle,r,r+A,seed.data(),nullptr,d,ds,drc.data(),drs.data());
                radial(a,b,true,1,J+1,row[0],nullptr,nullptr,nullptr,drc.data(),nullptr);
                radial(b,a,true,1,J+1,row[0],nullptr,nullptr,nullptr,drs.data(),nullptr);
            }
        }
        if (attention) att.reverse(i,nb,grad+AttentionWeightOffset());
    }
    if (lab.hidden) bilinear.finish(grad+AttentionWeightOffset()+lab.node_offset());
    if (attention) att.finish(adj);
    if (lab.sides) transverse.finish(atoms,adj.data(),width);
    if (bilateral.count) {
        for (int k=0;k<bonds.count;++k) {
            const Dual* p=pair_data(k+1);
            double* output=bilateral.output(2*k);
            for (int r=0;r<P;++r) {
                const Dual sum=p[r]+p[P+r];
                output[r]=sum.dot;
                output[P+r]=sum.value;
            }
        }
        bilateral.reverse(grad+dir+one);
        pair_pass(true);
    }
    if (gate_batch.count) {
        for (int i=0;i<atoms;++i) {
            double* output=gate_batch.output(2*i);
            const Dual* dh=adj.data()+size_t(i)*width+zwidth;
            for (int r=0;r<P;++r) {
                output[r]=dh[r].dot;
                output[P+r]=dh[r].value;
            }
        }
        gate_batch.reverse(grad+projection);
    }
    for (int i=0;i<atoms;++i) gate(i,true);
}

// Keep the midpoint grid, ordered pairs, physical scaling and separate
// per-bank normalisations of AddRadialSmoothnessPenalty. Rows that share a
// warp, basis index and cutoff need the same radial jet at each grid point.
// The groups contain only row indices and weights, never stale basis values.
void MLMTPR::AddDirectionalMatrixSmoothness(double coeff,int grid_size,
                                          double& loss,Array1D* grad,int rank,int ranks)
{
    const int K=sh_k_max_,L=sh_l_max_+1,R=p_RadialBasis->rb_size,C=species_count;
    const int blocks=static_cast<int>(radial_eval_to_scaling_block_.size());
    const bool separate=TwoLayerGateUsesDecoupledScaling();
    struct Row { int index; double weight; };
    std::vector<std::vector<Row>> groups((separate?2:1)*blocks);
    for (int bank=0;bank<2;++bank) {
        const int channels=bank?two_layer_gate_k_rank_:outer_k_rank_;
        const int rows=(bank?EffectInnerMixCoeffCount():TwoLayerGateRadialMixingCoeffCount())/R;
        if (rows<=0) ERROR("Distance-matrix smoothness requires nonempty W rows");
        const double norm=coeff/(double(grid_size)*rows*C*C);
        for (int ell=0;ell<L;++ell) for (int k=0;k<K;++k) {
            const int b=mu_to_radial_eval_block_[k*L+ell];
            auto& group=groups[b+(bank && separate?blocks:0)];
            const double weight=norm*RadialCutoffForEval(b);
            for (int g=0;g<channels;++g) {
                const int row=bank?EffectInnerMixCoeffIndex(ell,g,k,0)
                                  :TwoLayerGateRadialMixingCoeffIndex(ell,g,k,0);
                group.push_back({row,weight});
            }
        }
    }
    for (int center=0;center<C;++center) for (int neighbor=0;neighbor<C;++neighbor) {
        for (int block=0;block<static_cast<int>(groups.size());++block) {
            // Keep each group of rows on one rank so they share the same radial jet.
            const size_t tile=(size_t(center)*C+neighbor)*groups.size()+block;
            if (groups[block].empty() || tile%ranks!=size_t(rank)) continue;
            const bool inner=block>=blocks;
            const int b=inner?block-blocks:block;
            const int warp=radial_eval_to_scaling_block_[b];
            const int slope=inner?TwoLayerGateScalingSlopeOffset(warp,center,neighbor)
                                 :ScalingSlopeOffset(warp,center,neighbor);
            const int shift=inner?TwoLayerGateScalingShiftOffset(warp,center,neighbor)
                                 :ScalingShiftOffset(warp,center,neighbor);
            const double cutoff=RadialCutoffForEval(b);
            const auto& rows=groups[block];
            for (int q=0;q<grid_size;++q) {
                const double r=cutoff*(q+.5)/grid_size;
                p_RadialBasis->RB_CalcForCutoff(r,regression_coeffs[slope],regression_coeffs[shift],
                                               radial_eval_to_basis_k_[b],cutoff,grad?2:1);
                const double* d=p_RadialBasis->rb_ders.data();
                for (const auto& row:rows) {
                    const double* w=regression_coeffs.data()+row.index;
                    double der=0.,ds=0.,dt=0.;
                    for (int n=0;n<R;++n) {
                        const double a=w[n]*scaling;
                        der+=a*d[n];
                        if (grad) { ds+=a*d[2*R+n]; dt+=a*d[4*R+n]; }
                    }
                    loss+=row.weight*der*der;
                    if (!grad) continue;
                    const double seed=2.*row.weight*der;
                    for (int n=0;n<R;++n) (*grad)[row.index+n]+=seed*d[n]*scaling;
                    (*grad)[slope]+=seed*ds;
                    (*grad)[shift]+=seed*dt;
                }
            }
        }
    }
}
