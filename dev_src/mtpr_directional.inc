// Exact native reference for the directional mix-basis formats. Keep the
// existing model execution paths untouched. Only source moments and projected
// responses survive across sites. The gate is replayed for its pullback, so
// storage for the local differentiation program scales with one neighborhood.
#include "rd_m0_angular.h"
#include "mtpr_directional_fast.inc"

namespace directional_gate {
struct Dual {
    double value, dot;
    Dual(double v=0, double t=0): value(v), dot(t) {}
};
struct State {
    Dual x, adj;
};
struct Link {
    int dst, src;
    double partial, dot_partial;
};

// The tangent is the force/virial loss direction. Reverse propagation through
// a local Jacobian J maps (bar x, bar dot x) to (J bar x + dot J bar dot x,
// J bar dot x). No force Jacobian, finite difference or explicit triplet list.
struct Program {
    bool record;
    std::vector<State> nodes;
    std::vector<Link> links;
    std::vector<std::pair<int,State*> > sources;
    std::vector<std::pair<int,int> > parameters;

    // Record a single dense projection per edge rather than a separate
    // product, addition and parameter leaf for every matrix element.
    // Inputs are already on the tape, and each output is bound directly
    // to the unchanged unit-Jacobian source signal.
    struct Projection {
        size_t barrier,begin;
        int count,first,rows,offset;
        const double* weights;
    };
    std::vector<Projection> projections;
    std::vector<int> columns;
    void project(int first,int rows,const int* features,int count,const double* coeff,int offset) {
        if (record) {
            projections.push_back({links.size(),columns.size(),count,first,rows,offset,coeff+offset});
            columns.insert(columns.end(),features,features+count);
        }
        for (int r=0;r<rows;++r) {
            Dual& out=nodes[first+r].x;
            const auto w=coeff+offset+r*count;
            for (int u=0;u<count;++u) {
                const auto x=nodes[features[u]].x;
                out.value+=w[u]*x.value;
                out.dot+=w[u]*x.dot;
            }
        }
    }

    void reset(bool enabled) {
        projections.clear(); columns.clear();
        record=enabled;
        links.clear(); nodes.clear(); sources.clear(); parameters.clear();
        leaf(0); // A dedicated zero, shared by untouched moments.
    }
    int leaf(Dual x) {
        if (nodes.size() >= size_t(std::numeric_limits<int>::max()))
            ERROR("Directional gate neighborhood exceeds native index capacity");
        nodes.push_back({x,Dual()});
        return int(nodes.size())-1;
    }
    int bind(State& state) {
        int id=leaf(state.x);
        if (record) sources.emplace_back(id,&state);
        return id;
    }
    void link(int dst,int src,double partial,double dot_partial=0) {
        if (record && src) links.push_back({dst,src,partial,dot_partial});
    }
    int add(int x,int y) {
        if (!x || !y) return x+y;
        const Dual a=nodes[x].x, b=nodes[y].x;
        const int out=leaf({a.value+b.value,a.dot+b.dot});
        link(out,x,1); link(out,y,1);
        return out;
    }
    int scale(int x,double s) {
        const Dual a=nodes[x].x;
        const int out=leaf({s*a.value,s*a.dot});
        link(out,x,s);
        return out;
    }
    int product(int x,int y,double s=1) {
        const Dual a=nodes[x].x, b=nodes[y].x;
        const int out=leaf({s*a.value*b.value,s*(a.dot*b.value+a.value*b.dot)});
        link(out,x,s*b.value,s*b.dot); link(out,y,s*a.value,s*a.dot);
        return out;
    }
    int activate(int x) {
        const Dual a=nodes[x].x;
        const double v=std::tanh(a.value), d=1-v*v;
        const int out=leaf({v,d*a.dot});
        link(out,x,d,-2*v*d*a.dot);
        return out;
    }
    void seed(int x,Dual a) {
        nodes[x].adj.value+=a.value;
        nodes[x].adj.dot+=a.dot;
    }
    void reverse(Array1D* gradient) {
        size_t pos=links.size();
        auto replay=[&](size_t barrier) {
            while (pos>barrier) {
                const auto& link=links[--pos];
                const Dual a=nodes[link.dst].adj;
                seed(link.src,{a.value*link.partial+a.dot*link.dot_partial,a.dot*link.partial});
            }
        };
        for (auto it=projections.rbegin();it!=projections.rend();++it) {
            replay(it->barrier);
            for (int r=0;r<it->rows;++r) {
                const Dual a=nodes[it->first+r].adj;
                for (int u=0;u<it->count;++u) {
                    const int k=r*it->count+u,node=columns[it->begin+u];
                    const double w=it->weights[k];
                    seed(node,{a.value*w,a.dot*w});
                    if (gradient) {
                        const Dual x=nodes[node].x;
                        (*gradient)[it->offset+k]+=a.value*x.value+a.dot*x.dot;
                    }
                }
            }
        }
        replay(0);
        for (const auto& src:sources) {
            const Dual a=nodes[src.first].adj;
            src.second->adj.value+=a.value;
            src.second->adj.dot+=a.dot;
        }
        if (gradient)
            for (const auto& p:parameters) (*gradient)[p.second]+=nodes[p.first].adj.value;
    }
};

// The common axis is the l=1 harmonic in Cartesian order. All products
// live on the native tape so the force/virial loss differentiates through
// every power of the generator and both endpoint moments.
void resolve(Program& p, int order, const int axis[3], int aggregate,
             std::array<int,9> zi, std::array<int,9> zj,
             double c, int stride, int* output)
{
    const auto& table=sus2_azimuth::table(order);
    int powers[4]={aggregate};
    for (int k=1;k<order;++k) {
        std::array<int,9> a={}, b={};
        for (int t=0;t<table.count;++t) {
            const auto& r=table.terms[t];
            a[r.to]=p.add(a[r.to],p.product(zi[r.from],axis[r.axis],r.weight));
            b[r.to]=p.add(b[r.to],p.product(zj[r.from],axis[r.axis],r.weight));
        }
        zi=a; zj=b;
        int dot=0;
        for (int m=0;m<2*order+1;++m)
            dot=p.add(dot,p.product(zi[m],zj[m]));
        powers[k]=p.scale(dot,c);
    }
    for (int m=0;m<order;++m) {
        int value=0;
        for (int k=0;k<order;++k)
            value=p.add(value,p.scale(powers[k],table.inverse[k][m]));
        output[m*stride]=value;
    }
}
// Independent reference for the coupled channels: lower the higher
// angular rank to the lower one, then resolve powers of the bond-axis
// generator. Reuse these powers across *all* partners of an endpoint.
struct ChannelTape {
    using Moment=std::array<int,9>;
    struct Arm {
        Moment power[4];
        int axial;
    };
    CrossPlan plan;
    int s;
    std::vector<Arm> left,right;
    std::vector<int> send;
    ChannelTape(const std::string& text,int order,int G)
        : plan(text,G),s(order),left(text.empty()?0:size_t(s)*s*G),right(left.size()),
          send(text.empty()?0:s*G) {}

    int id(int j,int h,int g) const { return ((h-1)*s+j-1)*plan.rank+g; }
    void prepare(Program& p,const int axis[3],const int* y,
                 const std::vector<Moment>& z,std::vector<Arm>& arms) {
        const int G=plan.rank;
        for (int h=1;h<=s;++h) for (int g=0;g<G;++g) {
            for (int j=h;j>=1;--j) {
                Arm& arm=arms[id(j,h,g)];
                if (j==h) arm.power[0]=z[(h-1)*G+g];
                else {
                    const auto& upper=arms[id(j+1,h,g)].power[0];
                    const auto& map=sus2_azimuth::lowering(j+1);
                    arm.power[0].fill(0);
                    for (int t=0;t<map.count;++t) {
                        const auto& r=map.terms[t];
                        int& v=arm.power[0][r.to];
                        v=p.add(v,p.product(upper[r.from],axis[r.axis],r.weight));
                    }
                }
                arm.axial=0;
                for (int k=0;k<=2*j;++k)
                    arm.axial=p.add(arm.axial,p.product(arm.power[0][k],y[j*j+k]));
                const auto& table=sus2_azimuth::table(j);
                for (int t=1;t<j;++t) {
                    arm.power[t].fill(0);
                    for (int l=0;l<table.count;++l) {
                        const auto& r=table.terms[l];
                        int& v=arm.power[t][r.to];
                        v=p.add(v,p.product(arm.power[t-1][r.from],axis[r.axis],r.weight));
                    }
                }
            }
        }
    }
    void apply(Program& p,const int axis[3],const int* y,const std::vector<Moment>& zi,
               const std::vector<Moment>& zj,const int* recv,int* f) {
        if (plan.pairs.empty()) return;
        std::copy_n(f,s*plan.rank,send.begin());
        prepare(p,axis,y,zi,left);
        prepare(p,axis,y,zj,right);
        plan.visit([&](const CrossPlan::Pair& d,int a,int b,int idx) {
            const int j=d.j,h=d.h,u=(j-1)*plan.rank+a,v=(h-1)*plan.rank+b;
            const auto& table=sus2_azimuth::table(j);
            const double pole=RDM0Angular::PoleValue(j),norm=1./(pole*pole);
            const auto& low_i=left[id(j,j,a)];
            const auto& low_j=right[id(j,j,a)];
            const auto& high_i=left[id(j,h,b)];
            const auto& high_j=right[id(j,h,b)];
            int q[5]={p.add(p.product(recv[u],send[v],.5),p.product(recv[v],send[u],.5))};
            for (int t=0;t<j;++t) {
                auto dot = [&](const Arm& x,const Arm& z) {
                    int sum=0;
                    for (int m=0;m<=2*j;++m)
                        sum=p.add(sum,p.product(x.power[t][m],z.power[t][m]));
                    return t ? p.scale(sum,norm)
                             : p.add(p.scale(sum,norm),p.product(x.axial,z.axial,-norm*norm));
                };
                const int both=p.add(dot(low_i,high_j),p.scale(dot(high_i,low_j),(h-j)%2 ? -1. : 1.));
                for (int m=1;m<=j;++m) {
                    const double c=.5*table.inverse[t][m-1]*sus2_azimuth::strength(j,h,m);
                    if (c!=0.) q[m]=p.add(q[m],p.scale(both,c));
                }
            }
            for (int k=0;k<d.block.width;++k) {
                int value=0;
                for (int m=0;m<=j;++m) if (d.block.matrix[m][k]!=0.)
                    value=p.add(value,p.scale(q[m],d.block.matrix[m][k]));
                f[idx+k*d.stride]=value;
            }
        });
    }
};
} // namespace directional_gate

void MLMTPR::EvaluateDirectionalGate(Configuration& cfg,const Neighborhoods& neighborhoods,
    const DirectionalRequest& request)
{
    using namespace directional_gate;
    const bool forces=request.forces, stress=request.stress;
    const bool components=request.components, fixed_center=request.fixed_center;
    Array1D* gradient=request.gradient;
    const auto* energy_weights=request.energy_weights;
    const auto* force_weights=request.force_weights;
    const auto* stress_weights=request.stress_weights;
    auto* site_features=request.site_features;
    auto* descriptors=request.descriptors;
    const int descriptor_width=alpha_scalar_moments+JointReadoutScalarCount();
    if (descriptors) descriptors->resize(size_t(cfg.size())*descriptor_width);
    const bool adaptive=AdaptiveUsesMixBasis(), species=UsesSpeciesReadout();
    const bool derive=forces || stress || gradient;
    const int atoms=cfg.size(), L=sh_l_max_+1, H=L*L, J=DirectionalGateLMax();
    const int K=sh_k_max_, G=two_layer_gate_k_rank_, O=outer_k_rank_, N=p_RadialBasis->rb_size;
    const int Q=TwoLayerGateScalarCount(), P=adaptive ? AdaptiveRadialProjectionRowCount() : L*K;
    const int cols=LinearEquationCount(), width=G*H+P+(TwoLayerGateReadoutEnabled() ? Q : 0);
    if (!EffectUsesMixBasis() || !J || atoms!=neighborhoods.size())
        ERROR("Invalid directional gate configuration");
    PrepareEvalCaches();
    two_layer_reuse_full_edge_cache_once_=two_layer_full_edge_cache_for_next_calc_=false;
    if (gradient) {
        if ((!request.penalty && (!energy_weights || int(energy_weights->size())!=atoms)) ||
            (force_weights && !force_weights->empty() && int(force_weights->size())!=atoms))
            ERROR("Invalid directional gate energy/force weights");
        gradient->resize(CoeffCount());
    } else if (components) {
        std::fill(energy_cmpnts,energy_cmpnts+cols,0.0);
        if (forces) { forces_cmpnts.resize(atoms,cols,3); forces_cmpnts.set(0); }
        if (stress) std::memset(stress_cmpnts,0,cols*sizeof(stress_cmpnts[0]));
    } else if (!site_features && !descriptors && !request.penalty) {
        ResetEFS(cfg);
        cfg.has_energy(true); cfg.has_forces(forces); cfg.has_stresses(stress);
        cfg.has_site_energies(true);
        cfg.cal_se.resize(atoms); cfg.cal_se0.resize(atoms);
        cfg.type_mean.assign(cfg.unique_elems.size(),0.0);
        // Keep the tape available as a numerical oracle for prediction.
        const char* reference=std::getenv("SUS2_SL_DIRECTIONAL_REFERENCE");
        if (!reference || std::strcmp(reference,"1")!=0) {
            PredictDirectionalGate(cfg,neighborhoods,forces,stress);
            return;
        }
    }
    Program p;
    std::vector<State> state(size_t(atoms)*width);
    auto param = [&](int index) {
        int id=p.leaf(regression_coeffs.at(index));
        if (gradient && p.record) p.parameters.emplace_back(id,index);
        return id;
    };
    std::vector<int> moment(alpha_moments_count), raw, y(H), radial(L*G);
    const int axial_width=J*G;
    const bool cross_channels=DirectionalChannelsCross();
    ChannelTape channel_tape(DirectionalGateLimits(),J,G);
    const int response_width=cross_channels ? DirectionalChannelWidth() : DirectionalGateAzimuth() ? sus2_azimuth::blocks(J,DirectionalGateCross(),DirectionalGateJoint())*G
        : axial_width*(DirectionalGateTransverse() ? 2 : 1);
    using Moment=std::array<int,9>;
    std::vector<Moment> endpoint_i(DirectionalGateCross() ? axial_width : 0),endpoint_j(endpoint_i.size());
    std::vector<int> recv(DirectionalGateJoint() ? axial_width : 0);
    std::vector<int> signal(P), direction(std::max(response_width,axial_width)), hidden(K), joint(joint_readout_graph_.moments_count);
    std::vector<std::array<int,3> > coords;
    auto accumulate = [&](int& sum,int a,int b,double scale) {
        sum=p.add(sum,p.product(a,b,scale));
    };
    auto products = [&](const std::vector<SHProduct>& graph,int first,int end) {
        for (int k=first;k<end;++k) {
            const auto& t=graph[k];
            accumulate(moment[t.target],moment[t.left],moment[t.right],t.coeff);
        }
    };
    auto basis = [&](int first,int second,bool inner,double r,int radius) {
        const int blocks=int(radial_eval_to_scaling_block_.size());
        raw.resize(blocks*N);
        const double dr=p.nodes[radius].x.dot;
        for (int block=0;block<blocks;++block) {
            const int warp=radial_eval_to_scaling_block_[block];
            const int slope=inner ? TwoLayerGateScalingSlopeOffset(warp,first,second)
                                  : ScalingSlopeOffset(warp,first,second);
            const int shift=inner ? TwoLayerGateScalingShiftOffset(warp,first,second)
                                  : ScalingShiftOffset(warp,first,second);
            p_RadialBasis->RB_CalcForCutoff(r,regression_coeffs[slope],regression_coeffs[shift],
                radial_eval_to_basis_k_[block],RadialCutoffForEval(block),gradient ? 2 : derive ? 1 : 0);
            const int ds=gradient ? param(slope) : 0, dh=gradient ? param(shift) : 0;
            const auto& d=p_RadialBasis->rb_ders;
            for (int n=0;n<N;++n) {
                const double rder=derive ? scaling*d[n] : 0;
                int v=p.leaf({scaling*p_RadialBasis->rb_vals[n],dr*rder});
                if (!gradient) p.link(v,radius,rder);
                else {
                    // r is geometry only. The mixed (r,slope) and (r,shift)
                    // derivatives suffice even for the full force objective.
                    p.link(v,ds,scaling*d[N+n],dr*scaling*d[2*N+n]);
                    p.link(v,dh,scaling*d[3*N+n],dr*scaling*d[4*N+n]);
                }
                raw[block*N+n]=v;
            }
        }
    };
    auto inner_radial = [&](int first,int second,int begin,int end) {
        for (int l=begin;l<end;++l) for (int g=0;g<G;++g) {
            int s=0;
            for (int k=0;k<K;++k) {
                const int mu=k*L+l, offset=mu_to_radial_eval_block_[mu]*N;
                int row=0;
                for (int n=0;n<N;++n)
                    accumulate(row,param(EffectInnerMixCoeffOffset()+((l*G+g)*K+k)*N+n),raw[offset+n],1);
                accumulate(s,row,p.product(param(TwoLayerGateTypeCoeffIndex(first,mu)),
                                           param(TwoLayerGateTypeCoeffIndex(second,mu))),1);
            }
            radial[l*G+g]=s;
        }
    };
    auto geometry = [&](int i,const Neighborhood& nb,int e) {
        const int j=nb.inds[e];
        const Vector3& v=nb.vecs[e];
        const double r=nb.dists[e];
        Vector3 dv(0,0,0);
        if (force_weights && !force_weights->empty()) dv=(*force_weights)[i]-(*force_weights)[j];
        if (stress_weights) for (int a=0;a<3;++a) for (int b=0;b<3;++b) dv[a]+=(*stress_weights)[a][b]*v[b];
        for (int a=0;a<3;++a) coords[e][a]=p.leaf({v[a],dv[a]});
        int radius=p.leaf(r);
        for (int a=0;a<3;++a) {
            p.nodes[radius].x.dot+=v[a]*dv[a]/r;
            p.link(radius,coords[e][a],v[a]/r);
        }
        // Long scalar edges still need every query harmonic, even when the
        // inner angular reverse contribution and outer angular rows vanish.
        double d[49], dd[147];
        RDM0Angular::Eval(&v[0],r,L-1,d,derive ? dd : nullptr);
        for (int l=0;l<L;++l) {
            const double pole=RDM0Angular::PoleValue(l);
            for (int h=l*l;h<(l+1)*(l+1);++h) {
                y[h]=p.leaf(d[h]*pole);
                if (derive) for (int a=0;a<3;++a) {
                    const double jac=pole*dd[3*h+a];
                    p.nodes[y[h]].x.dot+=dv[a]*jac;
                    p.link(y[h],coords[e][a],jac);
                }
            }
        }
        return radius;
    };
    auto reverse = [&](int i,int column) {
        p.reverse(gradient);
        if (gradient) return;
        const Neighborhood& nb=neighborhoods[i];
        for (int e=0;e<nb.count;++e) for (int a=0;a<3;++a) {
            const double d=p.nodes[coords[e][a]].adj.value;
            if (forces) {
                if (components) {
                    forces_cmpnts(i,column,a)+=d;
                    forces_cmpnts(nb.inds[e],column,a)-=d;
                } else {
                    cfg.force(i,a)+=d;
                    cfg.force(nb.inds[e],a)-=d;
                }
            }
            if (stress) for (int b=0;b<3;++b) {
                const double s=d*nb.vecs[e][b];
                if (components) stress_cmpnts[column][a][b]-=s;
                else cfg.stresses[a][b]-=s;
            }
        }
    };
    auto gate = [&](int i,bool replay,int column) {
        const Neighborhood& nb=neighborhoods[i];
        p.reset(replay);
        coords.resize(nb.count);
        std::fill(moment.begin(),moment.end(),0);
        for (int e=0;e<nb.count;++e) {
            const int radius=geometry(i,nb,e);
            basis(nb.my_type,nb.types[e],true,nb.dists[e],radius);
            inner_radial(nb.my_type,nb.types[e],0,L);
            for (int l=0;l<L;++l) for (int g=0;g<G;++g) for (int m=-l;m<=l;++m)
                accumulate(moment[TwoLayerGateKRankBasicIndex(g,l,m)],radial[l*G+g],y[l*l+l+m],1);
        }
        products(sh_products_,two_layer_gate_k_rank_product_begin_,two_layer_gate_k_rank_product_end_);
        const int start=adaptive ? AdaptiveRadialWeightOffset() : TwoLayerGateWeightOffset();
        const bool bottleneck=EffectGateTanhProjection();
        for (int row=0;row<(bottleneck ? K : P);++row) {
            int acc=0;
            for (int q=0;q<Q;++q)
                accumulate(acc,param(start+row*Q+q),moment[TwoLayerGateScalarMomentIndexUnchecked(q)],1);
            if (bottleneck) hidden[row]=p.activate(acc);
            else signal[row]=adaptive && AdaptiveRadialTanh() ? p.activate(acc) : acc;
        }
        if (bottleneck) for (int mu=0;mu<P;++mu) {
            signal[mu]=0;
            for (int k=0;k<K;++k) accumulate(signal[mu],param(start+K*Q+mu*K+k),hidden[k],1);
        }
        State* local=state.data()+size_t(i)*width;
        auto publish = [&](int offset,int node) {
            if (replay) p.seed(node,local[offset].adj);
            else local[offset].x=p.nodes[node].x;
        };
        for (int l=0;l<L;++l) for (int g=0;g<G;++g) for (int m=-l;m<=l;++m)
            publish(g*H+l*l+l+m,moment[TwoLayerGateKRankBasicIndex(g,l,m)]);
        for (int row=0;row<P;++row) publish(G*H+row,signal[row]);
        if (TwoLayerGateReadoutEnabled()) for (int q=0;q<Q;++q)
            publish(G*H+P+q,moment[TwoLayerGateScalarMomentIndexUnchecked(q)]);
        if (replay) reverse(i,column);
    };
    auto outer_edge = [&](int i,const Neighborhood& nb,int e) {
        State* source=state.data()+size_t(nb.inds[e])*width;
        const int first=nb.my_type, second=nb.types[e];
        const int radius=geometry(i,nb,e);
        const double r=nb.dists[e];
        // Re-evaluate the reverse ordered pair. Index-based removal would
        // also remove other images of the same atom in periodic cells.
        basis(second,first,true,r,radius);
        inner_radial(second,first,1,J+1);
        int axis[3]={};
        if (DirectionalGateAzimuth() && J>1) {
            const double scale=1.0/RDM0Angular::PoleValue(1);
            axis[0]=p.scale(y[3],scale);
            axis[1]=p.scale(y[1],scale);
            axis[2]=p.scale(y[2],scale);
        }
        for (int l=1;l<=J;++l) {
            const double pole=RDM0Angular::PoleValue(l);
            const double norm=(l%2 ? -1.0 : 1.0)/(pole*pole);
            for (int g=0;g<G;++g) {
                int response=0, local_dot=0, pair_dot=0;
                std::array<int,9> local_z={}, source_z={};
                for (int h=l*l;h<(l+1)*(l+1);++h) {
                    const int zj=p.bind(source[g*H+h]);
                    accumulate(response,zj,y[h],1);
                    if (DirectionalGateTransverse()) {
                        const int zi=p.bind(state[size_t(i)*width+g*H+h]);
                        if (DirectionalGateAzimuth() && (l>1 || DirectionalGateCross())) {
                            local_z[h-l*l]=zi;
                            source_z[h-l*l]=zj;
                        }
                        accumulate(local_dot,zi,y[h],1);
                        if (!cross_channels) accumulate(pair_dot,zi,zj,1);
                    }
                }
                const int f=(l-1)*G+g;
                direction[f]=p.add(p.scale(response,norm),p.scale(radial[l*G+g],-1));
                if (DirectionalGateTransverse()) {
                    // Both raw moments use the common global frame. Project
                    // off the bond once, with no parity or self subtraction.
                    // Distinct bindings also sum both seeds for self images.
                    const double c=1.0/(pole*pole);
                    if (DirectionalGateCross()) {
                        endpoint_i[f]=local_z;
                        endpoint_j[f]=source_z;
                    }
                    if (DirectionalGateJoint()) recv[f]=p.scale(local_dot,c);
                    if (cross_channels) continue;
                    const int aggregate=p.add(p.scale(pair_dot,c),p.product(local_dot,response,-c*c));
                    if (DirectionalGateAzimuth() && l>1)
                        resolve(p,l,axis,aggregate,local_z,source_z,c,G,
                                direction.data()+sus2_azimuth::first(J,l)*G+g);
                    else direction[axial_width+f]=aggregate;
                }
            }
        }
        if (DirectionalGateCross() && !cross_channels) {
            // Lower the higher degree through each intermediate degree on
            // the same axis. Both the angular and moment inputs stay on the
            // local tape, including their force/virial loss tangents.
            auto transverse = [&](int j,const Moment& u,const Moment& v,int* out) {
                int a=0,b=0,dot=0;
                for (int m=0;m<=2*j;++m) {
                    accumulate(a,u[m],y[j*j+m],1.);
                    accumulate(b,v[m],y[j*j+m],1.);
                    accumulate(dot,u[m],v[m],1.);
                }
                const double pole=RDM0Angular::PoleValue(j),c=1./(pole*pole);
                const int aggregate=p.add(p.scale(dot,c),p.product(a,b,-c*c));
                if (j==1) out[0]=aggregate;
                else resolve(p,j,axis,aggregate,u,v,c,1,out);
            };
            for (int h=2;h<=J;++h) for (int g=0;g<G;++g) {
                Moment u=endpoint_i[(h-1)*G+g],v=endpoint_j[(h-1)*G+g];
                for (int j=h-1;j>=1;--j) {
                    Moment lower_u={},lower_v={};
                    const auto& map=sus2_azimuth::lowering(j+1);
                    for (int t=0;t<map.count;++t) {
                        const auto& r=map.terms[t];
                        accumulate(lower_u[r.to],u[r.from],axis[r.axis],r.weight);
                        accumulate(lower_v[r.to],v[r.from],axis[r.axis],r.weight);
                    }
                    u=lower_u;
                    v=lower_v;
                    int a[4]={},b[4]={};
                    transverse(j,endpoint_i[(j-1)*G+g],v,a);
                    transverse(j,u,endpoint_j[(j-1)*G+g],b);
                    const double sign=(h-j)%2 ? -1. : 1.;
                    const int start=sus2_azimuth::first_cross(J,j,h);
                    for (int m=0;m<j;++m)
                        direction[(start+m)*G+g]=p.scale(p.add(a[m],p.scale(b[m],sign)),
                                                        .5*sus2_azimuth::strength(j,h,m+1));
                }
            }
        }
        if (DirectionalGateJoint()) {
            // The receiver uses +n and the forward ordered pair, even when
            // the other endpoint is a periodic image of the same atom.
            basis(first,second,true,r,radius);
            inner_radial(first,second,1,J+1);
            for (int f=0;f<axial_width;++f)
                recv[f]=p.add(recv[f],p.scale(radial[G+f],-1.));
            if (cross_channels)
                channel_tape.apply(p,axis,y.data(),endpoint_i,endpoint_j,recv.data(),direction.data());
            else for (int j=1;j<=J;++j) for (int h=j;h<=J;++h) for (int g=0;g<G;++g) {
                const int a=(j-1)*G+g,b=(h-1)*G+g;
                direction[sus2_azimuth::first_polar(J,j,h)*G+g]=p.add(
                    p.product(direction[a],recv[b],.5),p.product(direction[b],recv[a],.5));
            }
        }
        for (int row=0;row<P;++row) {
            // Effect node signals are k-major. Its serialized directional
            // matrix and every Adaptive projected layout are ell-major.
            const int slot=adaptive ? row : (row%K)*L+row/K;
            int response=p.bind(source[G*H+slot]);
            if (!cross_channels) for (int u=0;u<response_width;++u)
                accumulate(response,param(DirectionalGateWeightOffset()+row*response_width+u),direction[u],1);
            signal[row]=response;
        }
        if (cross_channels)
            p.project(signal[0],P,direction.data(),response_width,regression_coeffs.data(),DirectionalGateWeightOffset());
        if (request.penalty) {
            const double norm=(*request.penalty_weights)[second];
            for (int l=0;l<L;++l) for (int k=0;k<K;++k) {
                const int node=p.product(param(TwoLayerGateAdditiveCoeffIndex(second,k*L+l)),signal[l*K+k]);
                const double x=p.nodes[node].x.value;
                *request.penalty+=norm*x*x;
                if (gradient) p.seed(node,2*norm*x);
            }
            return;
        }
        basis(first,second,false,r,radius);
        for (int l=0;l<L;++l) for (int o=0;o<O;++o) {
            int total=0;
            for (int k=0;k<K;++k) {
                const int mu=k*L+l, offset=mu_to_radial_eval_block_[mu]*N;
                int row=0;
                for (int n=0;n<N;++n) {
                    const int idx=((l*O+o)*K+k)*N+n;
                    int w=param(TwoLayerGateRadialMixingCoeffOffset()+idx);
                    if (adaptive) for (int t=0;t<AdaptiveRadialLatentCount();++t) {
                        const int amplitude=AdaptiveRadialAmplitudeOffset()+AdaptiveRadialAmplitudeLocal(second,idx,t);
                        accumulate(w,param(amplitude),signal[AdaptiveRadialProjectionRow(idx,t)],1);
                    }
                    accumulate(row,raw[offset+n],w,1);
                }
                int neighbor=param(OuterTypeCoeffIndex(second,mu));
                if (!adaptive)
                    accumulate(neighbor,param(TwoLayerGateAdditiveCoeffIndex(second,mu)),signal[l*K+k],1);
                accumulate(total,row,p.product(param(OuterTypeCoeffIndex(first,mu)),neighbor),1);
            }
            for (int m=-l;m<=l;++m) {
                const int h=l*l+l+m;
                int angular=y[h];
                if (l>0 && l<=tensor_message_lmax_) for (int g=0;g<G;++g)
                    accumulate(angular,param(TensorMessageCoeffIndex(l,o,g)),p.bind(source[g*H+h]),1);
                accumulate(moment[OuterKRank1OuterBasicIndex(o,l,m)],total,angular,1);
            }
        }
    };
    auto readout = [&](int i,int column) {
        const int type=neighborhoods[i].my_type;
        State* local=state.data()+size_t(i)*width;
        const int center=param(LinearCoeffOffset()+type);
        int head=0, selected=0;
        auto feature = [&](int col,int index,int node,double multiplier,bool use_center) {
            if (components) {
                if (column<0 || col==column) {
                    selected=use_center && fixed_center ? p.product(node,center) : node;
                    energy_cmpnts[col]+=p.nodes[selected].x.value;
                }
            } else {
                int value=p.product(param(index),node,multiplier);
                head=p.add(head,use_center ? p.product(center,value) : value);
            }
        };
        if (components && (column<0 || column==type)) energy_cmpnts[type]+=1;
        for (int q=0;q<alpha_scalar_moments;++q) {
            const int idx=(species ? type*alpha_scalar_moments : 0)+q;
            const int node=moment[alpha_moment_mapping[q]], col=species_count+idx;
            if (descriptors) (*descriptors)[size_t(i)*descriptor_width+q]=p.nodes[node].x.value;
            else if (site_features) {
                (*site_features)[size_t(i)*ScalarReadoutCoeffCount()+idx]=
                    (species ? 1.0 : p.nodes[center].x.value)*linear_mults[q]*p.nodes[node].x.value;
            } else {
                feature(col,LinearCoeffOffset()+col,node,linear_mults[q],!species);
                if (!components && !gradient)
                    max_linear[q]=std::max(max_linear[q],std::abs(regression_coeffs[LinearCoeffOffset()+col]*p.nodes[node].x.value));
            }
        }
        if (site_features) return;
        if (JointReadoutEnabled()) {
            std::fill(joint.begin(),joint.end(),0);
            for (size_t b=0;b<joint_readout_graph_.basic.size();++b) {
                const auto& spec=joint_readout_graph_.basic[b];
                const int l=spec[1],m=spec[2],h=l*l+l+m;
                int sum=0;
                if (spec[0]==0) for (int o=0;o<O;++o)
                    sum=p.add(sum,moment[OuterKRank1OuterBasicIndex(o,l,m)]);
                else for (int g=0;g<G;++g) sum=p.add(sum,p.bind(local[g*H+h]));
                joint[b]=p.scale(sum,1.0/(spec[0]==0 ? O : G));
            }
            for (const auto& t:joint_readout_graph_.products)
                accumulate(joint[t.target],joint[t.left],joint[t.right],t.coeff);
            for (int q=0;q<JointReadoutScalarCount();++q) {
                const int col=JointReadoutLinearColumnOffset()+(species ? type*JointReadoutScalarCount() : 0)+q;
                const int node=joint[joint_readout_graph_.scalar_mapping[q]];
                if (descriptors) (*descriptors)[size_t(i)*descriptor_width+alpha_scalar_moments+q]=p.nodes[node].x.value;
                else feature(col,JointReadoutCoeffIndex(type,q),node,1,!species);
            }
        }
        if (descriptors) return;
        if (TwoLayerGateReadoutEnabled()) {
            const int offset=TwoLayerGateReadoutLinearColumnOffset(), first=InnerReadoutScalarOffset();
            for (int q=0;q<Q+first;++q)
                feature(offset+q,TwoLayerGateReadoutCoeffOffset()+q,q<first ? p.leaf(1) :
                    p.bind(local[G*H+P+q-first]),1,true);
        }
        if (components) {
            if (derive) p.seed(selected,1);
        } else {
            const int energy=p.add(p.add(center,param(type)),head);
            if (gradient) p.seed(energy,{(*energy_weights)[i],1});
            else {
                cfg.cal_se0[i]=p.nodes[head].x.value;
                cfg.cal_se[i]=p.nodes[energy].x.value;
                cfg.energy+=cfg.cal_se[i];
                if (derive) p.seed(energy,1);
            }
        }
    };

    for (int i=0;i<atoms;++i) {
        if (neighborhoods[i].my_type<0 || neighborhoods[i].my_type>=species_count)
            ERROR("Directional gate atom type out of range");
    }
    for (int i=0;i<atoms;++i) gate(i,false,-1);
    // Linear least squares needs independent coordinate adjoints per column.
    // Replay one column at a time to avoid storing a dense per-edge Jacobian.
    const bool per_column=components && derive;
    for (int col=per_column ? 0 : -1;col<(per_column ? cols : 0);++col) {
        for (auto& s:state) s.adj=Dual();
        for (int i=0;i<atoms;++i) {
            p.reset(derive);
            const auto& nb=neighborhoods[i];
            coords.resize(nb.count);
            std::fill(moment.begin(),moment.end(),0);
            for (int e=0;e<nb.count;++e) outer_edge(i,nb,e);
            if (!request.penalty) {
                products(sh_products_,OuterKRank1ProductStart(),int(sh_products_.size()));
                readout(i,col);
            }
            if (derive) reverse(i,col);
        }
        if (derive) for (int i=0;i<atoms;++i) gate(i,true,col);
    }
}
