// Exact native derivatives for the directional mix-basis formats. The gate
// is replayed for its pullback, keeping the derivative program local to a
// single neighborhood. Effect 1.24 may cache a bounded set of paired values
// and adjoints across centers. No local derivative tape survives a center.
#include "rd_m0_angular.h"
#include <type_traits>

namespace directional_gate {
inline size_t cache_bytes(const char* name,size_t mb);
} // namespace directional_gate
#define SUS2_SL_NATIVE_WBN_BLAS
#include "effect_attention_flow.inc"
#undef SUS2_SL_NATIVE_WBN_BLAS
#include "mtpr_directional_fast.inc"
namespace directional_gate {
struct State {
    Dual x, adj;
};
// A tape only lives on a single center. Save values and the first adjoint
// for the exact opposite image until the second center is visited.
struct MatchedBonds : ReverseIndex {
    std::vector<State> cache;
    std::vector<Dual> features;
    int rows, axial, stride, width;
    MatchedBonds(const Neighborhoods& nb,int P,int A,int W,bool enabled)
        : ReverseIndex(nb,sizeof(State)*(P+2*A)+sizeof(Dual)*W,enabled ? pair_cache_budget() : 0),
          rows(P),axial(A),stride(P+2*A),width(W) {
        cache.resize(size_t(count)*stride);
        features.resize(size_t(count)*width);
    }
    Dual* values(int key) { return key ? features.data()+size_t(std::abs(key)-1)*width : nullptr; }
    State* entry(int key) { return cache.data()+size_t(std::abs(key)-1)*stride; }
    State* radial(int key) { return entry(key)+rows+(key<0 ? axial : 0); }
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
        const State* paired;
        int one,period;
        // Only the legacy Adaptive outer map has nonconstant coefficients.
        // signal points at the first bound node of this block. Latent
        // components are contiguous. Adjacent n share the row for
        // shared-n, otherwise the next n starts at the next node.
        int amplitude,signal,latent,stride;
        Dual weight(const State* states,int i,int n) const {
            Dual w(weights[i]);
            const double* a=weights+(amplitude-offset)+i*latent;
            const State* s=states+signal+n*stride;
            for (int t=0;t<latent;++t) {
                w.value+=a[t]*s[t].x.value;
                w.dot+=a[t]*s[t].x.dot;
            }
            return w;
        }
    };
    std::vector<Projection> projections;
    std::vector<int> columns;
    void contract(Dual& out,const int* features,const double* w,int count) const {
        for (int u=0;u<count;++u) {
            const auto x=nodes[features[u]].x;
            out.value+=w[u]*x.value;
            out.dot+=w[u]*x.dot;
        }
    }
    void project(int first,int rows,const int* features,int count,const double* coeff,int offset,
                 const State* paired=nullptr,int one=0,const int* reverse_d=nullptr,int period=1) {
        if (record) {
            projections.push_back({links.size(),columns.size(),count,first,rows,offset,coeff+offset,paired,one,period,0,0,0,0});
            columns.insert(columns.end(),features,features+count*period);
            if (one) columns.insert(columns.end(),reverse_d,reverse_d+one);
        }
        for (int r=0;r<rows;++r) {
            Dual& out=nodes[first+r].x;
            const auto w=coeff+offset+r*count;
            contract(out,features+(r%period)*count,w,paired?one:count);
            if (paired) {
                out.value+=paired[r].x.value;
                out.dot+=paired[r].x.dot;
            }
        }
    }

    // A single (l,o) block. Each k has its own bank of N inputs.
    // w_kn = w0_kn + sum_t a_knt s_nt. The projection shares s over k
    // and, in shared-n, over n. Recompute w in reverse to avoid a tape
    // node for every radial coefficient, latent factor and partial sum.
    void adaptive_bank(int first,int K,const int* features,int N,const double* coeff,
                       int offset,int amplitude,int signal,int latent,int stride) {
        const Projection op{links.size(),columns.size(),N,first,K,offset,coeff+offset,
                            nullptr,0,K,amplitude,signal,latent,stride};
        if (record) {
            projections.push_back(op);
            columns.insert(columns.end(),features,features+K*N);
        }
        for (int k=0;k<K;++k) {
            Dual& out=nodes[first+k].x;
            for (int n=0;n<N;++n) {
                const int i=k*N+n;
                const Dual w=op.weight(nodes.data(),i,n), x=nodes[features[i]].x;
                out.value+=x.value*w.value;
                out.dot+=x.value*w.dot+x.dot*w.value;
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
        if (gradient) pullback<true>(gradient->data());
        else pullback<false>(nullptr);
    }
    // The E/F-only tape has no parameter adjoint. Compile a separate
    // replay so its inner loops cannot load a null vector's data pointer.
    template<bool Parameters>
    void pullback(double* grad) {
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
            if (it->latent) {
                // Pull x*w back to x and w. For w = w0 + a*s, the
                // coefficient gradients use the value slot of the adjoint,
                // while s needs both slots for the force and virial terms.
                for (int k=it->rows-1;k>=0;--k) {
                    const Dual a=nodes[it->first+k].adj;
                    for (int n=it->count-1;n>=0;--n) {
                        const int i=k*it->count+n, raw=columns[it->begin+i];
                        const Dual x=nodes[raw].x, w=it->weight(nodes.data(),i,n);
                        seed(raw,{a.value*w.value+a.dot*w.dot,a.dot*w.value});
                        const Dual b{a.value*x.value+a.dot*x.dot,a.dot*x.value};
                        if (Parameters) grad[it->offset+i]+=b.value;
                        for (int t=0;t<it->latent;++t) {
                            const int h=it->signal+n*it->stride+t, j=it->amplitude+i*it->latent+t;
                            const double v=it->weights[j-it->offset];
                            seed(h,{b.value*v,b.dot*v});
                            if (Parameters) grad[j]+=b.value*nodes[h].x.value+b.dot*nodes[h].x.dot;
                        }
                    }
                }
                continue;
            }
            for (int r=0;r<it->rows;++r) {
                const Dual a=nodes[it->first+r].adj;
                auto propagate=[&](int u,int node,Dual z) {
                    const int k=r*it->count+u;
                    const double w=it->weights[k];
                    seed(node,{z.value*w,z.dot*w});
                    if (Parameters) {
                        const Dual x=nodes[node].x;
                        grad[it->offset+k]+=z.value*x.value+z.dot*x.dot;
                    }
                };
                Dual both=a;
                if (it->paired) {
                    const Dual previous=it->paired[r].adj;
                    for (int u=0;u<it->one;++u) {
                        propagate(u,columns[it->begin+u],a);
                        propagate(u,columns[it->begin+it->count+u],previous);
                    }
                    both.value+=previous.value;
                    both.dot+=previous.dot;
                }
                const auto begin=it->begin+(r%it->period)*it->count;
                for (int u=it->one;u<it->count;++u)
                    propagate(u,columns[begin+u],both);
            }
        }
        replay(0);
        for (const auto& src:sources) {
            const Dual a=nodes[src.first].adj;
            src.second->adj.value+=a.value;
            src.second->adj.dot+=a.dot;
        }
        if (Parameters)
            for (const auto& p:parameters) grad[p.second]+=nodes[p.first].adj.value;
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
               const std::vector<Moment>& zj,const int* recv,int* f,Dual* shared) {
        if (plan.pairs.empty()) return;
        std::copy_n(f,s*plan.rank,send.begin());
        prepare(p,axis,y,zi,left);
        prepare(p,axis,y,zj,right);
        // For a paired bond the first visit evaluates the bilinear forms
        // and caches their coupled columns. The reverse visit needs only
        // the two endpoint partials. All operations between each product
        // and the restored column are linear, so no product replay is needed.
        auto add_term=[&](int& sum,int a,int b,double w) {
            if (!shared) {
                sum=p.add(sum,p.product(a,b,w));
                return;
            }
            if (!sum) sum=p.leaf(0.);
            const auto x=p.nodes[a].x,z=p.nodes[b].x;
            if (p.record) {
                p.link(sum,a,w*z.value,w*z.dot);
                p.link(sum,b,w*x.value,w*x.dot);
            } else {
                p.nodes[sum].x.value+=w*x.value*z.value;
                p.nodes[sum].x.dot+=w*(x.dot*z.value+x.value*z.dot);
            }
        };
        plan.visit([&](const CrossPlan::Pair& d,int a,int b,int idx) {
            const int j=d.j,h=d.h,u=(j-1)*plan.rank+a,v=(h-1)*plan.rank+b;
            const auto& table=sus2_azimuth::table(j);
            const double pole=RDM0Angular::PoleValue(j),norm=1./(pole*pole);
            const auto& low_i=left[id(j,j,a)];
            const auto& low_j=right[id(j,j,a)];
            const auto& high_i=left[id(j,h,b)];
            const auto& high_j=right[id(j,h,b)];
            int q[5]={};
            add_term(q[0],recv[u],send[v],.5);
            add_term(q[0],recv[v],send[u],.5);
            for (int t=0;t<j;++t) {
                auto dot = [&](const Arm& x,const Arm& z) {
                    int sum=0;
                    for (int m=0;m<=2*j;++m)
                        add_term(sum,x.power[t][m],z.power[t][m],1.);
                    sum=p.scale(sum,norm);
                    if (!t) add_term(sum,x.axial,z.axial,-norm*norm);
                    return sum;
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
                const int col=idx+k*d.stride;
                f[col]=value;
                if (shared) {
                    if (p.record) p.nodes[value].x=shared[col];
                    else shared[col]=p.nodes[value].x;
                }
            }
        });
    }
};
} // namespace directional_gate

#include "mtpr_directional_train.inc"

// Ordinary mix-basis is the zero-angular-response case. It can still
// share the raw basis, the gate projection and the outer mixer. Retain
// the independent implementations for unsupported readouts and as an oracle.
bool MLMTPR::UseStreamedMix(bool training) const
{
    if (!EffectUsesMixBasis() || DirectionalGateLMax() || tensor_message_lmax_
        || !TwoLayerGateEnabled() || JointReadoutEnabled() || TwoLayerGateReadoutEnabled()
        || MultiLayerGateEnabled() || TwoLayerResidualEnabled() || TwoLayerGateEdgeL1Enabled()
        || two_layer_gate_site_mode_!="neighbor") return false;
    if (AdaptiveUsesMixBasis()) {
        // Adaptive's dedicated projection cache amortizes both forward
        // and adjoint contractions. Keep the joint stream opt-in here.
        const char* flag=std::getenv("SUS2_SL_STREAM_MIX");
        if (training || !flag || std::strcmp(flag,"1")) return false;
    } else if (!TwoLayerGateUsesFullScalarWeights() && !EffectGateTanhProjection()) return false;
    const char* mode=std::getenv("SUS2_SL_STREAM_MIX");
    // The older fallback predates the site update. With J=0 WBN still
    // requires the outer site evaluator even if ordinary streaming is disabled.
    return SiteOnlyWBN() || !mode || std::strcmp(mode,"0");
}

// For a fixed linear head problem h = h_scalar + B D. At B=0 its
// coordinate Jacobian is also the scalar one. This does not hold for
// d/dB, so only the linear component builders may use this shortcut.
bool MLMTPR::NeedsDirectionalLinearComponents() const
{
    if (!NeedsOuterUpdate()) return false;
    if (!is_sh_potential_ || !EffectUsesMixBasis() || !TwoLayerGateEnabled()
        || TwoLayerResidualEnabled() || TwoLayerGateEdgeL1Enabled()
        || MultiLayerGateEnabled() || TwoLayerGateReadoutEnabled()
        || JointReadoutEnabled() || TensorMessageEnabled()) return true;
    const char* ref = std::getenv("SUS2_SL_DIRECTIONAL_REFERENCE");
    if (ref && !std::strcmp(ref, "1")) return true;

    // The optimizer can mutate regression_coeffs in place between calls.
    // Check the live block, including inactive rows, without a tolerance.
    const int offset = DirectionalGateWeightOffset(), count = DirectionalStorageCount();
    if (offset < 0 || count <= 0 || size_t(offset) + size_t(count) > regression_coeffs.size())
        ERROR("Invalid directional gate parameter layout for linear components");
    // In a Wigner product the hidden maps can be nonzero at initialization.
    // Its contribution and coordinate derivatives vanish identically if C is
    // exactly zero. A and B never feed any other branch. This shortcut only
    // applies to the fixed readout solve, never to nonlinear gradients.
    const auto lab=AttentionLayout();
    const int skip=lab.hidden ? 2*(lab.wbn_size/3) : 0;
    const int start=lab.hidden ? count-lab.wbn_size : count;
    for (int i = 0; i < count; ++i) {
        if (i>=start && i<start+skip)continue;
        // Ignore only the sign bit of IEEE zero, even with denormals-are-zero.
        std::uint64_t bits;
        static_assert(sizeof(bits) == sizeof(double), "Expected binary64 coefficients");
        std::memcpy(&bits, &regression_coeffs[offset+i], sizeof(bits));
        if (bits << 1) return true;
    }
    return false;
}

bool MLMTPR::UseAnalyticDirectionalGradient() const
{
    if (!DirectionalChannelsCross() || AdaptiveUsesMixBasis() || tensor_message_lmax_ ||
        JointReadoutEnabled() || TwoLayerGateReadoutEnabled()) return false;
    const char* mode=std::getenv("SUS2_SL_CROSS_TRAIN");
    return !mode || !*mode || !std::strcmp(mode,"analytic");
}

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
    if (!EffectUsesMixBasis() || (!J && !UseStreamedMix(gradient!=nullptr)) || atoms!=neighborhoods.size())
        ERROR("Invalid directional gate configuration");
    PrepareEvalCaches();
    two_layer_reuse_full_edge_cache_once_=two_layer_full_edge_cache_for_next_calc_=false;
    if (gradient) {
        if ((!request.penalty && (!energy_weights || int(energy_weights->size())!=atoms)) ||
            (force_weights && !force_weights->empty() && int(force_weights->size())!=atoms))
            ERROR("Invalid directional gate energy/force weights");
        gradient->resize(CoeffCount());
        if (!request.penalty && (!J || UseAnalyticDirectionalGradient())) {
            AccumulateDirectionalCrossGrad(neighborhoods,request);
            return;
        }
    } else if (components) {
        std::fill(energy_cmpnts,energy_cmpnts+cols,0.0);
        if (forces) { forces_cmpnts.resize(atoms,cols,3); forces_cmpnts.set(0); }
        if (stress) std::memset(stress_cmpnts,0,cols*sizeof(stress_cmpnts[0]));
        // A checkpoint with nonzero directions also needs the readout metric
        // when resuming with efs-head. Select analytic tangents or prediction
        // adjoints by shape. Retain the separate scalar-tape oracle.
        // Energy-only construction already visits all columns together.
        const char* reference=std::getenv("SUS2_SL_DIRECTIONAL_REFERENCE");
        // The bare directional checkpoint has the same independent readout
        // columns as the augmented model. A nonzero attention count is not
        // required. The initial all-zero directional shortcut stays intact.
        if (atoms>0 && derive && (SiteOnlyWBN() || (J>0 && DirectionalChannelsCross())) && !adaptive && !tensor_message_lmax_
            && !TwoLayerGateReadoutEnabled() && !JointReadoutEnabled()
            && !request.penalty && !site_features && !descriptors
            && cols==species_count+(species ? species_count : 1)*alpha_scalar_moments
            && (!reference || std::strcmp(reference,"1"))) {
            for (int i=0;i<atoms;++i) {
                const int t=neighborhoods[i].my_type;
                if (t<0 || t>=species_count) ERROR("Invalid readout atom type");
                energy_cmpnts[t]+=1.;
            }
            // One tangent gives one physical row of the FULL component Jacobian.
            // The original one-column reverse remains available for wide frames.
            const size_t nforce=forces ? 3*size_t(atoms) : 0;
            const size_t axes=nforce+(stress ? 9 : 0);
            const char* jvp=std::getenv("SUS2_SL_HEAD_JVP");
            // A normal solve squares the condition number and can amplify
            // a last-bit change of Jacobian orientation on a short sample.
            // Keep its legacy columns. The diagonal efs-head metric and
            // standalone components can safely use the shorter orientation.
            if (!request.normal_equations && axes && axes<=size_t(cols-species_count)
                && (!jvp || std::strcmp(jvp,"0"))) {
                Array1D row(cols);
                std::vector<Vector3> fw(forces ? atoms : 0,Vector3(0.,0.,0.));
                Matrix3 sw(0.,0.,0., 0.,0.,0., 0.,0.,0.);
                DirectionalRequest tangent=request;
                tangent.component_row=row.data();
                for (size_t axis=0;axis<axes;++axis) {
                    tangent.component_energy=axis==0 ? energy_cmpnts : nullptr;
                    const bool force=axis<nforce;
                    const size_t k=force ? axis : axis-nforce;
                    if(force) fw[k/3][k%3]=1.;
                    else sw[k/3][k%3]=-1.;
                    tangent.force_weights=force?&fw:nullptr;
                    tangent.stress_weights=force?nullptr:&sw;
                    std::fill(row.begin(),row.end(),0.);
                    AccumulateDirectionalCrossGrad(neighborhoods,tangent);
                    for(int col=species_count;col<cols;++col) {
                        if (force) forces_cmpnts(k/3,col,k%3)=row[col];
                        else stress_cmpnts[col][k/3][k%3]=row[col];
                    }
                    if (force) fw[k/3][k%3]=0.;
                    else sw[k/3][k%3]=0.;
                }
                return;
            }
            Configuration out=cfg;
            out.cal_se.resize(atoms);
            out.cal_se0.resize(atoms);
            for (int col=species_count;col<cols;++col) {
                ResetEFS(out);
                PredictDirectionalGate<true>(out,neighborhoods,forces,stress,nullptr,col,fixed_center);
                energy_cmpnts[col]=out.energy;
                if (forces) for (int i=0;i<atoms;++i) for (int a=0;a<3;++a)
                    forces_cmpnts(i,col,a)=out.force(i,a);
                if (stress) for (int a=0;a<3;++a) for(int b=0;b<3;++b)
                    stress_cmpnts[col][a][b]=out.stresses[a][b];
            }
            return;
        }
    } else if (!site_features && !descriptors && !request.penalty) {
        ResetEFS(cfg);
        cfg.has_energy(true); cfg.has_forces(forces); cfg.has_stresses(stress);
        cfg.has_site_energies(true);
        cfg.cal_se.resize(atoms); cfg.cal_se0.resize(atoms);
        cfg.type_mean.assign(cfg.unique_elems.size(),0.0);
        // Keep the tape available as a numerical oracle for prediction.
        const char* reference=std::getenv("SUS2_SL_DIRECTIONAL_REFERENCE");
        if ((!J && !SiteOnlyWBN()) || !reference || std::strcmp(reference,"1")!=0) {
            PredictDirectionalGate(cfg,neighborhoods,forces,stress,request.fused_gate_x);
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
    const bool cross_training=cross_channels && gradient;
    const char* option=cross_training ? std::getenv("SUS2_SL_CROSS_TRAIN") : nullptr;
    const bool both=cross_training && (!option || !*option || !std::strcmp(option,"both"));
    // Pre-1.24 directional models have a single, contiguous signal map.
    // Batch its matrix products without pairing or reordering the two endpoints.
    const char* legacy_mode=gradient && !cross_channels ? std::getenv("SUS2_SL_DIRECTIONAL_DENSE") : nullptr;
    const bool legacy_dense=J>0 && !cross_channels && gradient && !request.penalty &&
        (!legacy_mode || std::strcmp(legacy_mode,"0"));
    const bool fused_dense=legacy_dense || both || (option && !std::strcmp(option,"dense"));
    const bool paired=both || (option && !std::strcmp(option,"pair"));
    const int response_width=cross_channels ? DirectionalChannelWidth() : DirectionalGateAzimuth() ? sus2_azimuth::blocks(J,DirectionalGateCross(),DirectionalGateJoint())*G
        : axial_width*(DirectionalGateTransverse() ? 2 : 1);
    MatchedBonds bonds(neighborhoods,P,axial_width,response_width,paired && !request.penalty && !channel_tape.plan.pairs.empty());
    std::vector<Dual> first_signal(bonds.cache.empty()?0:P);
    std::vector<int> scalar_nodes(fused_dense?Q:0);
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
    // Each radial bank is a [output,k,n] tensor applied to [k,n].
    // Use one rectangular primitive per l and bank with k-periodic inputs.
    std::vector<int> bank(fused_dense?K*N:0);
    auto mix_basis=[&](int l,int rows,int offset,int sender) {
        if (!fused_dense) return 0;
        for (int k=0;k<K;++k) {
            const int start=mu_to_radial_eval_block_[k*L+l]*N;
            std::copy_n(raw.data()+start,N,bank.data()+k*N);
        }
        const int first=p.leaf(0.);
        for (int i=1;i<rows*K;++i) p.leaf(0.);
        if (sender>=0 && adaptive) {
            const int T=AdaptiveRadialLatentCount(), amp=AdaptiveRadialAmplitudeOffset();
            const int stride=AdaptiveRadialSharedN() ? 0 : 1;
            for (int o=0;o<rows;++o) {
                // The projected response is shared across k. Each
                // amplitude still has its own k and radial index.
                const int idx=(l*rows+o)*K*N;
                p.adaptive_bank(first+o*K,K,bank.data(),N,regression_coeffs.data(),
                    offset+idx,amp+AdaptiveRadialAmplitudeLocal(sender,idx),
                    signal[AdaptiveRadialProjectionRow(idx)],T,stride);
            }
        } else {
            p.project(first,rows*K,bank.data(),N,regression_coeffs.data(),offset+l*rows*K*N,
                      nullptr,0,nullptr,K);
        }
        return first;
    };
    auto inner_radial = [&](int first,int second,int begin,int end) {
        for (int l=begin;l<end;++l) {
            const int first_row=mix_basis(l,G,EffectInnerMixCoeffOffset(),-1);
            for (int g=0;g<G;++g) {
                int s=0;
                for (int k=0;k<K;++k) {
                    const int mu=k*L+l, offset=mu_to_radial_eval_block_[mu]*N;
                    int row=first_row ? first_row+g*K+k : 0;
                    if (!first_row) for (int n=0;n<N;++n)
                        accumulate(row,param(EffectInnerMixCoeffOffset()+((l*G+g)*K+k)*N+n),raw[offset+n],1);
                    accumulate(s,row,p.product(param(TwoLayerGateTypeCoeffIndex(first,mu)),
                                               param(TwoLayerGateTypeCoeffIndex(second,mu))),1);
                }
                radial[l*G+g]=s;
            }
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
            // Each ordered exclusion already exists in the inner gate.
            // Seed its two-end contribution here on the usual gate replay.
            if (const int match=bonds.key(i,e)) {
                State* saved=bonds.radial(match);
                for (int f=0;f<axial_width;++f) {
                    const int id=radial[G+f];
                    if (replay) p.seed(id,saved[f].adj);
                    else saved[f].x=p.nodes[id].x;
                }
            }
            for (int l=0;l<L;++l) for (int g=0;g<G;++g) for (int m=-l;m<=l;++m)
                accumulate(moment[TwoLayerGateKRankBasicIndex(g,l,m)],radial[l*G+g],y[l*l+l+m],1);
        }
        products(sh_products_,two_layer_gate_k_rank_product_begin_,two_layer_gate_k_rank_product_end_);
        const int start=adaptive ? AdaptiveRadialWeightOffset() : TwoLayerGateWeightOffset();
        const bool bottleneck=EffectGateTanhProjection();
        if (fused_dense) {
            // Keep the existing order of physical rows and the original
            // scalar-vector activation. Record one rectangular map instead
            // of a parameter leaf, product and sum for every coefficient.
            for (int q=0;q<Q;++q) scalar_nodes[q]=moment[TwoLayerGateScalarMomentIndexUnchecked(q)];
            auto dense=[&](int offset,int rows,int cols,const int* input,std::vector<int>& output) {
                for (int a=0;a<rows;++a) output[a]=p.leaf(0.);
                p.project(output.front(),rows,input,cols,regression_coeffs.data(),offset);
            };
            if (bottleneck) {
                dense(start,K,Q,scalar_nodes.data(),hidden);
                for (int k=0;k<K;++k) hidden[k]=p.activate(hidden[k]);
                dense(start+K*Q,P,K,hidden.data(),signal);
            } else {
                dense(start,P,Q,scalar_nodes.data(),signal);
                if (adaptive && AdaptiveRadialTanh())
                    for (int row=0;row<P;++row) signal[row]=p.activate(signal[row]);
            }
        } else {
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
#include "effect_attention_tape.inc"
    auto outer_edge = [&](int i,const Neighborhood& nb,int e) {
        State* source=state.data()+size_t(nb.inds[e])*width;
        const int first=nb.my_type, second=nb.types[e];
        const int radius=geometry(i,nb,e);
        const double r=nb.dists[e];
        const int match=bonds.key(i,e);
        const size_t mark=p.nodes.size();
        if (match>0) p.record=false;
        // Reuse the specific image already used in the node gate. If no
        // exact reverse is certified, evaluate its ordered radial directly.
        auto exclusion=[&](int key,int a,int b) {
            if (key) {
                State* saved=bonds.radial(key);
                for (int f=0;f<axial_width;++f) radial[G+f]=p.bind(saved[f]);
            } else {
                basis(a,b,true,r,radius);
                inner_radial(a,b,1,J+1);
            }
        };
        exclusion(-match,second,first);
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
            exclusion(match,first,second);
            for (int f=0;f<axial_width;++f)
                recv[f]=p.add(recv[f],p.scale(radial[G+f],-1.));
            if (cross_channels)
                channel_tape.apply(p,axis,y.data(),endpoint_i,endpoint_j,recv.data(),direction.data(),bonds.values(match));
            else for (int j=1;j<=J;++j) for (int h=j;h<=J;++h) for (int g=0;g<G;++g) {
                const int a=(j-1)*G+g,b=(h-1)*G+g;
                direction[sus2_azimuth::first_polar(J,j,h)*G+g]=p.add(
                    p.product(direction[a],recv[b],.5),p.product(direction[b],recv[a],.5));
            }
        }
        if (match>0) {
            State* saved=bonds.entry(match);
            const int one=channel_tape.plan.one;
            for (int row=0;row<P;++row) {
                const int slot=(row%K)*L+row/K;
                Dual out=source[G*H+slot].x;
                const double* w=regression_coeffs.data()+DirectionalGateWeightOffset()+row*response_width;
                p.contract(out,direction.data(),w,one);
                p.contract(saved[row].x,direction.data()+one,w+one,response_width-one);
                out.value+=saved[row].x.value;
                out.dot+=saved[row].x.dot;
                first_signal[row]=out;
            }
            // Primal-only angular nodes are dead. Reverse will differentiate
            // the opposite representation of this bond once for both seeds.
            p.nodes.resize(mark);
            p.record=true;
            for (int row=0;row<P;++row) {
                const int slot=(row%K)*L+row/K;
                const int node=signal[row]=p.bind(source[G*H+slot]);
                p.nodes[node].x=first_signal[row];
                p.sources.emplace_back(node,saved+row);
            }
        } else {
            for (int row=0;row<P;++row) {
                // Effect node signals are k-major. Its serialized directional
                // matrix and every Adaptive projected layout are ell-major.
                const int slot=adaptive ? row : (row%K)*L+row/K;
                int response=p.bind(source[G*H+slot]);
                if (!cross_channels && !legacy_dense) for (int u=0;u<response_width;++u)
                    accumulate(response,param(DirectionalGateWeightOffset()+row*response_width+u),direction[u],1);
                signal[row]=response;
            }
            if (cross_channels || legacy_dense)
                p.project(signal[0],P,direction.data(),response_width,regression_coeffs.data(),DirectionalGateWeightOffset(),
                          match<0?bonds.entry(match):nullptr,match<0?channel_tape.plan.one:0,recv.data());
        }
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
        if (attend || layout.focus) {
            ar[e]=radius;
            std::copy_n(y.data(),H,angles_saved.data()+size_t(e)*H);
        }
        const auto turn=layout.sides && !request.penalty ? transport_center(i,e,nb,y.data()) : std::vector<int>();
        basis(first,second,false,r,radius);
        for (int l=0;l<L;++l) {
            const int first_row=mix_basis(l,O,TwoLayerGateRadialMixingCoeffOffset(),second);
            for (int o=0;o<O;++o) {
                int total=0;
                for (int k=0;k<K;++k) {
                    const int mu=k*L+l, offset=mu_to_radial_eval_block_[mu]*N;
                    int row=first_row ? first_row+o*K+k : 0;
                    if (!first_row) for (int n=0;n<N;++n) {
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
                if (attend || layout.focus) { values[(e*L+l)*O+o]=total;continue; }
                for (int m=-l;m<=l;++m) {
                    const int h=l*l+l+m;
                    int angular=turn.empty() ? y[h] : p.add(y[h],turn[o*H+h]);
                    if (l>0 && l<=tensor_message_lmax_) for (int g=0;g<G;++g)
                        accumulate(angular,param(TensorMessageCoeffIndex(l,o,g)),p.bind(source[g*H+h]),1);
                    accumulate(moment[OuterKRank1OuterBasicIndex(o,l,m)],total,angular,1);
                }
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
            if (attend || layout.focus) {
                ar.resize(nb.count); values.resize(size_t(nb.count)*L*O);
                angles_saved.resize(size_t(nb.count)*H);
            }
            for (int e=0;e<nb.count;++e) outer_edge(i,nb,e);
            if (attend) attend_center(i,nb);
            if (layout.focus && !request.penalty) focus_center(nb);
            if (layout.coupling && !request.penalty) couple_center(i);
            if (layout.wbn && !request.penalty) wigner_center();
            if (layout.gram_heads && !request.penalty) gram_center();
            if (layout.rms_size && !request.penalty) rms_center();
            if (!request.penalty) {
                products(sh_products_,OuterKRank1ProductStart(),int(sh_products_.size()));
                readout(i,col);
            }
            if (derive) reverse(i,col);
        }
        if (derive) for (int i=0;i<atoms;++i) gate(i,true,col);
    }
}
