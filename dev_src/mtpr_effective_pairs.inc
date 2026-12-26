// Effective pairs are a conditional partition of the scalar energy, not
// derivatives of the energy with respect to a distance or a gate. All
// environment-dependent radial, angular and normalization factors are taken
// at the actual geometry. No per-edge model evaluation or division by a
// moment, site energy or coordination number is required.
namespace effective_pair_detail {

// The SH builder sorts each CG product by *node number*. The left operand
// therefore need not contain the historical q0 leg. Recover that leg from
// the tensor group labels, never from m or a numerical value. For repeated
// identical tensors the two permutations have already been coalesced.
// Split such terms equally to preserve the full covariant contraction.
struct Tag {
    int first, second, degree;
    Tag(int q=INT_MAX) : first(q), second(INT_MAX), degree(q==INT_MAX ? 0 : 1) {}
    static Tag combine(const Tag& a, const Tag& b) {
        Tag t;
        t.first = std::min(a.first,b.first);
        t.second = std::min(std::max(a.first,b.first),std::min(a.second,b.second));
        t.degree = a.degree+b.degree;
        return t;
    }
    bool operator<(const Tag& b) const {
        if (first!=b.first) return first<b.first;
        if (second!=b.second) return second<b.second;
        // For the six-body tree (01)((23)4), prefer (01) on a tie.
        return degree<b.degree;
    }
};

struct Plan {
    struct Step { int source, other, target; double scale; };
    std::vector<Step> steps;
    template<class Product>
    void append(const Product& p, std::vector<Tag>& tags, bool cartesian=false) {
        const Tag a=tags[p.left], b=tags[p.right];
        tags[p.target]=Tag::combine(a,b);
        if (p.left==p.right || (!cartesian && a<b)) {
            steps.push_back({p.left,p.right,p.target,p.coeff});
        } else if (!cartesian && b<a) {
            steps.push_back({p.right,p.left,p.target,p.coeff});
        } else {
            const double w=cartesian && (a.degree+b.degree)>0
                ? double(a.degree)/(a.degree+b.degree) : .5;
            steps.push_back({p.left,p.right,p.target,w*p.coeff});
            steps.push_back({p.right,p.left,p.target,(1.-w)*p.coeff});
        }
    }
    void apply(const double* x, double* weights) const {
        for (auto it=steps.rbegin(); it!=steps.rend(); ++it)
            weights[it->source]+=weights[it->target]*it->scale*x[it->other];
    }
};

// Value-only Effect projection for a single center. The basis and the
// directed type/gate factor do not depend on output channel o. Packing
// their product once turns sum_k f_ek sum_n W_okn R_ekn into Y W^T.
// Each shell has a distinct W. Keep the scalar order as a bounded fallback.
struct MixPanel {
    std::vector<double> data;
    bool allocate(int degree, int L, int K, int N, int O, size_t stride) {
        const size_t columns=size_t(K)*N;
        if (degree<8 || O<6 || columns<24 || stride>INT_MAX) return false;
        const size_t max_count=(2u<<20)/sizeof(double);
        if (size_t(degree)>max_count/(L*columns+stride)) return false;
        data.resize(size_t(degree)*L*columns);
        return true;
    }
    void add(int edge, int degree, int L, int K, int N, const int* offset,
             const double* factor, const double* basis) {
        for (int l=0;l<L;++l) {
            double* row=data.data()+(size_t(l)*degree+edge)*K*N;
            for (int k=0;k<K;++k) {
                const int t=l*K+k;
                const double* r=basis+offset[t];
                for (int n=0;n<N;++n) row[k*N+n]=factor[t]*r[n];
            }
        }
    }
    void project(int degree, int L, int K, int N, int O, const double* w,
                 double* v, size_t stride) const {
        const int columns=K*N;
        for (int l=0;l<L;++l)
            cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,degree,O,columns,
                        1.,data.data()+size_t(l)*degree*columns,columns,
                        w+size_t(l)*O*columns,columns,0.,v+l*O,int(stride));
    }
};

inline double contract(const double* row, const double* w, int size) {
    double value=0.;
    for (int b=0;b<size;++b) value+=row[b]*w[b];
    return value;
}

} // namespace effective_pair_detail

struct MLMTPR::PairProjection {
    effective_pair_detail::Plan outer, inner, joint;
    effective_pair_detail::MixPanel panel;
    std::vector<size_t> start;
    std::vector<double> directed, reference, site, rows, mixed, seed, gate, aux, joint_seed;
    int begin, width;
    PairProjection(const MLMTPR& m, const Neighborhoods& nb, bool stream)
        : start(nb.size()+1), reference(nb.size()), site(nb.size()),
          seed(stream ? 0 : m.alpha_moments_count),
          begin(m.OuterKRankEnabled() ? m.outer_k_rank1_basic_begin_ : 0),
          width(m.OuterKRankEnabled() ? m.outer_k_rank1_basic_count_ : m.alpha_index_basic_count) {
        using effective_pair_detail::Tag;
        for (int i=0;i<nb.size();++i) start[i+1]=start[i]+nb[i].count;
        directed.resize(start.back());
        const int L=m.sh_l_max_+1;
        std::vector<Tag> tags(m.alpha_moments_count);
        if (!m.is_sh_potential_) {
            for (int b=0;b<m.alpha_index_basic_count;++b) tags[b]=Tag(0);
            for (int i=0;i<m.alpha_index_times_count;++i) {
                const auto& t=m.alpha_index_times_;
                const SHProduct p={t.comp0[i],t.comp1[i],t.comp3[i],double(t.comp2[i])};
                outer.append(p,tags,true);
            }
            return;
        }
        // Tag every component of an irrep with the same q index. Contracted
        // ranks (including the two lanes of WBN-Cross) have their own order.
        for (int b=0;b<m.alpha_index_basic_count;++b) {
            const int mu=m.alpha_index_basic_.comp0[b], l=m.alpha_index_basic_.comp1[b];
            tags[b]=Tag((L-1-l)*m.sh_k_max_+m.sh_k_max_-1-mu/L);
        }
        auto tag_block = [&](int base,int count) {
            int b=base;
            for (int l=L-1;l>=0;--l)
                for (int k=count-1;k>=0;--k)
                    for (int h=0;h<=2*l;++h)
                        tags[b++]=Tag((L-1-l)*count+count-1-k);
        };
        if (m.OuterKRankEnabled()) tag_block(begin,m.OuterGraphChannels());
        if (m.TwoLayerGateKRankEnabled()) tag_block(m.two_layer_gate_k_rank_basic_begin_,m.two_layer_gate_k_rank_);
        const size_t first=m.OuterKRank1ProductStart();
        outer.steps.reserve(m.sh_products_.size()-first);
        if (m.TwoLayerGateReadoutEnabled() || m.JointReadoutEnabled()) {
            gate.resize(m.alpha_moments_count);
            if (m.TwoLayerGateReadoutEnabled()) {
                if (m.TwoLayerGateKRankEnabled()) {
                    for (int k=m.two_layer_gate_k_rank_product_begin_;k<m.two_layer_gate_k_rank_product_end_;++k)
                        inner.append(m.sh_products_[k],tags);
                } else {
                    for (int k:m.two_layer_gate_required_product_indices_)
                        inner.append(m.sh_products_[k],tags);
                }
            }
        }
        for (size_t k=first;k<m.sh_products_.size();++k)
            outer.append(m.sh_products_[k],tags);
        if (m.JointReadoutEnabled()) {
            const auto& g=m.joint_readout_graph_;
            if (!stream) joint_seed.resize(g.moments_count);
            std::vector<Tag> jt(g.moments_count);
            for (size_t k=0;k<g.basic.size();++k)
                jt[k]=Tag((L-1-g.basic[k][1])*2+g.basic[k][0]);
            for (const auto& p:g.products) joint.append(p,jt);
        }
    }

    // Directional/SO(2) kernels use absolute primitive indices. A single
    // prefix supports those indices without a graph-sized row per neighbor.
    void allocate(int n) { rows.assign(size_t(begin)+size_t(n)*width,0.); }
    double* row(int e) { return rows.data()+size_t(e)*width; }
    void reduce(int i, const Neighborhood& nb, const double* w) {
        for (int e=0;e<nb.count;++e)
            directed[start[i]+e]+=effective_pair_detail::contract(row(e)+begin,w+begin,width);
    }
    void reset() {
        std::fill(seed.begin(),seed.end(),0.);
        std::fill(gate.begin(),gate.end(),0.);
    }
};


// Inner scalar heads and the inner part of a joint contraction contribute
// directly. The inner signal used *inside* an outer edge is already in that
// edge and must not be counted again.
void MLMTPR::ProjectInnerPairs(const Neighborhood& nb, int i, PairProjection& p, double factor)
{
    if (p.gate.empty() || !nb.count) return;
    const auto& required=two_layer_gate_required_moment_indices_;
    if (TwoLayerGateReadoutEnabled()) {
        const int Q=TwoLayerGateScalarCount(), off=InnerReadoutScalarOffset();
        if (!required.empty() && two_layer_gate_moment_values_cache_.size()>=(size_t(i)+1)*required.size()) {
            const auto* saved=two_layer_gate_moment_values_cache_.data()+size_t(i)*required.size();
            for (size_t k=0;k<required.size();++k) moment_vals[required[k]]=saved[k];
        } else {
            CalcTwoLayerGateScalarValuesOnly(nb,sh_gate_scalar_values_,i);
        }
        for (int q=0;q<Q;++q) {
            const int id=TwoLayerGateScalarMomentIndexUnchecked(q);
            const double w=factor*TwoLayerGateReadoutCoeff(off+q);
            p.site[i]+=w*moment_vals[id];
            p.gate[id]+=w;
        }
        p.inner.apply(moment_vals,p.gate.data());
    }
    if (EffectUsesMixBasis()) {
        const int L=sh_l_max_+1, G=two_layer_gate_k_rank_, H=L*L;
        if (!HasTwoLayerEdgePrimitiveCache(i,false,false))
            ERROR("Effective-pair inner mix requires prepared primitive rows");
        for (int e=0;e<nb.count;++e) {
            const size_t edge=TwoLayerEdgePrimitiveOffset(i,e);
            const double* y=two_layer_edge_sh_values_cache_.data()+edge*H;
            const double* row=effect_inner_edge_values_.data()+edge*L*G;
            double v=0.;
            for (int l=0;l<L;++l) for (int g=0;g<G;++g) {
                const int b=TwoLayerGateKRankBasicIndex(g,l,-l);
                v+=row[l*G+g]*effective_pair_detail::contract(y+l*l,p.gate.data()+b,2*l+1);
            }
            p.directed[p.start[i]+e]+=v;
        }
    } else {
        BackpropTwoLayerGateKRankAdjoints(p.gate);
        for (int e=0;e<nb.count;++e) {
            CalcTwoLayerGateEdgeBasicValues(nb,e,i,p.aux);
            p.directed[p.start[i]+e]+=effective_pair_detail::contract(
                p.aux.data(),p.gate.data(),alpha_index_basic_count);
        }
    }
}

void MLMTPR::ProjectLocalPairs(Configuration& cfg, const Neighborhoods& neighbors, PairProjection& p)
{
    const bool gated=RequiresTwoLayerGateEvaluation();
    if (gated) {
        BuildTwoLayerEdgePrimitiveCache(neighbors,false,false);
        PrepareTwoLayerGateValues(cfg,neighbors);
        active_two_layer_gate_values_=&two_layer_gate_values_;
        if (MultiLayerGateEnabled()) active_second_layer_gate_values_=&second_layer_gate_values_;
    }
    const bool pure=OuterUsesPureRadialMatrix();
    const bool mixed=TwoLayerGateRadialMixingEnabled();
    const bool residual=TwoLayerResidualEnabled();
    const bool repuls=!is_sh_potential_ && p_RadialBasis->GetRBTypeString()=="RBChebyshev_repuls";
    const int raw=pure ? 0 : alpha_index_basic_count;
    const int H=(sh_l_max_+1)*(sh_l_max_+1);
    const int mix=mixed ? H*outer_k_rank_ : 0;
    std::vector<int> mixed_nodes(mix);
    for (int a=0;mixed && a<outer_k_rank_;++a)
        for (int l=0;l<=sh_l_max_;++l)
            for (int m=-l;m<=l;++m) mixed_nodes[a*H+l*l+l+m]=OuterKRank1OuterBasicIndex(a,l,m);

    for (int i=0;i<neighbors.size();++i) {
        const auto& nb=neighbors[i];
        const int t=nb.my_type;
        if (gated) active_two_layer_edge_cache_atom_index_=i;
        const double factor=(residual || UsesSpeciesReadout()) ? 1. : linear_coeffs[t];
        const int head=species_count+(UsesSpeciesReadout() ? t*alpha_scalar_moments : 0);
        // A residual model has two readouts on two forward graphs, once
        // without the gate, then with it. The one-body term appears once.
        for (int layer=residual ? 0 : 1;layer<=1;++layer) {
            if (gated) active_two_layer_gate_values_=layer ? &two_layer_gate_values_ : nullptr;
            p.reset();
            p.rows.assign(size_t(nb.count)*raw,0.);
            p.mixed.assign(size_t(nb.count)*mix,0.);
            if (is_sh_potential_)
                SHMomentRows(nb,p.rows.data(),p.mixed.data());
            else
                CartesianMomentRows<true>(nb,basis_vals,p.rows.data());
            for (int q=0;q<alpha_scalar_moments;++q) {
                const int idx=alpha_moment_mapping[q];
                const double w=factor*linear_mults[q]*(layer ? linear_coeffs[head+q] : TwoLayerResidualE0Coeff(q));
                p.site[i]+=w*moment_vals[idx];
                p.seed[idx]+=w;
            }
            p.outer.apply(moment_vals,p.seed.data());
            if (is_sh_potential_) BackpropOuterKRank1Adjoints(p.seed);
            p.aux.resize(mix);
            for (int b=0;b<mix;++b) p.aux[b]=p.seed[mixed_nodes[b]];
            for (int e=0;e<nb.count;++e) {
                double v=0.;
                if (raw) v+=effective_pair_detail::contract(p.rows.data()+size_t(e)*raw,p.seed.data(),raw);
                if (mix) v+=effective_pair_detail::contract(p.mixed.data()+size_t(e)*mix,p.aux.data(),mix);
                if (repuls && nb.dists[e]<p_RadialBasis->min_dist) {
                    const double r=10000.*(std::exp(-10.*(nb.dists[e]-1.))-
                                           std::exp(-10.*(p_RadialBasis->min_dist-1.)));
                    v+=r;
                    p.site[i]+=r;
                }
                p.directed[p.start[i]+e]+=v;
            }
        }
        ProjectInnerPairs(nb,i,p,factor);
    }
}

void MLMTPR::ProjectAdaptivePairs(const Neighborhoods& neighbors, PairProjection& p)
{
    // Full, shared-n, shared-o, tensor and joint layouts all materialize
    // the physical harmonic rows and the contracted radial value per edge.
    PrepareAdaptiveRadial(neighbors,false,false);
    auto& ex=adaptive_radial_execution_;
    const bool mix=AdaptiveUsesMixBasis(), tensor=TensorMessageEnabled();
    const int O=outer_k_rank_, G=two_layer_gate_k_rank_, L=sh_l_max_+1;
    const int H=ex.harmonics, TC=tensor ? TensorMessageComponentCount() : 0;
    const auto& graph=joint_readout_graph_;
    for (int i=0;i<neighbors.size();++i) {
        const auto& nb=neighbors[i];
        const int t=nb.my_type;
        const double center=linear_coeffs[t], factor=UsesSpeciesReadout() ? 1. : center;
        ForwardAdaptiveRadialSite(nb,i,nullptr);
        p.reset();
        for (int q=0;q<alpha_scalar_moments;++q) {
            const int id=alpha_moment_mapping[q];
            const double w=factor*linear_mults[q]*regression_coeffs[ScalarReadoutCoeffIndex(t,q)];
            p.site[i]+=w*ex.values[id];
            p.seed[id]+=w;
        }
        if (JointReadoutEnabled()) {
            std::fill(p.joint_seed.begin(),p.joint_seed.end(),0.);
            for (int q=0;q<JointReadoutScalarCount();++q) {
                const int id=graph.scalar_mapping[q];
                const double w=factor*regression_coeffs[JointReadoutCoeffIndex(t,q)];
                p.site[i]+=w*ex.joint_values[id];
                p.joint_seed[id]+=w;
            }
            p.joint.apply(ex.joint_values.data(),p.joint_seed.data());
            for (size_t b=0;b<graph.basic.size();++b) {
                const auto& s=graph.basic[b];
                const int l=s[1], m=s[2], h=l*l+l+m;
                if (!s[0]) {
                    for (int o=0;o<O;++o) p.seed[ex.outer_nodes[o*H+h]]+=p.joint_seed[b]/O;
                } else {
                    for (int g=0;g<G;++g) p.gate[TwoLayerGateKRankBasicIndex(g,l,m)]+=p.joint_seed[b]/G;
                }
            }
        }
        p.outer.apply(ex.values.data(),p.seed.data());
        for (int e=0;e<nb.count;++e) {
            const size_t edge=two_layer_edge_offsets_cache_[i]+e;
            const double* y=two_layer_edge_sh_values_cache_.data()+edge*H;
            const double* radial=ex.radial_values.data()+edge*L*O;
            const double* hmsg=tensor ? ex.tensor_messages.data()+size_t(nb.inds[e])*TC : nullptr;
            double v=0.;
            for (int l=0;l<L;++l) for (int o=0;o<O;++o) {
                const int mu=o*L+l;
                const double species=mix ? 1. : regression_coeffs[ex.type_offset[mu]+t]*
                    regression_coeffs[ex.type_offset[mu]+nb.types[e]];
                double a=0.;
                for (int m=-l;m<=l;++m) {
                    const int h=l*l+l+m;
                    double angular=y[h];
                    if (tensor && l>0 && l<=tensor_message_lmax_)
                        angular+=hmsg[TensorMessageComponentIndex(l,o,m)];
                    a+=p.seed[ex.outer_nodes[o*H+h]]*angular;
                }
                v+=a*species*radial[l*O+o];
            }
            p.directed[p.start[i]+e]=v;
        }
        ProjectInnerPairs(nb,i,p,center);
    }
}


namespace effective_pair_detail {

// Duals of just the active lattice rows. A full inverse is undefined for
// molecules, wires and slabs. The relative vector comes from the actual
// neighbor entry, not a minimum-image guess.
struct Images {
    double dual[3][3] = {};
    bool periodic=false;
    explicit Images(const Configuration& cfg) {
        double q[3][3]={}, transform[3][3]={};
        for (int a=0;a<3;++a) {
            double r2=0.;
            for (int b=0;b<3;++b) {
                q[a][b]=cfg.lattice[a][b];
                r2+=q[a][b]*q[a][b];
            }
            if (!r2) continue;
            periodic=true;
            transform[a][a]=1.;
            for (int c=0;c<a;++c) {
                double d=0.;
                for (int b=0;b<3;++b) d+=q[a][b]*q[c][b];
                for (int b=0;b<3;++b) {
                    q[a][b]-=d*q[c][b];
                    transform[a][b]-=d*transform[c][b];
                }
            }
            double length=0.;
            for (int b=0;b<3;++b) length+=q[a][b]*q[a][b];
            if (!(length>1e-24*r2)) ERROR("Effective pairs require independent periodic lattice rows");
            const double inv=1./std::sqrt(length);
            for (int b=0;b<3;++b) { q[a][b]*=inv; transform[a][b]*=inv; }
            for (int c=0;c<3;++c) for (int b=0;b<3;++b)
                dual[c][b]+=transform[a][c]*q[a][b];
        }
    }
    std::array<int,3> shift(const Configuration& cfg,int i,int j,const Vector3& r) const {
        std::array<int,3> image={{0,0,0}};
        if (!periodic) return image;
        const auto t=r-(cfg.pos(j)-cfg.pos(i));
        for (int a=0;a<3;++a) {
            const double v=dual[a][0]*t[0]+dual[a][1]*t[1]+dual[a][2]*t[2];
            if (!(std::abs(v)<double(INT_MAX))) ERROR("Effective-pair translation out of range");
            image[a]=int(std::round(v));
            if (std::abs(v-image[a])>1e-6) ERROR("Inconsistent effective-pair periodic image");
        }
        return image;
    }
};

// In native lists each i<j insertion appends its reverse to j immediately.
// Thus all incoming lower-index edges form a prefix, even for repeated
// images of exactly the same length. Consume it once in insertion order.
// Self-images alone use a local translation lookup.
void collect(EffectivePairs& result,const Configuration& cfg,const Neighborhoods& nb,
             const Images& images,const std::vector<size_t>& start,
             const std::vector<double>& directed,const ZBLPotential* zbl,
             double outside=0.,std::ostream* legacy=nullptr) {
    std::vector<int> cursor(nb.size(),0);
    std::map<std::array<int,3>,int> self;
    for (int i=0;i<nb.size();++i) {
        const auto& n=nb[i];
        for (int e=cursor[i];e<n.count;++e) {
            const int j=n.inds[e];
            int b=-1;
            if (j<i || j>=nb.size()) ERROR("Invalid effective-pair neighbor ordering");
            if (i!=j) {
                b=cursor[j]++;
                if (b>=nb[j].count || nb[j].inds[b]!=i ||
                    (n.vecs[e]+nb[j].vecs[b]).NormSq()>1e-18)
                    ERROR("Effective-pair reverse edge is missing or out of order");
            }
            const double r=n.dists[e];
            if (legacy) {
                // Preserve the old neighbor order and both incidences of a
                // self-image. Skip image resolution, repulsion and result rows.
                const double value=directed[start[i]+e]+(i==j ? 0. : directed[start[j]+b]);
                *legacy<<std::min(n.my_type,n.types[e])<<' '<<std::max(n.my_type,n.types[e])
                       <<' '<<r<<' '<<value<<'\n';
                continue;
            }
            if (outside && r<outside) continue;
            const double rep=zbl ? zbl->PairEnergy(n.my_type,n.types[e],r) : 0.;
            if (outside && rep==0.) continue;
            const auto s=images.shift(cfg,i,j,n.vecs[e]);
            if (i==j) {
                const std::array<int,3> rev={{-s[0],-s[1],-s[2]}};
                if (rev==s) ERROR("Zero-translation self edge");
                auto it=self.find(rev);
                if (it==self.end()) {
                    if (!self.emplace(s,e).second) ERROR("Duplicate effective-pair image");
                    continue;
                }
                b=it->second;
                self.erase(it);
            }
            const double a0=outside ? 0. : directed[start[i]+e];
            const double b0=outside ? 0. : directed[start[j]+b];
            if (!std::isfinite(rep) || !std::isfinite(a0) || !std::isfinite(b0))
                ERROR("Nonfinite effective-pair contribution");
            result.pairs.push_back({i,j,s,n.vecs[e],r,a0,b0,rep});
            if (i==j && s<std::array<int,3>{{0,0,0}}) {
                auto& back=result.pairs.back();
                for (int k=0;k<3;++k) { back.shift[k]*=-1; back.displacement[k]*=-1; }
                std::swap(back.from_i,back.from_j);
            }
            result.site_energies[i]+=.5*rep;
            result.site_energies[j]+=.5*rep;
            result.zbl_energy+=rep;
        }
        if (!self.empty()) ERROR("Missing opposite effective-pair self-image");
    }
}

} // namespace effective_pair_detail

EffectivePairs MLMTPR::CalcEffectivePairs(Configuration& cfg)
{
    if (!cfg.size()) return EffectivePairs();
    const Neighborhoods neighbors(cfg,CutOff());
    return CalcEffectivePairs(cfg,neighbors,ZBLEvaluationEnabled());
}

EffectivePairs MLMTPR::CalcEffectivePairs(Configuration& cfg,const Neighborhoods& neighbors,
                                          bool include_zbl)
{
    return EffectivePairsImpl(cfg,neighbors,include_zbl,nullptr);
}

EffectivePairs MLMTPR::EffectivePairsImpl(Configuration& cfg,const Neighborhoods& neighbors,
                                          bool include_zbl,std::ostream* legacy)
{
    using namespace effective_pair_detail;
    if (neighbors.size()!=cfg.size() || neighbors.cutoff!=CutOff())
        ERROR("Effective pairs require the full native list at the learned cutoff");
    if (!cfg.size()) return EffectivePairs();
    for (int i=0;i<cfg.size();++i) {
        const auto& nb=neighbors[i];
        if (nb.my_type!=cfg.type(i) || nb.my_type<0 || nb.my_type>=species_count)
            ERROR("Effective-pair type out of range");
        for (int e=0;e<nb.count;++e)
            if (nb.inds[e]<0 || nb.inds[e]>=cfg.size() || nb.types[e]!=cfg.type(nb.inds[e])
                || !(nb.dists[e]>0.) || !std::isfinite(nb.dists[e]))
                ERROR("Invalid effective-pair neighbor or coincident atoms");
    }
    struct Reset {
        MLMTPR& m;
        void clear() {
            m.active_two_layer_gate_values_=nullptr;
            m.active_two_layer_gate_adjoints_=nullptr;
            m.active_second_layer_gate_values_=nullptr;
            m.active_second_layer_gate_adjoints_=nullptr;
            m.active_two_layer_edge_cache_atom_index_=-1;
            m.two_layer_full_edge_cache_for_next_calc_=false;
            m.two_layer_reuse_full_edge_cache_once_=false;
            m.two_layer_forward_final_moment_cache_ready_=false;
        }
        ~Reset() { clear(); }
    } guard{*this};
    guard.clear();
    PrepareEvalCaches();
    if (TwoLayerGateReadoutEnabled() && two_layer_gate_required_product_indices_.empty())
        BuildTwoLayerGateProductProgram();
    const bool stream=NeedsOuterUpdate() || UseStreamedMix(false);
    PairProjection p(*this,neighbors,stream);
    for (int i=0;i<cfg.size();++i) {
        const int t=cfg.type(i);
        const double center=linear_coeffs[t];
        const double inner_scale=(UsesSpeciesReadout() && !OuterUsesAdaptiveRadialCoefficients() && !stream)
            ? 1. : center;
        p.site[i]=p.reference[i]=regression_coeffs[t]+center+
            (TwoLayerGateReadoutIncludesConstant() ? inner_scale*TwoLayerGateReadoutCoeff(0) : 0.);
    }
    if (stream) PredictDirectionalGate<false,true>(cfg,neighbors,false,false,nullptr,-1,false,&p);
    else if (OuterUsesAdaptiveRadialCoefficients()) ProjectAdaptivePairs(neighbors,p);
    else ProjectLocalPairs(cfg,neighbors,p);

    // Check the independent scalar readout before adding repulsion. Do not
    // absorb an error into the reference, rescale pairs or assign a residual.
    EffectivePairs result;
    for (int i=0;i<cfg.size();++i) {
        double sum=0., scale=1.+std::abs(p.reference[i]);
        for (size_t k=p.start[i];k<p.start[i+1];++k) {
            sum+=p.directed[k];
            scale+=std::abs(p.directed[k]);
        }
        if (!std::isfinite(p.site[i]) || !std::isfinite(sum) ||
            std::abs((p.site[i]-p.reference[i])-sum)>1.e-9*scale) {
            std::ostringstream msg;
            msg<<"Effective-pair closure failed at atom "<<i<<", reference "<<p.reference[i]
               <<", readout "<<p.site[i]<<", directed sum "<<sum;
            ERROR(msg.str());
        }
        result.energy+=p.site[i];
    }
    result.one_body.swap(p.reference);
    result.site_energies.swap(p.site);
    if (!legacy) result.pairs.reserve(p.directed.size()/2);
    const auto* rep=(HasZBL() && include_zbl) ? &ZBL() : nullptr;
    const Images images(cfg);
    collect(result,cfg,neighbors,images,p.start,p.directed,rep,0.,legacy);
    if (rep && rep->MaxOuterCutoff()>CutOff()) {
        // Extra repulsion-only images must never change a gate/coordination.
        const Neighborhoods extra(cfg,rep->MaxOuterCutoff());
        collect(result,cfg,extra,images,p.start,p.directed,rep,CutOff());
    }
    result.energy+=result.zbl_energy;
    if (!std::isfinite(result.energy)) ERROR("Nonfinite effective-pair energy");
    return result;
}

void MLMTPR::CalcEij(Configuration& cfg,std::ofstream& out)
{
    CalcEij(cfg,out,false,0);
}

void MLMTPR::CalcEij(Configuration& cfg,std::ostream& out,bool extended,size_t frame)
{
    out.setf(std::ios::scientific, std::ios::floatfield);
    out.precision(extended ? 17 : 15);
    if (!extended) {
        if (cfg.size()) EffectivePairsImpl(cfg,Neighborhoods(cfg,CutOff()),false,&out);
        return;
    }

    const EffectivePairs result=CalcEffectivePairs(cfg);
    out<<"# frame "<<frame<<" atoms "<<cfg.size()<<" pairs "<<result.pairs.size()
       <<" energy "<<result.energy<<" zbl "<<result.zbl_energy<<'\n';
    out<<"# atom index type one_body site_energy\n";
    for (int i=0;i<cfg.size();++i)
        out<<"# atom "<<i<<' '<<cfg.type(i)<<' '<<result.one_body[i]<<' '<<result.site_energies[i]<<'\n';
    out<<"# i j type_i type_j sx sy sz dx dy dz distance from_i from_j ep_energy zbl_energy pair_energy\n";
    for (const auto& r:result.pairs) {
        out<<r.i<<' '<<r.j<<' '<<cfg.type(r.i)<<' '<<cfg.type(r.j);
        for (int s:r.shift) out<<' '<<s;
        for (int k=0;k<3;++k) out<<' '<<r.displacement[k];
        out<<' '<<r.distance<<' '<<r.from_i<<' '<<r.from_j<<' '<<r.learned()
           <<' '<<r.zbl<<' '<<r.total()<<'\n';
    }
}
