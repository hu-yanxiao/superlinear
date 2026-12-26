// DPA-4 (25)-(26) inspired local update. Real symmetric-parity paths only.
// The first tensor is degree-wise RMS normalized. Neither path adds a
// neighbor shell. Store a snapshot for the entire residual (no in-place feedback).
struct NodeCG {
    struct Term { int j,h,d; double c; };
    struct Block { int J,H,D; std::vector<Term> terms; };
    std::vector<Block> blocks;
    explicit NodeCG(int L) {
        for(int j=1;j<L;++j) for(int h=0;h<L;++h)
            for(int d=std::abs(j-h);d<L && d<=j+h;d+=2) {
                Block b{j,h,d,{}};
                for(int a=-j;a<=j;++a) for(int k=-h;k<=h;++k)
                    for(int m=-d;m<=d;++m) {
                        if(std::abs(m)!=std::abs(a+k) && std::abs(m)!=std::abs(a-k)) continue;
                        const double c=GateUpgradeRealCGCoeff(j,a,h,k,d,m);
                        if (c!=0.) b.terms.push_back({j+a,h+k,d+m,c});
                    }
                blocks.push_back(std::move(b));
            }
    }
    static const NodeCG* get(int L) {
#define LAB_DATA(S) case S: { static const NodeCG data(S); return &data; }
        switch(L) {
            LAB_DATA(2) LAB_DATA(3) LAB_DATA(4) LAB_DATA(5) LAB_DATA(6) LAB_DATA(7)
            default:throw std::invalid_argument("Unsupported node CG order");
        }
#undef LAB_DATA
    }
};

template<class T> class Coupling {
    const int L,F,G,O;
    const bool self;
    const NodeCG* table;
    const int *left,*right;
    const double *w;
    const double scale;
    std::vector<T> a,b,da,db,inv;
public:
    Coupling(const Layout& p,const std::vector<int>& in,const std::vector<int>& out,const double* weights):
        L(p.degree_count),F(L*L),G(p.rank),O(p.channels),self(p.self),
        table(p.coupling ? NodeCG::get(L) : nullptr),left((self ? out : in).data()),right(out.data()),
        w(weights),scale(G ? .5/std::sqrt(double(G)) : 0.) {
        if (!table) return;
        if (int(table->blocks.size())!=p.paths) throw std::logic_error("Bad CG layout");
        a.resize(size_t(F)*G); b.resize(size_t(F)*O);
        da.resize(a.size());db.resize(b.size());inv.resize(L);
    }
    void forward(const T* z,T* x) {
        for(int j=1;j<L;++j) {
            const double c=1./(G*(2*j+1));
            T sum=.1;
            for (int g=0;g<G;++g) {
                T* out=a.data()+j*j*G+g*(2*j+1);
                const T* src=(self ? x : z)+left[j*G+g];
                for(int m=0;m<=2*j;++m) {
                    out[m]=src[m];sum+=c*src[m]*src[m];
                }
            }
            inv[j]=reciprocal(root(sum));
            for(int r=j*j*G;r<(j+1)*(j+1)*G;++r) a[r]=inv[j]*a[r];
        }
        for(int h=0;h<L;++h) for(int o=0;o<O;++o)
            std::copy_n(x+right[h*O+o],2*h+1,b.data()+h*h*O+o*(2*h+1));
        int off=0;
        for(const auto& row:table->blocks) {
            const int j=row.J,h=row.H,d=row.D;
            for(int o=0;o<O;++o) {
                const T* rhs=b.data()+h*h*O+o*(2*h+1);
                T* y=x+right[d*O+o];
                for(int g=0;g<G;++g,++off) {
                    const T* lhs=a.data()+j*j*G+g*(2*j+1);
                    const double f=scale*w[off];
                    for(const auto& t:row.terms) y[t.d]+=(f*t.c)*lhs[t.j]*rhs[t.h];
                }
            }
        }
    }
    // Condition on the normalized left tensor, and project the linear
    // right leg only. Accumulate separately so no new seed feeds the map.
    void project_pairs(T* dx) {
        std::fill(db.begin(),db.end(),T(0.));
        int off=0;
        for(const auto& row:table->blocks) {
            const int j=row.J,h=row.H,d=row.D;
            for(int o=0;o<O;++o) {
                T* dr=db.data()+h*h*O+o*(2*h+1);
                const T* dy=dx+right[d*O+o];
                for(int g=0;g<G;++g,++off) {
                    const T* lhs=a.data()+j*j*G+g*(2*j+1);
                    for(const auto& t:row.terms) dr[t.h]+=(scale*w[off]*t.c)*dy[t.d]*lhs[t.j];
                }
            }
        }
        for(int h=0;h<L;++h)for(int o=0;o<O;++o)for(int m=0;m<=2*h;++m)
            dx[right[h*O+o]+m]+=db[h*h*O+o*(2*h+1)+m];
    }
    void reverse(T* dz,T* dx,double* grad) {
        std::fill(da.begin(),da.end(),T(0.));
        std::fill(db.begin(),db.end(),T(0.));
        int off=0;
        for(const auto& row:table->blocks) {
            const int j=row.J,h=row.H,d=row.D;
            for(int o=0;o<O;++o) {
                const T* rhs=b.data()+h*h*O+o*(2*h+1);
                T* dr=db.data()+h*h*O+o*(2*h+1);
                const T* dy=dx+right[d*O+o];
                for(int g=0;g<G;++g,++off) {
                    const T* lhs=a.data()+j*j*G+g*(2*j+1);
                    T* dl=da.data()+j*j*G+g*(2*j+1);
                    T dw=0.;
                    for(const auto& t:row.terms) {
                        const T dt=(scale*t.c)*dy[t.d];
                        if(grad) dw+=dt*lhs[t.j]*rhs[t.h];
                        dl[t.j]+=w[off]*dt*rhs[t.h];
                        dr[t.h]+=w[off]*dt*lhs[t.j];
                    }
                    if(grad) grad[off]+=parameter(dw);
                }
            }
        }
        for(int j=1;j<L;++j) {
            T beta=0.;
            for(int r=j*j*G;r<(j+1)*(j+1)*G;++r) beta+=da[r]*a[r];
            beta=(1./(G*(2*j+1)))*beta;
            for(int g=0;g<G;++g) {
                T* seed=(self ? dx : dz)+left[j*G+g];
                for(int m=0;m<=2*j;++m) {
                    const int r=j*j*G+g*(2*j+1)+m;
                    seed[m]+=inv[j]*(da[r]-beta*a[r]);
                }
            }
        }
        // Identity contribution is already in dx.
        for(int h=0;h<L;++h) for(int o=0;o<O;++o) {
            T* seed=dx+right[h*O+o];
            for(int m=0;m<=2*h;++m) seed[m]+=db[h*h*O+o*(2*h+1)+m];
        }
    }
};
