// A dense on-site bilinear equivariant residual. The result is a sum of
// real CG products with learnable channel maps. The O(3)-even paths use
// one representative per exchange class. No angular quadrature or grid.
struct PairCG {
    struct Index { int start1,start2,row,offset; };
    std::vector<Index> indices;
    std::vector<NodeCG::Block> rows;
    std::vector<double> factor;
    int block=0;
    PairCG(const Layout& lab,int L,int O) {
        if(!lab.wbn)return;
        rows.push_back({0,0,0,{{0,0,0,1.}}});
        for(const auto& b:NodeCG::get(L)->blocks) if(b.H<=b.J)rows.push_back(b);
        factor.resize(L);
        for(int k=0;k<int(rows.size());++k) {
            const int j=rows[k].J,h=rows[k].H,d=rows[k].D;
            for(int a=0;a<O;++a) {
                const int start=lab.diagonal ? a : 0;
                const int stop=lab.diagonal || j==h ? a+1 : O;
                for(int b=start;b<stop;++b) {
                    indices.push_back({j*j*O+(2*j+1)*a,h*h*O+(2*h+1)*b,k,block});
                    block+=O;
                    factor[d]+=1.;
                }
            }
        }
        for(double& f:factor)f=1./std::sqrt(f);
        if(block!=lab.pair_size)throw std::logic_error("Inconsistent on-site weight table");
    }
};
template<class T> class Bilinear {
    const int L,O;
    const bool gate;
    const int* output;
    const double* w;
    PairCG plan;
    // SO(3) multiplication has one CG contraction on the spatial
    // indices and another on the frame indices. Fold the latter into
    // the channel coefficients, independent of position and atom.
    const int chi,span;
    const double* raw;
    std::vector<double> effective,deffective;
    template<bool backward> void fold(double* grad) {
        for(const auto& p:plan.indices) {
            const auto& row=plan.rows[p.row];
            const int j=row.J,h=row.H,d=row.D;
            const int a=(p.start1-j*j*O)/(2*j+1), b=(p.start2-h*h*O)/(2*h+1);
            const bool both=j!=h || a!=b;
            const double scale=O/std::sqrt(2.*chi*(2*d+1));
            for(const auto& t:row.terms)for(int c=0;c<chi;++c) {
                const int x=((j*j+t.j)*chi+c)*O+a;
                const int y=((h*h+t.h)*chi+c)*O+b;
                const int z=2*span+((d*d+t.d)*chi+c)*O;
                const double weight=scale*t.c;
                const double v=(raw[x]*raw[span+y]+(both?raw[y]*raw[span+x]:0.))*weight;
                if(backward) {
                    double dv=0.;
                    for(int o=0;o<O;++o) {
                        grad[z+o]+=v*deffective[p.offset+o];
                        dv+=deffective[p.offset+o]*raw[z+o];
                    }
                    dv*=weight;
                    grad[x]+=dv*raw[span+y];
                    grad[span+y]+=dv*raw[x];
                    if(both) {
                        grad[y]+=dv*raw[span+x];
                        grad[span+x]+=dv*raw[y];
                    }
                } else {
                    for(int o=0;o<O;++o)effective[p.offset+o]+=v*raw[z+o];
                }
            }
        }
    }
    std::vector<T> u,du,inv,g,dg,inc,dinc;
    double invO;
    static int id(int d,int o,int O){return d*d*O+(2*d+1)*o;}
public:
    Bilinear(const Layout& cfg,int degrees,const std::vector<int>& out,const double* weights):
        L(degrees),O(cfg.channels),gate(cfg.safety),output(out.data()),w(weights),
        plan(cfg,L,O),chi(cfg.hidden),span(chi?cfg.wbn_size/3:0),raw(weights),invO(O?1./std::sqrt(double(O)):0.) {
        if(!cfg.wbn)return;
        if(chi) {
            effective.resize(plan.block);
            fold<false>(nullptr);
            w=effective.data();
        }
        u.resize(size_t(L)*L*O);du.resize(u.size());inv.resize(L);
        g.resize(O,T(1.));dg.resize(O);
        inc.resize(u.size());dinc.resize(u.size());
    }
    void forward(T* x){
        std::fill(inc.begin(),inc.end(),T(0.));
        for(int j=0;j<L;++j){
            T s=.25;
            const double k=1./(O*(2*j+1));
            for(int o=0;o<O;++o)for(int m=0;m<=2*j;++m) {
                T v=x[output[j*O+o]+m];
                u[id(j,o,O)+m]=v;
                s+=k*v*v;
            }
            inv[j]=reciprocal(root(s));
            for(int r=j*j*O;r<(j+1)*(j+1)*O;++r)u[r]=u[r]*inv[j];
        }
        if(gate)for(int o=0;o<O;++o) {
            T a=0.;
            for(int b=0;b<O;++b)a+=w[plan.block+o*O+b]*u[b];
            g[o]=T(1.)+squash(invO*a);
        }
        for(const auto& p:plan.indices) {
            const auto& row=plan.rows[p.row];
            const int d=row.D;
            T z[13]={};
            for(const auto& t:row.terms) z[t.d]+=t.c*u[p.start1+t.j]*u[p.start2+t.h];
            for(int o=0;o<O;++o) {
                const double a=w[p.offset+o]*plan.factor[d];
                T* target=inc.data()+id(d,o,O);
                for(int m=0;m<=2*d;++m)target[m]+=a*z[m];
            }
        }
        for(int d=0;d<L;++d)for(int o=0;o<O;++o)for(int m=0;m<=2*d;++m)
            x[output[d*O+o]+m]+=g[o]*inc[id(d,o,O)+m];
    }
    void finish(double* grad) {
        if(chi && !deffective.empty())fold<true>(grad);
    }
    void reverse(T* dx,double* grad) {
        if(chi && grad) {
            if(deffective.empty())deffective.resize(plan.block);
            grad=deffective.data();
        }
        std::fill(du.begin(),du.end(),T(0.));
        std::fill(dg.begin(),dg.end(),T(0.));
        for(int d=0;d<L;++d)for(int o=0;o<O;++o)for(int m=0;m<=2*d;++m) {
            const int k=id(d,o,O)+m;
            const T seed=dx[output[d*O+o]+m];
            dinc[k]=seed*g[o];
            if(gate)dg[o]+=seed*inc[k];
        }
        if(gate)for(int o=0;o<O;++o) {
            const T dt=invO*dg[o]*g[o]*(T(2.)-g[o]);
            for(int b=0;b<O;++b) {
                const int k=plan.block+o*O+b;
                du[b]+=w[k]*dt;
                if(grad)grad[k]+=parameter(dt*u[b]);
            }
        }
        for(const auto& p:plan.indices) {
            const auto& row=plan.rows[p.row];
            const int d=row.D;
            T z[13]={},dz[13]={};
            if(grad) for(const auto& t:row.terms)z[t.d]+=t.c*u[p.start1+t.j]*u[p.start2+t.h];
            for(int o=0;o<O;++o) {
                T dw=0.;
                for(int m=0;m<=2*d;++m){
                    const T dt=plan.factor[d]*dinc[id(d,o,O)+m];
                    dz[m]+=w[p.offset+o]*dt;
                    if(grad)dw+=z[m]*dt;
                }
                if(grad)grad[p.offset+o]+=parameter(dw);
            }
            for(const auto& t:row.terms) {
                const T dt=t.c*dz[t.d];
                du[p.start1+t.j]+=dt*u[p.start2+t.h];
                du[p.start2+t.h]+=dt*u[p.start1+t.j];
            }
        }
        for(int j=0;j<L;++j) {
            T s=0.;
            for(int r=j*j*O;r<(j+1)*(j+1)*O;++r)s+=du[r]*u[r];
            s=(1./(O*(2*j+1)))*s;
            for(int o=0;o<O;++o)for(int m=0;m<=2*j;++m) {
                const int k=id(j,o,O)+m;
                dx[output[j*O+o]+m]+=inv[j]*(du[k]-s*u[k]);
            }
        }
    }
};
