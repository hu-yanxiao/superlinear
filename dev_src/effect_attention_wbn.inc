// A dense on-site bilinear equivariant residual. The result is a sum of
// real CG products with learnable channel maps. The O(3)-even paths use
// one representative per exchange class. No angular quadrature or grid.
struct PairCG {
    struct Index { int start1,start2,row,offset; };
    std::vector<Index> indices;
    std::vector<NodeCG::Block> rows;
    std::vector<NodeCG::Block> third;
    bool cross=false;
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
        if(lab.trilinear) {
            // Ordered B_lambda x Z_J paths. The scalar B leg is included.
            cross=lab.trilinear_cross;
            for(int j=0;j<L;++j) {
                NodeCG::Block scalar{0,j,j,{}};
                for(int m=0;m<=2*j;++m)scalar.terms.push_back({0,m,m,1.});
                third.push_back(std::move(scalar));
            }
            for(const auto& row:NodeCG::get(L)->blocks)
                if(row.J<=2)third.push_back(row);
            if(block+int(third.size())*O*(cross ? O : 1)!=lab.wbn_size)
                throw std::logic_error("Inconsistent B x Z weight table");
        }
    }
};
template<class T> class Bilinear {
    const int L,O;
    const bool gate,separate;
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
    std::vector<T> original,doriginal;
    double invO;
#ifdef SUS2_SL_NATIVE_WBN_BLAS
    // Retain the complete CG product in physical channel-pair order.
    // Only scratch owned by the current site computation, no cross-call state.
    struct Block { int start,n,out,b; };
    std::vector<Block> tiles;
    std::vector<double> product,pull,workspace,swapped;
    static constexpr int dim=std::is_same<T,double>::value?1:2;
    static void save(double* p,double a) {p[0]=a;}
    static void save(double* p,Dual a){p[0]=a.value;p[1]=a.dot;}
    static void read(const double* p,double& a){a=p[0];}
    static void read(const double* p,Dual& a){a={p[0],p[1]};}
    void prepare(const Layout& cfg) {
        // Narrow/dilute blocks are faster in the direct loop. Restrict the
        // new dispatch to the native mixed derivative, leaving EFS, pair
        // decomposition and standalone include users on their old paths.
        const char* flag=std::getenv("SUS2_SL_WBN_BATCH");
        if (!std::is_same<T,Dual>::value || cfg.diagonal || O<16 || O>32 ||
            L>5 || (flag && !std::strcmp(flag,"0"))) return;
        int height=0,maxn=0;
        for(int i=0;i<int(plan.indices.size());) {
            const int first=i,row=plan.indices[i].row;
            while(i<int(plan.indices.size()) && plan.indices[i].row==row)++i;
            const int count=i-first,d=plan.rows[row].D;
            tiles.push_back({first,count,d,height});
            height+=count*(2*d+1)*dim;
            maxn=std::max(maxn,count*(2*d+1)*dim);
        }
        const size_t scratch=size_t(height)+maxn+2*dim*O*L*L;
        if (scratch>2*1024*1024/sizeof(double)) {
            tiles.clear();
            return;
        }
        product.resize(height);
        pull.resize(maxn);
        workspace.resize(dim*O*L*L);
    }
    void batch_forward() {
        std::fill(workspace.begin(),workspace.end(),0.);
        for(const auto& block:tiles) {
            const int q=block.start,d=block.out,n=dim*(2*d+1);
            const auto& row=plan.rows[plan.indices[q].row];
            for(int k=0;k<block.n;++k) {
                const auto& p=plan.indices[q+k];
                T z[13]={};
                for(const auto& t:row.terms)z[t.d]+=t.c*u[p.start1+t.j]*u[p.start2+t.h];
                double* data=product.data()+block.b+n*k;
                for(int m=0;m<=2*d;++m)save(data+m*dim,z[m]);
            }
            cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,O,n,block.n,
                plan.factor[d],w+plan.indices[q].offset,O,product.data()+block.b,n,
                1.,workspace.data()+dim*d*d*O,n);
        }
        for(int i=0;i<int(inc.size());++i)read(workspace.data()+dim*i,inc[i]);
    }
    void batch_reverse(double* grad){
        // dinc=(bar_tangent,bar_value); the weight derivative needs opposite lanes.
        for(int i=0;i<int(dinc.size());++i)save(workspace.data()+dim*i,dinc[i]);
        const double* dst=workspace.data();
        if(grad && dim==2){
            swapped.resize(workspace.size());
            for(size_t i=0;i<workspace.size();++i)swapped[i]=workspace[i^1];
            dst=swapped.data();
        }
        for(const auto& block:tiles) {
            const int q=block.start,d=block.out,n=dim*(2*d+1),start=plan.indices[q].offset;
            const auto& row=plan.rows[plan.indices[q].row];
            if(grad) cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,block.n,O,n,
                plan.factor[d],product.data()+block.b,n,dst+dim*d*d*O,n,1.,grad+start,O);
            cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,block.n,n,O,
                plan.factor[d],w+start,O,workspace.data()+dim*d*d*O,n,0.,pull.data(),n);
            for(int k=0;k<block.n;++k){
                const auto& p=plan.indices[q+k];
                const double* data=pull.data()+k*n;
                for(const auto& t:row.terms) {
                    T v; read(data+t.d*dim,v);
                    const T dt=t.c*v;
                    du[p.start1+t.j]+=dt*u[p.start2+t.h];
                    du[p.start2+t.h]+=dt*u[p.start1+t.j];
                }
            }
        }
    }
#endif
    static int id(int d,int o,int O){return d*d*O+(2*d+1)*o;}

    // Mix the raw Z channels before contracting with B. Each B and all
    // of Z are snapshots, so the cubic output cannot feed another path.
    // For reverse, x still holds the unmodified incoming adjoint.
    template<bool backward, bool Partition=false> void third_pass(T* x,double* grad) {
        int offset=plan.block;
        if(backward)std::fill(doriginal.begin(),doriginal.end(),T(0.));
        for(const auto& row:plan.third)for(int o=0;o<O;++o) {
            const int start=plan.cross ? 0 : o, stop=plan.cross ? O : o+1;
            const int width=2*row.H+1;
            T mix[13]={},dmix[13]={};
            for(int c=start;c<stop;++c) {
                const double p=w[offset+c-start];
                const T* z=&original[id(row.H,c,O)];
                for(int m=0;m<width;++m)mix[m]+=p*z[m];
            }
            T* y=x+output[row.D*O+o];
            const T* b=&inc[id(row.J,o,O)];
            if(backward) {
                T* db=&dinc[id(row.J,o,O)];
                for(const auto& t:row.terms) {
                    const T seed=t.c*y[t.d];
                    // A cubic term assigns one third to each of its Z legs.
                    db[t.j]+=(Partition ? (2./3.)*seed : seed)*mix[t.h];
                    dmix[t.h]+=(Partition ? (1./3.)*seed : seed)*b[t.j];
                }
                for(int c=start;c<stop;++c) {
                    const int k=offset+c-start;
                    const int z=id(row.H,c,O);
                    T dp=0.;
                    for(int m=0;m<width;++m) {
                        doriginal[z+m]+=w[k]*dmix[m];
                        if(grad)dp+=dmix[m]*original[z+m];
                    }
                    if(grad)grad[k]+=parameter(dp);
                }
            } else {
                for(const auto& t:row.terms)y[t.d]+=t.c*b[t.j]*mix[t.h];
            }
            offset+=stop-start;
        }
    }
public:
    Bilinear(const Layout& cfg,int degrees,const std::vector<int>& out,const double* weights):
        L(degrees),O(cfg.channels),gate(cfg.safety),separate(cfg.wbn_cross),output(out.data()),w(weights),
        plan(cfg,L,O),chi(cfg.hidden),span(chi?cfg.wbn_size/3:0),raw(weights),invO(O?1./std::sqrt(double(O)):0.) {
        if(!cfg.wbn)return;
#ifdef SUS2_SL_NATIVE_WBN_BLAS
        prepare(cfg);
#endif
        if(chi) {
            effective.resize(plan.block);
            fold<false>(nullptr);
            w=effective.data();
        }
        u.resize(size_t(L)*L*O);du.resize(u.size());inv.resize(L);
        g.resize(O,T(1.));dg.resize(O);
        inc.resize(u.size());dinc.resize(u.size());
        if(cfg.trilinear) {
            original.resize(u.size());
            doriginal.resize(u.size());
        }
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
            if(!plan.third.empty())
                std::copy(u.begin()+j*j*O,u.begin()+(j+1)*(j+1)*O,original.begin()+j*j*O);
            inv[j]=reciprocal(root(s));
            for(int r=j*j*O;r<(j+1)*(j+1)*O;++r)u[r]=u[r]*inv[j];
        }
        if(gate)for(int o=0;o<O;++o) {
            T a=0.;
            for(int b=0;b<O;++b)a+=w[plan.block+o*O+b]*u[b];
            g[o]=T(1.)+squash(invO*a);
        }
#ifdef SUS2_SL_NATIVE_WBN_BLAS
        if (!tiles.empty()) batch_forward();
        else
#endif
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
        // Graph order is descending q=2*o+s. Lane 1 (B) immediately
        // precedes lane 0 (Z), which retains its original value.
        if(separate) {
            for(int d=0;d<L;++d)for(int o=0;o<O;++o)
                std::copy_n(inc.data()+id(d,o,O),2*d+1,x+output[d*O+o]-(2*d+1));
            return;
        }
        for(int d=0;d<L;++d)for(int o=0;o<O;++o)for(int m=0;m<=2*d;++m)
            x[output[d*O+o]+m]+=g[o]*inc[id(d,o,O)+m];
        if(!plan.third.empty())third_pass<false>(x,nullptr);
    }
    void finish(double* grad) {
        if(chi && !deffective.empty())fold<true>(grad);
    }
    void reverse(T* dx,double* grad) { propagate<false>(dx,grad); }
    void project_pairs(T* dx) { propagate<true>(dx,nullptr); }
private:
    template<bool Partition> void propagate(T* dx,double* grad) {
        if(chi && grad) {
            if(deffective.empty())deffective.resize(plan.block);
            grad=deffective.data();
        }
        std::fill(du.begin(),du.end(),T(0.));
        std::fill(dg.begin(),dg.end(),T(0.));
        for(int d=0;d<L;++d)for(int o=0;o<O;++o)for(int m=0;m<=2*d;++m) {
            const int k=id(d,o,O)+m;
            // Only B seeds the CG pullback. The direct Z seed remains
            // in dx and receives the additional normalization derivative.
            const T seed=dx[output[d*O+o]+m-(separate ? 2*d+1 : 0)];
            dinc[k]=seed*g[o];
            if(gate)dg[o]+=seed*inc[k];
        }
        if(!plan.third.empty()) {
            third_pass<true,Partition>(dx,grad);
            // The third leg bypasses the WBN RMS normalization.
            for(int j=0;j<L;++j)for(int o=0;o<O;++o)for(int m=0;m<=2*j;++m)
                dx[output[j*O+o]+m]+=doriginal[id(j,o,O)+m];
        }
        if(!Partition && gate)for(int o=0;o<O;++o) {
            const T dt=invO*dg[o]*g[o]*(T(2.)-g[o]);
            for(int b=0;b<O;++b) {
                const int k=plan.block+o*O+b;
                du[b]+=w[k]*dt;
                if(grad)grad[k]+=parameter(dt*u[b]);
            }
        }
#ifdef SUS2_SL_NATIVE_WBN_BLAS
        if (!tiles.empty()) batch_reverse(grad);
        else
#endif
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
            // Keep the measured normalization and gates fixed. Each
            // bilinear term has two incidences and the residual has one.
            if (Partition) {
                for(int o=0;o<O;++o)for(int m=0;m<=2*j;++m)
                    dx[output[j*O+o]+m]+=.5*inv[j]*du[id(j,o,O)+m];
                continue;
            }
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
