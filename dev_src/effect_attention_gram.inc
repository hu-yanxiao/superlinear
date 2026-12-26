constexpr double gram_epsilon=0.04;
// Final invariant gate from per-degree, normalized channel contractions.
// The tensor entering this block is the pre-readout outer moment. All
// channel contractions are computed before scaling a single input.
template<class T> class GramGate {
    const int levels, O, width, heads;
    const bool diag,local,shared;
    const int* out;
    const double* w;
    const double inv_width;
    std::vector<T> z,v,dv,inv,c,dc,g,dg;
    int index(int j,int a) const {return j*j*O+(2*j+1)*a;}
    int head(int j,int a) const {return (shared?0:j*O)+a;}
public:
    GramGate(const Layout& cfg,int L,const std::vector<int>& output,const double* weights):
        levels(L),O(cfg.channels),width(cfg.gram_width),heads(cfg.gram_heads),
        diag(cfg.gram_diag),local(cfg.gram_local),shared(cfg.gram_shared),
        out(output.data()),w(weights),inv_width(width?1./std::sqrt(double(width)):0.) {
        if(!heads)return;
        z.resize(size_t(L)*L*O);v.resize(z.size());dv.resize(z.size());
        inv.resize(L*O);c.resize(local?heads:width);dc.resize(c.size());
        g.resize(heads);dg.resize(heads);
    }
    void forward(T* x) {
        int row=0;
        for(int j=0;j<levels;++j) {
            const double a=1./(2*j+1);
            for(int p=0;p<O;++p) {
                const int l=j*O+p, b=index(j,p);
                T r=gram_epsilon;
                for(int m=0;m<=2*j;++m) {
                    const T t=x[out[l]+m];z[b+m]=t;r+=a*t*t;
                }
                inv[l]=reciprocal(root(r));
                for(int m=0;m<=2*j;++m)v[b+m]=inv[l]*z[b+m];
                for(int q=diag?p:0;q<=p;++q) {
                    T d=0.;
                    for(int m=0;m<=2*j;++m)d+=v[b+m]*v[index(j,q)+m];
                    c[row++]=a*d;
                }
            }
        }
        for(int h=0;h<heads;++h) {
            T u=0.;
            for(int k=0;k<width;++k)u+=w[h*width+k]*c[local?h:k];
            g[h]=T(1.)+squash(inv_width*u);
        }
        for(int j=0;j<levels;++j)for(int p=0;p<O;++p)for(int m=0;m<=2*j;++m)
            x[out[j*O+p]+m]=g[head(j,p)]*z[index(j,p)+m];
    }
    void project_pairs(T* dx) const {
        for(int j=0;j<levels;++j)for(int p=0;p<O;++p)for(int m=0;m<=2*j;++m)
            dx[out[j*O+p]+m]*=g[head(j,p)];
    }
    void reverse(T* dx,double* grad) {
        std::fill(dv.begin(),dv.end(),T());
        std::fill(dc.begin(),dc.end(),T());
        std::fill(dg.begin(),dg.end(),T());
        for(int j=0;j<levels;++j)for(int p=0;p<O;++p)for(int m=0;m<=2*j;++m) {
            T& d=dx[out[j*O+p]+m];
            const int h=head(j,p);
            dg[h]+=d*z[index(j,p)+m];d=d*g[h];
        }
        for(int h=0;h<heads;++h) {
            const T s=inv_width*dg[h]*g[h]*(T(2.)-g[h]);
            for(int k=0;k<width;++k) {
                const int r=local?h:k;
                dc[r]+=w[h*width+k]*s;
                if(grad)grad[h*width+k]+=parameter(c[r]*s);
            }
        }
        int row=0;
        for(int j=0;j<levels;++j) {
            const double a=1./(2*j+1);
            for(int p=0;p<O;++p)for(int q=diag?p:0;q<=p;++q) {
                const T d=a*dc[row++];
                for(int m=0;m<=2*j;++m){
                    const int u=index(j,p)+m,b=index(j,q)+m;
                    dv[u]+=d*v[b];dv[b]+=d*v[u];
                }
            }
            for(int p=0;p<O;++p) {
                const int l=j*O+p,b=index(j,p);
                T s=0.;
                for(int m=0;m<=2*j;++m)s+=dv[b+m]*v[b+m];
                for(int m=0;m<=2*j;++m)dx[out[l]+m]+=inv[l]*(dv[b+m]-a*s*v[b+m]);
            }
        }
    }
};
