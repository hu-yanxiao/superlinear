// A scalar normalizer on each real irrep. Preserve the original moments at
// c=0 and a nonzero derivative there. Set u = q/sqrt(1+q).
// 1 + c*u + c*c*q >= 1 - q/[4*(1+q)] >= 3/4 (also at q=0).
// Scales are shared between datasets. No batch or running statistics.
template<class T> class SoftRMS {
    const int L,O;
    const int* out;
    const double* w;
    std::vector<T> z,inv,dq,dc;
public:
    SoftRMS(const Layout& cfg,int levels,const std::vector<int>& output,const double* weights)
        :L(levels), O(cfg.channels), out(output.data()), w(weights) {
        if(!cfg.rms_size)return;
        z.resize(size_t(L)*L*O);
        inv.resize(cfg.rms_size);dq.resize(inv.size());dc.resize(inv.size());
    }
    void forward(T* x) {
        for(int j=0;j<L;++j)for(int o=0;o<O;++o) {
            const int a=j*O+o, b=j*j*O+(2*j+1)*o;
            const double scale=(j==0 ? 1. : 16.)/(2*j+1), c=w[a];
            T q=0.;
            for(int m=0;m<=2*j;++m){
                const T v=x[out[a]+m];z[b+m]=v;q+=scale*v*v;
            }
            const T s=reciprocal(root(T(1.)+q));
            const T f=reciprocal(root(T(1.)+c*q*(s+T(c))));
            inv[a]=f;
            dq[a]=scale*c*(T(c)+s*(T(1.)-.5*q*s*s));
            dc[a]=.5*q*(s+T(2.*c));
            for(int m=0;m<=2*j;++m)x[out[a]+m]=f*z[b+m];
        }
    }
    void project_pairs(T* dx) const {
        for(int j=0;j<L;++j)for(int o=0;o<O;++o)for(int m=0;m<=2*j;++m)
            dx[out[j*O+o]+m]*=inv[j*O+o];
    }
    void reverse(T* dx,double* grad) {
        for(int j=0;j<L;++j)for(int o=0;o<O;++o) {
            const int a=j*O+o, b=j*j*O+(2*j+1)*o;
            T dot=0.;
            for(int m=0;m<=2*j;++m)dot+=dx[out[a]+m]*z[b+m];
            const T f=inv[a], seed=(-1.)*f*f*f*dot;
            for(int m=0;m<=2*j;++m)dx[out[a]+m]=f*dx[out[a]+m]+seed*dq[a]*z[b+m];
            if(grad)grad[a]+=parameter(seed*dc[a]);
        }
    }
};
