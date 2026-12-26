// Bond-frame |m|=1 transport. The three real infinitesimal rotations G_a
// map Y_l(n) to the Cartesian tangent plane at n. Contract the three lanes
// without choosing a tangent frame (or differentiating a coordinate chart).
// U_{l,a}=sqrt(2) [Y_l x e_a]_l, using the existing real CG convention.
// U_l^T U_l = pole_l^2 (I-n n^T) and Y_l^T U_l=0 in the real l=1 basis.
struct Transverse {
    struct Entry { int lane,h,k; double c; };
    std::vector<Entry> map;
    explicit Transverse(int L) {
        for(int j=1;j<L;++j) for(int a=-1;a<=1;++a)
            for(int m=-j;m<=j;++m) for(int k=-j;k<=j;++k) {
                if(std::abs(std::abs(k)-std::abs(m))!=std::abs(a))continue;
                const double t=std::sqrt(2.)*GateUpgradeRealCGCoeff(j,k,1,a,j,m);
                if(t!=0.) map.push_back({a+1,j*j+j+m,j*j+j+k,t});
            }
    }
    static const Transverse* get(int L) {
#define LAB_TR(S) case S: { static const Transverse tri(S);return &tri; }
        switch(L) {
            LAB_TR(2) LAB_TR(3) LAB_TR(4) LAB_TR(5) LAB_TR(6) LAB_TR(7)
            default:throw std::invalid_argument("Invalid transverse order");
        }
#undef LAB_TR
    }
};

template<class T> class Transport {
    typedef std::array<T,3> Vec;
    const int L,F,G,O,B,R;
    const bool source;
    const Transverse* basis;
    std::unique_ptr<SpectralTransport<T>> spectral;
    std::unique_ptr<LocalSpectralTransport<T>> local;
    const int *in,*out;
    const double *theta;
    const double scale;
    std::vector<T> z,dz,rms;
    std::vector<Vec> rot,drot,p,dp;
    std::vector<double> phase;
    const Vec zero={};
    static T dot(const Vec& a,const Vec& c) {
        return a[0]*c[0]+a[1]*c[1]+a[2]*c[2];
    }
    static void axpy(Vec& y,const T& x,const Vec& a) {
        for(int u=0;u<3;++u) y[u]+=x*a[u];
    }
    int endpoint(int i,int j,int side) const {return source && !side ? j : i;}
public:
    int ordinary; // First degree whose ordinary m=0 term is inside the transport.
    std::vector<T> dv;
    Transport(const Layout& cfg,int atoms,int degrees,int rank,const std::vector<int>& inner,
              const std::vector<int>& outer,const T* states,size_t width,const double* weights,bool fold_ok=true):
        L(degrees),F(L*L),G(rank),O(cfg.channels),B(cfg.sides),R((L-1)*G*B),
        source(cfg.source),basis(B ? Transverse::get(L) : nullptr),
        in(inner.data()),out(outer.data()),theta(weights),scale(R ? .5/std::sqrt(double(R)) : 0.) {
        ordinary=L;
        if(!B) return;
        // At the pole, sqrt(2) C(j 0,1 a|j m) is the SAME tangent
        // isometry for every j. Paired with its transpose it transports
        // precisely the real ±1 pair. Keep the original 3-vector
        // implementation as the independent oracle (and at degrees >4).
        const bool tangent=!cfg.min_frequency && L<=5;
        if(cfg.min_frequency || tangent) {
            const char* flag=std::getenv("SUS2_SL_SO2");
            const std::string path=flag && *flag ? flag : "joint";
            const bool joint=path=="joint" || path=="light";
            if(joint && fold_ok && !cfg.heads && !cfg.focus)ordinary=tangent?1:cfg.min_frequency;
            if(path=="reference") {
                if(!tangent)spectral.reset(new SpectralTransport<T>(cfg,L,G,out,theta));
            }
            else if(path=="cache" || path=="stream" || path=="frame" || path=="pack" || path=="direct" || joint) {
                const size_t bytes=(path=="stream" || path=="direct" || path=="light") ? 0 :
                    directional_gate::cache_bytes("SUS2_SL_SO2_MB",2);
                local.reset(new LocalSpectralTransport<T>(cfg,L,G,out,theta,bytes,
                    path=="frame" || path=="pack" || path=="direct" || joint,
                    path=="pack" || path=="direct" || joint,ordinary!=L));
            } else throw std::invalid_argument("SUS2_SL_SO2 must be joint, light, pack, direct, frame, cache, stream or reference");
        }
        z.resize(size_t(atoms)*F*G); dz.resize(z.size()); rms.resize(size_t(atoms)*L);
        phase.resize(B*L);
        for(int side=0;side<B;++side)for(int h=1;h<L;++h)
            phase[side*L+h]=(source && !side && h%2 ? -1. : 1.)/RDM0Angular::PoleValue(h);
        for(int i=0;i<atoms;++i) for(int h=1;h<L;++h) {
            const double norm=1./((2*h+1)*G);
            T s=.1;
            for(int g=0;g<G;++g) {
                const T* v=states+width*i+in[h*G+g];
                T* q=z.data()+size_t(i)*F*G+h*h*G+g*(2*h+1);
                for(int m=0;m<=2*h;++m) {
                    q[m]=v[m]; s+=norm*v[m]*v[m];
                }
            }
            const T a=rms[size_t(i)*L+h]=reciprocal(root(s));
            for(int u=h*h*G;u<(h+1)*(h+1)*G;++u) {
                T& v=z[size_t(i)*F*G+u];v=a*v;
            }
        }
        rot.resize(F);drot.resize(F);p.resize(R);dp.resize(R);
        dv.resize(L*O);
    }
    int angle_count() const { return local || spectral ? 4 : F; }
    void begin(int count) { if(local)local->begin(count); }
    template<bool back> void edge(int i,int j,const T* y,const T* amp,T* x,
                                  const T* dx,T* dy,double* grad,int slot) {
        if(local) {
            local->template edge<back>(i,j,slot,y,amp,x,dx,dy,grad,z.data(),dz.data(),dv.data());
            return;
        }
        if(spectral) {
            spectral->template edge<back>(i,j,y,amp,x,dx,dy,grad,z.data(),dz.data(),dv.data());
            return;
        }
        std::fill(rot.begin(),rot.end(),zero);
        for(const auto& e:basis->map) rot[e.h][e.lane]+=e.c*y[e.k];
        int k=0;
        for(int side=0;side<B;++side) {
            const T* at=z.data()+size_t(endpoint(i,j,side))*F*G;
            for(int h=1;h<L;++h)for(int g=0;g<G;++g,++k) {
                const T* q=at+h*h*G+g*(2*h+1);
                Vec t={};
                for(int m=0;m<=2*h;++m)axpy(t,q[m],rot[h*h+m]);
                for(int a=0;a<3;++a)p[k][a]=phase[side*L+h]*t[a];
            }
        }
        if(back) {
            std::fill(dp.begin(),dp.end(),zero);
            if(dy) std::fill(drot.begin(),drot.end(),zero);
        }
        for(int l=1;l<L;++l)for(int o=0;o<O;++o) {
            const int u=l*O+o,begin=(u-O)*R;
            Vec t={};
            for(int f=0;f<R;++f) axpy(t,T(scale*theta[begin+f]),p[f]);
            const int offset=out[u];
            if(!back) {
                for(int m=0;m<=2*l;++m)x[offset+m]+=amp[u]*dot(rot[l*l+m],t);
                continue;
            }
            Vec seed={};
            for(int m=0;m<=2*l;++m) {
                axpy(seed,dx[offset+m],rot[l*l+m]);
                if(dy)axpy(drot[l*l+m],amp[u]*dx[offset+m],t);
            }
            dv[u]=dot(seed,t);
            for(int a=0;a<3;++a)seed[a]=scale*amp[u]*seed[a];
            for(int f=0;f<R;++f) {
                if(grad)grad[begin+f]+=parameter(dot(seed,p[f]));
                axpy(dp[f],T(theta[begin+f]),seed);
            }
        }
        if(!back)return;
        k=0;
        for(int side=0;side<B;++side) {
            const size_t start=size_t(endpoint(i,j,side))*F*G;
            for(int h=1;h<L;++h)for(int g=0;g<G;++g,++k) {
                const size_t off=start+h*h*G+g*(2*h+1);
                Vec dd=dp[k];
                for(int a=0;a<3;++a)dd[a]=phase[side*L+h]*dd[a];
                for(int m=0;m<=2*h;++m) {
                    dz[off+m]+=dot(rot[h*h+m],dd);
                    if(dy)axpy(drot[h*h+m],z[off+m],dd);
                }
            }
        }
        if(dy) {
            std::fill_n(dy,F,T(0.));
            for(const auto& e:basis->map) dy[e.k]+=e.c*drot[e.h][e.lane];
        }
    }
    void finish(int atoms,T* adj,size_t width) const {
        for(int i=0;i<atoms;++i)for(int h=1;h<L;++h) {
            const size_t start=size_t(i)*F*G+h*h*G;
            const int size=(2*h+1)*G;
            T beta=0.;
            for(int k=0;k<size;++k)beta+=dz[start+k]*z[start+k];
            beta=(1./size)*beta;
            for(int g=0;g<G;++g)for(int m=0;m<=2*h;++m) {
                const size_t k=start+g*(2*h+1)+m;
                adj[size_t(i)*width+in[h*G+g]+m]+=rms[size_t(i)*L+h]*(dz[k]-beta*z[k]);
            }
        }
    }
};
