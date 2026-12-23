// Exact lab SO(2). Work in the common bond frame. The differential of R
// is Omega R. Apply the skew generator to a vector instead of the matrix.
// The scratch index is the neighbor list *slot*, not the atom index.
template<class T> class LocalSpectralTransport {
    using Frame=sus2_azimuth::BondFrame;
    const int L,H,G,O,B,first;
    const bool source;
    const int* out;
    const size_t budget;
    const bool fast_frame,packed,fold;
    struct Span { int m,offset,nin,nout,src,dst; };
    std::vector<int> from, to; // Map -m directly. The +m component is 2*m slots later.
    std::vector<Span> spans;
    std::vector<double> weights,scales;
    size_t nq,nval,nrot;
    size_t base[5]={};
    std::vector<T> state,dq,dv;
    std::vector<double> axes;
    bool retain=false;
    static double rate(double) { return 0.; }
    static double rate(Dual t) { return t.dot; }
    struct Turn { int a,b; double w; int axis; };
    Turn turns[5][14];
    int nt[5]={};
    void init_turns(int j) {
        auto push=[&](int a,int b,double w,int axis) {
            turns[j][nt[j]++]={j+a,j+b,w,axis};
        };
        const double c=std::sqrt(.5*j*(j+1));
        push(-1,0,-c,0);push(1,0,c,1);
        for(int m=1;m<j;++m) {
            const double s=.5*std::sqrt(double((j-m)*(j+m+1)));
            push(m+1,-m,s,0);push(-m-1,m,-s,0);
            push(m+1,m,s,1);push(-m-1,-m,s,1);
        }
    }
    // Vector components with |m|<first must remain available: the generator
    // links adjacent orders, including m=0 even for a transverse transfer.
    void move(int,const double*,double*,double) const {}
    void move(int j,const double* f,Dual* y,double sign) const {
        for(int a=0;a<nt[j];++a) {
            const Turn& u=turns[j][a];
            const double t=sign*u.w*f[6+u.axis];
            y[u.b].dot+=t*y[u.a].value;
            y[u.a].dot-=t*y[u.b].value;
        }
    }
    void torque(int j,const T* y,const T* seed,double* moments) const {
        for(int a=0;a<nt[j];++a) {
            const Turn& u=turns[j][a];
            moments[u.axis]+=u.w*(primal(seed[u.b])*primal(y[u.a])
                                -primal(seed[u.a])*primal(y[u.b]));
        }
    }
    template<int j> void project(const double* f,const T* z,T* q,double gain) const {
        const int n=2*j+1;
        const double* r=f+base[j];
        for(int k=0;k<n;++k) {
            T s{};
            for(int a=0;a<n;++a) s+=r[k*n+a]*z[a];
            q[k]=gain*s;
        }
        move(j,f,q,1.);
    }
    template<int j> void lift(const double* f,const T* v,T* x,T amp) const {
        const int n=2*j+1;
        const double* r=f+base[j];
        T t[n];
        for(int k=0;k<n;++k)t[k]=amp*v[k];
        // d(R^T t) = R^T (dt - Omega t).
        move(j,f,t,-1.);
        for(int a=0;a<n;++a) {
            T s{};
            for(int k=0;k<n;++k)s+=r[k*n+a]*t[k];
            x[a]+=s;
        }
    }
    template<int j,bool back> void poles(int ia,int ib,const double* f,T* q,
        const T* z,T* dz,double* moments) {
        if(j<first || j>=L)return;
        for(int b=0;b<B;++b) {
            const bool src=source && !b;
            const double sign=src && j%2 ? -1. : 1.;
            const size_t off=size_t(src ? ib : ia)*H*G+j*j*G;
            for(int g=0;g<G;++g) {
                const size_t u=(size_t(b)*G+g)*H+j*j,v=off+g*(2*j+1);
                if(!back)project<j>(f,z+v,q+u,sign);
                else {
                    if(moments)torque(j,q+u,dq.data()+u,moments);
                    lift<j>(f,dq.data()+u,dz+v,T(sign));
                }
            }
        }
    }
    template<int j,bool back> void outputs(const double* f,const T* amp,const T* v,
        T* x,const T* dx,T* damp,double* moments) {
        if(j<first || j>=L)return;
        for(int o=0;o<O;++o) {
            const int row=j*O+o,idx=out[row];
            const size_t k=size_t(o)*H+j*j;
            if(!back)lift<j>(f,v+k,x+idx,amp[row]);
            else {
                T* seed=dv.data()+k;
                project<j>(f,dx+idx,seed,1.);
                T acc{};
                for(int m=0;m<2*j+1;++m) {
                    acc+=v[k+m]*seed[m];
                    seed[m]=amp[row]*seed[m];
                }
                damp[row]=acc;
                if(moments)torque(j,seed,v+k,moments);
            }
        }
    }
#if defined(__AVX2__) && !defined(SUS2_SL_SO2_SCALAR_MIX)
    // A lane always represents an independent channel. There is no horizontal
    // reduction: both matrix products visit the contracted index in file order.
    // Keep component planes separate so Dual does not need type-punning.
    std::vector<double> transposed;
    typedef __m256d V4;
    static V4 madd(V4 w,V4 x,V4 acc) {
#if defined(__FMA__) && !defined(SUS2_SL_SO2_NO_FMA)
        return _mm256_fmadd_pd(w,x,acc);
#else
        return _mm256_add_pd(_mm256_mul_pd(w,x),acc);
#endif
    }
    static void put(double& x,double v,double) { x=v; }
    static void put(Dual& x,double v,double d) { x=Dual(v,d); }
    struct Plane {
        V4 v,d;
        Plane():v(_mm256_setzero_pd()),d(_mm256_setzero_pd()) {}
        explicit Plane(T x):v(_mm256_set1_pd(primal(x))),d(_mm256_set1_pd(rate(x))) {}
        Plane(const T* q,const int* map) {
            v=_mm256_setr_pd(primal(q[map[0]]),primal(q[map[1]]),
                             primal(q[map[2]]),primal(q[map[3]]));
            d=_mm256_setr_pd(rate(q[map[0]]),rate(q[map[1]]),
                             rate(q[map[2]]),rate(q[map[3]]));
        }
        void store(T* q,const int* map) const {
            double a[4],b[4];
            _mm256_storeu_pd(a,v);_mm256_storeu_pd(b,d);
            for(int k=0;k<4;++k)put(q[map[k]],a[k],b[k]);
        }
        void add(V4 w,const Plane& x) {
            v=madd(w,x.v,v);
            if(std::is_same<T,Dual>::value)d=madd(w,x.d,d);
        }
        // parameter(double) selects the value, parameter(Dual) only the
        // tangent. In particular, no q.dot * seed.dot term is present.
        V4 product(const Plane& q) const {
            if(std::is_same<T,Dual>::value)return madd(v,q.d,_mm256_mul_pd(d,q.v));
            return _mm256_mul_pd(v,q.v);
        }
    };
    template<int blocks> void push_tile(const Span& p,int u,const T* q,T* v) const {
        Plane s[blocks],t[blocks];
        const int* src=from.data()+p.src;
        const double* w=transposed.data()+p.offset;
        for(int a=0;a<p.nin;++a) {
            const int h=src[a];
            const Plane x(q[h]),y(q[h+2*p.m]);
            for(int i=0;i<blocks;++i) {
                const V4 c=_mm256_loadu_pd(w+a*p.nout+u+4*i);
                s[i].add(c,x); t[i].add(c,y);
            }
        }
        for(int i=0;i<blocks;++i) {
            const int* dst=to.data()+p.dst+u+4*i;
            s[i].store(v,dst);
            t[i].store(v+2*p.m,dst);
        }
    }
    template<bool update> void pull_tiles(const Span p,const T* q,double* grad) {
        const int* dst=to.data()+p.dst;
        const double* w=weights.data()+p.offset;
        const T* seed=dv.data();
        const double* row_scale=scales.data()+p.dst;
        for(int a=0;a<=p.nin-4;a+=4) {
            const int* src=from.data()+p.src+a;
            Plane ds,dt,x,y;
            if(update) {
                x=Plane(q,src); y=Plane(q+2*p.m,src);
            }
            for(int u=0;u<p.nout;++u) {
                const int d=dst[u],r=u*p.nin+a;
                const Plane s(seed[d]),t(seed[d+2*p.m]);
                const V4 c=_mm256_loadu_pd(w+r);
                ds.add(c,s); dt.add(c,t);
                if(update) {
                    double* g=grad+p.offset+r;
                    const V4 v=_mm256_add_pd(s.product(x),t.product(y));
                    const V4 scale=_mm256_set1_pd(row_scale[u]);
                    _mm256_storeu_pd(g,madd(scale,v,_mm256_loadu_pd(g)));
                }
            }
            ds.store(dq.data(),src); dt.store(dq.data()+2*p.m,src);
        }
    }
    void pack_channels() {
        transposed.resize(weights.size());
        for(const Span& p:spans) {
            for(int u=0;u<p.nout;++u) {
                for(int a=0;a<p.nin;++a)
                    transposed[p.offset+a*p.nout+u]=weights[p.offset+u*p.nin+a];
            }
        }
    }
#endif
    template<bool back> void mix(const T* q,T* v,double* grad) {
        // Each active (channel, signed m) belongs to exactly one span.
        // Inactive v and dq slots are zero at allocation and never written.
        for(const Span& p:spans) {
            const int step=2*p.m;
            const double* w=weights.data()+p.offset;
            if(!back) {
                int u=0;
#if defined(__AVX2__) && !defined(SUS2_SL_SO2_SCALAR_MIX)
                if(packed) {
                    for(;u<=p.nout-8;u+=8)push_tile<2>(p,u,q,v);
                    if(u<=p.nout-4) {push_tile<1>(p,u,q,v);u+=4;}
                }
#endif
                for(;u<p.nout;++u) {
                    const int d=to[p.dst+u];
                    T s{},t{};
                    for(int a=0;a<p.nin;++a) {
                        const int h=from[p.src+a];
                        const double c=w[u*p.nin+a];
                        s+=c*q[h];t+=c*q[h+step];
                    }
                    v[d]=s;v[d+step]=t;
                }
            } else {
                int a=0;
#if defined(__AVX2__) && !defined(SUS2_SL_SO2_SCALAR_MIX)
                if(packed) {
                    if(grad)pull_tiles<true>(p,q,grad);
                    else pull_tiles<false>(p,q,nullptr);
                    a=p.nin-p.nin%4;
                }
#endif
                for(;a<p.nin;++a) {
                    const int h=from[p.src+a];
                    T ds{},dt{};
                    for(int u=0;u<p.nout;++u) {
                        const int d=to[p.dst+u],r=u*p.nin+a;
                        const T s=dv[d],t=dv[d+step];
                        ds+=w[r]*s;dt+=w[r]*t;
                        if(grad)grad[p.offset+r]+=parameter(scales[p.dst+u]*(s*q[h]+t*q[h+step]));
                    }
                    dq[h]=ds;dq[h+step]=dt;
                }
            }
        }
    }
    void frame(const T* y,double* f) {
        double yy[25];
        for(int a=0;a<H;++a)yy[a]=primal(y[a]);
        Frame r(yy);
        std::copy_n(r.ex,3,f);std::copy_n(r.ey,3,f+3);
        f[6]=f[7]=0.;
        if(std::is_same<T,Dual>::value) {
            const int order[]={3,1,2};
            const double gain=1./RDM0Angular::PoleValue(1);
            for(int d=0;d<3;++d) {
                f[6]-=gain*f[d+3]*rate(y[order[d]]);
                f[7]+=gain*f[d]*rate(y[order[d]]);
            }
        }
        if(fast_frame) {
            for(int j=first;j<L;++j)r.packed_degree(j,yy,1./RDM0Angular::PoleValue(j),f+base[j]);
            return;
        }
        for(int j=first;j<L;++j) {
            r.degree(j,yy,1./RDM0Angular::PoleValue(j));
            const int n=2*j+1;
            for(int k=0;k<n;++k)
                std::copy_n(r.r[j*j+k],n,f+base[j]+k*n);
        }
    }
public:
    LocalSpectralTransport(const Layout& cfg,int degrees,int rank,const int* output,
        const double* w,size_t bytes,bool rows,bool pack,bool join):L(degrees),H(L*L),G(rank),O(cfg.channels),
        B(cfg.sides),first(cfg.min_frequency ? cfg.min_frequency : 1),source(cfg.source),out(output),budget(bytes),fast_frame(rows),packed(pack),fold(join) {
        if(L>5 || !first || first>=L)throw std::invalid_argument("Invalid lab SO2 angular dimension");
        nq=size_t(B)*G*H; nval=nq+size_t(O)*H;
        dq.resize(nq);dv.resize(nval-nq);
        weights.reserve(cfg.turn_size);
        nrot=8;
        for(int m=first;m<L;++m) {
            base[m]=nrot;nrot+=(2*m+1)*(2*m+1);init_turns(m);
            if(!cfg.min_frequency && m>1)continue;
            const Span p={m,int(weights.size()),(L-m)*B*G,(L-m)*O,int(from.size()),int(to.size())};
            spans.push_back(p);
            for(int b=0;b<B;++b)for(int h=m;h<L;++h)for(int g=0;g<G;++g)
                from.push_back((b*G+g)*H+h*(h+1)-m);
            for(int l=m;l<L;++l) {
                const double c=.5/std::sqrt(double(p.nin))*RDM0Angular::PoleValue(l);
                for(int o=0;o<O;++o) {
                    to.push_back(o*H+l*(l+1)-m);scales.push_back(c);
                    for(int a=0;a<p.nin;++a) {
                        const double val=w[weights.size()];
                        weights.push_back(c*val);
                    }
                }
            }
        }
        if(weights.size()!=size_t(cfg.turn_size))
            throw std::invalid_argument("SO(2) channel spans do not match file");
#if defined(__AVX2__) && !defined(SUS2_SL_SO2_SCALAR_MIX)
        if(packed)pack_channels();
#endif
    }
    // Clear ownership between centers. Excess degree uses recomputation;
    // neither the minimum image nor atom order is assumed.
    void begin(int count) {
        const size_t stride=nrot*sizeof(double)+nval*sizeof(T);
        retain=count>0 && size_t(count)<=budget/stride;
        const size_t slots=retain ? size_t(count) : 1;
        if(slots*nrot>axes.size())std::vector<double>(slots*nrot).swap(axes);
        if(slots*nval>state.size()) {
            std::vector<T>(slots*nval).swap(state);
            // R^T e0 P_l = Y_l. Keep the axially symmetric component in
            // this same local vector, including its contribution to dR.
            // All active transverse slots have nonzero m, so the constants
            // survive all subsequent writes and do not enter dW.
            if(fold)for(size_t k=0;k<slots;++k)
                for(int j=first;j<L;++j)for(int o=0;o<O;++o)
                    state[k*nval+nq+o*H+j*(j+1)]=T(RDM0Angular::PoleValue(j));
        }
    }
    template<bool back> void edge(int i,int j,int e,const T* y,const T* amp,T* x,
      const T* dx,T* dy,double* grad,const T* z,T* dz,T* damp) {
        const size_t slot=retain ? size_t(e) : 0;
        double* f=axes.data()+slot*nrot;
        T* q=state.data()+slot*nval;
        T* v=q+nq;
        if(!back || !retain) {
            frame(y,f);
            poles<1,false>(i,j,f,q,z,dz,nullptr);
            poles<2,false>(i,j,f,q,z,dz,nullptr);
            poles<3,false>(i,j,f,q,z,dz,nullptr);
            poles<4,false>(i,j,f,q,z,dz,nullptr);
            mix<false>(q,v,nullptr);
        }
        double t[2]={};
        double* moments=dy ? t : nullptr;
        if(back)std::fill_n(damp,first*O,T());
        outputs<1,back>(f,amp,v,x,dx,damp,moments);
        outputs<2,back>(f,amp,v,x,dx,damp,moments);
        outputs<3,back>(f,amp,v,x,dx,damp,moments);
        outputs<4,back>(f,amp,v,x,dx,damp,moments);
        if(!back)return;
        mix<true>(q,v,grad);
        poles<1,true>(i,j,f,q,z,dz,moments);
        poles<2,true>(i,j,f,q,z,dz,moments);
        poles<3,true>(i,j,f,q,z,dz,moments);
        poles<4,true>(i,j,f,q,z,dz,moments);
        if(dy) {
            const int order[]={3,1,2};
            const double gain=1./RDM0Angular::PoleValue(1);
            std::fill_n(dy,H,T());
            for(int d=0;d<3;++d)dy[order[d]]=gain*(f[d]*t[1]-f[d+3]*t[0]);
        }
    }
};
