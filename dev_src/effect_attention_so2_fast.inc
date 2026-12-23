// Exact lab SO(2). Work in the common bond frame. The differential of R
// is Omega R. Apply the skew generator to a vector instead of the matrix.
// The scratch index is the neighbor list *slot*, not the atom index.
template<class T> class LocalSpectralTransport {
    using Frame=sus2_azimuth::BondFrame;
    const int L,H,G,O,B,first;
    const bool source;
    const int* out;
    const size_t budget;
    const bool fast_frame;
    struct Span { int m,offset,nin,nout,src,dst; };
    std::vector<int> from, to;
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
    template<bool back> void mix(const T* q,T* v,double* grad) {
        if(back)std::fill(dq.begin(),dq.end(),T());
        else std::fill_n(v,nval-nq,T());
        for(const Span& p:spans) {
            const int m=p.m;
            for(int u=0;u<p.nout;++u) {
                const int d=to[p.dst+u];
                const int row=p.offset+u*p.nin;
                const double* w=weights.data()+row;
                if(!back) {
                    T s{},t{};
                    for(int a=0;a<p.nin;++a) {
                        const int h=from[p.src+a];
                        s+=w[a]*q[h-m];t+=w[a]*q[h+m];
                    }
                    v[d-m]=s;v[d+m]=t;
                } else {
                    const T s=dv[d-m],t=dv[d+m];
                    const double c=scales[p.dst+u];
                    for(int a=0;a<p.nin;++a) {
                        const int h=from[p.src+a];
                        dq[h-m]+=w[a]*s;dq[h+m]+=w[a]*t;
                        if(grad)grad[row+a]+=parameter(c*(s*q[h-m]+t*q[h+m]));
                    }
                }
            }
        }
    }
    #include "effect_attention_frame_fast.inc"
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
        if(fast_frame) { generate_rows(yy,r,f); return; }
        for(int j=first;j<L;++j) {
            r.degree(j,yy,1./RDM0Angular::PoleValue(j));
            const int n=2*j+1;
            for(int k=0;k<n;++k)
                std::copy_n(r.r[j*j+k],n,f+base[j]+k*n);
        }
    }
public:
    LocalSpectralTransport(const Layout& cfg,int degrees,int rank,const int* output,
        const double* w,size_t bytes,bool rows):L(degrees),H(L*L),G(rank),O(cfg.channels),
        B(cfg.sides),first(cfg.min_frequency),source(cfg.source),out(output),budget(bytes),fast_frame(rows) {
        if(L>5 || !first || first>=L)throw std::invalid_argument("Invalid lab SO2 angular dimension");
        nq=size_t(B)*G*H; nval=nq+size_t(O)*H;
        dq.resize(nq);dv.resize(nval-nq);
        nrot=8;
        for(int m=first;m<L;++m) {
            base[m]=nrot;nrot+=(2*m+1)*(2*m+1);init_turns(m);
            const Span p={m,int(weights.size()),(L-m)*B*G,(L-m)*O,int(from.size()),int(to.size())};
            spans.push_back(p);
            for(int b=0;b<B;++b)for(int h=m;h<L;++h)for(int g=0;g<G;++g)
                from.push_back((b*G+g)*H+h*(h+1));
            for(int l=m;l<L;++l) {
                const double c=.5/std::sqrt(double(p.nin))*RDM0Angular::PoleValue(l);
                for(int o=0;o<O;++o) {
                    to.push_back(o*H+l*(l+1));scales.push_back(c);
                    for(int a=0;a<p.nin;++a) {
                        const double val=w[weights.size()];
                        weights.push_back(c*val);
                    }
                }
            }
        }
    }
    // Clear ownership between centers. Excess degree uses recomputation;
    // neither the minimum image nor atom order is assumed.
    void begin(int count) {
        const size_t stride=nrot*sizeof(double)+nval*sizeof(T);
        retain=count>0 && size_t(count)<=budget/stride;
        const size_t slots=retain ? size_t(count) : 1;
        if(slots*nrot>axes.size())std::vector<double>(slots*nrot).swap(axes);
        if(slots*nval>state.size())std::vector<T>(slots*nval).swap(state);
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
