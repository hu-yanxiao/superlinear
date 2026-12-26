// The two real rows at each |m| share one channel matrix. A common roll
// about the axis cancels in their dot product. Use the existing 1..4
// BondFrame rows in the hot path. Keep the axes on the scalar tape for
// an independent check of the parallel-transport derivative.
template<class T> class SpectralTransport {
    using Frame=sus2_azimuth::BondFrame;
    const int L,H,G,O,B,first;
    const bool source;
    const double* weight;
    const int* out;
    std::vector<T> q,dq,v,dv;
    std::vector<double> scale;
    // Each row has length 2l+1, with l<=4 in the native frame table.
    T r[25][9],dr[25][9];
    static double rate(double) {return 0.;}
    static double rate(Dual a) {return a.dot;}
    static void add_rate(double&,double) {}
    static void add_rate(Dual& a,double x) {a.dot+=x;}
    template<bool pull> void generator(const Frame& frame,const T* y,T* dy) {
        // The y(1,+1),y(1,-1),y(1,0) values are n_x,n_y,n_z times p1.
        const double gain=1./RDM0Angular::PoleValue(1);
        const int order[]={3,1,2};
        double tx=0.,ty=0.;
        if(!pull) for(int d=0;d<3;++d) {
            tx-=gain*frame.ey[d]*rate(y[order[d]]);
            ty+=gain*frame.ex[d]*rate(y[order[d]]);
        }
        for(int j=first;j<L;++j) {
            const int k=j*(j+1);
            auto term=[&](int a,int b,double w,double& t) {
                const int u=k+a,s=k+b;
                for(int h=0;h<=2*j;++h) {
                    if(pull)t+=w*(primal(dr[s][h])*primal(r[u][h])-primal(dr[u][h])*primal(r[s][h]));
                    else {
                        add_rate(r[s][h], w*t*primal(r[u][h]));
                        add_rate(r[u][h],-w*t*primal(r[s][h]));
                    }
                }
            };
            const double c=std::sqrt(.5*j*(j+1));
            term(-1,0,-c,tx);term(1,0,c,ty);
            for(int m=1;m<j;++m) {
                const double a=.5*std::sqrt(double((j-m)*(j+m+1)));
                term(m+1,-m,a,tx);term(-m-1,m,-a,tx);
                term(m+1,m,a,ty);term(-m-1,-m,a,ty);
            }
        }
        if(pull) {
            std::fill_n(dy,H,T());
            for(int d=0;d<3;++d)dy[order[d]]=gain*(frame.ex[d]*ty-frame.ey[d]*tx);
        }
    }
    size_t start(int i,int j,int side,int h,int g) const {
        return size_t(source&&!side?j:i)*H*G+h*h*G+g*(2*h+1);
    }
public:
    SpectralTransport(const Layout& cfg,int degrees,int rank,const int* output,const double* w):
        L(degrees),H(L*L),G(rank),O(cfg.channels),B(cfg.sides),first(cfg.min_frequency),
        source(cfg.source),weight(w),out(output) {
        if(!first)return;
        q.resize(size_t(B)*G*H);dq.resize(q.size());
        v.resize(size_t(O)*H);dv.resize(v.size());scale.resize(L);
        for(int m=first;m<L;++m)scale[m]=.5/std::sqrt(double((L-m)*B*G));
    }
    template<bool back> void edge(int i,int j,const T* y,const T* amp,T* x,const T* dx,T* dy,
                                  double* grad,const T* z,T* dz,T* damp) {
        double yy[25];
        for(int a=0;a<H;++a)yy[a]=primal(y[a]);
        Frame frame(yy);
        for(int h=first;h<L;++h) {
            frame.degree(h,yy,1./RDM0Angular::PoleValue(h));
            for(int k=h*h;k<(h+1)*(h+1);++k)for(int a=0;a<=2*h;++a) {
                r[k][a]=frame.r[k][a];
                if(back && dy)dr[k][a]=0.;
            }
        }
        if(std::is_same<T,Dual>::value)generator<false>(frame,y,nullptr);
        for(int b=0;b<B;++b)for(int h=first;h<L;++h)for(int g=0;g<G;++g) {
            const T* local=z+start(i,j,b,h,g);
            const double sign=source && !b && h%2 ? -1. : 1.;
            for(int m=-h;m<=h;++m)if(std::abs(m)>=first) {
                const int k=h*h+h+m;
                T s=0.;
                for(int a=0;a<=2*h;++a)s+=r[k][a]*local[a];
                q[(b*G+g)*H+k]=sign*s;
            }
        }
        std::fill(v.begin(),v.end(),T());
        if(back) {
            std::fill_n(damp,O*L,T());
            std::fill(dq.begin(),dq.end(),T());
            for(int l=first;l<L;++l)for(int o=0;o<O;++o) {
                const int row=l*O+o;
                for(int m=-l;m<=l;++m)if(std::abs(m)>=first) {
                    const int k=l*l+l+m;
                    T s=0.;
                    for(int a=0;a<=2*l;++a)s+=r[k][a]*dx[out[row]+a];
                    dv[o*H+k]=amp[row]*s;
                }
            }
        }
        int w=0;
        for(int m=first;m<L;++m)for(int l=m;l<L;++l) {
            const double c=scale[m]*RDM0Angular::PoleValue(l);
            for(int o=0;o<O;++o) {
                const int d=o*H+l*l+l;
                for(int b=0;b<B;++b)for(int h=m;h<L;++h)for(int g=0;g<G;++g,++w) {
                    const int a=(b*G+g)*H+h*h+h;
                    const double t=c*weight[w];
                    v[d-m]+=t*q[a-m]; v[d+m]+=t*q[a+m];
                    if(back){
                        dq[a-m]+=t*dv[d-m]; dq[a+m]+=t*dv[d+m];
                        if(grad)grad[w]+=parameter(c*(dv[d-m]*q[a-m]+dv[d+m]*q[a+m]));
                    }
                }
            }
        }
        for(int l=first;l<L;++l)for(int o=0;o<O;++o) {
            const int row=l*O+o;
            for(int m=-l;m<=l;++m)if(std::abs(m)>=first) {
                const int k=l*l+l+m;
                for(int a=0;a<=2*l;++a) {
                    const int off=out[row]+a;
                    const T s=v[o*H+k]*r[k][a];
                    if(!back)x[off]+=amp[row]*s;
                    else {
                        damp[row]+=dx[off]*s;
                        if(dy)dr[k][a]+=amp[row]*dx[off]*v[o*H+k];
                    }
                }
            }
        }
        if(!back)return;
        for(int b=0;b<B;++b)for(int h=first;h<L;++h)for(int g=0;g<G;++g) {
            const size_t begin=start(i,j,b,h,g);
            const double sign=source && !b && h%2 ? -1. : 1.;
            for(int m=-h;m<=h;++m)if(std::abs(m)>=first) {
                const int k=h*h+h+m;
                const T d=sign*dq[(b*G+g)*H+k];
                for(int a=0;a<=2*h;++a) {
                    dz[begin+a]+=d*r[k][a];
                    if(dy)dr[k][a]+=d*z[begin+a];
                }
            }
        }
        if(dy)generator<true>(frame,y,dy);
    }
};
