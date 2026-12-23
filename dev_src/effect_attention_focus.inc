// Cross-focus competition and an axial gate on *existing* mixed edge
// amplitudes. No per-m operation and no extra radial function evaluation.
// The vector used to compute competition is invariant: spherical harmonics
// are applied after these amplitudes are modulated.
template<class T> struct Focus {
    const int L,O,N,D;
    const bool stack;
    const double* w;
    const double iv,il;
    std::vector<T> v,u,rms,prob,dprob,factor,gate,du,dv,da;
    Focus(const Layout& layout,int count,const double* weights):
        L(count),O(layout.channels),N(L*O),D(layout.competition),stack(layout.stack),w(weights),
        iv(D ? 1./std::sqrt(double(D)):0.),il(1./std::sqrt(double(L))) {
        if (!layout.focus) return;
        v.resize(N); u.resize(N); rms.resize(L);
        prob.resize(O); dprob.resize(O); factor.assign(O,T(1.));
        gate.resize(N);du.resize(N);dv.resize(N);da.resize(O);
    }
    void forward(const T* raw) {
        for(int l=0;l<L;++l) {
            T s=.01;
            for(int o=0;o<O;++o) {
                const T x=raw[l*O+o]; s+=(1./O)*x*x;
            }
            rms[l]=reciprocal(root(s));
            for(int o=0;o<O;++o) u[l*O+o]=rms[l]*raw[l*O+o];
        }
        if(D) {
            T sum=0.;
            for(int o=0;o<O;++o) {
                T s=0.;
                for(int h=0;h<D;++h) s+=w[o*D+h]*u[h];
                const T t=squash((iv*.25)*s);
                dprob[o]=iv*(T(1.)-t*t);
                sum+=(prob[o]=positive(4.*t));
            }
            const T inv=reciprocal(sum);
            for(int o=0;o<O;++o) {
                prob[o]=inv*prob[o];
                factor[o]=T(.05)+(.95*O)*prob[o];
            }
        }
        for(int k=0;k<N;++k) {
            const int o=k%O;
            T s=0.;
            if(stack) {
                for(int l=0;l<L;++l) s+=w[O*D+k*L+l]*u[l*O+o];
                s=squash(il*s);
            }
            gate[k]=s;
            v[k]=raw[k]*(T(1.)+s)*factor[o];
        }
    }
    // Reverse seeds live in dv, overwritten with the derivative wrt raw.
    void reverse(const T* raw,double* grad) {
        std::fill(da.begin(),da.end(),T(0.));
        std::fill(du.begin(),du.end(),T(0.));
        for(int k=0;k<N;++k) {
            const int o=k%O;
            const T t=gate[k],b=T(1.)+t;
            if(D)da[o]+=dv[k]*raw[k]*b;
            if(stack) {
                const T d=il*(T(1.)-t*t)*dv[k]*factor[o]*raw[k];
                for(int l=0;l<L;++l) {
                    const int j=O*D+k*L+l;
                    du[l*O+o]+=w[j]*d;
                    if(grad)grad[j]+=parameter(d*u[l*O+o]);
                }
            }
            dv[k]=dv[k]*factor[o]*b;
        }
        if(D) {
            T mean=0.;
            for(int o=0;o<O;++o) mean+=prob[o]*da[o];
            for(int o=0;o<O;++o) {
                const T d=(.95*O)*prob[o]*(da[o]-mean)*dprob[o];
                for(int h=0;h<D;++h) {
                    du[h]+=w[o*D+h]*d;
                    if(grad)grad[o*D+h]+=parameter(d*u[h]);
                }
            }
        }
        for(int l=0;l<L;++l) {
            T mean=0.;
            for(int k=l*O;k<(l+1)*O;++k) mean+=du[k]*u[k];
            mean=(1./O)*mean;
            for(int k=l*O;k<(l+1)*O;++k) dv[k]+=rms[l]*(du[k]-u[k]*mean);
        }
    }
};
