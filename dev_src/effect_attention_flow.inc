// Destination-normalized scalar attention for the research-only D4A1 models.
// Each head multiplies complete irreps, never individual m components.
// Envelope-normalized weight relative to the unmodified radial envelope.
// At zero coefficients, even the derivative of this ratio is exactly zero.
// No stored tensors indexed by neighbor pairs.
#if defined(__AVX2__) && !defined(SUS2_SL_SO2_SCALAR_MIX)
#include <immintrin.h>
#endif
namespace directional_gate {
inline Dual operator+(Dual a,Dual b) { return {a.value+b.value,a.dot+b.dot}; }
inline Dual operator-(Dual a,Dual b) { return {a.value-b.value,a.dot-b.dot}; }
inline Dual operator*(Dual a,Dual b) {
    return {a.value*b.value,a.value*b.dot+a.dot*b.value};
}
inline Dual operator*(double w,Dual a) { return {w*a.value,w*a.dot}; }
inline Dual& operator+=(Dual& a,Dual b) { return a=a+b; }
}
namespace effect_attention {
using directional_gate::Dual;
inline double primal(double x) { return x; }
inline double primal(Dual x) { return x.value; }
inline double reciprocal(double x) { return 1./x; }
inline Dual reciprocal(Dual x) { const double y=1./x.value; return {y,-y*y*x.dot}; }
inline double root(double x) { return std::sqrt(x); }
inline Dual root(Dual x) { const double y=std::sqrt(x.value);return {y,.5*x.dot/y}; }
inline double squash(double x) { return std::tanh(x); }
inline Dual squash(Dual x) { const double y=std::tanh(x.value);return {y,(1.-y*y)*x.dot}; }
inline double positive(double x) { return std::exp(x); }
inline Dual positive(Dual x) { const double y=std::exp(x.value);return {y,y*x.dot}; }
inline double logarithm(double x) {return std::log(x);}
inline Dual logarithm(Dual x) { return {std::log(x.value),x.dot/x.value}; }
inline double parameter(double x) {return x;}
inline double parameter(Dual x) {return x.dot;}

#include "effect_attention_axis.inc"
#include "effect_attention_so2.inc"
#include "effect_attention_so2_fast.inc"
#include "effect_attention_turn.inc"
#include "effect_attention_focus.inc"
#include "effect_attention_cg.inc"
#include "effect_attention_wbn.inc"
#include "effect_attention_gram.inc"
#include "effect_attention_rms.inc"

// The same analytic Jacobian runs on real scalars for E/F/W and on
// (value, directional derivative) pairs for joint E/F/W parameter fitting.
template<class T> class Flow : public Layout {
    const int G;
    const double invR, invD;
    const double* theta;
    const T* z;
    const size_t width;
    const int* map;
    std::vector<T> node,dnode,invnorm,mag;
    std::vector<T> taper,dtaper;
    std::vector<T> f,df,basis,dbasis,q,dq,out,invden,act,prob;
    T norm;
    void lift(int i) {
        T* v=node.data()+size_t(i)*features;
        T rms=0.01;
        const T* a=z+size_t(i)*width;
        for (int u=0;u<features;++u) {
            const int l=u/G;
            const T* p=a+map[u];
            if (l==0) v[u]=p[0];
            else {
                T p2;
                p2=T(0.);
                for(int m=0;m<=2*l;++m) p2+=p[m]*p[m];
                const T r=mag[size_t(i)*features+u]=root(T(.01)+(1./(2*l+1))*p2);
                v[u]=r-T(.1);
            }
            rms+=(1./features)*v[u]*v[u];
        }
        const T s=invnorm[i]=reciprocal(root(rms));
        for(int u=0;u<features;++u) v[u]=s*v[u];
    }
public:
    Axis<T> axis;
    std::vector<T> radius,scale,dscale,dr;
    Flow(Layout layout,int atoms,int g,double cutoff,const double* weights,
         const std::vector<T>& state,size_t stride,const std::vector<int>& indices)
        :Layout(layout),G(g),invR(1./cutoff),invD(features ? 1./std::sqrt(double(features)) : 0.),
         theta(weights),z(state.data()),width(stride),map(indices.data()),axis(angular) {
        if (!heads) return;
        if(features) {
            node.resize(size_t(atoms)*features); dnode.resize(node.size());
            invnorm.resize(atoms); if(powers) mag.resize(node.size());
            for(int i=0;i<atoms;++i) lift(i);
        }
        q.resize(size_t(heads)*query); dq.resize(q.size());
        out.resize(heads); invden.resize(heads);
    }
    size_t index(int e,int l,int o) const { return size_t(e)*heads+head(l,o); }
    void begin(int n) { radius.resize(n); }
    void compute(int i,const Neighborhood& nb) {
        const size_t n=nb.count;
        f.resize(n); df.resize(n); dr.resize(n);
        if (envelope) {taper.resize(n);dtaper.resize(n);}
        basis.resize(n*radial);dbasis.resize(basis.size());
        scale.resize(n*heads); act.resize(scale.size()); prob.resize(scale.size());
        dscale.assign(scale.size(),T(0.));
        const T* center=features ? node.data()+size_t(i)*features : nullptr;
        norm=T(1.);
        // Quadratic envelope, identical to the legacy Chebyshev prefactor up
        // to a constant. The message already carries its own cutoff.
        for (size_t e=0;e<n;++e) {
            const T x=invR*radius[e],t=primal(x)<1. ? T(1.)-x : T(0.);
            f[e]=t*t; df[e]=(-2.*invR)*t; norm+=f[e];
            if(envelope) {
                // DPA4 S5 (Eq. 53), evaluated in factored form. A positive
                // floor preserves the direction and all edges of the MLIP.
                const T r=envelope*x, a=primal(r)<1. ? T(1.)-r : T(0.);
                const T a2=a*a,b2=r*r;
                const T y=a2*a2*(T(1.)+r*(T(4.)+r*(T(10.)+r*(T(20.)+35.*r))));
                const T dy=(-280.*envelope*invR)*b2*b2*a2*a;
                const T g=T(.025)+.975*y*y;
                taper[e]=logarithm(g);
                dtaper[e]=1.95*y*dy*reciprocal(g);
            }
            if (bias) {
                const T a=squash(4.*(x-T(.36))), da=(4.*invR)*(T(1.)-a*a);
                T y=1.,dy=0.,b=a,db=da;
                for(int j=0;j<bias;++j) {
                    basis[e*radial+j]=b;dbasis[e*radial+j]=db;
                    const T next=2.*a*b-y,dnext=2.*(da*b+a*db)-dy;
                    y=b;b=next;dy=db;db=dnext;
                }
            }
        }
        if (angular) axis.forward(nb,invR,radius,basis,dbasis,radial,bias);
        for(int h=0;h<heads;++h) {
            const double* p=theta+h*head_size;
            T v=0.;
            for(int g=0;g<receiver;++g) v+=p[output()+g]*center[g];
            out[h]=T(1.)+squash(invD*v);
            invden[h]=T(1.);
            for(int g=0;g<query;++g) {
                T w=p[radial+g];
                for(int j=0;j<query;++j)
                    w+=invD*p[radial+query+j*query+g]*center[j];
                q[h*query+g]=invD*w;
            }
        }
        for(size_t e=0;e<n;++e) {
            const T* src=query ? node.data()+size_t(nb.inds[e])*features : nullptr;
            for(int h=0;h<heads;++h) {
                const size_t u=e*heads+h;
                const double* p=theta+h*head_size;
                T s=0.;
                for(int j=0;j<radial;++j) s+=p[j]*basis[e*radial+j];
                for(int j=0;j<query;++j) s+=q[h*query+j]*src[j];
                act[u]=squash(.25*s);
                T logit=4.*act[u];
                if(envelope) logit+=2.*std::tanh(.5*p[head_size-1])*taper[e];
                prob[u]=positive(logit);
                invden[h]+=f[e]*prob[u];
            }
        }
        for(int h=0;h<heads;++h) invden[h]=reciprocal(invden[h]);
        for(size_t u=0;u<scale.size();++u) {
            const int h=int(u%heads);
            scale[u]=(norm*invden[h])*out[h]*prob[u];
        }
    }
    void reverse(int i,const Neighborhood& nb,double* grad) {
        const size_t n=nb.count;
        T* center=features ? node.data()+size_t(i)*features : nullptr;
        T* dc=features ? dnode.data()+size_t(i)*features : nullptr;
        std::fill(dq.begin(),dq.end(),T(0.));
        std::vector<T> ds(heads);
        for(size_t u=0;u<scale.size();++u) ds[u%heads]+=dscale[u]*scale[u];
        const T invnorme=reciprocal(norm);
        for(size_t e=0;e<n;++e) {
            T* src=query ? node.data()+size_t(nb.inds[e])*features : nullptr;
            T* dsrc=query ? dnode.data()+size_t(nb.inds[e])*features : nullptr;
            T grad_r=0.,grad_f=0.;
            for(int h=0;h<heads;++h) {
                const size_t u=e*heads+h;
                const T t=prob[u]*invden[h];
                const T dp=dscale[u]*scale[u]-ds[h]*f[e]*t;
                const T a=dp*(T(1.)-act[u]*act[u]);
                if(envelope) {
                    const int ix=(h+1)*head_size-1;
                    const double s=std::tanh(.5*theta[ix]);
                    if(grad)grad[ix]+=parameter((1.-s*s)*dp*taper[e]);
                    else grad_r+=2.*s*dp*dtaper[e];
                }
                grad_f+=ds[h]*(invnorme-t);
                const double* p=theta+h*head_size;
                for(int j=0;j<radial;++j) {
                    if (grad) grad[h*head_size+j]+=parameter(a*basis[e*radial+j]);
                    if (!grad) {
                        grad_r+=p[j]*a*dbasis[e*radial+j];
                        if(j>=bias) axis.dscore[e*(3*angular)+j-bias]+=p[j]*a;
                    }
                }
                for(int j=0;j<query;++j) {
                    dq[h*query+j]+=a*src[j];
                    dsrc[j]+=a*q[h*query+j];
                }
            }
            dr[e]=grad_r+grad_f*df[e];
        }
        if (angular && !grad) axis.reverse(dr);
        for(int h=0;h<heads;++h) {
            const int k=h*head_size;
            const double* p=theta+k;
            const T a=invD*ds[h]*(T(2.)-out[h]);
            for(int g=0;g<receiver;++g) {
                if (grad) grad[k+output()+g]+=parameter(a*center[g]);
                dc[g]+=p[output()+g]*a;
            }
            for(int g=0;g<query;++g) {
                const T b=invD*dq[h*query+g];
                if (grad) grad[k+radial+g]+=parameter(b);
                for(int j=0;j<query;++j) {
                    const int u=radial+query+j*query+g;
                    if (grad) grad[k+u]+=parameter(invD*b*center[j]);
                    dc[j]+=invD*p[u]*b;
                }
            }
        }
    }
    void finish(std::vector<T>& adj) const {
        for(size_t i=0;i<invnorm.size();++i) {
            const T* v=node.data()+i*features;
            const T* d=dnode.data()+i*features;
            T sum=0.;
            for(int u=0;u<features;++u) sum+=d[u]*v[u];
            sum=(1./features)*sum;
            for(int u=0;u<features;++u) {
                const int l=u/G;
                const size_t loc=i*width+map[u];
                T seed=invnorm[i]*(d[u]-sum*v[u]);
                if(!l) adj[loc]+=seed;
                else {
                    seed=(1./(2*l+1))*seed*reciprocal(mag[i*features+u]);
                    for(int m=0;m<=2*l;++m) adj[loc+m]+=seed*z[loc+m];
                }
            }
        }
    }
};
} // namespace effect_attention
