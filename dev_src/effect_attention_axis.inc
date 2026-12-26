// SO(2) scalar slice as an additional attention score. The learned
// coefficients are attached to the scores, not to the angular basis.
// For a unit harmonic column U_J, U_J(n).U_J(t)=P_J(n.t). Therefore
// the sum excludes exactly one directed edge even for periodic self images.
// The separate scalar oracle uses a direct Legendre recurrence over pairs.
inline double axis_value(double,double y,double) { return y; }
inline Dual axis_value(Dual,double y,double d) { return Dual(y,d); }

template <class T> struct Axis {
    using Vector=std::array<double,3>;
    int J,H;
    std::vector<Vector> tangent,angle_grad;
    std::vector<double> deriv,db;
    std::vector<T> u,z,phi,psi,dscore;
    std::vector<int> active;
    explicit Axis(int j) : J(j),H((j+1)*(j+1)) {}
    void forward(const Neighborhood& nb, double invR,const std::vector<T>& radius,
                 std::vector<T>& basis,std::vector<T>& dbasis,int stride,int first) {
        const size_t n=nb.count;
        active.clear();
        z.assign(3*H,T(0.));
        u.resize(n*H);
        phi.resize(n);psi.resize(n*3);
        deriv.resize(n*H*3);db.resize(n*3);
        dscore.assign(n*3*J,T(0.));
        const Vector zero={};
        for(size_t e=0;e<n;++e) {
            const T x=invR*radius[e];
            if(primal(x)>=2./3.) {
                std::fill_n(basis.data()+e*stride+first,3*J,T(0.));
                std::fill_n(dbasis.data()+e*stride+first,3*J,T(0.));
                continue;
            }
            active.push_back(int(e));
            const T r=T(1.)-2.25*x*x;
            phi[e]=r*r*r;
            const double dphi=-13.5*invR*primal(x*r*r);
            const T v=squash(5.*(x-T(1./3.)));
            const double dv=5.*invR*(1.-primal(v*v));
            const T cheb[3]={T(1.),v,2.*v*v-T(1.)};
            const double dc[3]={0.,dv,4.*primal(v)*dv};
            const Vector& d=tangent.empty() ? zero : tangent[e];
            double y[49],*dy=deriv.data()+3*e*H;
            RDM0Angular::Eval(&nb.vecs[e][0],nb.dists[e],J,y,dy);
            for(int h=1;h<H;++h)
                u[e*H+h]=axis_value(T(),y[h],d[0]*dy[3*h]+d[1]*dy[3*h+1]+d[2]*dy[3*h+2]);
            for(int q=0;q<3;++q) {
                const T b=psi[e*3+q]=phi[e]*cheb[q];
                db[e*3+q]=dphi*primal(cheb[q])+primal(phi[e])*dc[q];
                for(int h=1;h<H;++h) z[q*H+h]+=b*u[e*H+h];
            }
        }
        for(int e:active) {
            const double x=primal(radius[e])*invR,r=1.-2.25*x*x;
            const double dphi=-13.5*invR*x*r*r;
            for(int q=0;q<3;++q) for(int j=1;j<=J;++j) {
                const size_t k=size_t(e)*stride+first+q*J+j-1;
                T dot=0.;
                for(int h=j*j;h<(j+1)*(j+1);++h)
                    dot+=u[size_t(e)*H+h]*z[q*H+h];
                const T v=dot-psi[3*e+q];
                basis[k]=2.*phi[e]*v;
                // Holding z fixed in the direct derivative. Its dependence
                // on the same shell (including this edge) returns below.
                dbasis[k]=2.*(dphi*primal(v)-primal(phi[e])*db[3*e+q]);
            }
        }
    }
    // The angular descriptor is independent of the learned parameters.
    // Training needs its tangent, but no Hessian of the edge geometry.
    void reverse(std::vector<T>& dr) {
        angle_grad.assign(dr.size(),Vector{});
        std::vector<double> dz(3*H),du(H);
        for(int e:active) for(int q=0;q<3;++q) for(int j=1;j<=J;++j) {
            const double a=2.*primal(phi[e]*dscore[(size_t(e)*3+q)*J+j-1]);
            for(int h=j*j;h<(j+1)*(j+1);++h)
                dz[q*H+h]+=a*primal(u[size_t(e)*H+h]);
        }
        for(int e:active) {
            std::fill(du.begin(),du.end(),0.);
            for(int q=0;q<3;++q) {
                double dpsi=0.;
                for(int j=1;j<=J;++j) {
                    const double a=2.*primal(phi[e]*dscore[(size_t(e)*3+q)*J+j-1]);
                    for(int h=j*j;h<(j+1)*(j+1);++h) {
                        du[h]+=a*primal(z[q*H+h])+primal(psi[e*3+q])*dz[q*H+h];
                        dpsi+=primal(u[size_t(e)*H+h])*dz[q*H+h];
                    }
                }
                dr[e]+=T(dpsi*db[e*3+q]);
            }
            for(int h=1;h<H;++h) for(int a=0;a<3;++a)
                angle_grad[e][a]+=du[h]*deriv[3*(size_t(e)*H+h)+a];
        }
    }
};
