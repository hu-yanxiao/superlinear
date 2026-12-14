// Shared asymmetric Chebyshev coordinate. eta belongs to the radial input
// channel k even when several channels share a scaling parameter.
#ifndef SUS2_SL_WARP_H
#define SUS2_SL_WARP_H
#include <cmath>

namespace sus2_sl_warp {
struct Warp {
    double x, first, second;
};
#ifdef __CUDACC__
#define SUS2_WARP_HD __host__ __device__
#else
#define SUS2_WARP_HD
#endif
SUS2_WARP_HD inline double channel_eta(int k,int count) {
    return count==1 ? 0. : -.75+1.5*k/(count-1);
}

// Derivatives with respect to z, before applying the channel's scale and
// shift. Evaluate tanh(z) from the intermediate already used by log(cosh z).
// This avoids a second transcendental path, also for very large |z|.
template<int Order>
SUS2_WARP_HD inline Warp evaluate(double z, double eta) {
    double u=z,du=1.,ddu=0.;
    if (eta!=0.) {
        const double a=::fabs(z);
        double t=0.;
        if (a<.5) {
            const double s=::sinh(.5*z),b=2.*s*s;
            u+=eta*::log1p(b);
            if (Order) t=2.*s*::sqrt(1.+s*s)/(1.+b);
        } else {
            const double e=::exp(-2.*a);
            u+=eta*(a+::log1p(e)-0.693147180559945309417232121458176568);
            if (Order) t=::copysign((1.-e)/(1.+e),z);
        }
        if (Order) du+=eta*t;
        if (Order==2) ddu=eta*(1.-t*t);
    }
    const double x=::tanh(u),g=1.-x*x;
    return {x, Order ? g*du : 0., Order==2 ? g*(ddu-2.*x*du*du) : 0.};
}
#undef SUS2_WARP_HD
} // namespace sus2_sl_warp
#endif
