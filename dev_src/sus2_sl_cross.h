// Standalone 1.24 cross-channel layout, CPU response and adjoint.
// The optimizer, trainer and LAMMPS must agree on the order of every
// (J, H, lambda, g, g') column, including channels exchanged with ranks.
#ifndef SUS2_SL_CROSS_H
#define SUS2_SL_CROSS_H
#if defined(__has_include)
# if __has_include("directional_options.h")
#  include "directional_options.h"
# else
#  include "../src/mlp/directional_options.h"
# endif
#else
# include "../src/mlp/directional_options.h"
#endif
#include "sus2_sl_azimuth.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace sus2 {
namespace directional {
// One positive pair. Physical coefficients are ordered by unsigned m,
// with m=0 in the axial bank and m>0 in the original resolved bank.
// The short columns use lambda=h-j+2*k. Prepare once, never per edge.
struct CoupledBlock {
    int size, width, slot[5];
    double matrix[5][5];

    // Racah's sum for CG(j,m; h,-m | lambda,0). Group factorials
    // into binomials so the alternating sum (including zeros) is exact.
    static double coefficient(int j, int h, int l, int m) {
        const auto factorial = [](int n) {
            double v = 1.;
            for (int i = 2; i <= n; ++i) v *= i;
            return v;
        };
        const auto choose = [](int n, int k) {
            if (k < 0 || k > n) return 0;
            int v = 1;
            for (int i = 1; i <= k; ++i) v = v * (n+1-i) / i;
            return v;
        };
        const int a = j+h-l, b = j-h+l, c = h-j+l;
        int sum = 0;
        for (int k = 0; k <= a; ++k)
            sum += (k%2 ? -1 : 1) * choose(a,k) * choose(b,j-m-k) * choose(c,h-m-k);
        const double norm = (2*l+1) * factorial(j+m) * factorial(j-m)
            * factorial(h+m) * factorial(h-m) * factorial(l) * factorial(l)
            / (factorial(j+h+l+1) * factorial(a) * factorial(b) * factorial(c));
        return (m && (h+m)%2 ? -sum : sum) * std::sqrt(norm);
    }

    CoupledBlock(int s, int j, int h, int cap)
        : size(j+1), width(1 + (std::min(cap,j+h)-(h-j))/2), slot{}, matrix{} {
        slot[0] = sus2_azimuth::first_polar(s,j,h);
        const int first = j == h ? s + j*(j-1)/2 : sus2_azimuth::first_cross(s,j,h);
        for (int m = 1; m <= j; ++m) slot[m] = first + m-1;
        for (int m = 0; m <= j; ++m)
            for (int k = 0; k < width; ++k)
                matrix[m][k] = coefficient(j,h,h-j+2*k,m);
    }

    // Left inverse M^T diag(1,2,...). The optimizer's dual map instead
    // uses M^T without multiplicities. Each real m>0 slot already
    // accumulates the contributions from both real harmonics.
    void reduce(const double* physical, double* reduced, bool inverse) const {
        for (int k = 0; k < width; ++k) {
            double v = 0.;
            for (int m = 0; m < size; ++m)
                v += matrix[m][k] * physical[m] * (inverse && m ? 2. : 1.);
            reduced[k] = v;
        }
    }
    double expand(const double* reduced, int m) const {
        double v = 0.;
        for (int k = 0; k < width; ++k) v += matrix[m][k] * reduced[k];
        return v;
    }
};

} // namespace directional
} // namespace sus2

namespace directional_gate {
// The 1.24 bank stores [l,k,column]. Each pair starts a lambda-major
// group of channel pairs. Exchange always swaps rank AND radial channel.
struct CrossPlan {
    struct Pair {
        int j,h,begin,stride;
        sus2::directional::CoupledBlock block;
        Pair(int s,int a,int b,int cap,int offset,int span)
            : j(a),h(b),begin(offset),stride(span),block(s,a,b,cap) {}
    };
    std::vector<Pair> pairs;
    int rank,one=0;
    CrossPlan(const std::string& text,int G) : rank(G) {
        if (text.empty()) return;
        const auto limits=sus2::directional::Limits::Parse(text);
        int index=one=limits.one_sided()*G;
        for (int j=1;j<=limits.smaller();++j)
            for (int h=j;h<=limits.order() && h-j<=limits.lambda;++h) {
                int span=j==h ? int(1LL*G*(G+1LL)/2) : G*G;
                pairs.emplace_back(limits.order(),j,h,limits.lambda,index,span);
                index+=span*pairs.back().block.width;
            }
        if (index!=limits.CrossWidth(G)) throw std::invalid_argument("Inconsistent directional channel width");
    }
    template<class Fn>
    void visit(const Fn& f) const {
        for (const auto& d:pairs) {
            int idx=d.begin;
            for (int a=0;a<rank;++a)
                for (int b=d.j==d.h ? a : 0;b<rank;++b) f(d,a,b,idx++);
        }
    }
};

// Four independent partial sums avoid a long scalar FMA chain and do
// not assume any alignment, rank multiple or vector instruction set.
inline double project_row(const double* w,const double* x,int count) {
    int t=0;
    double p=0.,q=0.,r=0.,s=0.;
    for (;t+3<count;t+=4) {
        p+=w[t]*x[t]; q+=w[t+1]*x[t+1];
        r+=w[t+2]*x[t+2]; s+=w[t+3]*x[t+3];
    }
    double sum=(p+q)+(r+s);
    for (;t<count;++t) sum+=w[t]*x[t];
    return sum;
}

// This is the single channel/rank/lambda contraction for both prediction
// and tangent training. Axial and transverse terms use the same block.
template<class Scalar>
struct CoupledChannels {
    static bool ordered_rows() {
        const char* p=std::getenv("SUS2_SL_BOND_ROWS");
        return !p || *p!='0';
    }
    const bool ordered=ordered_rows();
    CrossPlan plan;
    using Row=std::array<Scalar,25>;
    std::vector<Row> i,j,di,dj;
    CoupledChannels(const std::string& text,int G)
        : plan(text,G),i(text.empty()?0:G),j(i.size()),di(i.size()),dj(i.size()) {}
    // Expose the short m ranges to the compiler. G, H and the retained
    // lambda width are runtime quantities. This specializes angular
    // order only, including truncated and rectangular channel layouts.
    template<bool Back,int J>
    void block(const CrossPlan::Pair& d,const Scalar* recv,const Scalar* send,Scalar* f) {
        const int G=plan.rank, h=d.h, x=J*(J+1), z=h*(h+1);
        const double sign=(h-J)%2 ? -1. : 1.;
        int idx=d.begin;
        for (int a=0;a<G;++a) for (int b=J==h ? a : 0;b<G;++b,++idx) {
            const int u=(J-1)*G+a, v=(h-1)*G+b;
            Scalar q[J+1]={};
            if (Back) {
                for (int t=0;t<d.block.width;++t) {
                    const Scalar seed=f[idx+t*d.stride];
                    for (int m=0;m<=J;++m) q[m]+=d.block.matrix[m][t]*seed;
                }
                di[a][x]+=.5*q[0]*send[v]; dj[b][z]+=.5*q[0]*recv[u];
                di[b][z]+=.5*q[0]*send[u]; dj[a][x]+=.5*q[0]*recv[v];
            } else q[0]=.5*(recv[u]*send[v]+recv[v]*send[u]);
            for (int m=1;m<=J;++m) for (int r=0;r<2;++r) {
                const int delta=r ? m : -m, p=x+delta, t=z+delta;
                if (Back) {
                    di[a][p]+=.5*q[m]*j[b][t]; dj[b][t]+=.5*q[m]*i[a][p];
                    di[b][t]+=.5*sign*q[m]*j[a][p]; dj[a][p]+=.5*sign*q[m]*i[b][t];
                } else q[m]+=.5*(i[a][p]*j[b][t]+sign*i[b][t]*j[a][p]);
            }
            if (!Back) {
                for (int t=0;t<d.block.width;++t) {
                    Scalar value{};
                    for (int m=0;m<=J;++m) value+=d.block.matrix[m][t]*q[m];
                    f[idx+t*d.stride]=value;
                }
            }
        }
    }
    template<bool Back>
    void couple(const Scalar* recv,const Scalar* send,Scalar* f) {
        for (const auto& d:plan.pairs) {
            switch(d.j) {
              case 1: block<Back,1>(d,recv,send,f); break;
              case 2: block<Back,2>(d,recv,send,f); break;
              case 3: block<Back,3>(d,recv,send,f); break;
              case 4: block<Back,4>(d,recv,send,f); break;
              default: throw std::logic_error("Unsupported coupled rank");
            }
        }
    }
};

// Independent CPU prediction. Rotate each endpoint once per (j,g).
// The derivative of a change of bond direction is the two endpoint
// torques in the common frame. No derivative of a roll convention.
struct ChannelResponse : CoupledChannels<double> {
    using CoupledChannels<double>::CoupledChannels;

    template<bool Back>
    double evaluate(const sus2_azimuth::Response& view,const double* center,const double* source,
                    const double* self,const double* y,double* f,double* polar,
                    const double* forward=nullptr,const double* dy=nullptr,
                    double* dc=nullptr,double* ds=nullptr,std::array<double,3>* grad=nullptr,
                    const double* reverse_direct=nullptr) {
        const int s=view.dir_lmax_,G=plan.rank,N=s*G;
        double* send=polar;
        double* recv=polar+N;
        sus2_azimuth::BondFrame frame(y);
        for (int l=1;l<=s;++l) {
            if(ordered)frame.ordered_degree(l,y,view.factor(l));
            else frame.degree(l,y,view.factor(l));
        }
        for (int g=0;g<G;++g) {
            auto a=i[g].data(), b=j[g].data();
            const int p=view.offset(1,g);
            frame.rotate<1>(center+p,source+p,a,b);
            if (s>=2) frame.rotate<2>(center+view.offset(2,g),source+view.offset(2,g),a,b);
            if (s>=3) frame.rotate<3>(center+view.offset(3,g),source+view.offset(3,g),a,b);
            if (s>=4) frame.rotate<4>(center+view.offset(4,g),source+view.offset(4,g),a,b);
            if (Back) { di[g].fill(0.); dj[g].fill(0.); }
            for (int l=1;l<=s;++l) {
                const int k=l*(l+1),u=(l-1)*G+g;
                if (!Back) {
                    send[u]=(l%2 ? -b[k] : b[k])-self[u];
                    recv[u]=a[k]-forward[u];
                    if (u<plan.one) f[u]=send[u];
                } else if (u<plan.one) {
                    dj[g][k]=f[u];
                    if (reverse_direct) di[g][k]=reverse_direct[u];
                }
            }
        }
        couple<Back>(recv,send,f);
        if (!Back) return 0.;
        double dr=0.,torque[2]={};
        for (int g=0;g<G;++g) {
            for (int l=1;l<=s;++l) {
                const int k=l*(l+1),u=(l-1)*G+g;
                dr-=di[g][k]*forward[u]+dj[g][k]*self[u];
                if (l%2) dj[g][k]*=-1.;
            }
            const double* a=i[g].data(), *b=j[g].data(), *da=di[g].data(), *db=dj[g].data();
            int p=view.offset(1,g);
            frame.back<1>(a,b,da,db,dc+p,ds+p,torque);
            if (s>=2) {p=view.offset(2,g); frame.back<2>(a,b,da,db,dc+p,ds+p,torque);}
            if (s>=3) {p=view.offset(3,g); frame.back<3>(a,b,da,db,dc+p,ds+p,torque);}
            if (s>=4) {p=view.offset(4,g); frame.back<4>(a,b,da,db,dc+p,ds+p,torque);}
        }
        frame.pull_axis(torque,dy,*grad);
        return dr;
    }
};
} // namespace directional_gate
#endif
