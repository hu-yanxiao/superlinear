#ifndef SUS2_EFFECT_ATTENTION_SCALARS_H
#define SUS2_EFFECT_ATTENTION_SCALARS_H
#include <cmath>

// Scalar and tangent traits shared by the native and in-process SO(2) kernels.
namespace directional_gate {
struct Dual {
    double value, dot;
    Dual(double v=0, double t=0): value(v), dot(t) {}
};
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
} // namespace effect_attention
#endif
