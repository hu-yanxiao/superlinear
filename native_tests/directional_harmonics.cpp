// Standalone arm-pair Legendre oracle for 1.20--1.23. Build from the root:
// c++ -O2 -std=c++11 -I. native_tests/directional_harmonics.cpp -o check
#include "dev_src/rd_m0_angular.h"
#include "dev_src/sus2_sl_azimuth.h"
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Vec = std::array<double,3>;
using Row = std::vector<double>;
double worst=0.,worst_fd=0.;
double dot(const Vec& a,const Vec& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
Vec unit(Vec a) {
    const double r=std::sqrt(dot(a,a));
    for (double& x:a) x/=r;
    return a;
}
void compare(double a,double b) {
    const double d=std::abs(a-b);
    if (!(d<2.e-11)) throw std::runtime_error("arm-pair or exchange mismatch");
    worst=std::max(d,worst);
}
// m-th derivative of the ordinary Legendre polynomial, through degree four.
double polynomial(int j,int m,double x) {
    static const double coef[5][5]={{1.},{0.,1.},{-.5,0.,1.5},{0.,-1.5,0.,2.5},
                                      {.375,0.,-3.75,0.,4.375}};
    double value=0.;
    for (int k=j;k>=m;--k) {
        double w=coef[j][k];
        for (int p=0;p<m;++p) w*=k-p;
        value=value*x+w;
    }
    return value;
}
double norm(int j,int m) {
    double w=2.;
    for (int k=j-m+1;k<=j+m;++k) w/=k;
    return std::sqrt(w);
}
double angular(int j,int h,int m,const Vec& n,const Vec& u,const Vec& v) {
    const double x=dot(n,u),y=dot(n,v),a=dot(u,v)-x*y,b=(1-x*x)*(1-y*y);
    // Scale the cosine recurrence by the transverse radii. No division at poles.
    double prev=1.,curr=a;
    for (int k=2;k<=m;++k) {
        const double next=2*a*curr-b*prev;
        prev=curr;
        curr=next;
    }
    return curr*norm(j,m)*norm(h,m)*polynomial(j,m,x)*polynomial(h,m,y);
}
Row harmonics(int s,const Vec& d,Row* dy=nullptr) {
    Row y((s+1)*(s+1));
    if (dy) dy->resize(3*y.size());
    RDM0Angular::Eval(d.data(),std::sqrt(dot(d,d)),s,y.data(),dy ? dy->data() : nullptr);
    for (int j=0;j<=s;++j) for (int k=j*j;k<(j+1)*(j+1);++k) {
        const double pole=RDM0Angular::PoleValue(j);
        y[k]*=pole;
        if (dy) for (int t=0;t<3;++t) (*dy)[3*k+t]*=pole;
    }
    return y;
}
void test(int s,bool joint,const Vec& d,Vec u,Vec v) {
    const int G=3,S=s*G,A=s+1;
    const int width=G*(s+s*(s+1)/2+s*(s-1)*(s+1)/6+(joint ? s*(s+1)/2 : 0));
    Row weights(width*width);
    for (int k=0;k<width;++k) weights[k*width+k]=1.;
    const sus2_azimuth::Response gate{s,G,true,true,true,joint,size_t(width),size_t(width),
                                      weights.data(),nullptr,sus2_azimuth::use_frame()};
    const Vec n=unit(d),back={{-n[0],-n[1],-n[2]}};
    u=unit(u); v=unit(v);
    Row dy;
    const Row y=harmonics(s,d,&dy),yn=harmonics(s,back),yu=harmonics(s,u),yv=harmonics(s,v);
    Row zi(G*(A*A-1)),zj(zi.size()),fi(S),fj(S),di(S),dj(S),a(S),b(S),send(S),recv(S);
    for (int j=1;j<=s;++j) for (int g=0;g<G;++g) {
        const int k=(j-1)*G+g;
        a[k]=std::sin(.61+k); b[k]=std::cos(.3+2.*k);
        fi[k]=.17+.025*k; fj[k]=-.36+.014*k;
        di[k]=-.04+.028*k; dj[k]=.23+.017*k;
        send[k]=b[k]*polynomial(j,0,dot(back,v));
        recv[k]=a[k]*polynomial(j,0,dot(n,u));
        for (int m=0;m<=2*j;++m) {
            const int p=G*(A*A-(j+1)*(j+1))+(G-1-g)*(2*j+1)+m;
            zi[p]=a[k]*yu[j*j+m]+fi[k]*y[j*j+m];
            zj[p]=b[k]*yv[j*j+m]+fj[k]*yn[j*j+m];
        }
    }
    Row scratch(width),out(width),swapped(width),polar(3*S),other(3*S);
    std::copy(di.begin(),di.end(),polar.begin()+2*S);
    gate.forward(zi.data(),zj.data(),fj.data(),y.data(),scratch.data(),out.data(),fi.data(),polar.data());
    gate.forward(zj.data(),zi.data(),fi.data(),yn.data(),scratch.data(),swapped.data(),fj.data(),other.data());
    for (int k=0;k<S;++k) {
        compare(out[k],send[k]);
        compare(swapped[k],recv[k]);
    }
    for (int k=S;k<width;++k) compare(out[k],swapped[k]);
    int col=S;
    for (int j=1;j<=s;++j) for (int m=1;m<=j;++m) for (int g=0;g<G;++g) {
        const int p=(j-1)*G+g;
        compare(out[col++],a[p]*b[p]*angular(j,j,m,n,u,v));
    }
    for (int j=1;j<=s;++j) for (int h=j+1;h<=s;++h)
        for (int m=1;m<=j;++m) for (int g=0;g<G;++g) {
            const int p=(j-1)*G+g,q=(h-1)*G+g;
            const double sign=(h-j)%2 ? -1. : 1.;
            compare(out[col++],.5*(a[p]*b[q]*angular(j,h,m,n,u,v)
                                      +sign*a[q]*b[p]*angular(h,j,m,n,u,v)));
        }
    if (joint) for (int j=1;j<=s;++j) for (int h=j;h<=s;++h) for (int g=0;g<G;++g) {
        const int p=(j-1)*G+g,q=(h-1)*G+g;
        compare(out[col++],.5*(send[p]*recv[q]+send[q]*recv[p]));
    }
    if (col!=width) throw std::runtime_error("wrong block count");

    // Independent simultaneous perturbations of both endpoint tensors,
    // the displacement and both ordered subtractions.
    Row seed(width),ui(zi.size()),uj(zi.size()),li(zi.size()),lj(zi.size());
    for (int k=0;k<width;++k) seed[k]=std::cos(.23+.79*k);
    for (size_t k=0;k<zi.size();++k) {
        ui[k]=std::sin(.7+.56*k);
        uj[k]=std::cos(.3+.93*k);
    }
    const Vec dd={{.34,-.13,.27}};
    Vec grad={};
    const double dr=gate.reverse(zi.data(),zj.data(),dj.data(),y.data(),dy.data(),seed.data(),
                                 scratch.data(),li.data(),lj.data(),grad,polar.data());
    double analytic=dot(grad,dd)+dr*dot(n,dd);
    for (size_t k=0;k<zi.size();++k) analytic+=li[k]*ui[k]+lj[k]*uj[k];
    auto energy = [&](double t) {
        Vec x=d;
        for (int q=0;q<3;++q) x[q]+=t*dd[q];
        const double delta=std::sqrt(dot(x,x))-std::sqrt(dot(d,d));
        Row u0=zi,v0=zj,f0=fi,f1=fj;
        for (int k=0;k<S;++k) { f0[k]+=delta*di[k]; f1[k]+=delta*dj[k]; }
        for (size_t k=0;k<u0.size();++k) { u0[k]+=t*ui[k]; v0[k]+=t*uj[k]; }
        const Row y0=harmonics(s,x);
        gate.forward(u0.data(),v0.data(),f1.data(),y0.data(),scratch.data(),out.data(),f0.data(),polar.data());
        double result=0.;
        for (int k=0;k<width;++k) result+=seed[k]*out[k];
        return result;
    };
    const double eps=2.e-5;
    const double fd=(energy(-2*eps)-8*energy(-eps)+8*energy(eps)-energy(2*eps))/(12*eps);
    if (!(std::abs(fd-analytic)<1.e-8)) throw std::runtime_error("edge pullback mismatch");
    worst_fd=std::max(worst_fd,std::abs(fd-analytic));
}
}
int main() {
    for (int s=1;s<=4;++s) for (bool joint:{false,true}) {
        test(s,joint,{{1.2,-.73,.25}},{{.3,.5,.7}},{{-.7,.8,-.4}});
        test(s,joint,{{0.,0.,1.}},{{0.,0.,-1.}},{{.4,-.2,.1}});
        test(s,joint,{{0.,1.,0.}},{{.4,.2,-.6}},{{.3,.4,.7}});
        test(s,joint,{{1.,0.,0.}},{{1.,0.,0.}},{{-1.,0.,0.}});
    }
    std::cout<<"max arm-pair and exchange error "<<worst<<", pullback error "<<worst_fd<<"\n";
}
