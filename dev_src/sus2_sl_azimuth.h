// Normalized real-harmonic angular generators in row-vector convention.
// Indices 0..2J label m=-J..J. Axes are Cartesian x,y,z. For unit n,
// right multiplication by G(n) maps z[to] += n[axis]*weight*z[from].
// inverse[p][m-1] inverts V[m-1][p]=(m/J)^(2p), m=1..J, p=0..J-1.
// Generated in double precision from the real basis transform of iL*/J.
#ifndef SUS2_SL_AZIMUTH_H
#define SUS2_SL_AZIMUTH_H
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
namespace sus2_azimuth {
struct Term {
    int axis, from, to;
    double weight;
};
struct Table {
    const Term* terms;
    int count;
    double inverse[4][4];
};
// The loader validates 1 <= J <= 4. Index zero is unused.
inline const Table& table(int J) {
    static const Term g1[] = {
        {0, 0, 1, -1},
        {0, 1, 0, 1},
        {1, 1, 2, -1},
        {1, 2, 1, 1},
        {2, 0, 2, 0.99999999999999978},
        {2, 2, 0, -0.99999999999999978},
    };
    static const Term g2[] = {
        {0, 0, 3, -0.49999999999999989},
        {0, 1, 2, -0.86602540378443849},
        {0, 1, 4, -0.49999999999999989},
        {0, 2, 1, 0.86602540378443849},
        {0, 3, 0, 0.49999999999999989},
        {0, 4, 1, 0.49999999999999989},
        {1, 0, 1, 0.49999999999999989},
        {1, 1, 0, -0.49999999999999989},
        {1, 2, 3, -0.86602540378443849},
        {1, 3, 2, 0.86602540378443849},
        {1, 3, 4, -0.49999999999999989},
        {1, 4, 3, 0.49999999999999989},
        {2, 0, 4, 0.99999999999999978},
        {2, 1, 3, 0.49999999999999989},
        {2, 3, 1, -0.49999999999999989},
        {2, 4, 0, -0.99999999999999978},
    };
    static const Term g3[] = {
        {0, 0, 5, -0.40824829046386291},
        {0, 1, 4, -0.52704627669472981},
        {0, 1, 6, -0.40824829046386291},
        {0, 2, 3, -0.81649658092772592},
        {0, 2, 5, -0.52704627669472981},
        {0, 3, 2, 0.81649658092772592},
        {0, 4, 1, 0.52704627669472981},
        {0, 5, 0, 0.40824829046386291},
        {0, 5, 2, 0.52704627669472981},
        {0, 6, 1, 0.40824829046386291},
        {1, 0, 1, 0.40824829046386291},
        {1, 1, 0, -0.40824829046386291},
        {1, 1, 2, 0.52704627669472981},
        {1, 2, 1, -0.52704627669472981},
        {1, 3, 4, -0.81649658092772592},
        {1, 4, 3, 0.81649658092772592},
        {1, 4, 5, -0.52704627669472981},
        {1, 5, 4, 0.52704627669472981},
        {1, 5, 6, -0.40824829046386291},
        {1, 6, 5, 0.40824829046386291},
        {2, 0, 6, 0.99999999999999989},
        {2, 1, 5, 0.66666666666666652},
        {2, 2, 4, 0.33333333333333326},
        {2, 4, 2, -0.33333333333333326},
        {2, 5, 1, -0.66666666666666652},
        {2, 6, 0, -0.99999999999999989},
    };
    static const Term g4[] = {
        {0, 0, 7, -0.35355339059327373},
        {0, 1, 6, -0.46770717334674256},
        {0, 1, 8, -0.35355339059327373},
        {0, 2, 5, -0.53033008588991049},
        {0, 2, 7, -0.46770717334674256},
        {0, 3, 4, -0.79056941504209477},
        {0, 3, 6, -0.53033008588991049},
        {0, 4, 3, 0.79056941504209477},
        {0, 5, 2, 0.53033008588991049},
        {0, 6, 1, 0.46770717334674256},
        {0, 6, 3, 0.53033008588991049},
        {0, 7, 0, 0.35355339059327373},
        {0, 7, 2, 0.46770717334674256},
        {0, 8, 1, 0.35355339059327373},
        {1, 0, 1, 0.35355339059327373},
        {1, 1, 0, -0.35355339059327373},
        {1, 1, 2, 0.46770717334674256},
        {1, 2, 1, -0.46770717334674256},
        {1, 2, 3, 0.53033008588991049},
        {1, 3, 2, -0.53033008588991049},
        {1, 4, 5, -0.79056941504209477},
        {1, 5, 4, 0.79056941504209477},
        {1, 5, 6, -0.53033008588991049},
        {1, 6, 5, 0.53033008588991049},
        {1, 6, 7, -0.46770717334674256},
        {1, 7, 6, 0.46770717334674256},
        {1, 7, 8, -0.35355339059327373},
        {1, 8, 7, 0.35355339059327373},
        {2, 0, 8, 0.99999999999999978},
        {2, 1, 7, 0.74999999999999989},
        {2, 2, 6, 0.49999999999999989},
        {2, 3, 5, 0.24999999999999994},
        {2, 5, 3, -0.24999999999999994},
        {2, 6, 2, -0.49999999999999989},
        {2, 7, 1, -0.74999999999999989},
        {2, 8, 0, -0.99999999999999978},
    };
    static const Table rows[] = {
        {},
        {g1, 6, {
            {1},
        }},
        {g2, 16, {
            {1.3333333333333333, -0.33333333333333331},
            {-1.3333333333333333, 1.3333333333333333},
        }},
        {g3, 26, {
            {1.5, -0.59999999999999998, 0.10000000000000006},
            {-4.875, 6, -1.1250000000000004},
            {3.375, -5.4000000000000004, 2.0250000000000004},
        }},
        {g4, 36, {
            {1.6000000000000001, -0.79999999999999982, 0.22857142857142854, -0.028571428571428525},
            {-10.844444444444447, 15.02222222222222, -4.7999999999999998, 0.62222222222222145},
            {20.622222222222231, -36.977777777777789, 19.200000000000006, -2.8444444444444437},
            {-11.377777777777784, 22.755555555555567, -14.628571428571435, 3.2507936507936508},
        }},
    };
    return rows[J];
}
inline int cross_count(int s) { return s*(s-1)*(s+1)/6; }
inline int blocks(int s,bool cross=false,bool joint=false) {
    return s+s*(s+1)/2+(cross ? cross_count(s) : 0)+(joint ? s*(s+1)/2 : 0);
}
inline int first_cross(int s,int j,int h) {
    int index=blocks(s);
    for (int k=1;k<j;++k) index+=k*(s-k);
    return index+j*(h-j-1);
}
inline int first_polar(int s,int j,int h) {
    return blocks(s,true)+(j-1)*(2*s+2-j)/2+(h-j);
}

// Row-vector contraction with the common bond axis. B lowers degree h
// along +z. Infinitesimal rotations give the x and y entries of M(n).
// All arrays are bounded by the format's s<=4, independent of channel count.
struct Lowering {
    Term terms[3*9*7];
    int count;
    explicit Lowering(int h):count(0) {
        const int j=h-1;
        double b[7]={}, matrix[3][9][7]={};
        for (int m=-j;m<=j;++m) {
            const double ratio=double(m)/h;
            b[m+j]=std::sqrt((2.*j+1)/(2*h+1)*(1.-ratio*ratio));
            matrix[2][m+h][m+j]=b[m+j];
        }
        // Mx=Uy B - B Vy, My=B Vx - Ux B. The tabulated generators
        // are divided by their degrees, hence factors h and j.
        const auto& u=table(h);
        const auto& v=table(j);
        for (int t=0;t<u.count;++t) {
            const auto& a=u.terms[t];
            if (a.axis<2 && a.to>0 && a.to<2*h)
                matrix[1-a.axis][a.from][a.to-1]+=(a.axis ? h : -h)*a.weight*b[a.to-1];
        }
        for (int t=0;t<v.count;++t) {
            const auto& a=v.terms[t];
            if (a.axis<2)
                matrix[1-a.axis][a.from+1][a.to]+=(a.axis ? -j : j)*a.weight*b[a.from];
        }
        for (int axis=0;axis<3;++axis) for (int i=0;i<=2*h;++i) for (int k=0;k<=2*j;++k)
            if (matrix[axis][i][k]!=0.) terms[count++]={axis,i,k,matrix[axis][i][k]};
    }
};
inline const Lowering& lowering(int h) {
    static const Lowering maps[]={Lowering(2),Lowering(3),Lowering(4)};
    return maps[h-2];
}
inline double strength(int j,int h,int m) {
    double result=1.;
    for (int k=j+1;k<=h;++k) {
        const double ratio=double(m)/k;
        result/=std::sqrt(1.-ratio*ratio);
    }
    return result;
}

inline int first(int max_j, int J) { return max_j + J*(J-1)/2; }
// Resolve the transverse block without choosing a local frame. Reverse
// replays the short power sequence and returns the aggregate (p=0) seed.
// This uses no persistent per-edge storage or additional communication.
template<bool Reverse>
inline double azimuth_powers(int J,int stride,double c,const double* zi,const double* zj,
                             const double* y,double* features,double aggregate,
                             double* adj_i=nullptr,double* adj_j=nullptr,
                             const double* dy=nullptr,std::array<double,3>* gradient=nullptr){
 const auto& table=sus2_azimuth::table(J);
 const int n=2*J+1, coord[3]={3,1,2};
 const double norm=std::sqrt(4.*std::acos(-1.)/3.);
 const double axis[3]={norm*y[3],norm*y[1],norm*y[2]};
 double u[4][9]={},v[4][9]={};
 std::copy_n(zi,n,u[0]);
 std::copy_n(zj,n,v[0]);
 for(int p=1;p<J;++p){
  for(int t=0;t<table.count;++t){
   const auto& r=table.terms[t];
   const double a=axis[r.axis]*r.weight;
   u[p][r.to]+=a*u[p-1][r.from];
   v[p][r.to]+=a*v[p-1][r.from];
  }
 }
 if(!Reverse){
  double powers[4]={aggregate};
  for(int p=1;p<J;++p){
   double dot=0;
   for(int m=0;m<n;++m)dot+=u[p][m]*v[p][m];
   powers[p]=c*dot;
  }
  for(int m=0;m<J;++m){
   double value=0;
   for(int p=0;p<J;++p)value+=powers[p]*table.inverse[p][m];
   features[m*stride]=value;
  }
  return 0;
 }
 double seeds[4]={},du[4][9]={},dv[4][9]={},daxis[3]={};
 for(int p=0;p<J;++p)
  for(int m=0;m<J;++m)seeds[p]+=features[m*stride]*table.inverse[p][m];
 for(int p=J-1;p>=1;--p){
  for(int m=0;m<n;++m){
   du[p][m]+=c*seeds[p]*v[p][m];
   dv[p][m]+=c*seeds[p]*u[p][m];
  }
  for(int t=0;t<table.count;++t){
   const auto& r=table.terms[t];
   const double a=r.weight*du[p][r.to],b=r.weight*dv[p][r.to];
   du[p-1][r.from]+=axis[r.axis]*a;
   dv[p-1][r.from]+=axis[r.axis]*b;
   daxis[r.axis]+=a*u[p-1][r.from]+b*v[p-1][r.from];
  }
 }
 for(int m=0;m<n;++m){adj_i[m]+=du[0][m];adj_j[m]+=dv[0][m];}
 for(int d=0;d<3;++d)for(int q=0;q<3;++q)
  (*gradient)[q]+=norm*daxis[d]*dy[3*coord[d]+q];
 return seeds[0];
}


// Shared analytical edge response for the native and embedded evaluators.
// Endpoint z blocks are ordered by descending J, descending g, ascending m.
// A native model can supply its own 1/Y_J0(pole)^2 rounding convention.
struct Response {
 int dir_lmax_, gate_rank_;
 bool dir_transverse_, dir_azimuth_, dir_cross_, dir_joint_;
 std::size_t rows, width;
 const double* weights;
 const double* factors;
 double factor(int J) const {
  return factors ? factors[J] : 4.*std::acos(-1.)/(2*J+1);
 }
 int offset(int j,int g) const {
    const int a=dir_lmax_+1;
    return gate_rank_*(a*a-(j+1)*(j+1))+(gate_rank_-1-g)*(2*j+1);
 }
 // One Q_jm between two equal-degree tensors after lowering. The p=0
 // moment is the transverse dot; higher powers use the original resolver.
 template<bool Reverse>
 void transverse(int j,const double* u,const double* v,const double* y,double* q,
                 double* du,double* dv,const double* dy,std::array<double,3>* grad) const {
    const double c=factor(j);
    double a=0.,b=0.,pair=0.;
    for (int m=0;m<=2*j;++m) {
        a+=u[m]*y[j*j+m];
        b+=v[m]*y[j*j+m];
        pair+=u[m]*v[m];
    }
    if (!Reverse) {
        const double agg=c*pair-c*c*a*b;
        if (j==1) q[0]=agg;
        else azimuth_powers<false>(j,1,c,u,v,y,q,agg);
        return;
    }
    const double seed=c*(j==1 ? q[0] : azimuth_powers<true>(j,1,c,u,v,y,q,0.,du,dv,dy,grad));
    for (int m=0;m<=2*j;++m) {
        du[m]+=seed*(v[m]-c*y[j*j+m]*b);
        dv[m]+=seed*(u[m]-c*y[j*j+m]*a);
        const double w=-seed*c*(u[m]*b+v[m]*a);
        for (int d=0;d<3;++d) (*grad)[d]+=w*dy[3*(j*j+m)+d];
    }
 }
 // One descent h -> h-1 -> ... -> 1 serves every pair with upper
 // degree h. Apply the transpose maps in ascending order on the pullback.
 template<bool Reverse>
 void cross(const double* center,const double* source,const double* y,double* f,
            double* dc=nullptr,double* ds=nullptr,const double* dy=nullptr,
            std::array<double,3>* grad=nullptr) const {
    const double norm=std::sqrt(4.*std::acos(-1.)/3.);
    const int coord[3]={3,1,2};
    const double n[3]={norm*y[3],norm*y[1],norm*y[2]};
    double dn[3]={};
    for (int h=2;h<=dir_lmax_;++h) for (int g=0;g<gate_rank_;++g) {
        double u[5][9]={},v[5][9]={},du[5][9]={},dv[5][9]={};
        const int hi=offset(h,g);
        std::copy_n(center+hi,2*h+1,u[h]);
        std::copy_n(source+hi,2*h+1,v[h]);
        for (int j=h-1;j>=1;--j) {
            const auto& map=lowering(j+1);
            for (int t=0;t<map.count;++t) {
                const auto& r=map.terms[t];
                const double w=r.weight*n[r.axis];
                u[j][r.to]+=w*u[j+1][r.from];
                v[j][r.to]+=w*v[j+1][r.from];
            }
            const int lo=offset(j,g),start=first_cross(dir_lmax_,j,h)*gate_rank_+g;
            const double sign=(h-j)%2 ? -1. : 1.;
            double a[4]={},b[4]={};
            if (Reverse) for (int m=0;m<j;++m) {
                a[m]=.5*strength(j,h,m+1)*f[start+m*gate_rank_];
                b[m]=sign*a[m];
            }
            transverse<Reverse>(j,center+lo,v[j],y,a,Reverse ? dc+lo : nullptr,dv[j],dy,grad);
            transverse<Reverse>(j,u[j],source+lo,y,b,du[j],Reverse ? ds+lo : nullptr,dy,grad);
            if (!Reverse) for (int m=0;m<j;++m)
                f[start+m*gate_rank_]=.5*strength(j,h,m+1)*(a[m]+sign*b[m]);
        }
        if (!Reverse) continue;
        for (int j=1;j<h;++j) {
            const auto& map=lowering(j+1);
            for (int t=0;t<map.count;++t) {
                const auto& r=map.terms[t];
                const double a=r.weight*du[j][r.to],b=r.weight*dv[j][r.to];
                du[j+1][r.from]+=n[r.axis]*a;
                dv[j+1][r.from]+=n[r.axis]*b;
                dn[r.axis]+=a*u[j+1][r.from]+b*v[j+1][r.from];
            }
        }
        for (int m=0;m<=2*h;++m) {
            dc[hi+m]+=du[h][m];
            ds[hi+m]+=dv[h][m];
        }
    }
    if (Reverse) for (int a=0;a<3;++a) for (int d=0;d<3;++d)
        (*grad)[d]+=norm*dn[a]*dy[3*coord[a]+d];
 }
 // The joint workspace contains send, receive and the forward-pair
 // radial slope, each of length s*G. Save both axial values for reverse.
 void polar_forward(const double* center,const double* forward_self,const double* y,
                    double* features,double* pair) const {
    const int s=dir_lmax_,G=gate_rank_;
    double* recv=pair+s*G;
    std::copy_n(features,s*G,pair);
    for (int j=1;j<=s;++j) for (int g=0;g<G;++g) {
        double dot=0.;
        const int off=offset(j,g),idx=(j-1)*G+g;
        for (int m=0;m<=2*j;++m) dot+=center[off+m]*y[j*j+m];
        recv[idx]=factor(j)*dot-forward_self[idx];
    }
    for (int j=1;j<=s;++j) for (int h=j;h<=s;++h) for (int g=0;g<G;++g) {
        const int a=(j-1)*G+g,b=(h-1)*G+g;
        features[first_polar(s,j,h)*G+g]=.5*(pair[a]*recv[b]+pair[b]*recv[a]);
    }
 }
 double polar_reverse(const double* center,const double* y,const double* dy,
                      double* features,const double* pair,double* dc,std::array<double,3>& grad) const {
    const int s=dir_lmax_,G=gate_rank_;
    const double* recv=pair+s*G;
    const double* forward_dr=recv+s*G;
    double dr=0.;
    for (int g=0;g<G;++g) {
        double seed[4]={};
        for (int j=1;j<=s;++j) for (int h=j;h<=s;++h) {
            const int a=(j-1)*G+g,b=(h-1)*G+g;
            const double w=.5*features[first_polar(s,j,h)*G+g];
            features[a]+=w*recv[b];
            features[b]+=w*recv[a];
            seed[j-1]+=w*pair[b];
            seed[h-1]+=w*pair[a];
        }
        for (int j=1;j<=s;++j) {
            const int off=offset(j,g);
            const double w=seed[j-1]*factor(j);
            dr-=seed[j-1]*forward_dr[(j-1)*G+g];
            for (int m=0;m<=2*j;++m) {
                dc[off+m]+=w*y[j*j+m];
                for (int d=0;d<3;++d) grad[d]+=w*center[off+m]*dy[3*(j*j+m)+d];
            }
        }
    }
    return dr;
 }
 void forward(const double* center,const double* z,const double* self,const double* y,
              double* features,double* signal,const double* forward_self,double* polar) const {
 const int A=dir_lmax_+1;
 for(int J=1;J<=dir_lmax_;++J){
  const int n=2*J+1;
  const double scale=(J%2?-1.:1.)*(factor(J));
  for(int g=0;g<gate_rank_;++g){
   const int off=gate_rank_*(A*A-(J+1)*(J+1))+(gate_rank_-1-g)*n;
   double dot=0;
   for(int m=0;m<n;++m)dot+=z[off+m]*y[J*J+m];
   const int f=(J-1)*gate_rank_+g;
   features[f]=scale*dot-self[f];
   if(dir_transverse_){
    const double* zi=center+off;
    const double c=factor(J);
    double local=0,pair=0;
    for(int m=0;m<n;++m){
     local+=zi[m]*y[J*J+m];
     pair+=zi[m]*z[off+m];
    }
    const double aggregate=c*pair-c*c*local*dot;
    if(dir_azimuth_ && J>1){
     const int first=sus2_azimuth::first(dir_lmax_,J)*gate_rank_+g;
     azimuth_powers<false>(J,gate_rank_,c,zi,z+off,y,features+first,aggregate);
    }else features[dir_lmax_*gate_rank_+f]=aggregate;
   }
  }
 }
 if(dir_cross_)cross<false>(center,z,y,features);
 if(dir_joint_)polar_forward(center,forward_self,y,features,polar);
 const auto F=width;
 for(std::size_t a=0;a<rows;++a){
  double v=0;
  for(std::size_t f=0;f<F;++f)v+=weights[a*F+f]*features[f];
  signal[a]=v;
 }
}

 double reverse(const double* center,const double* z,const double* self_dr,
               const double* y,const double* dy,const double* seed_rows,double* features,
               double* center_adj,double* adj,std::array<double,3>& gradient,const double* polar) const {
 const auto F=width;
 std::fill_n(features,width,0.);
 for(std::size_t a=0;a<rows;++a)
  for(std::size_t f=0;f<F;++f)features[f]+=seed_rows[a]*weights[a*F+f];
 const int A=dir_lmax_+1;
 double dr=0;
 if(dir_cross_)cross<true>(center,z,y,features,center_adj,adj,dy,&gradient);
 if(dir_joint_)dr+=polar_reverse(center,y,dy,features,polar,center_adj,gradient);
 for(int J=1;J<=dir_lmax_;++J){
  const int n=2*J+1;
  const double scale=(J%2?-1.:1.)*(factor(J));
  for(int g=0;g<gate_rank_;++g){
   const int off=gate_rank_*(A*A-(J+1)*(J+1))+(gate_rank_-1-g)*n;
   const int f=(J-1)*gate_rank_+g;
   const double seed=scale*features[f];
   dr-=features[f]*self_dr[f];
   for(int m=0;m<n;++m){
    adj[off+m]+=seed*y[J*J+m];
    for(int q=0;q<3;++q)gradient[q]+=seed*z[off+m]*dy[3*(J*J+m)+q];
   }
   if(dir_transverse_){
    // Both endpoints can be images of one atom. Accumulate each seed,
    // including the local one, before the existing reverse halo exchange.
    const double* zi=center+off;
    double* local_adj=center_adj+off;
    const double c=factor(J);
    double seed0;
    if(dir_azimuth_ && J>1){
     const int first=sus2_azimuth::first(dir_lmax_,J)*gate_rank_+g;
     seed0=azimuth_powers<true>(J,gate_rank_,c,zi,z+off,y,features+first,
                                0.,local_adj,adj+off,dy,&gradient);
    }else seed0=features[dir_lmax_*gate_rank_+f];
    const double t=c*seed0;
    double local=0,remote=0;
    for(int m=0;m<n;++m){
     local+=zi[m]*y[J*J+m];
     remote+=z[off+m]*y[J*J+m];
    }
    for(int m=0;m<n;++m){
     local_adj[m]+=t*(z[off+m]-c*y[J*J+m]*remote);
     adj[off+m]+=t*(zi[m]-c*y[J*J+m]*local);
     const double angular=-t*c*(zi[m]*remote+z[off+m]*local);
     for(int q=0;q<3;++q)gradient[q]+=angular*dy[3*(J*J+m)+q];
    }
   }
  }
 }
 return dr;
 }
};
} // namespace sus2_azimuth
#endif
