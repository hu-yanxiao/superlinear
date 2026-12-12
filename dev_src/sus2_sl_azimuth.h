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
inline int blocks(int J) { return J + J*(J+1)/2; }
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
 bool dir_transverse_, dir_azimuth_;
 std::size_t rows, width;
 const double* weights;
 const double* factors;
 double factor(int J) const {
  return factors ? factors[J] : 4.*std::acos(-1.)/(2*J+1);
 }
 void forward(const double* center,const double* z,const double* self,const double* y,
              double* features,double* signal) const {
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
 const auto F=width;
 for(std::size_t a=0;a<rows;++a){
  double v=0;
  for(std::size_t f=0;f<F;++f)v+=weights[a*F+f]*features[f];
  signal[a]=v;
 }
}

 double reverse(const double* center,const double* z,const double* self_dr,
               const double* y,const double* dy,const double* seed_rows,double* features,
               double* center_adj,double* adj,std::array<double,3>& gradient) const {
 const auto F=width;
 std::fill_n(features,width,0.);
 for(std::size_t a=0;a<rows;++a)
  for(std::size_t f=0;f<F;++f)features[f]+=seed_rows[a]*weights[a*F+f];
 const int A=dir_lmax_+1;
 double dr=0;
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
