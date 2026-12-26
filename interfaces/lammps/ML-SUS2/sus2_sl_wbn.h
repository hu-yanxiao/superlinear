// Standalone on-site bilinear update for Effect. Communication and radial
// kernels always see the O physical channels, including for WBN-Cross.
#ifndef LMP_SUS2_SL_WBN_H
#define LMP_SUS2_SL_WBN_H
#include "sus2_sl_model.h"
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
#include "sus2_sl_dense.h"
#endif
#include <algorithm>
#include <cmath>
#include <climits>
#include <complex>
#include <stdexcept>
namespace LAMMPS_NS { namespace SUS2SL {
namespace wbn_detail {
// Same real basis, phase and numerical CG convention as dev_src/mtpr.cpp.
// Construct the sparse angular table once at pair_coeff, never per site.
inline double GateUpgradeFact(int n)
{
	if (n < 0)
		return 0.0;
	double value = 1.0;
	for (int i = 2; i <= n; ++i)
		value *= static_cast<double>(i);
	return value;
}

inline bool GateUpgradeTriangle(int l1, int l2, int l3)
{
	return std::abs(l1 - l2) <= l3 && l3 <= l1 + l2;
}

inline double GateUpgradeClebschGordan(int j1, int m1, int j2, int m2, int j, int m)
{
	if (m != m1 + m2)
		return 0.0;
	if (!GateUpgradeTriangle(j1, j2, j))
		return 0.0;
	if (std::abs(m1) > j1 || std::abs(m2) > j2 || std::abs(m) > j)
		return 0.0;

	const double pref1 = std::sqrt((2.0 * j + 1.0)
		* GateUpgradeFact(j1 + j2 - j)
		* GateUpgradeFact(j1 - j2 + j)
		* GateUpgradeFact(-j1 + j2 + j)
		/ GateUpgradeFact(j1 + j2 + j + 1));
	const double pref2 = std::sqrt(GateUpgradeFact(j1 + m1)
		* GateUpgradeFact(j1 - m1)
		* GateUpgradeFact(j2 + m2)
		* GateUpgradeFact(j2 - m2)
		* GateUpgradeFact(j + m)
		* GateUpgradeFact(j - m));

	double sum = 0.0;
	for (int k = 0; k <= 64; ++k) {
		const int a = j1 + j2 - j - k;
		const int b = j1 - m1 - k;
		const int c = j2 + m2 - k;
		const int d = j - j2 + m1 + k;
		const int e = j - j1 - m2 + k;
		if (a < 0 || b < 0 || c < 0 || d < 0 || e < 0)
			continue;
		const double term = ((k % 2) ? -1.0 : 1.0)
			/ (GateUpgradeFact(k) * GateUpgradeFact(a)
			   * GateUpgradeFact(b) * GateUpgradeFact(c)
			   * GateUpgradeFact(d) * GateUpgradeFact(e));
		sum += term;
	}
	return pref1 * pref2 * sum;
}

inline double GateUpgradeParitySign(int m)
{
	return (std::abs(m) % 2) == 0 ? 1.0 : -1.0;
}

inline std::complex<double> GateUpgradeRealFromComplexCoeff(int real_m, int complex_m)
{
	const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
	if (real_m == 0)
		return complex_m == 0 ? std::complex<double>(1.0, 0.0)
		                      : std::complex<double>(0.0, 0.0);
	const int a = std::abs(real_m);
	if (std::abs(complex_m) != a)
		return std::complex<double>(0.0, 0.0);
	if (real_m > 0) {
		if (complex_m == a)
			return inv_sqrt2 * GateUpgradeParitySign(a);
		return inv_sqrt2;
	}
	if (complex_m == a)
		return std::complex<double>(0.0, -inv_sqrt2 * GateUpgradeParitySign(a));
	return std::complex<double>(0.0, inv_sqrt2);
}

inline std::complex<double> GateUpgradeRealCouplingPhase(int l1, int l2, int L)
{
	switch ((l1 + l2 - L) & 3) {
	case 0:
		return std::complex<double>(1.0, 0.0);
	case 1:
		return std::complex<double>(0.0, 1.0);
	case 2:
		return std::complex<double>(-1.0, 0.0);
	default:
		return std::complex<double>(0.0, -1.0);
	}
}

inline double GateUpgradeRealCGCoeff(int l1, int rm1, int l2, int rm2, int L, int rM)
{
	std::complex<double> sum(0.0, 0.0);
	for (int M = -L; M <= L; ++M) {
		const std::complex<double> out_u =
			std::conj(GateUpgradeRealFromComplexCoeff(rM, M));
		if (std::abs(out_u) == 0.0)
			continue;
		for (int m1 = -l1; m1 <= l1; ++m1) {
			const std::complex<double> in1 =
				GateUpgradeRealFromComplexCoeff(rm1, m1);
			if (std::abs(in1) == 0.0)
				continue;
			for (int m2 = -l2; m2 <= l2; ++m2) {
				const std::complex<double> in2 =
					GateUpgradeRealFromComplexCoeff(rm2, m2);
				if (std::abs(in2) == 0.0)
					continue;
				const double cg =
					GateUpgradeClebschGordan(l1, m1, l2, m2, L, M);
				if (std::abs(cg) < 1.0e-14)
					continue;
				sum += out_u * cg * in1 * in2;
			}
		}
	}
	sum *= GateUpgradeRealCouplingPhase(l1, l2, L);
	if (std::abs(sum.imag()) > 1.0e-10)
		throw std::runtime_error("Non-real WBN CG coefficient");
	return sum.real();
}
}

class SiteBilinear {
  struct Term { int a,b,m; double c; };
  struct Pair { int a,b; std::size_t weight; };
  struct Block { int d; std::vector<Term> terms; std::vector<Pair> pairs; };
  int O,L,N;
  bool cross;
  std::vector<Block> blocks;
  std::vector<double> weights;
  // Input and output offsets for each (l,o), measured from outer_begin.
  std::vector<int> physical,graph;
  int id(int l,int o) const {return l*l*O+o*(2*l+1);}
 public:
  struct Scratch {
    std::vector<double> u,du,b;
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
    std::vector<double> z,dz,db;
#endif
    double inv[5];
    void resize(int n) {u.resize(n);du.resize(n);b.resize(n);}
  };
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
 private:
#include "site_third.inc"
 public:
#endif
  std::vector<Scratch> work;
  void reserve(int count) {
    while(int(work.size())<count){
      work.emplace_back();auto& s=work.back();s.resize(N);
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
      if(!third_.empty()){s.z.resize(N);s.dz.resize(N);s.db.resize(N);}
#endif
    }
  }
  explicit SiteBilinear(const Model& model)
    : O(model.integer("outer_k_rank",1)), L(model.lmax+1), N(L*L*O),
      cross(model.wbn_cross()), weights(model.numbers("sl_attention_weights")) {
    std::vector<double> paths(L);
    std::size_t offset=0;
    for(int j=0;j<L;++j) {
      for(int a=0;a<O;++a){
        const int src=O*(L*L-(j+1)*(j+1))+(O-1-a)*(2*j+1);
        physical.push_back(src);
        graph.push_back(cross?2*src+(2*j+1):src);
      }
      for(int h=0;h<=j;++h)for(int d=j-h;d<L && d<=j+h;d+=2){
        Block block{d,{},{}};
        for(int a=-j;a<=j;++a)for(int b=-h;b<=h;++b)for(int m=-d;m<=d;++m){
          if(std::abs(m)!=std::abs(a+b) && std::abs(m)!=std::abs(a-b))continue;
          double c=wbn_detail::GateUpgradeRealCGCoeff(j,a,h,b,d,m);
          if(c!=0.)block.terms.push_back({a+j,b+h,m+d,c});
        }
        for(int a=0;a<O;++a)for(int b=0;b<(j==h?a+1:O);++b){
          block.pairs.push_back({id(j,a),id(h,b),offset});
          offset+=O;
        }
        paths[d]+=block.pairs.size();
        blocks.push_back(std::move(block));
      }
    }
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
    const auto layout=model.effect_layout();
    // The optional two-end transport precedes the site weights.
    if(layout.turn_size){
      if(layout.turn_size>int(weights.size()))throw std::runtime_error("short SO(2) array");
      weights.erase(weights.begin(),weights.begin()+layout.turn_size);
    }
    if(layout.trilinear)initialize_third(offset,layout.trilinear_cross);
#endif
    if(offset!=weights.size())throw std::runtime_error("WBN coefficient count mismatch");
    for(const auto& block:blocks){
      const double scale=1./std::sqrt(paths[block.d]);
      for(const auto& p:block.pairs)for(int o=0;o<O;++o)weights[p.weight+o]*=scale;
    }
    reserve(1);
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
    configure_batch();
#endif
  }

  void snapshot(double* x,Scratch& s) const {
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
    if(!third_.empty())std::copy_n(x,N,s.z.data());
#endif
    // Snapshot all physical channels before expanding the graph in place.
    for(int l=0;l<L;++l){
      double sum=.25;
      const double k=1./(O*(2*l+1));
      for(int o=0;o<O;++o)for(int m=0;m<=2*l;++m){
        const double z=x[physical[l*O+o]+m];
        s.u[id(l,o)+m]=z;
        sum+=k*z*z;
      }
      s.inv[l]=1./std::sqrt(sum);
    }
    if(cross)for(int l=0;l<L;++l)for(int o=0;o<O;++o)
      std::copy_n(s.u.data()+id(l,o),2*l+1,x+graph[l*O+o]);
    for(int l=0;l<L;++l)for(int k=l*l*O;k<(l+1)*(l+1)*O;++k)s.u[k]*=s.inv[l];
  }
  void add_residual(double* x,Scratch& s) const {
    for(int l=0;l<L;++l)for(int o=0;o<O;++o)for(int m=0;m<=2*l;++m){
      const int q=graph[l*O+o]+m;
      const double b=s.b[(l*l+m)*O+o];
      if(cross)x[q-(2*l+1)]=b;
      else x[q]+=b;
    }
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
    if(!third_.empty())apply_third<false>(x,s);
#endif
  }

  void forward(double* x,Scratch& s) const {
    snapshot(x,s);
    // Component-major scratch keeps channels contiguous for vector FMA.
    std::fill(s.b.begin(),s.b.end(),0.);
    for(const auto& block:blocks)for(const auto& p:block.pairs){
      double z[9]={};
      for(const auto& t:block.terms)z[t.m]+=t.c*s.u[p.a+t.a]*s.u[p.b+t.b];
      for(int m=0;m<=2*block.d;++m){
        double* out=s.b.data()+(block.d*block.d+m)*O;
        const double* w=weights.data()+p.weight;
        for(int o=0;o<O;++o)out[o]+=w[o]*z[m];
      }
    }
    add_residual(x,s);
  }
  void gather_seed(double* dx,Scratch& s) const {
    auto* db0=s.b.data();
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
    if(!third_.empty())db0=s.db.data();
#endif
    for(int l=0;l<L;++l)for(int o=0;o<O;++o)for(int m=0;m<=2*l;++m)
      db0[(l*l+m)*O+o]=dx[graph[l*O+o]+m-(cross?2*l+1:0)];
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
    if(!third_.empty())apply_third<true>(dx,s);
#endif
  }
  void scatter_seed(double* dx,Scratch& s) const {
    // Save every direct Z seed before overwriting the compact physical span.
    for(int l=0;l<L;++l)for(int o=0;o<O;++o)
      std::copy_n(dx+graph[l*O+o],2*l+1,s.b.data()+id(l,o));
    for(int l=0;l<L;++l){
      double dot=0.;
      for(int k=l*l*O;k<(l+1)*(l+1)*O;++k)dot+=s.u[k]*s.du[k];
      dot/=O*(2*l+1);
      for(int o=0;o<O;++o)for(int m=0;m<=2*l;++m){
        const int k=id(l,o)+m;
        dx[physical[l*O+o]+m]=s.b[k]+s.inv[l]*(s.du[k]-dot*s.u[k]);
      }
    }
  }
  void reverse(double* dx,Scratch& s) const {
    gather_seed(dx,s);
    std::fill(s.du.begin(),s.du.end(),0.);
    for(const auto& block:blocks)for(const auto& p:block.pairs){
      double dz[9]={};
      for(int m=0;m<=2*block.d;++m){
        const double* db=s.b.data()+(block.d*block.d+m)*O;
        const double* w=weights.data()+p.weight;
        for(int o=0;o<O;++o)dz[m]+=w[o]*db[o];
      }
      for(const auto& t:block.terms){
        const double v=t.c*dz[t.m];
        s.du[p.a+t.a]+=v*s.u[p.b+t.b];
        s.du[p.b+t.b]+=v*s.u[p.a+t.a];
      }
    }
    scatter_seed(dx,s);
  }
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
#include "site_batch.inc"
#endif
  // Device CSR rows are indexed by m then channel. A forward term shares
  // its input pair across O coefficient columns. Two transposed terms route
  // the two legs back to their own inputs, including a == b.
  template<class Row,class TermType>
  void pack(std::vector<Row>& rows,std::vector<TermType>& terms,std::vector<int>& offset,
            std::vector<double>& w) const {
    rows.resize(N);
    std::vector<int> to_device(N);
    for(int l=0;l<L;++l)for(int o=0;o<O;++o)for(int m=0;m<=2*l;++m){
      const int k=(l*l+m)*O+o;
      to_device[id(l,o)+m]=k;
      const int z=graph[l*O+o]+m;
      rows[k]={physical[l*O+o]+m,z,z-(cross?2*l+1:0),l};
    }
    std::vector<std::vector<TermType>> table(L*L+N);
    for(const auto& block:blocks)for(const auto& p:block.pairs)for(const auto& t:block.terms){
      const int a=to_device[p.a+t.a],b=to_device[p.b+t.b],m=block.d*block.d+t.m;
      if(p.weight>std::size_t(INT_MAX-O))throw std::overflow_error("CUDA WBN coefficient index");
      table[m].push_back({a,b,int(p.weight),t.c});
      table[L*L+a].push_back({b,m*O,int(p.weight),t.c});
      table[L*L+b].push_back({a,m*O,int(p.weight),t.c});
    }
    offset.push_back(0);
    for(const auto& r:table){
      if(terms.size()+r.size()>std::size_t(INT_MAX))throw std::overflow_error("CUDA WBN term count");
      terms.insert(terms.end(),r.begin(),r.end());
      offset.push_back(int(terms.size()));
    }
    w=weights;
  }
  std::size_t bytes() const {
    std::size_t n=sizeof(*this)+weights.capacity()*sizeof(double)+
      (physical.capacity()+graph.capacity())*sizeof(int)+blocks.capacity()*sizeof(Block);
    for(const auto& b:blocks)n+=b.terms.capacity()*sizeof(Term)+b.pairs.capacity()*sizeof(Pair);
    for(const auto& s:work)n+=sizeof(s)+(s.u.capacity()+s.du.capacity()+s.b.capacity())*sizeof(double);
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
    n+=batch_bytes();
    n+=third_.capacity()*sizeof(ThirdPath);
    for(const auto& p:third_)n+=p.terms.capacity()*sizeof(Term);
    for(const auto& s:work)n+=(s.z.capacity()+s.dz.capacity()+s.db.capacity())*sizeof(double);
#endif
    return n;
  }
};
}}
#endif
