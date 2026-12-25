// Compare batched Adaptive basis loads to independent per-channel table reads.
// Standalone, no LAMMPS or data dependencies. Both evaluators start cold.
#include "sus2_sl_model.h"
#include "sus2_sl_radial.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
using namespace LAMMPS_NS::SUS2SL;
namespace {
void check(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
void run(const std::string& map, bool split, bool asym, int R, int L, int K, int O) {
  const int C=3, F=L*K, P=C*C;
  const bool by_k=map=="K";
  const int shells=by_k?(split?2:1):L;
  const std::size_t width=std::size_t(2)*R*shells*O;
  Model m;
  m.species_count=C; m.lmax=L-1; m.kmax=K; m.radial_size=R; m.radial_funcs=F;
  m.min_dist=.5; m.max_dist=3.7; m.angular_max_dist=split?2.1:m.max_dist; m.scaling=.05;
  m.fields["scaling_map"]=map;
  m.fields["outer_k_rank"]=std::to_string(O);
  m.fields["outer_radial_mode"]="adaptive-coefficients";
  m.fields["radial_basis_type"]=asym?"RBChebyshev_sss_asym":"RBChebyshev_sss";
  m.radial_coeffs.assign(F*(R+C),.02);
  std::ostringstream sc;
  sc<<"{";
  for(int j=0;j<2*P*F;++j) {
    // At equal warps the asymmetric transform must still resolve each k.
    if(j)sc<<",";
    sc<<((j/P)%2?.97:1.31)+.07*(j%P)+(asym?0:.001*(j/(2*P)));
  }
  sc<<"}";
  m.fields["scal_coeffs"]=sc.str();
  const auto scale=m.numbers("scal_coeffs");
  Radial radial(m.text("radial_basis_type"),m.min_dist,m.max_dist,R,m.scaling,"legacy",5,m.angular_max_dist,K);
  radial.configure(RadialTableMode::Table,.004,32u<<20);
  radial.freeze(m,{2,0});
  auto references=[&](double r,int i,int j) {
    std::vector<double> v(width,55.);
    int end=r<m.angular_max_dist?shells:1;
    for(int l=0;l<end;++l)for(int k=0;k<O;++k){
      const int sb=map=="pair"?0:map=="L"?l:by_k?k:k*L+l;
      const int p=2*sb*P+i*C+j;
      const double *y,*dy;
      radial.eval_view(r,scale[p],scale[p+P],k,y,dy,true,l>0);
      auto a=v.begin()+2*R*(l*O+k);
      std::copy_n(y,R,a);std::copy_n(dy,R,a+R);
    }
    return v;
  };
  auto test=[&](double r,int i,int j){
    auto want=references(r,i,j);
    auto before=radial.stats();
    std::vector<double> record(width,55.);
    check(radial.eval_adaptive_tables(r,i,j,record.data(),width),"qualified basis table group missed");
    auto after=radial.stats();
    check(after.hits-before.hits==std::size_t((r<m.angular_max_dist?shells:1)*O),"hit count");
    check(after.tables==before.tables && after.bytes==before.bytes,"allocated knots during lookup");
    // Re-read the ordinary interface after binding. The scalar path must
    // still address the same knots, even when the physical stride changed.
    auto plain=references(r,i,j);
    for(std::size_t k=0;k<width;++k) {
      check(std::abs(record[k]-want[k])<5.e-13*(1+std::abs(want[k])),"basis or gradient mismatch");
      check(plain[k]==want[k],"ordinary lookup changed after binding");
    }
  };
  auto miss=[&](double r,int i,int j) {
    std::vector<double> buf(width,5.);
    const auto a=radial.stats();
    check(!radial.eval_adaptive_tables(r,i,j,buf.data(),width),"unexpected hit");
    const auto b=radial.stats();
    check(a.hits==b.hits && a.tables==b.tables && a.bytes==b.bytes,"lookup changed miss counters");
    check(std::all_of(buf.begin(),buf.end(),[](double v){return v==5.;}),"miss wrote data");
  };
  miss(.83,2,0);
  references(1.32,2,0);
  {
    std::vector<double> out(width,5.);
    check(!radial.eval_adaptive_tables(1.32,2,0,out.data(),width-1),"undersized output");
    check(std::all_of(out.begin(),out.end(),[](double x){return x==5.;}),"width failure wrote data");
  }
  for(double r:{2.43,2.1,std::nextafter(2.1,0.),.5,1.59233,std::nextafter(3.7,0.)}){
    test(r,2,0);test(r,0,2);
  }
  miss(.49,2,0);miss(3.7,0,2);miss(1.1,1,2);
  // A first-time frozen gate table retires existing generic knots.
  std::vector<double> vals,ders;
  check(radial.eval_frozen(1.4,2*C,true,vals,ders),"failed to create gate table");
  miss(1.4,2,0);
  test(1.4,2,0);
  radial.configure(RadialTableMode::Auto,.004,std::size_t(2)*R*810*sizeof(double));
  references(1.2,2,0);
  miss(1.2,2,0);
  check(radial.stats().memory_fallbacks>0,"missing memory fallback");
  radial.configure(RadialTableMode::Table,.003,32u<<20);
  radial.freeze(m,{0,1});
  miss(.85,2,0);
  test(.85,1,0);
  // Other ordered pairs can reuse the same knots when the fitted
  // warps match. The lookup is legal even after one pair packs them.
  std::string coeff=m.fields["scal_coeffs"];
  std::ostringstream repeated;
  repeated<<"{";
  for(int j=0;j<2*P*F;++j){
    if(j)repeated<<",";
    repeated<<scale[(j/P)*P+2];
  }
  repeated<<"}";
  m.fields["scal_coeffs"]=repeated.str();
  radial.freeze(m,{0,1,2});
  references(1.26,0,2);
  std::vector<double> left(width),right(width);
  check(radial.eval_adaptive_tables(1.26,0,2,left.data(),width),"binding first species pair");
  check(radial.eval_adaptive_tables(1.26,2,1,right.data(),width),"binding shared pair");
  check(left==right,"sharing changed ordered basis");
  m.fields["scal_coeffs"]=coeff;
  radial.configure(RadialTableMode::Direct);
  miss(1.1,1,0);
  // The small budget admits exactly one curve. Other keys either reuse
  // its knots or must keep the direct result. Test partially bound shells,
  // domains below the first knot, and a completely exhausted table.
  for(const double r:{.2743,1.23345,2.57123}){
    radial.configure(RadialTableMode::Direct);
    const auto direct=references(r,2,0);
    for(bool one:{false,true}){
      radial.configure(RadialTableMode::Table,.004,one?2*R*805*sizeof(double):1);
      radial.freeze(m,{0,2});
      if(r>=m.min_dist)check(!radial.adaptive_table_miss(r,2,0),"inferred a cold miss");
      auto old=radial.stats();
      const auto expected=references(r,2,0);
      auto base=radial.stats();
      check(!base.invalid_fallbacks,"capacity test rejected its grid");
      const bool needs=base.direct_fallbacks!=old.direct_fallbacks;
      if(needs)miss(r,2,0);
      else test(r,2,0);
      if(radial.adaptive_table_miss(r,2,0)!=needs){
        std::cerr<<map<<" split="<<split<<" asym="<<asym<<" R="<<R
                 <<" distance="<<r<<" one="<<one<<" required="<<needs
                 <<" tables="<<base.tables<<" hits="<<base.hits<<" domain="<<base.domain_fallbacks
                 <<" memory="<<base.memory_fallbacks<<" invalid="<<base.invalid_fallbacks<<'\n';
        throw std::runtime_error("wrong set of analytical lanes");
      }
      auto v=direct;
      const auto before=radial.stats();
      check(radial.eval_adaptive_tables(r,2,0,v.data(),width,needs),"partial lookup failed");
      const auto after=radial.stats();
      check(after.tables==before.tables && after.bytes==before.bytes,"rebound a curve");
      check(after.hits-before.hits==base.hits-old.hits &&
            after.direct_fallbacks-before.direct_fallbacks==base.direct_fallbacks-old.direct_fallbacks &&
            after.memory_fallbacks-before.memory_fallbacks==base.memory_fallbacks-old.memory_fallbacks &&
            after.domain_fallbacks-before.domain_fallbacks==base.domain_fallbacks-old.domain_fallbacks,
            "analytical fallback counters changed");
      for(std::size_t j=0;j<width;++j)
        check(std::abs(v[j]-expected[j])<5.e-13*(1+std::abs(expected[j])),"partial values or slopes");
    }
  }
  // A failed grid validation must not be mistaken for an out-of-memory
  // cache miss. The usual scalar fallback remains responsible for it.
  radial.configure(RadialTableMode::Table,.5,32u<<20);
  radial.freeze(m,{0,2});
  references(1.23345,2,0);
  if(radial.stats().invalid_fallbacks){
    miss(1.23345,2,0);
    check(!radial.adaptive_table_miss(1.23345,2,0),"invalid table was eligible for batching");
  }
}
}
int main(){
  int count=0;
  for(const auto* s:{"pair","L","K","LK"})for(bool split:{false,true})for(bool asym:{false,true}) {
    run(s,split,asym,5,2,3,2);
    run(s,split,asym,8,5,8,8);
    run(s,split,asym,10,4,6,5);
    run(s,split,asym,6,3,3,3);
    count+=4;
  }
  std::cout<<"qualified Adaptive basis loads: "<<count<<" cases\n";
}
