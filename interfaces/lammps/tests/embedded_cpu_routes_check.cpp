// Compare scalar and selected execution on the same directed edge lists.
// This synthetic kernel check complements actual distributed LAMMPS tests.
// See README.superlinear-embedded-cpu.md for build and launch instructions.
#include "sus2_sl_kernel.h"
#include "sus2_sl_lane_warp.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace LAMMPS_NS::SUS2SL;

namespace {
constexpr std::size_t MiB = 1024 * 1024;
void check_warp() {
  constexpr double tiny=1.e-13;
  const double cases[][8]={
    {0.,tiny,-tiny,.125,-.25,.375,-.375,std::nextafter(.5,0.)},
    {-.5,.5,-2.,3.,-9.,22.,-1.e5,1.e5},
    {-.5,std::nextafter(-.5,0.),.5,std::nextafter(.5,1.),tiny,-tiny,-1.e4,1.e4}
  };
  for(int K:{1,3,8,13,50})for(int k=0;k<K;++k){
    const double eta=sus2_sl_warp::channel_eta(k,K);
    for(const auto& z:cases) {
      double x[8],y[8],dx[8];
      for(int p=0;p<8;++p){x[p]=y[p]=z[p];dx[p]=.25*(p-3);}
      lane_warp::apply<true>(x,dx,eta);
      lane_warp::apply<false>(y,nullptr,eta);
      for(int p=0;p<8;++p){
        const auto ref=sus2_sl_warp::evaluate<1>(z[p],eta);
        const double diff=std::abs(x[p]-ref.x)+std::abs(y[p]-ref.x)
                         +std::abs(dx[p]-.25*(p-3)*ref.first);
        if(!(diff<4.e-14))throw std::runtime_error("Asymmetric warp or slope mismatch");
      }
    }
  }
}

struct Frame {
  int n;
  std::vector<int> types;
  std::vector<Edge> edges;
};

// Alternate a sparse and a dense list on one live kernel. The last slot
// represents a remote atom, with no local reverse edge of the same type.
Frame frame(const Model& m, int n, int neighbors, bool unsorted, double spacing) {
  Frame f{n,std::vector<int>(n+1,0),{}};
  f.types[n]=m.species_count-1;
  const double hi=m.angular_max_dist, lo=m.min_dist;
  const double step=(hi-lo)/std::max(1.,std::ceil((hi-lo)/spacing));
  for(int i=0;i<n;++i) {
    for(int k=0;k<neighbors;++k) {
      const int j=(i+1+k)%n;
      const double x=.82*hi;
      if(k==0) {
        f.edges.push_back({i,n,{0.,0.,x}});
      } else if(k==1) {
        f.edges.push_back({i,i,{0.,-x,0.}});
      } else if(k==2){
        f.edges.push_back({i,i,{0., x,0.}});
      } else if(k%5==0){
        const double knot=std::min(.94*hi,std::max(.62*hi,lo+32.*(1+i%9)*step));
        f.edges.push_back({i,n,{std::nextafter(knot,0.),0.,0.}});
      } else if(k%7==0){
        const double r=(hi+m.max_dist)*.5;
        f.edges.push_back({i,j,{0.,r,0.}});
      } else {
        // Exact opposite displacements and repeated neighbors must not be
        // merged by atom id. Include non-axial edges to exercise torques.
        const double sign=j>i?1.:-1.;
        f.edges.push_back({i,j,{sign*.48*hi,sign*.37*hi,sign*.61*hi}});
      }
    }
  }
  if(unsorted)std::reverse(f.edges.begin(),f.edges.end());
  return f;
}

void route(bool fast, const char* capacity) {
  setenv("SUS2_SL_CPU_FAST",fast?"1":"0",1);
  setenv("SUS2_SL_STEP_RADIAL_CACHE_MB",capacity,1);
  if(fast)unsetenv("SUS2_SL_STEP_RADIAL_CACHE");
  else setenv("SUS2_SL_STEP_RADIAL_CACHE","0",1);
}

std::vector<double> evaluate(Kernel& k,const Frame& f) {
  k.begin(f.n,f.n+1,f.types,f.edges);
  std::vector<double> buffer(k.communication_width());
  for(std::size_t i=0;i<buffer.size();++i)buffer[i]=.002*double(1+i%19);
  if(!buffer.empty())k.unpack_forward(f.n,buffer.data());
  k.outer();
  if(!buffer.empty())k.pack_reverse(f.n,buffer.data());
  const auto& r=k.finish();
  buffer.push_back(r.energy);
  buffer.insert(buffer.end(),r.site_energy.begin(),r.site_energy.begin()+f.n);
  for(const auto& a:r.force)buffer.insert(buffer.end(),a.begin(),a.end());
  buffer.insert(buffer.end(),r.virial.begin(),r.virial.end());
  return buffer;
}

void check(const Model& m,const char* capacity,bool table,bool blocks,bool shared=false) {
  const double spacing=.00355;
  const auto mode=table?RadialTableMode::Table:RadialTableMode::Direct;
  const auto configure=[&](Kernel& k){
    k.configure_species(m.species_count==1?std::vector<int>{0}:std::vector<int>{0,m.species_count-1});
    k.configure_radial(mode,spacing,shared?128*MiB:MiB);
    if(shared && k.uses_blocked_kernel()) {
      // Touch both shared and on-demand rows on one kernel. Under MPI,
      // the pair style calls this routine on the node-local communicator.
      std::vector<unsigned char> pairs(std::size_t(m.species_count)*m.species_count);
      pairs[0]=1;
      pairs[m.species_count-1]=1;
      k.prepare_shared_tables(pairs);
    }
    if(blocks)k.enable_radial_blocks();
  };
  route(false,capacity);
  Kernel reference(m);
  configure(reference);
  route(true,capacity);
  Kernel candidate(m);
  configure(candidate);
  double peak=0.;
  // Force switches between a partial cache, an eight-center window and
  // a full cache. Include empty centers and a final incomplete batch.
  const bool adaptive=m.text("outer_radial_mode")=="adaptive-coefficients";
  const bool window=shared || (std::string(capacity)=="1" && (adaptive ||
      (m.text("outer_radial_mode")=="effect-mix-basis" &&
       !m.integer("directional_gate_l_max"))));
  // Large full-cache models can still recycle their outer working set.
  // Cover paired and unpaired images at a scale that triggers streaming.
  const bool stream=std::string(capacity)=="128" && !blocks && !shared &&
      m.lmax>=3 && m.integer("outer_k_rank")>=8 &&
      (m.text("outer_radial_mode")=="adaptive-mix-basis" || m.integer("directional_gate_l_max"));
  for(int i=0;i<(stream?9:(window?8:5));++i) {
    const int n=i==2?7:(i==5?73:(i==6?31:32));
    auto f=frame(m,n,i==5?49:(i==6?11:(i%2?2:n+3)),i==4,spacing);
    if(i==3 && !table && m.directional_channels_cross()) {
      // Reuse a live bank for a 128-row projection and a one-edge tail.
      // The last active row can drop to monopole only on a split cutoff.
      f=frame(m,43,3,false,spacing);
      const double rc=m.angular_max_dist;
      f.edges[126].d={0.,0.,std::nextafter(rc,0.)};
      f.edges[127]={42,f.n,{0.,m.max_dist,0.}};
      f.edges[128]={42,f.n,{.5*(rc+m.max_dist),0.,0.}};
      if(rc==m.max_dist)f.edges[128].d={.57*rc,-.32*rc,.49*rc};
    }
    if(i==5) {
      f.edges.erase(std::remove_if(f.edges.begin(),f.edges.end(),
          [](const Edge& e){return e.i%13==4 || (e.i%5==3 && e.j%4);}),f.edges.end());
    }
    if(shared && (i==1 || i==3 || i==6)) {
      // Full and partial packets for both prepared and local species.
      // The receiver and its periodic images may repeat in one packet.
      f=frame(m,35,i==1?8:(i==3?21:74),false,spacing);
      for(std::size_t j=0;j<f.edges.size();++j) {
        auto& e=f.edges[j];
        const double theta=(j%113)*.381;
        const double len=m.min_dist+(m.max_dist-m.min_dist)*(.69+.012*(j%21));
        const double z=(int(j%17)-8)*.105;
        const double xy=std::sqrt(1.-z*z);
        e.d={{len*xy*std::cos(theta),len*xy*std::sin(theta),len*z}};
      }
      if(i==3)for(int a=0;a<35;++a)if(a%7==1)f.types[a]=m.species_count-1;
    }
    if(adaptive && i==6) {
      // Partial row, empty receivers and a reverse-free tail. Extra images
      // force reuse of slots after the bounded, prefilled gate prefix.
      f=frame(m,75,25,false,spacing);
      f.edges.erase(std::remove_if(f.edges.begin(),f.edges.end(),
          [](const Edge& e){return e.i<2 || e.i>71 || e.i%8==5;}),f.edges.end());
    }
    if(i==7)f.edges.clear();
    if(i==8)f=frame(m,86,68,false,spacing);
    route(false,capacity);
    auto a=evaluate(reference,f);
    route(true,capacity);
    auto b=evaluate(candidate,f);
    if(a.size()!=b.size())throw std::runtime_error("Communication or result shape changed");
    for(std::size_t j=0;j<a.size();++j) {
      const double error=std::abs(a[j]-b[j])/(1.+std::abs(a[j]));
      if(!std::isfinite(error) || error>1.e-9) {
        std::cerr<<"frame="<<i<<" component="<<j<<" reference="<<a[j]
                 <<" actual="<<b[j]<<" scaled error="<<error<<"\n";
        throw std::runtime_error("Route mismatch");
      }
      peak=std::max(peak,error);
    }
    if(table && (adaptive || m.integer("directional_gate_l_max"))) {
      const auto ref=reference.radial_stats(),cur=candidate.radial_stats();
      if(ref.bytes!=cur.bytes || ref.tables!=cur.tables)
        throw std::runtime_error("Batching changed table admission");
    }
  }
  std::cout<<"PASS step_mb="<<capacity<<" table="<<table<<" blocks="<<blocks<<" shared="<<shared
           <<" peak_scaled="<<peak<<"\n";
}
// The optimized path may only claim existing domain or capacity misses.
// Reconfigure one live kernel between budgets, then compare every table
// counter as well as the packed MPI data, local energies and total virial.
void check_mix_misses(const Model& m) {
  if(m.text("outer_radial_mode")!="adaptive-mix-basis" &&
     !(m.text("outer_radial_mode")=="effect-mix-basis" && m.integer("directional_gate_l_max")))return;
  const auto previous=std::getenv("SUS2_SL_MIX_MISSES");
  const bool was_set=previous!=nullptr;
  const std::string saved=was_set?previous:"";
  route(true,"1");
  Kernel ref(m),candidate(m);
  const double spacing=.0025;
  double peak=0.;
  std::size_t memory=0,domain=0,hits=0;
  for(std::size_t budget:{MiB,MiB/16,MiB*4}){
    setenv("SUS2_SL_MIX_MISSES","0",1);
    ref.configure_radial(RadialTableMode::Table,spacing,budget);
    setenv("SUS2_SL_MIX_MISSES","1",1);
    candidate.configure_radial(RadialTableMode::Table,spacing,budget);
    for(int rep=0;rep<4;++rep){
      auto f=frame(m,rep==2?9:37,rep==0?15:(rep==2?3:29),rep==3,spacing);
      for(int i=1;i<f.n;i+=3)f.types[i]=m.species_count-1;
      if(m.min_dist>0.1)for(std::size_t i=0;i<f.edges.size();i+=17)
        f.edges[i].d={{.96*m.min_dist,0.,0.}};
      auto a=evaluate(ref,f),b=evaluate(candidate,f);
      if(a.size()!=b.size())throw std::runtime_error("Mixed radial communication changed");
      for(std::size_t j=0;j<a.size();++j){
        const double e=std::abs(a[j]-b[j])/(1.+std::abs(a[j]));
        if(!std::isfinite(e) || e>1.e-9)
          throw std::runtime_error("Packed mix analytical recovery mismatch");
        peak=std::max(peak,e);
      }
      const auto x=ref.radial_stats(),y=candidate.radial_stats();
      if(x.bytes!=y.bytes || x.tables!=y.tables || x.hits!=y.hits ||
         x.direct_fallbacks!=y.direct_fallbacks || x.memory_fallbacks!=y.memory_fallbacks ||
         x.domain_fallbacks!=y.domain_fallbacks || x.invalid_fallbacks!=y.invalid_fallbacks)
        throw std::runtime_error("Packed mix recovery changed a radial table counter");
    }
    const auto stats=ref.radial_stats();
    memory+=stats.memory_fallbacks;
    domain+=stats.domain_fallbacks;
    hits+=stats.hits;
  }
  if(was_set)setenv("SUS2_SL_MIX_MISSES",saved.c_str(),1);
  else unsetenv("SUS2_SL_MIX_MISSES");
  std::cout<<"MIX_RECOVERY hits="<<hits<<" memory="<<memory<<" domain="<<domain
           <<" peak_scaled="<<peak<<"\n";
}
} // namespace

int main(int argc,char** argv) try {
  if(argc<2)throw std::runtime_error("Usage: cpu-routes MODEL [MODEL ...]");
  check_warp();
  for(int i=1;i<argc;++i) {
    Model m;m.load(argv[i]);m.validate();
    if(m.text("outer_radial_mode")=="adaptive-coefficients"){
      Model invalid=m;
      invalid.fields["outer_k_rank"]=std::to_string(static_cast<long long>(m.kmax)+1);
      bool rejected=false;
      try{invalid.validate();}
      catch(const std::runtime_error& ex){
        rejected=std::string(ex.what()).find("require O <= raw K")!=std::string::npos;
      }
      if(!rejected)throw std::runtime_error("invalid ordinary Adaptive model width not rejected");
    }
    std::cout<<"Testing "<<argv[i]<<"\n";
    check_mix_misses(m);
    for(const char* size:{"0","1","128"}){
      check(m,size,false,false);
      check(m,size,true,false);
      if(m.integer("directional_gate_l_max"))check(m,size,true,true);
      if(std::string(size)!="0" && m.text("outer_radial_mode")=="effect-mix-basis" &&
         !m.integer("directional_gate_l_max") && m.angular_max_dist==m.max_dist &&
         m.integer("outer_k_rank")>=4)check(m,size,true,false,true);
    }
  }
  return 0;
} catch(const std::exception& e) {
  std::cerr<<"CPU route regression: "<<e.what()<<"\n";
  return 1;
}
