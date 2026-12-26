#include "sus2_sl_model.h"
#include "sus2_sl_zbl.h"
#include <cctype>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <set>
#include <stdexcept>
namespace LAMMPS_NS { namespace SUS2SL {
namespace {
std::string trim(const std::string &s) {
  const auto a=s.find_first_not_of(" \t\r\n");
  return a==std::string::npos ? "" : s.substr(a,s.find_last_not_of(" \t\r\n")-a+1);
}
void require(bool ok,const std::string &why) {
  if (!ok) throw std::runtime_error("SUS2 superlinear model: "+why);
}
// All inference kernels use int for their local flattened offsets. Check the
// mathematical extent before evaluating an int multiplication or allocating
// default coefficient arrays. Division avoids overflowing even size_t/uint64.
int index_product(const std::string &name,std::initializer_list<long long> dimensions) {
  const long long limit=std::numeric_limits<int>::max();
  long long result=1;
  for(long long n:dimensions) {
    require(n>=0,"negative index dimension in "+name);
    require(n==0 || result<=limit/n,"int index capacity exceeded in "+name);
    result*=n;
  }
  return static_cast<int>(result);
}
void validate_index_capacity(const Model &m) {
  require(m.species_count>0 && m.radial_size>0 && m.radial_funcs>0 &&
          m.kmax>0 && m.lmax>=0 && m.lmax<=4,"invalid species or radial dimensions");
  const int C=m.species_count,R=m.radial_size,F=m.radial_funcs,L=m.lmax+1,H=L*L;
  const bool ranked=m.boolean("outer_k_rank1_enabled"),gated=m.boolean("two_layer_gate_enabled");
  const int O=ranked?m.integer("outer_k_rank",1):0,G=m.integer("two_layer_gate_k_rank");
  const int Q=m.integer("two_layer_gate_scalar_count",0),tl=m.integer("tensor_message_lmax");
  require(O>=0 && G>=0 && Q>=0 && tl>=0 && tl<=2 && tl<=m.lmax,"invalid rank or feature dimensions");
  const int body_max=m.integer("two_layer_gate_body_order_max");
  require(body_max>=0 && body_max<=6 && (!gated || body_max>=2),"invalid gate body order");
  const auto outer=m.text("outer_radial_mode","legacy-plus-mixer");
  const bool adaptive_mix=outer=="adaptive-mix-basis";
  if(adaptive_mix || outer=="effect-mix-basis")
    index_product("Effect inner mix matrix",{L,G,m.kmax,R});
  if(adaptive_mix || outer=="adaptive-coefficients") {
    const bool shared=m.text("adaptive_radial_projection","full")=="shared-n";
    const int latent=shared?m.integer("adaptive_radial_shared_n_rank",1):1;
    require(O>0 && latent>0,"invalid adaptive rank");
    // In ordinary Adaptive, output o indexes the raw k=o basis and its
    // species amplitudes directly. Mix-basis has an independent output axis.
    require(adaptive_mix || O<=m.kmax,"adaptive radial coefficients require O <= raw K");
    const int rows=index_product("Adaptive rows",{L,O,R});
    const bool shared_o=m.text("adaptive_radial_projection","full")=="shared-o";
    const int projection=shared?index_product("Adaptive projection rows",{L,O,latent}):shared_o?rows/O:rows;
    if(adaptive_mix) {
      const int signals=shared?latent:R;
      index_product("Adaptive mixed outer cache",{L,1LL+signals,O});
    }
    index_product("Adaptive projection weights",{projection,Q});
    index_product("Adaptive source amplitudes",{m.text("adaptive_radial_amplitude_mode","shared")=="species"?C:1,rows,adaptive_mix?m.kmax:1,latent});
    const int tensor_features=index_product("Adaptive tensor features",{G,(tl+1)*(tl+1)-1});
    const long long width=static_cast<long long>(Q)+tensor_features;
    require(width<=std::numeric_limits<int>::max(),"int index capacity exceeded in Adaptive signal width");
    index_product("Adaptive primitive signal Jacobian",{O,H,width});
    index_product("Adaptive tensor coefficients",{tl,O,G});
  }
  const long long stride=static_cast<long long>(R)+C;
  index_product("radial coefficient row stride",{stride});
  index_product("radial coefficients",{F,stride});
  const auto sm=m.text("scaling_map","LK");
  const int blocks=sm=="pair"?1:sm=="L"?L:sm=="K"?m.kmax:F;
  index_product("scaling coefficients",{2,C,C,blocks});
  const int heads=m.text("readout_mode","shared")=="species"?C:1;
  index_product("scalar readout",{heads,m.scalar_count});
  index_product("primitive coordinate Jacobian",{3,m.integer("alpha_index_basic_count")});
  if(ranked) {
    index_product("outer primitives",{O,H});
    index_product("outer primitive coordinate Jacobian",{3,O,H});
    if(m.integer("outer_k_rank1_weight_count")>0)
      index_product("outer contraction weights",{L,O,m.kmax});
  }
  if(G>0) {
    index_product("gate primitives",{G,H});
    index_product("gate contraction weights",{L,G,m.kmax});
  }
  if(gated) {
    index_product("gate radial coefficients",{F,R});
    index_product("gate type coefficients",{C,F});
    if(!adaptive_mix && outer!="adaptive-coefficients") {
      if(m.text("two_layer_gate_mode")=="mu-body-linear-combo")
        index_product("gate body mix weights",{F,body_max-1});
      else if(outer!="effect-mix-basis" || !m.has("effect_gate_projection"))
        index_product("gate scalar weights",{F,Q});
    }
  }
  if(m.text("two_layer_gate_radial_mixing","none")=="full") {
    index_product("radial mixer coefficients",{L,O,m.kmax,R});
    if(!adaptive_mix && outer!="effect-mix-basis") index_product("radial mixer signal Jacobian",{O,H,F});
  }
  if(m.boolean("joint_readout_enabled"))
    index_product("joint scalar readout",{heads,m.integer("joint_readout_scalar_count")});
}
int exact_int(double x,const std::string &key) {
  require(std::isfinite(x) && x>=std::numeric_limits<int>::min() &&
          x<=std::numeric_limits<int>::max() && std::floor(x)==x,"noninteger "+key);
  return static_cast<int>(x);
}
std::string list_string(const std::vector<double> &v) {
  std::ostringstream out; out<<std::setprecision(17)<<"{";
  for (size_t i=0;i<v.size();++i) out<<(i ? "," : "")<<v[i];
  return out.str()+"}";
}
// Recursive list parsing retains strict separators and balanced braces.
void list_values(const char *&p,std::vector<double> &out,const std::string &key) {
  while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
  require(*p=='{',"expected list in "+key); ++p;
  while (true) {
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (*p=='}') { ++p; return; }
    if (*p=='{') list_values(p,out,key);
    else {
      char *end=nullptr; double x=std::strtod(p,&end);
      if(end==p || !std::isfinite(x)) require(false,"invalid finite number in "+key);
      out.push_back(x); p=end;
    }
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (*p=='}') { ++p; return; }
    if(*p!=',') require(false,"missing list separator in "+key);
    ++p;
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if(*p=='}') require(false,"trailing list separator in "+key);
  }
}
// Same local numbering as PT grouped_plan. Preserve the file's term order
// within each group, even if products from different groups are interleaved.
// The caller has checked bounds, ownership and availability of both inputs.
void validate_wbn_cross(const Model& model, const std::vector<int>& group,
                        int begin, int end, int first, int groups) {
  std::vector<int> local(model.moments-begin,-1), next(groups);
  // Primitives already occur in descending degree, virtual channel, then
  // ascending m. Subsequent nodes are numbered by increasing target index.
  for(int node=begin;node<model.moments;++node) {
    const int g=group[node];
    require(g>=0,"WBN-Cross outer graph contains unowned nodes");
    local[node-begin]=next[g]++;
  }
  std::vector<unsigned char> consumed(model.moments-end);
  std::vector<int> reference;
  for(int i=first;i<static_cast<int>(model.products.size());++i) {
    const auto& p=model.products[i];
    require(!consumed[p.out-end],"WBN-Cross outer graph reads an unfinished dependency");
    if(p.a>=end) consumed[p.a-end]=1;
    if(p.b>=end) consumed[p.b-end]=1;
    if(group[p.out]==0) reference.push_back(i);
  }
  std::fill(next.begin(),next.end(),0);
  for(std::size_t i=first;i<model.products.size();++i) {
    const auto& p=model.products[i];
    const int pos=next[group[p.out]]++;
    require(pos<static_cast<int>(reference.size()),"WBN-Cross extra product in group");
    const auto& r=model.products[reference[pos]];
    require(local[p.a-begin]==local[r.a-begin] && local[p.b-begin]==local[r.b-begin] &&
            local[p.out-begin]==local[r.out-begin] && p.c==r.c,
            "WBN-Cross groups must share one exact product template");
  }
  for(int n:next) require(n==static_cast<int>(reference.size()),"WBN-Cross missing product in group");
  require(model.scalar_count%groups==0,"WBN-Cross unequal scalar counts");
  const int per_group=model.scalar_count/groups;
  for(int i=0;i<model.scalar_count;++i) {
    const int node=model.scalar_mapping[i];
    require(group[node]==i/per_group,"WBN-Cross readout must be group-major");
    require(local[node-begin]==local[model.scalar_mapping[i%per_group]-begin],
            "WBN-Cross groups must share one exact scalar template");
  }
}
}
bool Model::has(const std::string &key) const { return fields.count(key)!=0; }
sus2_zbl_md::Metadata Model::zbl() const {
  return sus2_zbl_md::parse(fields,species_count);
}
void Model::zbl_cutoffs(const sus2_zbl_md::Metadata& md, std::vector<double>& inner,
                        std::vector<double>& outer) const {
  const size_t pairs=static_cast<size_t>(species_count)*species_count;
  inner.resize(pairs);
  outer.resize(pairs);
  if(md.v1) {
    md.fill_v1(inner.data(),outer.data(),nullptr);
  } else {
    std::vector<double> sq(pairs);
    sus2_sl_zbl::FillPairCutoffTables(species_count,md.z.data(),md.inner,md.outer,
                                     md.typewise,md.factor,inner.data(),outer.data(),sq.data());
  }
}
double Model::cutoff() const {
  if(!boolean("zbl_enabled")) return max_dist;
  const auto md=zbl();
  const double outer=md.v1 ? md.fill_v1(nullptr,nullptr,nullptr) :
      sus2_sl_zbl::MaxPairOuterCutoff(species_count,md.z.data(),md.outer,md.typewise,md.factor);
  return std::max(max_dist,outer);
}
std::string Model::text(const std::string &key,const std::string &fallback) const {
  const auto it=fields.find(key); return it==fields.end() ? fallback : it->second;
}
double Model::real(const std::string &key,double fallback) const {
  if (!has(key)) return fallback;
  const std::string s=text(key); char *end=nullptr;
  const double v=std::strtod(s.c_str(),&end);
  require(end!=s.c_str() && trim(end).empty() && std::isfinite(v),"invalid number "+key);
  return v;
}
int Model::integer(const std::string &key,int fallback) const {
  return has(key) ? exact_int(real(key),key) : fallback;
}
bool Model::boolean(const std::string &key,bool fallback) const {
  if (!has(key)) return fallback;
  const auto s=text(key);
  require(s=="true" || s=="false" || s=="0" || s=="1","invalid boolean "+key);
  return s=="true" || s=="1";
}
std::vector<double> Model::numbers(const std::string &key) const {
  const auto it=fields.find(key);
  if (it==fields.end()) return {};
  const auto &s=it->second;
  const auto cache=parsed_.lock();
  if(cache) {
    const auto found=cache->lists.find(key);
    // Some historical species fields are expanded in-place during load.
    if(found!=cache->lists.end() && found->second.first==s) return found->second.second;
  }
  const char *p=s.c_str(); std::vector<double> result;
  list_values(p,result,key); require(trim(p).empty(),"trailing list text in "+key);
  if(cache && s.size()<=cache->remaining &&
     result.size()<=(cache->remaining-s.size())/sizeof(double)) {
    cache->remaining-=s.size()+result.size()*sizeof(double);
    cache->lists[key]={s,result};
  }
  return result;
}
std::vector<int> Model::integers(const std::string &key) const {
  std::vector<int> result;
  for (double x:numbers(key)) result.push_back(exact_int(x,key));
  return result;
}
std::vector<std::vector<double> > Model::rows(const std::string &key,int width) const {
  require(width>0,"invalid row width"); const auto v=numbers(key);
  require(v.size()%width==0,"invalid row width in "+key);
  std::vector<std::vector<double> > result;
  for(size_t i=0;i<v.size();i+=width) result.emplace_back(v.begin()+i,v.begin()+i+width);
  return result;
}
void Model::load(const std::string &path) {
  load_native_checked(path,{});
}
void Model::load_native_checked(const std::string &path,const std::shared_ptr<NativeLoad>& cache) {
  *this=Model(); std::ifstream in(path.c_str()); require(bool(in),"cannot open "+path);
  parsed_=cache;
  native_checked_=static_cast<bool>(cache);
  sus2_zbl_md::Order zbl_order;
  std::string line,radial_text,previous; bool radial=false,header=false; int depth=0;
  while (std::getline(in,line)) {
    line=trim(line);
    if (line.empty() || line[0]=='#') {
      if(directional_transverse()) previous.clear();
      continue;
    }
    if (!header) { require(line=="MTP","missing MTP header"); header=true; continue; }
    const size_t eq=line.find('=');
    if (eq==std::string::npos) {
      if (line=="radial_coeffs") { require(!radial && radial_text.empty(),"duplicate radial_coeffs"); radial=true; continue; }
      require(radial,"unrecognized line: "+line);
      if (line=="0-0") continue;
      require(line[0]=='{',"invalid radial coefficient block");
      if (!radial_text.empty()) radial_text+=",";
      radial_text+=line; continue;
    }
    radial=false;
    const std::string key=trim(line.substr(0,eq)); std::string value=trim(line.substr(eq+1));
    require(!key.empty() && !has(key),"duplicate or empty field "+key);
    depth=0; for(char c:value) depth+=(c=='{')-(c=='}');
    if(key.compare(0,17,"directional_gate_")==0) {
      require(depth==0,"directional gate field must fit one line");
      if(key=="directional_gate_l_max") require(previous=="two_layer_gate_radial_mixing_coeffs","misplaced "+key);
      if(key=="directional_gate_limits") require(previous=="directional_gate_l_max","misplaced "+key);
      if(key=="directional_gate_weight_count")
        require(previous==(directional_channels_cross() ? "directional_gate_limits" : "directional_gate_l_max"),"misplaced "+key);
      if(key=="directional_gate_weights") require(previous=="directional_gate_weight_count","misplaced "+key);
    }
    if(key.compare(0,13,"sl_attention_")==0) {
      require(has_effect_update() && key=="sl_attention_weights" && depth==0 &&
              previous==(directional_channels_cross()?"directional_gate_weights":"two_layer_gate_radial_mixing_coeffs"),
              "unexpected or misplaced "+key);
    }
    zbl_order.key(key);
    previous=key;
    while(depth>0 && std::getline(in,line)) {
      value+=" "+trim(line); for(char c:line) depth+=(c=='{')-(c=='}');
    }
    require(depth==0,"unbalanced braces in "+key); fields[key]=value;
  }
  require(header,"empty model");
  species_count=integer("species_count"); lmax=integer("sh_l_max"); kmax=integer("sh_k_max");
  radial_size=integer("radial_basis_size"); radial_funcs=integer("radial_funcs_count");
  moments=integer("alpha_moments_count"); scalar_count=integer("alpha_scalar_moments");
  min_dist=real("min_dist"); max_dist=real("max_dist"); angular_max_dist=real("angular_max_dist",max_dist); scaling=real("scaling",1);
  validate_index_capacity(*this);
  const int radial_count=index_product("radial coefficients",{radial_funcs,static_cast<long long>(radial_size)+species_count});
  if(!radial_text.empty()) { fields["radial_coeffs"]="{"+radial_text+"}"; radial_coeffs=numbers("radial_coeffs"); }
  else {
    radial_coeffs.assign(static_cast<size_t>(radial_count),.01);
    for(int mu=0;mu<radial_funcs;++mu) for(int t=0;t<species_count;++t)
      radial_coeffs[static_cast<size_t>(mu)*(radial_size+species_count)+radial_size+t]=2.;
    fields["radial_coeffs"]=list_string(radial_coeffs);
  }
  if(!has("shift_coeffs")) fields["shift_coeffs"]=list_string(std::vector<double>(species_count,-1.));
  const std::string sm=text("scaling_map","LK");
  int blocks=sm=="pair" ? 1 : sm=="L" ? lmax+1 : sm=="K" ? kmax : radial_funcs;
  require(blocks>0,"invalid scaling block count");
  index_product("scaling coefficients",{2,species_count,species_count,blocks});
  if(!has("scal_coeffs")) {
    const int pairs=species_count*species_count; std::vector<double> v(2*pairs*blocks);
    const double start=text("radial_basis_type").find("RBLaguerre_log1p")==0 ? 3. : 4.;
    for(int b=0;b<blocks;++b) for(int t=0;t<species_count;++t) for(int u=0;u<species_count;++u) {
      const double x=species_count==1 ? .5 : (std::sqrt(t+1.)+std::sqrt(u+1.)-2.)/(2.*std::sqrt(double(species_count))-2.);
      v[2*b*pairs+t*species_count+u]=start+(2.-start)*x;
      v[(2*b+1)*pairs+t*species_count+u]=1.5+x;
    }
    fields["scal_coeffs"]=list_string(v);
  }
  index_product("scalar readout",{scalar_count,text("readout_mode","shared")=="species"?species_count:1});
  if(!has("species_coeffs")) {
    require(!has("moment_coeffs"),"moment_coeffs without species_coeffs");
    fields["species_coeffs"]=list_string(std::vector<double>(species_count,.001));
    fields["moment_coeffs"]=list_string(std::vector<double>(scalar_count*(text("readout_mode","shared")=="species" ? species_count : 1),text("readout_mode")=="species" ? 1e-6 : .001));
  }
  for(const auto &r:rows("alpha_index_basic",3)) basic.push_back({{exact_int(r[0],"basic k"),exact_int(r[1],"basic l"),exact_int(r[2],"basic m")}});
  for(const auto &r:rows("sh_products",4)) products.push_back({exact_int(r[0],"product a"),exact_int(r[1],"product b"),exact_int(r[2],"product out"),r[3]});
  scalar_mapping=integers("alpha_moment_mapping");
  if(boolean("two_layer_gate_enabled") && !has("two_layer_gate_scalar_count"))
    fields["two_layer_gate_scalar_count"]=std::to_string(numbers("two_layer_gate_scalar_indices").size());
  validate();
  if(text("outer_radial_mode")=="effect-mix-basis") {
    if(!has("two_layer_gate_additive_coeffs")) {
      const auto n=static_cast<size_t>(species_count)*radial_funcs;
      fields["two_layer_gate_additive_coeffs"]=list_string(std::vector<double>(n,1.0/12.0));
      fields["two_layer_gate_additive_coeff_count"]=std::to_string(n);
    }
    // The native loader broadcasts historical one-value-per-element gate rows.
    for(const char* base:{"two_layer_gate_type","two_layer_gate_additive"}) {
      const std::string key=std::string(base)+"_coeffs";
      const auto values=numbers(key);
      if(radial_funcs==1 || values.size()!=static_cast<size_t>(species_count)) continue;
      std::vector<double> expanded;
      expanded.reserve(static_cast<size_t>(species_count)*radial_funcs);
      for(double value:values) expanded.insert(expanded.end(),radial_funcs,value);
      fields[key]=list_string(expanded);
      fields[std::string(base)+"_coeff_count"]=std::to_string(expanded.size());
    }
  }
}
sus2::directional::Limits Model::directional_limits() const {
  const auto value=text("directional_gate_limits");
  require(value.size()>=7 && value.front()=='{' && value.back()=='}' &&
          std::count(value.begin(),value.end(),',')==2,
          "expected directional_gate_limits = {J,H,lambda}");
  const auto limits=sus2::directional::Limits::Parse(value.substr(1,value.size()-2));
  limits.CheckModel(lmax);
  require(limits.order()==integer("directional_gate_l_max"),"inconsistent directional limits");
  return limits;
}

void Model::validate() const {
  validate_index_capacity(*this);
  const auto ver=base_version();
  require(has_effect_update()==has("sl_attention_weights"),"inconsistent Effect update header and weights");
  const bool transverse=directional_transverse();
  const bool directional=transverse || ver=="1.14.0" || ver=="1.15.0";
  std::set<std::string> direction_keys={"directional_gate_l_max","directional_gate_weight_count","directional_gate_weights"};
  if (directional_channels_cross()) direction_keys.insert("directional_gate_limits");
  for(const auto &f:fields)
    if(f.first.compare(0,17,"directional_gate_")==0)
      require(directional && direction_keys.count(f.first),"unexpected directional gate metadata "+f.first);
  if(directional) {
    for(const auto &key:direction_keys) require(has(key),"missing required field "+key);
    for(const char* key:{"directional_gate_l_max","directional_gate_weight_count"})
      require(text(key).find_first_not_of("0123456789")==std::string::npos,"invalid unsigned integer "+std::string(key));
    const int j=integer("directional_gate_l_max");
    require(j>=1 && j<=lmax && (!directional_azimuth() || j<=4),"invalid directional_gate_l_max");
    const auto weights=text("directional_gate_weights");
    require(weights.find('{',1)==std::string::npos,"directional_gate_weights requires a flat list");
  }
  const bool extended=native_checked_ && (ver=="1.9.0" || ver=="1.10.0" || ver=="1.11.0");
  require(ver=="1.1.0" || ver=="1.2.0" || ver=="1.3.0" || ver=="1.4.0" || ver=="1.5.0" || ver=="1.6.0" || ver=="1.7.0" || ver=="1.8.0" || extended || ver=="1.12.0" || ver=="1.13.0" || directional,"unsupported version "+ver);
  const std::set<std::string> adaptive_keys={"adaptive_radial_projection","adaptive_radial_amplitude_mode","adaptive_radial_shared_n_rank","adaptive_radial_activation","adaptive_radial_amplitude_count","adaptive_radial_amplitudes","adaptive_radial_weight_count","adaptive_radial_weights","adaptive_radial_amplitude_optimizer_scales","adaptive_radial_weight_optimizer_scales"};
  const std::set<std::string> tensor_keys={"tensor_message_lmax","tensor_message_coeff_count","tensor_message_coeffs","tensor_message_optimizer_scales"};
  const std::set<std::string> joint_keys={"joint_readout_enabled","joint_readout_l_max","joint_readout_body_order","joint_readout_body_l_max","joint_readout_alpha_moments_count","joint_readout_alpha_index_basic_count","joint_readout_alpha_index_basic","joint_readout_sh_product_count","joint_readout_sh_products","joint_readout_scalar_count","joint_readout_scalar_mapping","joint_readout_scalar_info_count","joint_readout_scalar_info","joint_readout_coeff_count","joint_readout_coeffs","joint_readout_optimizer_scales"};
  for(const auto &f:fields) {
    if(f.first.compare(0,16,"adaptive_radial_")==0) require(adaptive_keys.count(f.first),"unknown adaptive metadata "+f.first);
    if(f.first.compare(0,15,"tensor_message_")==0) require(tensor_keys.count(f.first),"unknown tensor metadata "+f.first);
    if(f.first.compare(0,14,"joint_readout_")==0) require(joint_keys.count(f.first),"unknown joint metadata "+f.first);
    if(ver=="1.8.0") require(!adaptive_keys.count(f.first) && !tensor_keys.count(f.first) && !joint_keys.count(f.first),"version 1.8.0 is reserved for Legacy scalar models");
  }
  if(ver=="1.5.0" || ver=="1.6.0" || ver=="1.7.0" || ver=="1.13.0" || ver=="1.15.0" || ver=="1.17.0" || ver=="1.19.0" || ver=="1.21.0" || ver=="1.23.0") {
    for(const char *key:{"readout_mode","tensor_message_lmax","adaptive_radial_projection","adaptive_radial_amplitude_mode","adaptive_radial_amplitude_count","adaptive_radial_amplitudes","adaptive_radial_weight_count","adaptive_radial_weights"}) require(has(key),"missing required field "+std::string(key));
  }
  if(ver=="1.7.0" || ver=="1.13.0" || ver=="1.15.0" || ver=="1.17.0" || ver=="1.19.0" || ver=="1.21.0" || ver=="1.23.0") for(const char *key:{"adaptive_radial_shared_n_rank","adaptive_radial_activation","joint_readout_enabled"}) require(has(key),"missing required v1.7 field "+std::string(key));
  require(text("potential_tag")=="SUS2-SH","requires a SUS2-SH spherical harmonic model");
  require(lmax>=0 && lmax<=4 && kmax>0 && integer("L")==lmax && static_cast<long long>(kmax)*(lmax+1)==radial_funcs,"inconsistent L/K dimensions");
  require(integer("sh_body_order")>=2 && integer("sh_body_order")<=6 && text("sh_parity")=="even","unsupported body order or parity");
  require(max_dist>min_dist && min_dist>=0 && scaling>0,"invalid distance or scaling");
  require(std::isfinite(angular_max_dist)&&angular_max_dist>0&&angular_max_dist<=max_dist,"angular_max_dist must be finite and in (0,max_dist]");
  require(angular_max_dist==max_dist || text("radial_basis_type")=="RBChebyshev_sss" ||
          text("radial_basis_type")=="RBLaguerre_log1p" || text("radial_basis_type")=="RBChebyshev_sss_asym",
          "two-cutoff support requires RBChebyshev_sss, RBLaguerre_log1p or RBChebyshev_sss_asym");
  const auto sm=text("scaling_map","LK"); require(sm=="L" || sm=="K" || sm=="LK" || sm=="pair","unknown scaling_map");
  auto count=[&](const std::string &key,size_t n) { require(numbers(key).size()==n,"wrong coefficient count in "+key); };
  count("shift_coeffs",species_count); count("species_coeffs",species_count);
  count("scal_coeffs",static_cast<size_t>(2)*species_count*species_count*(sm=="pair" ? 1 : sm=="L" ? lmax+1 : sm=="K" ? kmax : radial_funcs));
  require(radial_coeffs.size()==static_cast<size_t>(radial_funcs)*(radial_size+species_count),"wrong radial coefficient count");
  require(moments>0 && basic.size()==static_cast<size_t>(integer("alpha_index_basic_count")) && moments>=static_cast<int>(basic.size()),"invalid basic graph dimensions");
  require(products.size()==static_cast<size_t>(integer("sh_product_count")),"wrong sh_product_count");
  require(integer("alpha_index_times_count")==0 && numbers("alpha_index_times").empty(),"Cartesian product graph is unsupported");
  for(const auto &b:basic) require(b[0]>=0 && b[0]<kmax && b[1]>=0 && b[1]<=lmax && b[2]>=-b[1] && b[2]<=b[1],"invalid basic (k,l,m)");
  for(const auto &p:products) require(p.a>=0 && p.b>=0 && p.out>=0 && p.a<p.out && p.b<p.out && p.out<moments,"invalid or cyclic product graph");
  require(scalar_mapping.size()==static_cast<size_t>(scalar_count),"wrong scalar mapping count");
  for(int i:scalar_mapping) require(i>=0 && i<moments,"scalar mapping out of range");
  for(int i:integers("sh_body_l_max")) require(i>=0 && i<=lmax,"body angular limit out of range");
  require(!boolean("two_layer_residual_enabled") && integer("multi_layer_gate_layers",1)<=1 && !boolean("multi_layer_gate_enabled"),"old residual/multilayer models are unsupported");
  const auto outer=text("outer_radial_mode","legacy-plus-mixer");
  const bool adaptive_mix=outer=="adaptive-mix-basis";
  const bool mix=adaptive_mix || outer=="effect-mix-basis";
  require(adaptive_mix==(ver=="1.13.0" || ver=="1.15.0" || ver=="1.17.0" || ver=="1.19.0" || ver=="1.21.0" || ver=="1.23.0"),"adaptive-mix-basis requires version 1.13.0, 1.15.0, 1.17.0, 1.19.0, 1.21.0 or 1.23.0 and vice versa");
  require((outer=="effect-mix-basis")==(ver=="1.12.0" || ver=="1.14.0" || ver=="1.16.0" || ver=="1.18.0" || ver=="1.20.0" || ver=="1.22.0" || ver=="1.24.0"),"effect-mix-basis requires version 1.12.0, 1.14.0, 1.16.0, 1.18.0, 1.20.0, 1.22.0 or 1.24.0 and vice versa");
  require(mix || outer=="legacy-plus-mixer" || outer=="pure-matrix" || outer=="adaptive-coefficients","unsupported outer_radial_mode");
  if(ver=="1.10.0")
    require(outer=="adaptive-coefficients" && text("adaptive_radial_projection")=="shared-o",
            "version 1.10 requires Adaptive shared-o");
  if(ver=="1.11.0") {
    require(boolean("two_layer_gate_enabled") && text("two_layer_gate_mode")=="mu-scalar-full" &&
            text("effect_gate_projection")=="tanh-gate" && outer!="adaptive-coefficients",
            "version 1.11 requires an Effect tanh projection");
    const int width=integer("two_layer_gate_scalar_count");
    require(width>0,"empty tanh-gate input");
    count("two_layer_gate_weights",index_product("Effect tanh projection",{kmax,1LL*width+radial_funcs}));
  }
  require(!has("effect_gate_projection") || (!adaptive_mix && (mix || ver=="1.11.0") && text("effect_gate_projection")=="tanh-gate"),
          "unsupported Effect gate projection");
  require(mix || (!has("effect_inner_mix_coeffs") && !has("effect_inner_mix_coeff_count")),
          "unexpected Effect inner mix coefficients");
  const auto radial_mode=text("two_layer_gate_radial_mode","base-radial");
  require(radial_mode=="shared-radial" || radial_mode=="base-radial" || radial_mode=="legacy","unknown two_layer_gate_radial_mode");
  // Native files omit the mixer section when inactive; an explicit section
  // only admits the current full/direct-k layout.
  if(mix) {
    const int G=integer("two_layer_gate_k_rank"), O=integer("outer_k_rank",1);
    const int Q=integer("two_layer_gate_scalar_count");
    require(sm=="K" || sm=="LK","Effect mix-basis requires K or LK scaling");
    const std::string basis=text("radial_basis_type");
    if(basis=="RBShapeev") require(radial_size<=12,"RBShapeev supports at most 12 basis functions");
    if(basis=="RBChebyshev_ssss") require(radial_size>=4,"RBChebyshev_ssss requires two blocks of at least two functions");
    if(basis=="RBChebyshev_sssss") require(radial_size>=6,"RBChebyshev_sssss requires three blocks of at least two functions");
    if(basis=="RBChebyshev_sssw" || basis.find("RBJacobi_sss")==0)
      require(kmax<=6,"radial basis supports at most six indexed channels");
    const auto scale_mode=text("two_layer_gate_scaling_mode","shared-scaling");
    if(scale_mode!="decoupled") require(numbers("two_layer_gate_scaling_coeffs").empty(),"independent gate warps require decoupled scaling");
    for(const char* key:{"two_layer_gate_type_coeffs","two_layer_gate_additive_coeffs"}) {
      const auto n=numbers(key).size();
      require(!has(key) || n==static_cast<size_t>(species_count) ||
              n==static_cast<size_t>(species_count)*radial_funcs,
              std::string("expected element or element/channel coefficients in ")+key);
    }
    require(boolean("two_layer_gate_enabled") && boolean("outer_k_rank1_enabled") && G>0 && O>0 && Q>0,
            "Effect mix-basis requires ranked gate and outer primitives");
    require(text("two_layer_gate_mode")=="mu-scalar-full" && text("two_layer_gate_scale_mode")=="additive-node" &&
            radial_mode=="shared-radial" && text("two_layer_gate_site_mode","neighbor")=="neighbor" &&
            !boolean("two_layer_gate_edge_l1_enabled") && (adaptive_mix || !boolean("two_layer_gate_readout_enabled")),
            "incompatible Effect mix-basis gate");
    require(!has("two_layer_gate_radial_coeffs") && !has("two_layer_gate_radial_coeff_count") &&
            numbers("outer_k_rank1_weights").empty() && numbers("two_layer_gate_k_rank_weights").empty(),
            "factorized radial weights in Effect mix-basis model");
    require(text("two_layer_gate_radial_mixing")=="full","missing Effect outer mix matrix");
    const int inner=index_product("Effect inner mix matrix",{lmax+1,G,kmax,radial_size});
    require(integer("effect_inner_mix_coeff_count",-1)==inner,"wrong Effect inner mix coefficient count");
    count("effect_inner_mix_coeffs",inner);
    count("two_layer_gate_radial_mixing_coeffs",index_product("Effect outer mix matrix",{lmax+1,O,kmax,radial_size}));
    if(directional) {
      const auto projection=text("adaptive_radial_projection","full");
      const int channels=adaptive_mix ? (projection=="shared-o"?1:O) : kmax;
      const int lanes=adaptive_mix ? (projection=="shared-n"?integer("adaptive_radial_shared_n_rank",1):radial_size) : 1;
      const int j=integer("directional_gate_l_max");
      const int blocks=directional_azimuth()?sus2_azimuth::blocks(j,directional_cross(),directional_joint()):j*(transverse?2:1);
      const int width=directional_channels_cross() ? directional_limits().CrossWidth(G)
                                                  : index_product("directional columns",{blocks,G});
      const int n=index_product("directional gate weights",{lmax+1,channels,lanes,width});
      require(integer("directional_gate_weight_count")==n,"wrong directional_gate_weight_count");
      count("directional_gate_weights",n);
    }
    const int weights=adaptive_mix ? 0 : has("effect_gate_projection")
        ? index_product("Effect tanh projection",{kmax,static_cast<long long>(Q)+radial_funcs})
        : index_product("Effect linear projection",{Q,radial_funcs});
    count("two_layer_gate_weights",weights);
  }
  if(has("two_layer_gate_radial_mixing")) {
    require(text("two_layer_gate_radial_mixing")=="full","unknown two_layer_gate_radial_mixing");
    require(text("two_layer_gate_radial_mixing_layout")=="direct-k","unsupported two_layer_gate_radial_mixing_layout");
  }
  const auto channel=text("outer_channel_mode","cross-channel"); require(channel=="cross-channel" || channel=="same-channel" || ((mix || extended) && channel=="grouped-cross"),"invalid outer_channel_mode");
  if(ver=="1.9.0") require(channel=="grouped-cross","version 1.9 requires grouped channels");
  if(channel=="grouped-cross"){
    const int group=integer("outer_channel_block_size");
    require(group>0 && integer("outer_k_rank",1)%group==0,"invalid outer channel block size");
  }
  const auto readout=text("readout_mode","shared"); require(readout=="shared" || readout=="species","invalid readout_mode");
  count("moment_coeffs",static_cast<size_t>(scalar_count)*(readout=="species" ? species_count : 1));
  if(has("sh_scalar_info")) {
    const auto info=rows("sh_scalar_info",7);
    require(info.size()==static_cast<size_t>(integer("sh_scalar_info_count")) && info.size()==static_cast<size_t>(scalar_count),"inconsistent scalar body metadata");
    for(const auto &r:info) for(double x:r) exact_int(x,"sh_scalar_info");
  }
  if(boolean("outer_k_rank1_enabled")) {
    const int ro=integer("outer_k_rank",1), begin=integer("outer_k_rank1_basic_begin"), n=integer("outer_k_rank1_basic_count"), p=integer("outer_k_rank1_product_begin");
    require(ro>0 && (outer!="legacy-plus-mixer" || ro<=kmax),"invalid outer rank");
    require(n==static_cast<long long>(ro)*(lmax+1)*(lmax+1)*(wbn_cross()?2:1) && begin>=static_cast<int>(basic.size()) && static_cast<long long>(begin)+n<=moments && p>=0 && p<=static_cast<int>(products.size()),"invalid outer rank graph segment");
    if(has_effect_update()) {
      require(lmax>=1 && lmax<=4 && !boolean("joint_readout_enabled"),"unsupported WBN angular order or joint readout");
      if(wbn_cross())require(channel=="same-channel" && !has("outer_channel_block_size"),
                             "WBN-Cross requires independent physical channels");
      const auto count_w=numbers("sl_attention_weights").size();
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
      require(outer=="effect-mix-basis" && !boolean("two_layer_gate_readout_enabled") && !integer("tensor_message_lmax"),
              "Effect updates require a mix-basis model without auxiliary readout or tensor messages");
      require(count_w==static_cast<size_t>(effect_layout().count()),"wrong sl_attention_weights count");
#else
      std::size_t remaining=count_w;
      for(int j=0;j<=lmax;++j)for(int h=0;h<=j;++h)for(int d=j-h;d<=lmax && d<=j+h;d+=2){
        const size_t pairs=j==h?size_t(ro)*(ro+1)/2:size_t(ro)*ro;
        require(pairs<=remaining/ro,"missing WBN weights");
        remaining-=pairs*ro;
      }
      require(remaining==0,"extra WBN weights");
#endif
    }
    const size_t nw=numbers("outer_k_rank1_weights").size();
    require(nw==0 || nw==static_cast<size_t>(lmax+1)*ro*kmax,"invalid outer contraction weights");
  } else require(outer=="legacy-plus-mixer","outer radial mode requires ranked graph");
  if(channel=="grouped-cross" || wbn_cross()) {
    const int rank=integer("outer_k_rank",1)*(wbn_cross()?2:1), width=wbn_cross()?2:integer("outer_channel_block_size"), H=(lmax+1)*(lmax+1);
    const int begin=integer("outer_k_rank1_basic_begin"), first=integer("outer_k_rank1_product_begin"), end=begin+rank*H;
    std::vector<int> group(moments,-1);
    for(int l=0;l<=lmax;++l) for(int o=0;o<rank;++o) for(int m=-l;m<=l;++m)
      group[begin+rank*(H-(l+1)*(l+1))+(rank-1-o)*(2*l+1)+m+l]=o/width;
    for(std::size_t q=first;q<products.size();++q) {
      const auto& p=products[q];
      require(p.out>=end && group[p.a]>=0 && group[p.a]==group[p.b],"grouped outer product has undefined or cross-block inputs");
      require(group[p.out]<0 || group[p.out]==group[p.a],"grouped outer output mixes different blocks");
      group[p.out]=group[p.a];
    }
    for(int node:scalar_mapping) require(group[node]>=0,"grouped outer scalar is outside the outer graph");
    if(wbn_cross()) validate_wbn_cross(*this,group,begin,end,first,rank/2);
  }
  if(integer("two_layer_gate_k_rank")>0) {
    const int rg=integer("two_layer_gate_k_rank"), begin=integer("two_layer_gate_k_rank_basic_begin"), n=integer("two_layer_gate_k_rank_basic_count"), p=integer("two_layer_gate_k_rank_product_begin"), end=integer("two_layer_gate_k_rank_product_end");
    require((mix || rg<=kmax) && n==static_cast<long long>(rg)*(lmax+1)*(lmax+1) && begin>=static_cast<int>(basic.size()) && static_cast<long long>(begin)+n<=moments && p>=0 && end>=p && end<=static_cast<int>(products.size()),"invalid gate rank graph segment");
    count("two_layer_gate_k_rank_weights",mix ? 0 : static_cast<size_t>(lmax+1)*rg*kmax);
  }
  // Validate every persisted count/list pair, including optional inference blocks.
  const char *pairs[][2]={{"outer_k_rank1_weight_count","outer_k_rank1_weights"},{"two_layer_gate_k_rank_weight_count","two_layer_gate_k_rank_weights"},{"two_layer_gate_radial_coeff_count","two_layer_gate_radial_coeffs"},{"two_layer_gate_type_coeff_count","two_layer_gate_type_coeffs"},{"two_layer_gate_weight_count","two_layer_gate_weights"},{"two_layer_gate_additive_coeff_count","two_layer_gate_additive_coeffs"},{"two_layer_gate_body_mix_weight_count","two_layer_gate_body_mix_weights"},{"two_layer_gate_scaling_coeff_count","two_layer_gate_scaling_coeffs"},{"two_layer_gate_radial_mixing_coeff_count","two_layer_gate_radial_mixing_coeffs"},{"two_layer_gate_readout_coeff_count","two_layer_gate_readout_coeffs"},{"adaptive_radial_amplitude_count","adaptive_radial_amplitudes"},{"adaptive_radial_weight_count","adaptive_radial_weights"},{"tensor_message_coeff_count","tensor_message_coeffs"},{"joint_readout_coeff_count","joint_readout_coeffs"}};
  for(const auto &p:pairs) if(has(p[0]) || has(p[1])) { const int n=integer(p[0],-1); require(n>=0,"missing/negative count "+std::string(p[0])); count(p[1],static_cast<size_t>(n)); }
  if(boolean("two_layer_gate_enabled")) {
    const int q=integer("two_layer_gate_scalar_count",static_cast<int>(numbers("two_layer_gate_scalar_indices").size())); require(q>0,"empty gate scalar basis");
    count("two_layer_gate_scalar_indices",q); count("two_layer_gate_scalar_body_orders",q);
    const auto ids=integers("two_layer_gate_scalar_moment_indices");
    if(has("two_layer_gate_scalar_moment_indices")) { require(ids.size()==static_cast<size_t>(q),"gate moment count mismatch"); for(int x:ids) require(x>=0 && x<moments,"gate moment out of range"); }
    const std::string mode=text("two_layer_gate_mode"), site=text("two_layer_gate_site_mode","neighbor"), prune=text("two_layer_gate_factor_pruning","q-total");
    require(mode=="mu-scalar-full" || mode=="mu-body-order" || mode=="mu-body-linear-combo","unsupported gate mode "+mode);
    require(site=="neighbor" && (prune=="q-total" || prune=="same-k"),"unsupported gate site/pruning mode");
    const auto gs=text("two_layer_gate_scaling_mode","shared-scaling"); require(gs=="shared-scaling" || gs=="legacy" || gs=="decoupled","invalid gate scaling mode");
    if(gs=="decoupled") count("two_layer_gate_scaling_coeffs",numbers("scal_coeffs").size());
    if(radial_mode=="shared-radial" && !mix) count("two_layer_gate_radial_coeffs",static_cast<size_t>(radial_funcs)*radial_size);
    else if(has("two_layer_gate_radial_mode")) count("two_layer_gate_radial_coeffs",0);
  }
  if(adaptive_mix || outer=="adaptive-coefficients") {
    require(boolean("two_layer_gate_enabled") && boolean("outer_k_rank1_enabled"),"adaptive model requires gate and outer rank");
    const std::string proj=text("adaptive_radial_projection","full"), amp=text("adaptive_radial_amplitude_mode","shared"), act=text("adaptive_radial_activation","none");
    require(proj=="full" || proj=="shared-n" || ((adaptive_mix || ver=="1.10.0") && proj=="shared-o"),"invalid adaptive projection"); require(amp=="shared" || amp=="species","invalid adaptive amplitude mode"); require(act=="none" || act=="tanh","invalid adaptive activation");
    const int rank=integer("adaptive_radial_shared_n_rank",1), ro=integer("outer_k_rank",1);
    require(rank>0 && rank<=radial_size && (proj=="shared-n" || rank==1) && ro>0,"invalid adaptive rank");
    const size_t rows=static_cast<size_t>(lmax+1)*ro*radial_size, latent=proj=="shared-n" ? rank : 1;
    count("adaptive_radial_amplitudes",rows*(adaptive_mix?kmax:1)*latent*(amp=="species" ? species_count : 1));
    count("adaptive_radial_weights",(proj=="shared-n" ? rows/radial_size*rank : proj=="shared-o" ? rows/ro : rows)*integer("two_layer_gate_scalar_count"));
    if(has("adaptive_radial_amplitude_optimizer_scales")) count("adaptive_radial_amplitude_optimizer_scales",numbers("adaptive_radial_amplitudes").size());
    if(has("adaptive_radial_weight_optimizer_scales")) count("adaptive_radial_weight_optimizer_scales",integer("two_layer_gate_scalar_count"));
  }
  const int tl=integer("tensor_message_lmax"); require(tl>=0 && tl<=2 && tl<=lmax,"invalid tensor message lmax");
  if(tl) { require(adaptive_mix || outer=="adaptive-coefficients","tensor requires adaptive coefficients"); count("tensor_message_coeffs",static_cast<size_t>(tl)*integer("outer_k_rank",1)*integer("two_layer_gate_k_rank")); }
  if(boolean("joint_readout_enabled")) {
    require(adaptive_mix || outer=="adaptive-coefficients","joint readout requires adaptive coefficients");
    const int jm=integer("joint_readout_alpha_moments_count"), jb=integer("joint_readout_alpha_index_basic_count"), jq=integer("joint_readout_scalar_count");
    require(jm>=jb && jb>=0 && jq>=0,"invalid joint graph dimensions");
    const auto b=rows("joint_readout_alpha_index_basic",3), p=rows("joint_readout_sh_products",4);
    require(b.size()==static_cast<size_t>(jb) && p.size()==static_cast<size_t>(integer("joint_readout_sh_product_count")),"joint graph count mismatch");
    for(const auto &r:b) { const int k=exact_int(r[0],"joint source"), l=exact_int(r[1],"joint l"), m=exact_int(r[2],"joint m"); require(k>=0 && k<=1 && l>=1 && l<=lmax && m>=-l && m<=l,"invalid joint basic"); }
    for(const auto &r:p) { const int a=exact_int(r[0],"joint a"), bb=exact_int(r[1],"joint b"), out=exact_int(r[2],"joint out"); require(a>=0 && bb>=0 && a<out && bb<out && out<jm,"invalid joint product graph"); }
    count("joint_readout_scalar_mapping",jq);
    for(int x:integers("joint_readout_scalar_mapping")) require(x>=0 && x<jm,"joint scalar out of range");
    count("joint_readout_coeffs",static_cast<size_t>(jq)*(readout=="species" ? species_count : 1));
  }
  zbl(); // check the table and species before building any host/device cache
  // The initialization provenance is a list of chemical symbols, not coefficients.
  if(has("scaling_elements")) {
    const auto list=text("scaling_elements");
    require(list.size()>2 && list.front()=='{' && list.back()=='}',"invalid scaling_elements list");
    std::istringstream stream(list.substr(1,list.size()-2));
    std::set<std::string> seen;
    std::string token;
    while(std::getline(stream,token,',')) {
      token=trim(token);
      require(!token.empty() && token.size()<=2 && token[0]>='A' && token[0]<='Z' &&
              (token.size()==1 || (token[1]>='a' && token[1]<='z')) && seen.insert(token).second,
              "invalid or duplicate scaling element");
    }
    require(seen.size()==static_cast<size_t>(species_count),"scaling_elements size differs from species_count");
  }
  // Parse all numeric lists once for finite-value and syntax validation.
  for(const auto &f:fields) if(f.first!="scaling_elements" && !f.second.empty() && f.second[0]=='{') {
    const auto v=numbers(f.first);
    if(f.first.find("optimizer_scales")!=std::string::npos) for(double x:v) require(x>0,"nonpositive optimizer scale "+f.first);
  }
}
} }
