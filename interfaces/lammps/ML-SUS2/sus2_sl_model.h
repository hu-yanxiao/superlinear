// Standalone native SUS2-SH model reader; no training-library dependency.
#ifndef LMP_SUS2_SL_MODEL_H
#define LMP_SUS2_SL_MODEL_H
// Standalone installs copy this header next to the CPU kernel.
#if __has_include("sus2_sl_cross.h")
#include "sus2_sl_cross.h"
#else
#include "../../../dev_src/sus2_sl_cross.h"
#endif
#include "sus2_sl_zbl_metadata.h"
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
#include "effect_attention.h"
#endif
#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>
namespace LAMMPS_NS { namespace SUS2SL {
struct Product { int a, b, out; double c; };
struct Model {
  std::map<std::string,std::string> fields;
  int species_count=0, lmax=0, kmax=0, radial_size=0, radial_funcs=0;
  int moments=0, scalar_count=0;
  double min_dist=0, max_dist=0, angular_max_dist=0, scaling=1;
  std::vector<double> radial_coeffs;
  std::vector<std::array<int,3> > basic;
  std::vector<Product> products;
  std::vector<int> scalar_mapping;
  // Neighbor cutoff includes the optional ZBL contribution.
  double cutoff() const;
  sus2_zbl_md::Metadata zbl() const;
  void zbl_cutoffs(const sus2_zbl_md::Metadata&, std::vector<double>& inner,
                   std::vector<double>& outer) const;
  void load(const std::string &path);
  // A second reader can reuse exact parsed lists while constructing an
  // inference kernel from a model already checked by the native C++ reader.
  // Its lifetime ends at construction, including in copies made by kernels.
  struct NativeLoad {
    std::map<std::string,std::pair<std::string,std::vector<double>>> lists;
    std::size_t remaining=64u*1024u*1024u;
  };
  void load_native_checked(const std::string &path,const std::shared_ptr<NativeLoad>&);
  void validate() const;
  bool has(const std::string &key) const;
  bool wbn_cross() const {
    const auto v=text("version");
    return v=="D4A1.wbncross" || v=="D4A1.wbncross_plain";
  }
  bool wbn() const {
    const auto v=text("version");
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
    if(v=="D4A1.wbnz" || v=="D4A1.wbnzx" || v=="D4A1.sowbn")return true;
#endif
    return wbn_cross() || v=="D4A1.wbn" || v=="D4A1.wbn_plain";
  }
  bool has_effect_update() const {
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
    const auto v=text("version");
    if(v=="D4A1.twoway" || v=="D4A1.sopair")return true;
#endif
    return wbn();
  }
#ifdef PYSUPERLINEAR_EFFECT_EXTENSIONS
  effect_attention::Layout effect_layout() const {
    const auto v=text("version");
    const auto tag=v=="D4A1.wbn_plain" ? "wbn" :
                   v=="D4A1.wbncross_plain" ? "wbncross" : v.substr(5);
    return effect_attention::Layout(tag,lmax+1,integer("two_layer_gate_k_rank"),integer("outer_k_rank"));
  }
#endif
  std::string base_version() const {
    const auto v=text("version");
    if(!has_effect_update())return v;
    return v=="D4A1.wbn_plain" || v=="D4A1.wbncross_plain" ? "1.12.0" : "1.24.0";
  }
  bool directional_channels_cross() const { return base_version()=="1.24.0"; }
  sus2::directional::Limits directional_limits() const;
  bool directional_joint() const {
    const auto version=text("version");
    return directional_channels_cross() || version=="1.22.0" || version=="1.23.0";
  }
  bool directional_cross() const {
    const auto version=text("version");
    return directional_joint() || version=="1.20.0" || version=="1.21.0";
  }
  bool directional_azimuth() const {
    const auto version=text("version");
    return directional_cross() || version=="1.18.0" || version=="1.19.0";
  }
  bool directional_transverse() const {
    const auto version=text("version");
    return directional_azimuth() || version=="1.16.0" || version=="1.17.0";
  }
  std::string text(const std::string &key,const std::string &fallback="") const;
  int integer(const std::string &key,int fallback=0) const;
  double real(const std::string &key,double fallback=0) const;
  bool boolean(const std::string &key,bool fallback=false) const;
  std::vector<double> numbers(const std::string &key) const;
  std::vector<int> integers(const std::string &key) const;
  std::vector<std::vector<double> > rows(const std::string &key,int width) const;
 private:
  std::weak_ptr<NativeLoad> parsed_;
  bool native_checked_=false;
};
} }
#endif
