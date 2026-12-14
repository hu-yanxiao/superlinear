/* Self-contained CPU + native CUDA FP64 SUS2 superlinear package. No native/training library. */
#ifdef PAIR_CLASS
PairStyle(sus2/embedded,PairSUS2Embedded);
#ifdef SUS2_SL_USE_CUDA
PairStyle(sus2/embedded/gpu,PairSUS2EmbeddedGPU);
#endif
#else
#ifndef LMP_PAIR_SUS2_EMBEDDED_H
#define LMP_PAIR_SUS2_EMBEDDED_H
#include "pair.h"
#include <array>
#include <memory>
#include <limits>
#include <string>
#include <vector>
namespace LAMMPS_NS {
namespace SUS2SL { struct Model; }
class PairSUS2Embedded : public Pair {
 public:
  explicit PairSUS2Embedded(class LAMMPS *);
  ~PairSUS2Embedded() override;
  void compute(int,int) override;
  void settings(int,char**) override;
  void coeff(int,char**) override;
  void init_style() override;
  double init_one(int,int) override;
  int pack_forward_comm(int,int*,double*,int,int*) override;
  void unpack_forward_comm(int,int,double*) override;
  int pack_reverse_comm(int,int,double*) override;
  void unpack_reverse_comm(int,int*,double*) override;
  double memory_usage() override;
 protected:
  const SUS2SL::Model& model_data() const;
  void validate_configuration();
  struct Embedded;
  std::unique_ptr<Embedded> embedded_;
  std::vector<int> type_map_;
  std::vector<std::string> model_elements_;
  std::string model_file_;
  std::string radial_mode_="direct";
  std::string device_="cpu";
  bool device_explicit_=false;
  double tabstep_=1e-3,cutoff_=0;
  std::size_t table_max_bytes_=std::numeric_limits<std::size_t>::max();
  bool radial_reported_=false;
  int profile_every_=0;
  unsigned long long profile_calls_=0;
  std::array<double,7> profile_seconds_{};
  std::array<double,5> profile_outer_seconds_{};
  std::array<unsigned long long,5> profile_radial_previous_{};
  void report_profile();
  void update_table_species();
  void allocate();
};

class PairSUS2EmbeddedGPU : public PairSUS2Embedded {
 public:
  explicit PairSUS2EmbeddedGPU(class LAMMPS *lmp) : PairSUS2Embedded(lmp) {
    device_ = "cuda";
    device_explicit_ = true;
  }
};
}
#endif
#endif
