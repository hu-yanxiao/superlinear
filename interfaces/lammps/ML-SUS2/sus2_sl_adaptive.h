#ifndef LMP_SUS2_SL_ADAPTIVE_H
#define LMP_SUS2_SL_ADAPTIVE_H
#include "sus2_sl_model.h"
#include "sus2_sl_radial.h"
namespace LAMMPS_NS { namespace SUS2SL {
class Adaptive {
 public:
  explicit Adaptive(const Model&);
  int signal_width() const;
  std::size_t storage_bytes() const {
    return sizeof(*this)+sizeof(double)*(amplitude_.capacity()+weight_.capacity()+tensor_.capacity()+
           scale_.capacity()+y_.capacity()+dy_.capacity()+phi_.capacity()+local_adj_.capacity()+
           rq_.capacity()+basis_cache_.capacity()+model_.radial_coeffs.capacity())+
           sizeof(int)*(gate_nodes_.capacity()+model_.scalar_mapping.capacity())+
           sizeof(Product)*model_.products.capacity()+sizeof(std::array<int,3>)*model_.basic.capacity();
  }
  std::size_t cached_radial_width() const;
  int projection_width() const { return projection_rows_; }
  void project(const double*, double*) const;
  void project_cloud(int n,const unsigned char* active,const int* types,const double* raw,
                     double* values,const double* seeds,double* adj,
                     std::vector<double>& scratch) const;
  void prepare_coefficients(double*, int source_type) const;
  void project_reverse(const double*, double*, const double* projected=nullptr) const;
  int mix_projection_start(int l,int o) const {return (l*(shared_o_?1:o_)+(shared_o_?0:o))*mix_lanes_;}
  bool has_tensor() const {return tl_>0;}
  double mix_tensor(int l,int o,int component,const double* raw,double adjoint=0,double* raw_adj=nullptr) const;
  int feature_moment_index(int feature) const;
  void edge(Radial&,const std::array<double,3>& d,int type_i,int type_j,
            const double* signal,std::vector<double>& value,
            std::vector<double>& coord_der,std::vector<double>& signal_der, bool derivatives=true, const double* adj=nullptr, double* signal_adj=nullptr, const double* projected=nullptr, double* projection_adj=nullptr, double* cached_radial=nullptr, bool cached_ready=false,
            double* moments=nullptr,std::array<double,3>* gradient=nullptr) const;
 private:
  Model model_;
  int q_,o_,g_,tl_,latent_,rows_,width_,scaling_map_;
  bool mix_=false, shared_o_=false;
  int projection_rows_=0,mix_lanes_=0;
  bool shared_n_,species_,tanh_,coefficient_cache_=false;
  std::vector<double> amplitude_,weight_,tensor_,scale_;
  mutable std::vector<double> y_,dy_,phi_,local_adj_,rq_;
  mutable std::vector<double> basis_cache_;
  std::vector<int> gate_nodes_;
};
} }
#endif
