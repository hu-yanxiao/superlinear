#ifndef LMP_SUS2_SL_CUDA_H
#define LMP_SUS2_SL_CUDA_H

#include <cstddef>
#include <cstdint>

namespace LAMMPS_NS {
namespace SUS2SL {

struct CudaProd {
  int a;
  int b;
  int out;
  double c;
};

struct CudaContraction {
  int src;
  int dst;
  double c;
};

struct CudaZBLConst {
  double screening_inv;
  double prefactor;
};

struct CudaPairColumn { int j,a,h,b,m; };
// A row owns one signed harmonic on both endpoints. Axial terms
// reference the self-corrected polar slots by a negative source index.
struct CudaEndpointRow { int dest,first,end,direct; };
struct CudaEndpointTerm { int feature,source,recv,send; };
struct CudaGenerator {
  enum { capacity=12 };
  int count,to[capacity],axis[capacity];
  double weight[capacity];
};
// Trivial layout so this can also live in a CUDA constant descriptor.
struct CudaMixPlan {
  int outputs,comm,j,columns,lanes;
  bool extended,adaptive,diagonal,gather,panel,shared_n,shared_o,tanh_activation,source_species;
  double rc_angular;
  const CudaPairColumn* keys;
  const CudaEndpointRow* endpoints;
  const CudaEndpointTerm* pull;
  int pull_count;
  const CudaGenerator* rot;
  const double *w,*amp;
  std::size_t amp_count;
};

struct CudaWBNRow { int physical,z,b,l; };
struct CudaWBNTerm { int a,b,w; double c; };
struct CudaWBN {
  int n=0;
  bool cross=false;
  CudaWBNRow* rows=nullptr;
  CudaWBNTerm* terms=nullptr;
  int* offset=nullptr;
  double* weights=nullptr;
};

struct CudaModelDesc {
  CudaWBN wbn;
  std::size_t wbn_weights=0,wbn_terms=0;
  CudaMixPlan mix{};

  // Core dimensions
  int species_count = 0;      // C
  int lmax = 0;               // 0..4
  int kmax = 0;               // K
  int radial_size = 0;        // R
  int radial_funcs = 0;       // F = K * (lmax + 1)
  int moments = 0;            // M
  int basic_count = 0;        // nb
  int scalar_count = 0;       // S

  // Cutoffs & radial basis
  double min_dist = 0.0;
  double max_dist = 0.0;
  double angular_max_dist = 0.0;
  double scaling = 1.0;
  double total_cutoff = 0.0;  // max(max_dist, max_zbl_outer)
  int rb_type = 0;            // 0 = RBChebyshev_sss, 1 = rational, 2 = asymmetric
  int cutoff_type = 0;        // 0 = legacy, 1 = polynomial
  int cutoff_p = 5;
  int scaling_mode = 3;       // 0=pair, 1=L, 2=K, 3=LK

  // Architecture flags
  bool gated = false;
  bool mix_basis = false;     // outer_radial_mode == "effect-mix-basis"
  bool mix_tanh = false;      // effect_gate_projection == "tanh-gate"
  bool species_readout = false;
  bool gate_readout_enabled = false;
  bool zbl_enabled = false;
  bool rank_fused_gate = false;
  bool rank_fused_outer = false;
  bool gate_type_all_ones = false;
  bool single_species_static = false;

  // Ranks & graph ranges
  int gate_rank = 0;
  int outer_rank = 0;
  int gate_begin = 0;
  int outer_begin = 0;
  int gate_prod_begin = 0;
  int gate_prod_end = 0;
  int outer_prod_begin = 0;
  int prod_count = 0;
  int gate_node_count = 0;    // Q
  int gate_graph_min_m = 0;
  int gate_graph_max_m = 0;
  int outer_graph_min_m = 0;
  int outer_graph_max_m = 0;

  // Host pointers (copied to device during cuda_create, not retained afterward)
  const double* scal_coeffs = nullptr;        int scal_size = 0;
  const double* gate_scal_coeffs = nullptr;   int gate_scal_size = 0;
  const double* outer_rad_c = nullptr;        // [F * R]
  const double* gate_rad_c = nullptr;         // [F * R] or nullptr (uses outer_rad_c)
  const double* gate_fused_rad_c = nullptr;   // [L * gate_rank * R] or nullptr
  const double* static_fused_rad_c = nullptr; // [K * L * outer_rank * R] or nullptr
  const double* effect_outer_type = nullptr;  // [C * F]
  const double* effect_gate_type = nullptr;   // [C * F]
  const double* effect_gate_add = nullptr;    // [C * F]
  const double* gate_rank_w = nullptr;        // [L * gate_rank * K]
  const double* outer_rank_w = nullptr;       // [L * outer_rank * K]
  const double* mix_inner_c = nullptr;        // [L * gate_rank * K * R]
  const double* mix_outer_c = nullptr;        // [L * outer_rank * (diagonal ? 1 : K) * R]
  const double* gate_weights_flat = nullptr;  // linear: [F * Q]; mix_tanh: [K * Q + F * K]
  const int* gate_nodes = nullptr;            // [Q]
  const double* gate_readout = nullptr;       // [Q]
  const double* species_coeffs = nullptr;     // [C]
  const double* shift_coeffs = nullptr;       // [C]
  const double* linear_coeffs = nullptr;      // [(species_readout ? C : 1) * S]
  const int* scalar_mapping = nullptr;        // [S]
  const std::int16_t* mu_m_to_basic = nullptr; // [F * 9]
  const CudaProd* products = nullptr;         // [prod_count]
  const CudaContraction* gate_contr = nullptr;  int gate_contr_count = 0;
  const CudaContraction* outer_contr = nullptr; int outer_contr_count = 0;
  const CudaZBLConst* zbl_consts = nullptr;   // [C * C]
  const double* zbl_inner = nullptr;          // [C * C]
  const double* zbl_outer = nullptr;          // [C * C]
};

struct CudaContext;

// The Kokkos CUDA pair borrows these device buffers for one step. They are
// owned by CudaContext and may move on the next call to cuda_prepare_device.
struct CudaDeviceStep {
  int *offsets=nullptr, *neighbors=nullptr, *types=nullptr;
  double *positions=nullptr, *forces=nullptr, *signal=nullptr, *adjoint=nullptr;
};
struct Model;
CudaContext* cuda_create_for_kokkos(const Model&, int device, int& width);
bool cuda_prepare_device(CudaContext*, int owned, int all, bool rebuild, std::size_t edges,
                         CudaDeviceStep&, char* error, std::size_t capacity);

int cuda_device_count();

CudaContext* cuda_create(const CudaModelDesc& desc, int device_id,
                         char* err_buf, std::size_t err_cap,
                         char* info_buf, std::size_t info_cap);

void cuda_destroy(CudaContext* ctx);

// Ensure host/device capacities for nlocal, nall, raw_edges; return pinned host pointers.
bool cuda_prepare_step(CudaContext* ctx, int nlocal, int nall,
                       bool rebuild_csr, std::size_t raw_edges,
                       double** h_x_out, int** h_type_out,
                       int** h_row_ptr_out, int** h_col_idx_out,
                       char* err_buf, std::size_t err_cap);

// Upload ghost_src[nghost] mapping on 1-rank reneighbor step for GPU-resident ghost sync.
bool cuda_set_ghost_map(CudaContext* ctx, int nghost, const int* ghost_src,
                        char* err_buf, std::size_t err_cap);

// Upload CSR (if rebuild_csr), upload x & type, run inner gate forward (if gated).
// If gated && !use_gpu_ghost_sync, D2H owned gate[0..nlocal*F) to *h_gate_out and sync.
bool cuda_begin(CudaContext* ctx, bool rebuild_csr, bool use_gpu_ghost_sync,
                double** h_gate_out, char* err_buf, std::size_t err_cap);

// Run outer pass:
//   - If gated: GPU ghost copy (use_gpu_ghost_sync) or H2D ghost slice h_gate[nlocal*F..nall*F)
//   - Outer forward -> graph fwd -> readout -> graph rev -> outer coord rev
//   - If gated && !use_gpu_ghost_sync: D2H ghost slice gate_adj[nlocal*F..nall*F) to *h_gate_adj_out and sync
bool cuda_outer(CudaContext* ctx, bool use_gpu_ghost_sync, bool eflag_atom,
                double** h_gate_adj_out, char* err_buf, std::size_t err_cap);

// Run finish pass:
//   - If gated: GPU ghost reverse-fold (use_gpu_ghost_sync) or H2D owned delta h_gate_adj[0..nlocal*F)
//   - Gate projection rev -> gate graph rev -> inner gate coord rev
//   - ZBL (if enabled)
//   - If fold_ghost_forces_on_gpu: fold d_f[nlocal..nall) into d_f[0..nlocal)
//   - D2H forces (nlocal*3 if folded else nall*3), energy, virial[6], optional site_energy[nlocal]
bool cuda_finish(CudaContext* ctx, bool use_gpu_ghost_sync,
                 bool fold_ghost_forces_on_gpu, bool eflag_atom,
                 const double** h_force_out, int* force_atoms_out,
                 const double** h_site_energy_out,
                 double* energy_out, double virial_out[6],
                 char* err_buf, std::size_t err_cap);

double cuda_memory_usage(const CudaContext* ctx);

} // namespace SUS2SL
} // namespace LAMMPS_NS

#endif
