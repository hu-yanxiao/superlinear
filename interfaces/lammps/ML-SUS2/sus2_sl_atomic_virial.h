#ifndef LMP_SUS2_SL_ATOMIC_VIRIAL_H
#define LMP_SUS2_SL_ATOMIC_VIRIAL_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <new>
#include <vector>

namespace LAMMPS_NS { namespace SUS2SL {

// Storage exists only after the first per-atom request. Coordinates are
// relative displacements of actual neighbor-list images, never wrapped atom
// positions. Even two images with the same owner can have different levers.
using VirialRows = std::array<std::vector<double>, 3>;
using VirialTensor = std::array<double, 9>; // row major until LAMMPS export

struct VirialSlice {
  std::vector<VirialTensor> w;
  VirialRows gate;

  void resize(std::size_t n, std::size_t features) {
    w.assign(n, VirialTensor{});
    for (auto& row : gate) row.assign(n * features, 0.);
  }

  // d = r_j - r_i, grad = dU_i/dd. The velocity in the energy current
  // is v_j. Put this term on j, with displacement as the first index.
  void endpoint(int j, double x, double y, double z, double gx, double gy, double gz) {
    auto& t = w[j];
    t[0] -= x*gx; t[1] -= x*gy; t[2] -= x*gz;
    t[3] -= y*gx; t[4] -= y*gy; t[5] -= y*gz;
    t[6] -= z*gx; t[7] -= z*gy; t[8] -= z*gz;
  }

  // The packed kernels have the unscattered derivative in [feature,lane].
  // Retain its three spatial moments before different centers are summed.
  void packed(int first, int count, int width, const int *j, const unsigned char *active,
              const double *dx, const double *dy, const double *dz, const double (*src)[8],
              const double *ci, const double *const *coupling) {
    for (int p=0; p<count; ++p) if (active[p]) {
      const std::size_t off=std::size_t(j[p])*width;
      const double x=dx[first+p], y=dy[first+p], z=dz[first+p];
      double *a=gate[0].data()+off, *b=gate[1].data()+off, *c=gate[2].data()+off;
      for (int k=0; k<width; ++k) {
        const double s=(ci[k]*coupling[p][k])*src[k][p];
        a[k]+=x*s; b[k]+=y*s; c[k]+=z*s;
      }
    }
  }

  std::size_t bytes() const {
    std::size_t n=w.capacity()*sizeof(VirialTensor);
    for (const auto& row : gate) n+=row.capacity()*sizeof(double);
    return n;
  }
};

struct AtomicVirial : VirialSlice {
  VirialRows projected, direction;
  std::vector<double> signal, projection, source;
  std::vector<std::array<double,3>> force;
  std::vector<VirialSlice> threads;

  void reset(std::size_t n, int width, int pw, int dw, int nt) {
    resize(n,width);
    // Only the blocked kernels use parallel scatter. The master writes
    // directly into this slice, all other threads own disjoint arrays.
    threads.resize(nt-1);
    for (auto& local : threads) local.resize(n,width);
    for (auto& a : projected) a.assign(n*pw,0.);
    for (auto& a : direction) a.assign(n*dw,0.);
    signal.resize(width);
    projection.resize(pw);
    source.resize(std::size_t(4)*dw);
  }

  VirialSlice& slice(int tid) { return tid ? threads[tid-1] : *this; }
  void reduce() {
    for (auto& local : threads) {
      for (std::size_t i=0; i<w.size(); ++i)
        for (int k=0; k<9; ++k) w[i][k]+=local.w[i][k];
      for (int a=0; a<3; ++a)
        for (std::size_t k=0; k<gate[a].size(); ++k) gate[a][k]+=local.gate[a][k];
    }
  }

  // Scatter the per-edge signal and its spatial moments in one pass.
  // The derivative at the receiver has zero lever, so only the source
  // channel needs this split (also for the two-ended directional gate).
  static void scatter(VirialRows& rows, const std::array<double,3>& d, int j, int width,
                      const double *edge, double *dst) {
    if(!width)return;
    const auto off=std::size_t(j)*width;
    double *a=rows[0].data()+off, *b=rows[1].data()+off, *c=rows[2].data()+off;
    for (int k=0; k<width; ++k) {
      const double s=edge[k];
      dst[off+k]+=s;
      a[k]+=d[0]*s; b[k]+=d[1]*s; c[k]+=d[2]*s;
    }
  }

  void feature(std::size_t k, const std::array<double,3>& d, double seed) {
    for (int a=0; a<3; ++a) gate[a][k]+=d[a]*seed;
  }

  double* clear_source(int width, int lane=0) {
    auto *p=source.data()+std::size_t(lane)*width;
    std::fill_n(p,width,0.);
    return p;
  }

  // For the scalar/Adaptive and mix-basis kernels keep only *primitive*
  // adjoints, not three more product graphs or any per-edge Jacobians.
  // Each lane is one spatial lever component. Padding to four doubles
  // allows a single AVX2 operation without requiring AVX or aligned loads.
  using Lane = std::array<double,4>;
  using Gradient = std::array<Lane,3>;
  std::vector<Lane> panel;
  int columns=0;

  void plan_panel(std::size_t n, int count) {
    columns=0;
    const std::size_t max_lanes=(64*1024*1024)/sizeof(Lane);
    if(!n || count<=0 || n>max_lanes/std::size_t(count))return;
    try {
      panel.resize(n*count);
      columns=count;
    } catch(const std::bad_alloc&) {
      // This optimization is optional. The three streaming pulls are exact.
      std::vector<Lane>().swap(panel);
    }
  }

  void save_row(int axis, int n, const double *adj, int stride, int first) {
    for(int i=0;i<n;++i) {
      const double* row=adj+std::size_t(i)*stride+first;
      Lane* dst=panel.data()+std::size_t(i)*columns;
      for(int b=0;b<columns;++b)dst[b][axis]=row[b];
    }
  }

  static void add_gradient(Gradient& g,const Lane& seed,double x,double y,double z) {
    #pragma omp simd
    for(int a=0;a<4;++a) {
      g[0][a]+=seed[a]*x;
      g[1][a]+=seed[a]*y;
      g[2][a]+=seed[a]*z;
    }
  }

  void edge_correction(int j,int k,const Gradient& g) {
    for(int a=0;a<3;++a)for(int q=0;q<3;++q) {
      w[j][3*a+q]+=g[q][a];
      w[k][3*a+q]-=g[q][a];
    }
  }

  // LAMMPS tensors are xx yy zz xy xz yz [yx zx zy]. Its stress computes
  // apply the minus sign, pressure conversion and reverse communication.
  void emit(double **v, double **cv) const {
    for (std::size_t j=0; j<w.size(); ++j) {
      const auto& t=w[j];
      if (cv) {
        auto *p=cv[j];
        p[0]+=t[0]; p[1]+=t[4]; p[2]+=t[8]; p[3]+=t[1]; p[4]+=t[2];
        p[5]+=t[5]; p[6]+=t[3]; p[7]+=t[6]; p[8]+=t[7];
      }
      if (v) {
        auto *p=v[j];
        p[0]+=t[0]; p[1]+=t[4]; p[2]+=t[8];
        p[3]+=.5*(t[1]+t[3]); p[4]+=.5*(t[2]+t[6]); p[5]+=.5*(t[5]+t[7]);
      }
    }
  }
  std::size_t bytes() const {
    auto n=VirialSlice::bytes()+force.capacity()*sizeof(force[0])+panel.capacity()*sizeof(Lane);
    for (const auto& local : threads) n+=local.bytes();
    for (const auto& row : projected) n+=row.capacity()*sizeof(double);
    for (const auto& row : direction) n+=row.capacity()*sizeof(double);
    return n+(signal.capacity()+projection.capacity()+source.capacity())*sizeof(double);
  }
};

} }
#endif
