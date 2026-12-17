#ifndef LMP_SUS2_SL_FAST_OPS_H
#define LMP_SUS2_SL_FAST_OPS_H

#include <array>
#include <cmath>
#include "sus2_sl_lane_warp.h"
#include <cstdint>
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if __has_include("sus2_sl_warp.h")
#include "sus2_sl_warp.h"
#else
#include "../../../src/sus2_sl_warp.h"
#endif

namespace LAMMPS_NS {
namespace SUS2SL {
namespace fast_ops {

constexpr int kMaxFastL = 6;
constexpr int kMaxFastH = (kMaxFastL + 1) * (kMaxFastL + 1); // 49
constexpr int kMaxFastR = 64;
constexpr int kMaxFastF = 64;

inline int sh_idx(int l, int m) { return l * l + l + m; }

struct RealSHTable {
  double norm_signed[kMaxFastH];
  double inv_d[kMaxFastL + 1];
  double dfact_sign[kMaxFastL + 1];
  RealSHTable() {
    for (int i = 0; i < kMaxFastH; ++i) norm_signed[i] = 0.0;
    const double pi = std::acos(-1.0);
    const double sqrt2 = std::sqrt(2.0);
    for (int l = 0; l <= kMaxFastL; ++l) {
      for (int m = 0; m <= l; ++m) {
        double ratio = 1.0;
        for (int a = l - m + 1; a <= l + m; ++a) ratio /= static_cast<double>(a);
        const double n = std::sqrt((2.0 * l + 1.0) * ratio / (4.0 * pi));
        const double f = m ? (sqrt2 * ((m & 1) ? -1.0 : 1.0)) : 1.0;
        norm_signed[sh_idx(l, m)] = n * f;
      }
    }
    inv_d[0] = 0.0;
    for (int d = 1; d <= kMaxFastL; ++d) inv_d[d] = 1.0 / static_cast<double>(d);
    dfact_sign[0] = 1.0;
    for (int m = 1; m <= kMaxFastL; ++m) {
      dfact_sign[m] = -static_cast<double>(2 * m - 1) * dfact_sign[m - 1];
    }
  }
};

inline const RealSHTable& real_sh_table() {
  static const RealSHTable tbl;
  return tbl;
}

// Exact real solid-harmonic recurrence for 8 edges simultaneously (SIMD Lane8).
// Outputs:
//   y[h][lane]   for h in [0, (L+1)^2)
//   if Derivatives: dyx[h][lane], dyy[h][lane], dyz[h][lane]
template <bool Derivatives>
inline void eval_real_sh_lane8(
    const double* __restrict ux,
    const double* __restrict uy,
    const double* __restrict uz,
    const double* __restrict inv_r,
    int L,
    double (* __restrict y)[8],
    double (* __restrict dyx)[8],
    double (* __restrict dyy)[8],
    double (* __restrict dyz)[8]) {
  const auto& tbl = real_sh_table();

  // Compute C_m(ux,uy), S_m(ux,uy) = Re/Im of (ux + i*uy)^m
  double C[kMaxFastL + 1][8];
  double S[kMaxFastL + 1][8];
  #pragma omp simd
  for (int p = 0; p < 8; ++p) {
    C[0][p] = 1.0;
    S[0][p] = 0.0;
  }
  for (int m = 1; m <= L; ++m) {
    #pragma omp simd
    for (int p = 0; p < 8; ++p) {
      C[m][p] = ux[p] * C[m - 1][p] - uy[p] * S[m - 1][p];
      S[m][p] = ux[p] * S[m - 1][p] + uy[p] * C[m - 1][p];
    }
  }

  double one_m_uz2[8];
  if (Derivatives) {
    #pragma omp simd
    for (int p = 0; p < 8; ++p) {
      one_m_uz2[p] = 1.0 - uz[p] * uz[p];
    }
  }

  for (int m = 0; m <= L; ++m) {
    const double dm = static_cast<double>(m);
    const double R_mm_c = tbl.dfact_sign[m];

    // Helper lambda to emit (l, m) and (l, -m)
    auto emit_l = [&](int l, const double* __restrict Rv, const double* __restrict Rzv) {
      const int hp = sh_idx(l, m);
      const double ns = tbl.norm_signed[hp];
      if (m == 0) {
        #pragma omp simd
        for (int p = 0; p < 8; ++p) {
          const double r_val = Rv[p];
          y[hp][p] = ns * r_val;
          if (Derivatives) {
            const double s_ir = ns * inv_r[p];
            const double rz = Rzv[p];
            const double cr = uz[p] * rz;
            dyx[hp][p] = -s_ir * cr * ux[p];
            dyy[hp][p] = -s_ir * cr * uy[p];
            dyz[hp][p] = s_ir * one_m_uz2[p] * rz;
          }
        }
      } else {
        const int hm = sh_idx(l, -m);
        #pragma omp simd
        for (int p = 0; p < 8; ++p) {
          const double r_val = Rv[p];
          const double cm = C[m][p];
          const double sm = S[m][p];
          y[hp][p] = ns * r_val * cm;
          y[hm][p] = ns * r_val * sm;
          if (Derivatives) {
            const double s_ir = ns * inv_r[p];
            const double rz = Rzv[p];
            const double cr = dm * r_val + uz[p] * rz;
            const double cz = one_m_uz2[p] * rz - dm * uz[p] * r_val;
            const double dCdx = dm * C[m - 1][p];
            const double dCdy = -dm * S[m - 1][p];
            const double dSdx = dm * S[m - 1][p];
            const double dSdy = dm * C[m - 1][p];
            dyx[hp][p] = s_ir * (r_val * dCdx - cr * ux[p] * cm);
            dyy[hp][p] = s_ir * (r_val * dCdy - cr * uy[p] * cm);
            dyz[hp][p] = s_ir * cz * cm;
            dyx[hm][p] = s_ir * (r_val * dSdx - cr * ux[p] * sm);
            dyy[hm][p] = s_ir * (r_val * dSdy - cr * uy[p] * sm);
            dyz[hm][p] = s_ir * cz * sm;
          }
        }
      }
    };

    double R_p2[8], Rz_p2[8];
    #pragma omp simd
    for (int p = 0; p < 8; ++p) {
      R_p2[p] = R_mm_c;
      Rz_p2[p] = 0.0;
    }
    emit_l(m, R_p2, Rz_p2);

    if (m < L) {
      const double c1 = static_cast<double>(2 * m + 1);
      double R_p1[8], Rz_p1[8];
      #pragma omp simd
      for (int p = 0; p < 8; ++p) {
        R_p1[p] = c1 * uz[p] * R_mm_c;
        Rz_p1[p] = c1 * R_mm_c;
      }
      emit_l(m + 1, R_p1, Rz_p1);

      for (int l = m + 2; l <= L; ++l) {
        const double A = static_cast<double>(2 * l - 1);
        const double B = static_cast<double>(l + m - 1);
        const double invD = tbl.inv_d[l - m];
        double R_cur[8], Rz_cur[8];
        #pragma omp simd
        for (int p = 0; p < 8; ++p) {
          R_cur[p] = (A * uz[p] * R_p1[p] - B * R_p2[p]) * invD;
          if (Derivatives) {
            Rz_cur[p] = (A * (R_p1[p] + uz[p] * Rz_p1[p]) - B * Rz_p2[p]) * invD;
          }
        }
        emit_l(l, R_cur, Rz_cur);
        #pragma omp simd
        for (int p = 0; p < 8; ++p) {
          R_p2[p] = R_p1[p];
          R_p1[p] = R_cur[p];
          if (Derivatives) {
            Rz_p2[p] = Rz_p1[p];
            Rz_p1[p] = Rz_cur[p];
          }
        }
      }
    }
  }
}

// Single-edge exact real solid-harmonic evaluator (replaces std::complex harmonics).
template <bool Derivatives>
inline void eval_real_sh_scalar(
    double ux, double uy, double uz, double inv_r, int L,
    double* __restrict y, double* __restrict dy) {
  const auto& tbl = real_sh_table();
  double C[kMaxFastL + 1], S[kMaxFastL + 1];
  C[0] = 1.0; S[0] = 0.0;
  for (int m = 1; m <= L; ++m) {
    C[m] = ux * C[m - 1] - uy * S[m - 1];
    S[m] = ux * S[m - 1] + uy * C[m - 1];
  }
  const double one_m_uz2 = 1.0 - uz * uz;
  for (int m = 0; m <= L; ++m) {
    const double dm = static_cast<double>(m);
    const double dCdx = m ? dm * C[m - 1] : 0.0;
    const double dCdy = m ? -dm * S[m - 1] : 0.0;
    const double dSdx = m ? dm * S[m - 1] : 0.0;
    const double dSdy = m ? dm * C[m - 1] : 0.0;

    auto emit = [&](int l, double R, double Rz) {
      const int hp = sh_idx(l, m);
      const double ns = tbl.norm_signed[hp];
      if (m == 0) {
        y[hp] = ns * R;
        if (Derivatives) {
          const double s_ir = ns * inv_r;
          const double cr = uz * Rz;
          dy[3 * hp + 0] = -s_ir * cr * ux;
          dy[3 * hp + 1] = -s_ir * cr * uy;
          dy[3 * hp + 2] = s_ir * one_m_uz2 * Rz;
        }
      } else {
        const int hm = sh_idx(l, -m);
        const double cm = C[m], sm = S[m];
        y[hp] = ns * R * cm;
        y[hm] = ns * R * sm;
        if (Derivatives) {
          const double s_ir = ns * inv_r;
          const double cr = dm * R + uz * Rz;
          const double cz = one_m_uz2 * Rz - dm * uz * R;
          dy[3 * hp + 0] = s_ir * (R * dCdx - cr * ux * cm);
          dy[3 * hp + 1] = s_ir * (R * dCdy - cr * uy * cm);
          dy[3 * hp + 2] = s_ir * cz * cm;
          dy[3 * hm + 0] = s_ir * (R * dSdx - cr * ux * sm);
          dy[3 * hm + 1] = s_ir * (R * dSdy - cr * uy * sm);
          dy[3 * hm + 2] = s_ir * cz * sm;
        }
      }
    };

    double R_p2 = tbl.dfact_sign[m], Rz_p2 = 0.0;
    emit(m, R_p2, Rz_p2);
    if (m < L) {
      const double c1 = static_cast<double>(2 * m + 1);
      double R_p1 = c1 * uz * R_p2;
      double Rz_p1 = c1 * R_p2;
      emit(m + 1, R_p1, Rz_p1);
      for (int l = m + 2; l <= L; ++l) {
        const double A = static_cast<double>(2 * l - 1);
        const double B = static_cast<double>(l + m - 1);
        const double invD = tbl.inv_d[l - m];
        const double R_cur = (A * uz * R_p1 - B * R_p2) * invD;
        const double Rz_cur = Derivatives ? (A * (R_p1 + uz * Rz_p1) - B * Rz_p2) * invD : 0.0;
        emit(l, R_cur, Rz_cur);
        R_p2 = R_p1; R_p1 = R_cur;
        Rz_p2 = Rz_p1; Rz_p1 = Rz_cur;
      }
    }
  }
}

// Register-only unrolled L=3 real solid harmonics for 8 edges (values only).
// Exact algebraic match to eval_real_sh_scalar (Condon-Shortley, real SH).
inline void eval_real_sh_L3_lane8(
    const double* __restrict ux,
    const double* __restrict uy,
    const double* __restrict uz,
    double (* __restrict y)[8]) {
  static const double pi = std::acos(-1.0);
  static const double c00 = std::sqrt(1.0 / (4.0 * pi));
  static const double c10 = std::sqrt(3.0 / (4.0 * pi));
  static const double c11 = std::sqrt(3.0 / (4.0 * pi));
  static const double c20 = 0.5 * std::sqrt(5.0 / (4.0 * pi));
  static const double c21 = std::sqrt(15.0 / (4.0 * pi));
  static const double c22 = 0.5 * std::sqrt(15.0 / (4.0 * pi));
  static const double c30 = 0.5 * std::sqrt(7.0 / (4.0 * pi));
  static const double c31 = 0.25 * std::sqrt(21.0 / (2.0 * pi));
  static const double c32 = 0.5 * std::sqrt(105.0 / (4.0 * pi));
  static const double c33 = 0.25 * std::sqrt(35.0 / (2.0 * pi));

  #pragma omp simd
  for (int p = 0; p < 8; ++p) {
    const double x = ux[p], yv = uy[p], z = uz[p];
    const double x2 = x * x, y2 = yv * yv, z2 = z * z;
    const double rxy2 = x2 + y2;
    const double c2 = x2 - y2;
    const double s2 = 2.0 * x * yv;
    const double q31 = 4.0 * z2 - rxy2;
    const double c21z = c21 * z;
    const double c31q = c31 * q31;
    const double c32z = c32 * z;

    y[0][p]  = c00;
    y[1][p]  = c11 * yv;
    y[2][p]  = c10 * z;
    y[3][p]  = c11 * x;
    y[4][p]  = c22 * s2;
    y[5][p]  = c21z * yv;
    y[6][p]  = c20 * (2.0 * z2 - rxy2);
    y[7][p]  = c21z * x;
    y[8][p]  = c22 * c2;
    y[9][p]  = c33 * yv * (3.0 * x2 - y2);
    y[10][p] = c32z * s2;
    y[11][p] = c31q * yv;
    y[12][p] = c30 * z * (2.0 * z2 - 3.0 * rxy2);
    y[13][p] = c31q * x;
    y[14][p] = c32z * c2;
    y[15][p] = c33 * x * (x2 - 3.0 * y2);
  }
}

// Register-only Euler-identity adjoint VJP for L=3 real solid harmonics.
// Computes g = dE_dr * u + sum_{l=1..3,m} y_adj[l,m] * grad_r Y_{l,m}(u)
// without ever materializing dyx/dyy/dyz!
inline void backprop_real_sh_L3_lane8(
    const double* __restrict ux,
    const double* __restrict uy,
    const double* __restrict uz,
    const double* __restrict inv_r,
    const double* __restrict dE_dr,
    const double (* __restrict y)[8],
    const double (* __restrict ya)[8],
    double* __restrict gx,
    double* __restrict gy,
    double* __restrict gz) {
  static const double pi = std::acos(-1.0);
  static const double c10 = std::sqrt(3.0 / (4.0 * pi));
  static const double c11 = std::sqrt(3.0 / (4.0 * pi));
  static const double c20 = 0.5 * std::sqrt(5.0 / (4.0 * pi));
  static const double c21 = std::sqrt(15.0 / (4.0 * pi));
  static const double c22 = 0.5 * std::sqrt(15.0 / (4.0 * pi));
  static const double c30 = 0.5 * std::sqrt(7.0 / (4.0 * pi));
  static const double c31 = 0.25 * std::sqrt(21.0 / (2.0 * pi));
  static const double c32 = 0.5 * std::sqrt(105.0 / (4.0 * pi));
  static const double c33 = 0.25 * std::sqrt(35.0 / (2.0 * pi));

  #pragma omp simd
  for (int p = 0; p < 8; ++p) {
    const double x = ux[p], yv = uy[p], z = uz[p], ir = inv_r[p];
    const double x2 = x * x, y2 = yv * yv, z2 = z * z;
    const double rxy2 = x2 + y2;
    const double c2 = x2 - y2;
    const double s2 = 2.0 * x * yv;
    const double xy = x * yv, xz = x * z, yz = yv * z;
    const double q31 = 4.0 * z2 - rxy2;

    const double a1 = ya[1][p],  a2 = ya[2][p],  a3 = ya[3][p];
    const double a4 = ya[4][p],  a5 = ya[5][p],  a6 = ya[6][p],  a7 = ya[7][p],  a8 = ya[8][p];
    const double a9 = ya[9][p],  a10 = ya[10][p], a11 = ya[11][p], a12 = ya[12][p];
    const double a13 = ya[13][p], a14 = ya[14][p], a15 = ya[15][p];

    const double dot1 = a1 * y[1][p] + a2 * y[2][p] + a3 * y[3][p];
    const double dot2 = a4 * y[4][p] + a5 * y[5][p] + a6 * y[6][p] + a7 * y[7][p] + a8 * y[8][p];
    const double dot3 = a9 * y[9][p] + a10 * y[10][p] + a11 * y[11][p] + a12 * y[12][p]
                      + a13 * y[13][p] + a14 * y[14][p] + a15 * y[15][p];
    const double y_dot = dot1 + 2.0 * dot2 + 3.0 * dot3;

    const double gx_u = c11 * a3
                      + c21 * z * a7
                      + (2.0 * c22) * (x * a8 + yv * a4)
                      - (2.0 * c20) * x * a6
                      - (6.0 * c30) * xz * a12
                      + c31 * ((q31 - 2.0 * x2) * a13 - 2.0 * xy * a11)
                      + (2.0 * c32) * (xz * a14 + yz * a10)
                      + (3.0 * c33) * (c2 * a15 + s2 * a9);

    const double gy_u = c11 * a1
                      + c21 * z * a5
                      + (2.0 * c22) * (x * a4 - yv * a8)
                      - (2.0 * c20) * yv * a6
                      - (6.0 * c30) * yz * a12
                      + c31 * (-2.0 * xy * a13 + (q31 - 2.0 * y2) * a11)
                      + (2.0 * c32) * (xz * a10 - yz * a14)
                      + (3.0 * c33) * (c2 * a9 - s2 * a15);

    const double gz_u = c10 * a2
                      + c21 * (x * a7 + yv * a5)
                      + (4.0 * c20) * z * a6
                      + c30 * (6.0 * z2 - 3.0 * rxy2) * a12
                      + (8.0 * c31) * (xz * a13 + yz * a11)
                      + c32 * (c2 * a14 + s2 * a10);

    const double rad = dE_dr[p] - ir * y_dot;
    gx[p] = rad * x + ir * gx_u;
    gy[p] = rad * yv + ir * gy_u;
    gz[p] = rad * z + ir * gz_u;
  }
}

// Register-only unrolled L=4 (25-component) real solid harmonics for 8 edges (values only).
// Exact algebraic match to eval_real_sh_scalar (Condon-Shortley, homogeneous degree-l polynomials).
inline void eval_real_sh_L4_lane8(
    const double* __restrict ux,
    const double* __restrict uy,
    const double* __restrict uz,
    double (* __restrict y)[8]) {
  static const double pi = std::acos(-1.0);
  static const double c00 = std::sqrt(1.0 / (4.0 * pi));
  static const double c10 = std::sqrt(3.0 / (4.0 * pi));
  static const double c11 = std::sqrt(3.0 / (4.0 * pi));
  static const double c20 = 0.5 * std::sqrt(5.0 / (4.0 * pi));
  static const double c21 = std::sqrt(15.0 / (4.0 * pi));
  static const double c22 = 0.5 * std::sqrt(15.0 / (4.0 * pi));
  static const double c30 = 0.5 * std::sqrt(7.0 / (4.0 * pi));
  static const double c31 = 0.25 * std::sqrt(21.0 / (2.0 * pi));
  static const double c32 = 0.5 * std::sqrt(105.0 / (4.0 * pi));
  static const double c33 = 0.25 * std::sqrt(35.0 / (2.0 * pi));
  static const double c40 = 0.125 * std::sqrt(9.0 / (4.0 * pi));
  static const double c41 = 0.25 * std::sqrt(45.0 / (2.0 * pi));
  static const double c42 = 0.25 * std::sqrt(45.0 / (4.0 * pi));
  static const double c43 = 0.25 * std::sqrt(315.0 / (2.0 * pi));
  static const double c44 = 0.125 * std::sqrt(315.0 / (4.0 * pi));

  #pragma omp simd
  for (int p = 0; p < 8; ++p) {
    const double x = ux[p], yv = uy[p], z = uz[p];
    const double x2 = x * x, y2 = yv * yv, z2 = z * z;
    const double rxy2 = x2 + y2;
    const double c2 = x2 - y2;
    const double s2 = 2.0 * x * yv;
    const double c3 = x * (x2 - 3.0 * y2);
    const double s3 = yv * (3.0 * x2 - y2);
    const double c4 = c2 * c2 - s2 * s2;
    const double s4 = 2.0 * c2 * s2;
    const double q31 = 4.0 * z2 - rxy2;
    const double q41 = 4.0 * z2 - 3.0 * rxy2;
    const double q42 = 6.0 * z2 - rxy2;
    const double c21z = c21 * z;
    const double c31q = c31 * q31;
    const double c32z = c32 * z;
    const double c41zq = c41 * z * q41;
    const double c42q = c42 * q42;
    const double c43z = c43 * z;

    y[0][p]  = c00;
    y[1][p]  = c11 * yv;
    y[2][p]  = c10 * z;
    y[3][p]  = c11 * x;
    y[4][p]  = c22 * s2;
    y[5][p]  = c21z * yv;
    y[6][p]  = c20 * (2.0 * z2 - rxy2);
    y[7][p]  = c21z * x;
    y[8][p]  = c22 * c2;
    y[9][p]  = c33 * s3;
    y[10][p] = c32z * s2;
    y[11][p] = c31q * yv;
    y[12][p] = c30 * z * (2.0 * z2 - 3.0 * rxy2);
    y[13][p] = c31q * x;
    y[14][p] = c32z * c2;
    y[15][p] = c33 * c3;
    y[16][p] = c44 * s4;
    y[17][p] = c43z * s3;
    y[18][p] = c42q * s2;
    y[19][p] = c41zq * yv;
    y[20][p] = c40 * (8.0 * z2 * z2 - 24.0 * z2 * rxy2 + 3.0 * rxy2 * rxy2);
    y[21][p] = c41zq * x;
    y[22][p] = c42q * c2;
    y[23][p] = c43z * c3;
    y[24][p] = c44 * c4;
  }
}

// Register-only Euler-identity adjoint VJP for L=4 (25-component) real solid harmonics.
// Computes g = dE_dr * u + sum_{l=1..4,m} y_adj[l,m] * grad_r Y_{l,m}(u)
// without ever materializing dyx/dyy/dyz!
inline void backprop_real_sh_L4_lane8(
    const double* __restrict ux,
    const double* __restrict uy,
    const double* __restrict uz,
    const double* __restrict inv_r,
    const double* __restrict dE_dr,
    const double (* __restrict y)[8],
    const double (* __restrict ya)[8],
    double* __restrict gx,
    double* __restrict gy,
    double* __restrict gz) {
  static const double pi = std::acos(-1.0);
  static const double c10 = std::sqrt(3.0 / (4.0 * pi));
  static const double c11 = std::sqrt(3.0 / (4.0 * pi));
  static const double c20 = 0.5 * std::sqrt(5.0 / (4.0 * pi));
  static const double c21 = std::sqrt(15.0 / (4.0 * pi));
  static const double c22 = 0.5 * std::sqrt(15.0 / (4.0 * pi));
  static const double c30 = 0.5 * std::sqrt(7.0 / (4.0 * pi));
  static const double c31 = 0.25 * std::sqrt(21.0 / (2.0 * pi));
  static const double c32 = 0.5 * std::sqrt(105.0 / (4.0 * pi));
  static const double c33 = 0.25 * std::sqrt(35.0 / (2.0 * pi));
  static const double c40 = 0.125 * std::sqrt(9.0 / (4.0 * pi));
  static const double c41 = 0.25 * std::sqrt(45.0 / (2.0 * pi));
  static const double c42 = 0.25 * std::sqrt(45.0 / (4.0 * pi));
  static const double c43 = 0.25 * std::sqrt(315.0 / (2.0 * pi));
  static const double c44 = 0.125 * std::sqrt(315.0 / (4.0 * pi));

  #pragma omp simd
  for (int p = 0; p < 8; ++p) {
    const double x = ux[p], yv = uy[p], z = uz[p], ir = inv_r[p];
    const double x2 = x * x, y2 = yv * yv, z2 = z * z;
    const double rxy2 = x2 + y2;
    const double c2 = x2 - y2;
    const double s2 = 2.0 * x * yv;
    const double c3 = x * (x2 - 3.0 * y2);
    const double s3 = yv * (3.0 * x2 - y2);
    const double xy = x * yv, xz = x * z, yz = yv * z;
    const double q31 = 4.0 * z2 - rxy2;
    const double q41 = 4.0 * z2 - 3.0 * rxy2;
    const double q42 = 6.0 * z2 - rxy2;

    const double a1 = ya[1][p],   a2 = ya[2][p],   a3 = ya[3][p];
    const double a4 = ya[4][p],   a5 = ya[5][p],   a6 = ya[6][p],   a7 = ya[7][p],   a8 = ya[8][p];
    const double a9 = ya[9][p],   a10 = ya[10][p], a11 = ya[11][p], a12 = ya[12][p];
    const double a13 = ya[13][p], a14 = ya[14][p], a15 = ya[15][p];
    const double a16 = ya[16][p], a17 = ya[17][p], a18 = ya[18][p], a19 = ya[19][p], a20 = ya[20][p];
    const double a21 = ya[21][p], a22 = ya[22][p], a23 = ya[23][p], a24 = ya[24][p];

    const double dot1 = a1 * y[1][p] + a2 * y[2][p] + a3 * y[3][p];
    const double dot2 = a4 * y[4][p] + a5 * y[5][p] + a6 * y[6][p] + a7 * y[7][p] + a8 * y[8][p];
    const double dot3 = a9 * y[9][p] + a10 * y[10][p] + a11 * y[11][p] + a12 * y[12][p]
                      + a13 * y[13][p] + a14 * y[14][p] + a15 * y[15][p];
    const double dot4 = a16 * y[16][p] + a17 * y[17][p] + a18 * y[18][p] + a19 * y[19][p]
                      + a20 * y[20][p] + a21 * y[21][p] + a22 * y[22][p] + a23 * y[23][p]
                      + a24 * y[24][p];
    const double y_dot = dot1 + 2.0 * dot2 + 3.0 * dot3 + 4.0 * dot4;

    const double gx_u = c11 * a3
                      + c21 * z * a7
                      + (2.0 * c22) * (x * a8 + yv * a4)
                      - (2.0 * c20) * x * a6
                      - (6.0 * c30) * xz * a12
                      + c31 * ((q31 - 2.0 * x2) * a13 - 2.0 * xy * a11)
                      + (2.0 * c32) * (xz * a14 + yz * a10)
                      + (3.0 * c33) * (c2 * a15 + s2 * a9)
                      - (12.0 * c40) * q31 * x * a20
                      + c41 * z * ((q41 - 6.0 * x2) * a21 - 6.0 * xy * a19)
                      + (2.0 * c42) * (2.0 * x * (3.0 * z2 - x2) * a22 + yv * (q42 - 2.0 * x2) * a18)
                      + (3.0 * c43) * z * (c2 * a23 + s2 * a17)
                      + (4.0 * c44) * (c3 * a24 + s3 * a16);

    const double gy_u = c11 * a1
                      + c21 * z * a5
                      + (2.0 * c22) * (x * a4 - yv * a8)
                      - (2.0 * c20) * yv * a6
                      - (6.0 * c30) * yz * a12
                      + c31 * (-2.0 * xy * a13 + (q31 - 2.0 * y2) * a11)
                      + (2.0 * c32) * (xz * a10 - yz * a14)
                      + (3.0 * c33) * (c2 * a9 - s2 * a15)
                      - (12.0 * c40) * q31 * yv * a20
                      + c41 * z * (-6.0 * xy * a21 + (q41 - 6.0 * y2) * a19)
                      + (2.0 * c42) * (-2.0 * yv * (3.0 * z2 - y2) * a22 + x * (q42 - 2.0 * y2) * a18)
                      + (3.0 * c43) * z * (c2 * a17 - s2 * a23)
                      + (4.0 * c44) * (c3 * a16 - s3 * a24);

    const double gz_u = c10 * a2
                      + c21 * (x * a7 + yv * a5)
                      + (4.0 * c20) * z * a6
                      + c30 * (6.0 * z2 - 3.0 * rxy2) * a12
                      + (8.0 * c31) * (xz * a13 + yz * a11)
                      + c32 * (c2 * a14 + s2 * a10)
                      + (16.0 * c40) * z * (2.0 * z2 - 3.0 * rxy2) * a20
                      + (3.0 * c41) * q31 * (x * a21 + yv * a19)
                      + (12.0 * c42) * z * (c2 * a22 + s2 * a18)
                      + c43 * (c3 * a23 + s3 * a17);

    const double rad = dE_dr[p] - ir * y_dot;
    gx[p] = rad * x + ir * gx_u;
    gy[p] = rad * yv + ir * gy_u;
    gz[p] = rad * z + ir * gz_u;
  }
}

// The blocked kernel admits lmax=0..4. For the lower orders use the
// Cartesian polynomials directly, with the same normalization as L3/L4.
inline void blocked_sh_lane8(int lmax, const double* ux, const double* uy,
                             const double* uz, double (* __restrict y)[8]) {
  if (lmax == 3) return eval_real_sh_L3_lane8(ux,uy,uz,y);
  if (lmax == 4) return eval_real_sh_L4_lane8(ux,uy,uz,y);
  const double pi = std::acos(-1.0);
  const double c0 = std::sqrt(1.0/(4*pi)), c1 = std::sqrt(3.0/(4*pi));
  const double c20 = 0.5*std::sqrt(5.0/(4*pi)), c21 = std::sqrt(15.0/(4*pi));
  #pragma omp simd
  for (int p=0; p<8; ++p) {
    const double x=ux[p], b=uy[p], z=uz[p];
    y[0][p]=c0;
    if (lmax >= 1) {
      y[1][p]=c1*b; y[2][p]=c1*z; y[3][p]=c1*x;
    }
    if (lmax == 2) {
      y[4][p]=c21*x*b; y[5][p]=c21*z*b;
      y[6][p]=c20*(3*z*z-1);
      y[7][p]=c21*z*x; y[8][p]=0.5*c21*(x*x-b*b);
    }
  }
}

// Project the accumulated unit-vector gradient once per lane with
// (I - u u^T)/r. The constant Y00 never requires an adjoint.
inline void blocked_sh_reverse_lane8(int lmax, const double* ux, const double* uy,
    const double* uz, const double* inv_r, const double* dr, const double (*y)[8],
    const double (*a)[8], double* __restrict gx, double* __restrict gy, double* __restrict gz) {
  if (lmax == 3) return backprop_real_sh_L3_lane8(ux,uy,uz,inv_r,dr,y,a,gx,gy,gz);
  if (lmax == 4) return backprop_real_sh_L4_lane8(ux,uy,uz,inv_r,dr,y,a,gx,gy,gz);
  const double pi = std::acos(-1.0);
  const double c1 = std::sqrt(3.0/(4*pi));
  const double c20 = 0.5*std::sqrt(5.0/(4*pi)), c21 = std::sqrt(15.0/(4*pi));
  #pragma omp simd
  for (int p=0; p<8; ++p) {
    const double x=ux[p], b=uy[p], z=uz[p], ir=inv_r[p];
    double dx=0, dy=0, dz=0;
    if (lmax >= 1) {
      dx=c1*a[3][p]; dy=c1*a[1][p]; dz=c1*a[2][p];
    }
    if (lmax == 2) {
      dx+=c21*(b*a[4][p]+z*a[7][p]+x*a[8][p]);
      dy+=c21*(x*a[4][p]+z*a[5][p]-b*a[8][p]);
      dz+=c21*(b*a[5][p]+x*a[7][p])+6*c20*z*a[6][p];
    }
    const double radial=dr[p]-ir*(x*dx+b*dy+z*dz);
    gx[p]=radial*x+ir*dx; gy[p]=radial*b+ir*dy; gz[p]=radial*z+ir*dz;
  }
}

// Register-carried Lane8 RBChebyshev_sss evaluator (legacy cutoff: (r - rc)^2).
// Specializes R==8 and R==10 with interleaved rolling (vp2, vp1, dp2, dp1) registers
// (7 vector regs total -> ZERO stack spills on BOTH AVX2 16-YMM and AVX-512 32-ZMM,
// and compile-time constant output indices immune to icpc recurrence bugs).
template <bool Derivatives>
inline void eval_cheb_sss_lane8(
    const double* __restrict r,
    const double* __restrict slope,
    const double* __restrict shift,
    double rc,
    double scaling,
    int R,
    double (* __restrict vals)[8],
    double (* __restrict ders)[8]) {
#define SUS2_CHEB_STEP(IDX) do { \
  const double vn = k2 * vp1 - vp2; \
  vals[(IDX)][p] = vn; \
  if (Derivatives) { \
    const double dn = 2.0 * (m * vp1 + k * dp1) - dp2; \
    ders[(IDX)][p] = dn; \
    dp2 = dp1; dp1 = dn; \
  } \
  vp2 = vp1; vp1 = vn; \
} while (0)
  if (R == 8) {
    #pragma omp simd
    for (int p = 0; p < 8; ++p) {
      const double sl = slope[p];
      const double x = sl * (r[p] - shift[p]) * 0.5;
      const double k = std::tanh(x);
      const double k2 = 2.0 * k;
      const double dr = r[p] - rc;
      const double cf = dr * dr;
      double vp2 = scaling * cf;
      double vp1 = scaling * (k * cf);
      vals[0][p] = vp2;
      vals[1][p] = vp1;
      double m = 0.0, dp2 = 0.0, dp1 = 0.0;
      if (Derivatives) {
        m = (1.0 - k * k) * sl * 0.5;
        const double cd = 2.0 * dr;
        dp2 = scaling * cd;
        dp1 = scaling * (m * cf + k * cd);
        ders[0][p] = dp2;
        ders[1][p] = dp1;
      }
      SUS2_CHEB_STEP(2);
      SUS2_CHEB_STEP(3);
      SUS2_CHEB_STEP(4);
      SUS2_CHEB_STEP(5);
      SUS2_CHEB_STEP(6);
      SUS2_CHEB_STEP(7);
    }
    return;
  }
  if (R == 10) {
    #pragma omp simd
    for (int p = 0; p < 8; ++p) {
      const double sl = slope[p];
      const double x = sl * (r[p] - shift[p]) * 0.5;
      const double k = std::tanh(x);
      const double k2 = 2.0 * k;
      const double dr = r[p] - rc;
      const double cf = dr * dr;
      double vp2 = scaling * cf;
      double vp1 = scaling * (k * cf);
      vals[0][p] = vp2;
      vals[1][p] = vp1;
      double m = 0.0, dp2 = 0.0, dp1 = 0.0;
      if (Derivatives) {
        m = (1.0 - k * k) * sl * 0.5;
        const double cd = 2.0 * dr;
        dp2 = scaling * cd;
        dp1 = scaling * (m * cf + k * cd);
        ders[0][p] = dp2;
        ders[1][p] = dp1;
      }
      SUS2_CHEB_STEP(2);
      SUS2_CHEB_STEP(3);
      SUS2_CHEB_STEP(4);
      SUS2_CHEB_STEP(5);
      SUS2_CHEB_STEP(6);
      SUS2_CHEB_STEP(7);
      SUS2_CHEB_STEP(8);
      SUS2_CHEB_STEP(9);
    }
    return;
  }
#undef SUS2_CHEB_STEP
  double ksi[8], mult[8], vp2[8], vp1[8], dp2[8], dp1[8];
  #pragma omp simd
  for (int p = 0; p < 8; ++p) {
    const double x = slope[p] * (r[p] - shift[p]) * 0.5;
    const double k = std::tanh(x);
    ksi[p] = k;
    const double dr = r[p] - rc;
    const double cf = dr * dr;
    const double cd = 2.0 * dr;
    const double v0 = scaling * cf;
    const double v1 = scaling * (k * cf);
    vp2[p] = v0;
    vp1[p] = v1;
    vals[0][p] = v0;
    if (R > 1) vals[1][p] = v1;
    if (Derivatives) {
      const double m = (1.0 - k * k) * slope[p] * 0.5;
      mult[p] = m;
      const double d0 = scaling * cd;
      const double d1 = scaling * (m * cf + k * cd);
      dp2[p] = d0;
      dp1[p] = d1;
      ders[0][p] = d0;
      if (R > 1) ders[1][p] = d1;
    }
  }
  for (int b = 2; b < R; ++b) {
    #pragma omp simd
    for (int p = 0; p < 8; ++p) {
      const double k = ksi[p];
      const double v_prev1 = vp1[p];
      const double v_cur = 2.0 * k * v_prev1 - vp2[p];
      vals[b][p] = v_cur;
      vp2[p] = v_prev1;
      vp1[p] = v_cur;
      if (Derivatives) {
        const double d_prev1 = dp1[p];
        const double d_cur = 2.0 * (mult[p] * v_prev1 + k * d_prev1) - dp2[p];
        ders[b][p] = d_cur;
        dp2[p] = d_prev1;
        dp1[p] = d_cur;
      }
    }
  }
}

// k is the radial input channel even for pair- or l-shared scaling.
// The symmetric route retains its existing unrolled eight-lane recurrence.
template<bool Derivatives, bool Raw = false>
inline void eval_channel_lane8(bool asymmetric,int channel,int channels,
                               const double* r,const double* slope,const double* shift,
                               double rc,double scale,int R,double (*v)[8],double (*d)[8]) {
  if(!asymmetric && !Raw) {
    eval_cheb_sss_lane8<Derivatives>(r,slope,shift,rc,scale,R,v,d);
    return;
  }
  const double eta=asymmetric ? sus2_sl_warp::channel_eta(channel,channels) : 0.;
  alignas(64) double x[8],dx[8];
  for(int p=0;p<8;++p) {
    dx[p]=.5*slope[p];
    x[p]=dx[p]*(r[p]-shift[p]);
  }
  lane_warp::apply<Derivatives>(x,dx,eta);
  #pragma omp simd
  for(int p=0;p<8;++p) {
    const double dr=r[p]-rc;
    v[0][p]=Raw ? scale : scale*(dr*dr);
    if(R>1)v[1][p]=x[p]*v[0][p];
    if(Derivatives) {
      d[0][p]=Raw ? 0. : scale*(2.*dr);
      if(R>1)d[1][p]=dx[p]*v[0][p]+x[p]*d[0][p];
    }
  }
  for(int n=2;n<R;++n) {
    #pragma omp simd
    for(int p=0;p<8;++p) {
      v[n][p]=2.*x[p]*v[n-1][p]-v[n-2][p];
      if(Derivatives)d[n][p]=2.*(dx[p]*v[n-1][p]+x[p]*d[n-1][p])-d[n-2][p];
    }
  }
}

// For split shells the coordinate warp is common to both envelopes. Apply
// f_l and df_l after the linear radial projection so K/pair only warp once.
// Rows are k-major [K,L] or, after the optional contraction, [L,rank].
inline void split_envelope_lane8(const double* r, double rc, double angular_rc,
    int L, int K, int rank, bool derivatives, double (* __restrict v)[8],
    double (* __restrict d)[8]) {
  alignas(64) double f[2][8], df[2][8];
  for (int shell=0; shell<2; ++shell) {
    const double cut=shell ? angular_rc : rc;
    #pragma omp simd
    for (int p=0; p<8; ++p) {
      const double dr=r[p]<cut ? r[p]-cut : 0.;
      f[shell][p]=dr*dr;
      df[shell][p]=2.*dr;
    }
  }
  const int n=rank ? L*rank : K*L;
  for (int mu=0; mu<n; ++mu) {
    const int shell=rank ? mu>=rank : mu%L!=0;
    #pragma omp simd
    for (int p=0; p<8; ++p) {
      if (derivatives) d[mu][p]=df[shell][p]*v[mu][p]+f[shell][p]*d[mu][p];
      v[mu][p]*=f[shell][p];
    }
  }
}

inline void prefetch_t0(const void* ptr) {
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
  _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
#else
  (void)ptr;
#endif
}

template <bool NeedD>
inline void rad_dot_lane8(
    int R,
    const double* __restrict crow,
    const double (* __restrict rb8)[8],
    const double (* __restrict dr8)[8],
    const double* __restrict mask,
    double* __restrict out_v,
    double* __restrict out_d) {
  if (R == 8) {
    const double c0=crow[0], c1=crow[1], c2=crow[2], c3=crow[3];
    const double c4=crow[4], c5=crow[5], c6=crow[6], c7=crow[7];
    #pragma omp simd
    for (int p = 0; p < 8; ++p) {
      const double mp = mask[p];
      const double av = c0*rb8[0][p] + c1*rb8[1][p] + c2*rb8[2][p] + c3*rb8[3][p]
                      + c4*rb8[4][p] + c5*rb8[5][p] + c6*rb8[6][p] + c7*rb8[7][p];
      out_v[p] = mp * av;
      if (NeedD) {
        const double ad = c0*dr8[0][p] + c1*dr8[1][p] + c2*dr8[2][p] + c3*dr8[3][p]
                        + c4*dr8[4][p] + c5*dr8[5][p] + c6*dr8[6][p] + c7*dr8[7][p];
        out_d[p] = mp * ad;
      }
    }
  } else if (R == 10) {
    const double c0=crow[0], c1=crow[1], c2=crow[2], c3=crow[3], c4=crow[4];
    const double c5=crow[5], c6=crow[6], c7=crow[7], c8=crow[8], c9=crow[9];
    #pragma omp simd
    for (int p = 0; p < 8; ++p) {
      const double mp = mask[p];
      const double av = c0*rb8[0][p] + c1*rb8[1][p] + c2*rb8[2][p] + c3*rb8[3][p] + c4*rb8[4][p]
                      + c5*rb8[5][p] + c6*rb8[6][p] + c7*rb8[7][p] + c8*rb8[8][p] + c9*rb8[9][p];
      out_v[p] = mp * av;
      if (NeedD) {
        const double ad = c0*dr8[0][p] + c1*dr8[1][p] + c2*dr8[2][p] + c3*dr8[3][p] + c4*dr8[4][p]
                        + c5*dr8[5][p] + c6*dr8[6][p] + c7*dr8[7][p] + c8*dr8[8][p] + c9*dr8[9][p];
        out_d[p] = mp * ad;
      }
    }
  } else {
    double av[8] = {0,0,0,0,0,0,0,0};
    double ad[8] = {0,0,0,0,0,0,0,0};
    for (int q = 0; q < R; ++q) {
      const double cq = crow[q];
      #pragma omp simd
      for (int p = 0; p < 8; ++p) {
        av[p] += cq * rb8[q][p];
        if (NeedD) ad[p] += cq * dr8[q][p];
      }
    }
    #pragma omp simd
    for (int p = 0; p < 8; ++p) {
      out_v[p] = mask[p] * av[p];
      if (NeedD) out_d[p] = mask[p] * ad[p];
    }
  }
}

// Batched 4-row radial contraction streaming basis[q][0..7] one compile-time constant q at a time.
// Uses only 4 accumulators + 1 basis reg (5 vector regs total) with ZERO inner loop overhead:
// ZERO stack spills on BOTH AVX2 (16 YMM) and AVX-512 (32 ZMM)!
// Computes out[row][p] = mask[p] * sum_{q=0..R-1} coeffs[row*R + q] * basis[q][p]
inline void rad_dot_batch_lane8(
    int R,
    int n_rows,
    const double* __restrict coeffs,
    const double (* __restrict basis)[8],
    const double* __restrict mask,
    double (* __restrict out)[8]) {
#define SUS2_RAD4_STEP(Q) do { \
  const double bv = basis[(Q)][p]; \
  s0 += c0[(Q)] * bv; s1 += c1[(Q)] * bv; s2 += c2[(Q)] * bv; s3 += c3[(Q)] * bv; \
} while (0)
  int r = 0;
  for (; r + 3 < n_rows; r += 4) {
    const double* __restrict c0 = coeffs + std::size_t(r + 0) * R;
    const double* __restrict c1 = coeffs + std::size_t(r + 1) * R;
    const double* __restrict c2 = coeffs + std::size_t(r + 2) * R;
    const double* __restrict c3 = coeffs + std::size_t(r + 3) * R;
    double* __restrict o0 = out[r + 0];
    double* __restrict o1 = out[r + 1];
    double* __restrict o2 = out[r + 2];
    double* __restrict o3 = out[r + 3];
    if (R == 8) {
      #pragma omp simd
      for (int p = 0; p < 8; ++p) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        SUS2_RAD4_STEP(0); SUS2_RAD4_STEP(1); SUS2_RAD4_STEP(2); SUS2_RAD4_STEP(3);
        SUS2_RAD4_STEP(4); SUS2_RAD4_STEP(5); SUS2_RAD4_STEP(6); SUS2_RAD4_STEP(7);
        const double mp = mask[p];
        o0[p] = mp * s0; o1[p] = mp * s1; o2[p] = mp * s2; o3[p] = mp * s3;
      }
    } else if (R == 10) {
      #pragma omp simd
      for (int p = 0; p < 8; ++p) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        SUS2_RAD4_STEP(0); SUS2_RAD4_STEP(1); SUS2_RAD4_STEP(2); SUS2_RAD4_STEP(3); SUS2_RAD4_STEP(4);
        SUS2_RAD4_STEP(5); SUS2_RAD4_STEP(6); SUS2_RAD4_STEP(7); SUS2_RAD4_STEP(8); SUS2_RAD4_STEP(9);
        const double mp = mask[p];
        o0[p] = mp * s0; o1[p] = mp * s1; o2[p] = mp * s2; o3[p] = mp * s3;
      }
    } else {
      #pragma omp simd
      for (int p = 0; p < 8; ++p) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int q = 0; q < R; ++q) {
          const double bv = basis[q][p];
          s0 += c0[q] * bv; s1 += c1[q] * bv; s2 += c2[q] * bv; s3 += c3[q] * bv;
        }
        const double mp = mask[p];
        o0[p] = mp * s0; o1[p] = mp * s1; o2[p] = mp * s2; o3[p] = mp * s3;
      }
    }
  }
#undef SUS2_RAD4_STEP
  for (; r < n_rows; ++r) {
    const double* __restrict c0 = coeffs + std::size_t(r) * R;
    double* __restrict o0 = out[r];
    if (R == 8) {
      #pragma omp simd
      for (int p = 0; p < 8; ++p) {
        o0[p] = mask[p] * (c0[0]*basis[0][p] + c0[1]*basis[1][p] + c0[2]*basis[2][p] + c0[3]*basis[3][p]
                         + c0[4]*basis[4][p] + c0[5]*basis[5][p] + c0[6]*basis[6][p] + c0[7]*basis[7][p]);
      }
    } else if (R == 10) {
      #pragma omp simd
      for (int p = 0; p < 8; ++p) {
        o0[p] = mask[p] * (c0[0]*basis[0][p] + c0[1]*basis[1][p] + c0[2]*basis[2][p] + c0[3]*basis[3][p] + c0[4]*basis[4][p]
                         + c0[5]*basis[5][p] + c0[6]*basis[6][p] + c0[7]*basis[7][p] + c0[8]*basis[8][p] + c0[9]*basis[9][p]);
      }
    } else {
      #pragma omp simd
      for (int p = 0; p < 8; ++p) {
        double s0 = 0.0;
        for (int q = 0; q < R; ++q) s0 += c0[q] * basis[q][p];
        o0[p] = mask[p] * s0;
      }
    }
  }
}

// ============================================================================
// Zero-gather / zero-scatter AVX2 4x4 in-register double transpose primitives.
// Works on BOTH -xCORE-AVX2 baseline AND -axICELAKE-SERVER multi-versioned
// builds, eliminating vgatherdpd / vscatterdpd instructions completely.
// ============================================================================
#if defined(__AVX2__)
inline void transpose_4x4_pd_regs(
    __m256d a0, __m256d a1, __m256d a2, __m256d a3,
    __m256d& c0, __m256d& c1, __m256d& c2, __m256d& c3) {
  const __m256d t0 = _mm256_unpacklo_pd(a0, a1);
  const __m256d t1 = _mm256_unpackhi_pd(a0, a1);
  const __m256d t2 = _mm256_unpacklo_pd(a2, a3);
  const __m256d t3 = _mm256_unpackhi_pd(a2, a3);
  c0 = _mm256_permute2f128_pd(t0, t2, 0x20);
  c1 = _mm256_permute2f128_pd(t1, t3, 0x20);
  c2 = _mm256_permute2f128_pd(t0, t2, 0x31);
  c3 = _mm256_permute2f128_pd(t1, t3, 0x31);
}
#endif

// Transpose 8 contiguous source rows of length N into dst[N][8],
// zeroing lanes p >= cnt.
inline void transpose_8xN_to_Nx8(
    const double* const rows[8], int cnt, int N,
    double (* __restrict dst)[8]) {
#if defined(__AVX2__)
  const __m256d z = _mm256_setzero_pd();
  int j = 0;
  for (; j + 3 < N; j += 4) {
    const __m256d a0 = (0 < cnt) ? _mm256_loadu_pd(rows[0] + j) : z;
    const __m256d a1 = (1 < cnt) ? _mm256_loadu_pd(rows[1] + j) : z;
    const __m256d a2 = (2 < cnt) ? _mm256_loadu_pd(rows[2] + j) : z;
    const __m256d a3 = (3 < cnt) ? _mm256_loadu_pd(rows[3] + j) : z;
    __m256d c0, c1, c2, c3;
    transpose_4x4_pd_regs(a0, a1, a2, a3, c0, c1, c2, c3);
    _mm256_storeu_pd(dst[j + 0] + 0, c0);
    _mm256_storeu_pd(dst[j + 1] + 0, c1);
    _mm256_storeu_pd(dst[j + 2] + 0, c2);
    _mm256_storeu_pd(dst[j + 3] + 0, c3);

    if (cnt > 4) {
      const __m256d b0 = _mm256_loadu_pd(rows[4] + j);
      const __m256d b1 = (5 < cnt) ? _mm256_loadu_pd(rows[5] + j) : z;
      const __m256d b2 = (6 < cnt) ? _mm256_loadu_pd(rows[6] + j) : z;
      const __m256d b3 = (7 < cnt) ? _mm256_loadu_pd(rows[7] + j) : z;
      __m256d d0, d1, d2, d3;
      transpose_4x4_pd_regs(b0, b1, b2, b3, d0, d1, d2, d3);
      _mm256_storeu_pd(dst[j + 0] + 4, d0);
      _mm256_storeu_pd(dst[j + 1] + 4, d1);
      _mm256_storeu_pd(dst[j + 2] + 4, d2);
      _mm256_storeu_pd(dst[j + 3] + 4, d3);
    } else {
      _mm256_storeu_pd(dst[j + 0] + 4, z);
      _mm256_storeu_pd(dst[j + 1] + 4, z);
      _mm256_storeu_pd(dst[j + 2] + 4, z);
      _mm256_storeu_pd(dst[j + 3] + 4, z);
    }
  }
  for (; j < N; ++j) {
    for (int p = 0; p < cnt; ++p) dst[j][p] = rows[p][j];
    for (int p = cnt; p < 8; ++p) dst[j][p] = 0.0;
  }
#else
  for (int j = 0; j < N; ++j) {
    for (int p = 0; p < cnt; ++p) dst[j][p] = rows[p][j];
    for (int p = cnt; p < 8; ++p) dst[j][p] = 0.0;
  }
#endif
}

// Same as transpose_8xN_to_Nx8, but pads lanes p >= cnt with lane 0 (for graph_batch8).
inline void transpose_8xN_to_Nx8_pad0(
    const double* const rows[8], int cnt, int N,
    double (* __restrict dst)[8]) {
#if defined(__AVX2__)
  int j = 0;
  if (cnt == 8) {
    for (; j + 3 < N; j += 4) {
      __m256d c0, c1, c2, c3, d0, d1, d2, d3;
      transpose_4x4_pd_regs(
          _mm256_loadu_pd(rows[0] + j), _mm256_loadu_pd(rows[1] + j),
          _mm256_loadu_pd(rows[2] + j), _mm256_loadu_pd(rows[3] + j),
          c0, c1, c2, c3);
      transpose_4x4_pd_regs(
          _mm256_loadu_pd(rows[4] + j), _mm256_loadu_pd(rows[5] + j),
          _mm256_loadu_pd(rows[6] + j), _mm256_loadu_pd(rows[7] + j),
          d0, d1, d2, d3);
      _mm256_storeu_pd(dst[j + 0] + 0, c0); _mm256_storeu_pd(dst[j + 0] + 4, d0);
      _mm256_storeu_pd(dst[j + 1] + 0, c1); _mm256_storeu_pd(dst[j + 1] + 4, d1);
      _mm256_storeu_pd(dst[j + 2] + 0, c2); _mm256_storeu_pd(dst[j + 2] + 4, d2);
      _mm256_storeu_pd(dst[j + 3] + 0, c3); _mm256_storeu_pd(dst[j + 3] + 4, d3);
    }
    for (; j < N; ++j) {
      for (int p = 0; p < 8; ++p) dst[j][p] = rows[p][j];
    }
  } else {
    for (; j < N; ++j) {
      const double v0 = rows[0][j];
      dst[j][0] = v0;
      for (int p = 1; p < cnt; ++p) dst[j][p] = rows[p][j];
      for (int p = cnt; p < 8; ++p) dst[j][p] = v0;
    }
  }
#else
  for (int j = 0; j < N; ++j) {
    const double v0 = rows[0][j];
    for (int p = 0; p < cnt; ++p) dst[j][p] = rows[p][j];
    for (int p = cnt; p < 8; ++p) dst[j][p] = v0;
  }
#endif
}

// Load rows[p][0..N-1], multiply by col_scale[j] (and optional row_scale[p]),
// and transpose into dst[N][8] with p >= cnt set to 0.
// Exact parenthesization:
//   WithRowScale=false: dst[j][p] = col_scale[j] * rows[p][j]
//   WithRowScale=true:  dst[j][p] = (row_scale[p] * col_scale[j]) * rows[p][j]
template <bool WithRowScale>
inline void load_mul_transpose_8xN_to_Nx8(
    const double* const rows[8],
    const double* __restrict col_scale,
    const double* __restrict row_scale,
    int cnt, int N,
    double (* __restrict dst)[8]) {
#if defined(__AVX2__)
  const __m256d z = _mm256_setzero_pd();
  const __m256d rs0 = WithRowScale ? _mm256_set1_pd(row_scale[0]) : z;
  const __m256d rs1 = (WithRowScale && 1 < cnt) ? _mm256_set1_pd(row_scale[1]) : z;
  const __m256d rs2 = (WithRowScale && 2 < cnt) ? _mm256_set1_pd(row_scale[2]) : z;
  const __m256d rs3 = (WithRowScale && 3 < cnt) ? _mm256_set1_pd(row_scale[3]) : z;
  const __m256d rs4 = (WithRowScale && 4 < cnt) ? _mm256_set1_pd(row_scale[4]) : z;
  const __m256d rs5 = (WithRowScale && 5 < cnt) ? _mm256_set1_pd(row_scale[5]) : z;
  const __m256d rs6 = (WithRowScale && 6 < cnt) ? _mm256_set1_pd(row_scale[6]) : z;
  const __m256d rs7 = (WithRowScale && 7 < cnt) ? _mm256_set1_pd(row_scale[7]) : z;
  int j = 0;
  for (; j + 3 < N; j += 4) {
    const __m256d cs = _mm256_loadu_pd(col_scale + j);
    const __m256d s0 = WithRowScale ? _mm256_mul_pd(rs0, cs) : cs;
    const __m256d s1 = WithRowScale ? _mm256_mul_pd(rs1, cs) : cs;
    const __m256d s2 = WithRowScale ? _mm256_mul_pd(rs2, cs) : cs;
    const __m256d s3 = WithRowScale ? _mm256_mul_pd(rs3, cs) : cs;
    const __m256d a0 = (0 < cnt) ? _mm256_mul_pd(s0, _mm256_loadu_pd(rows[0] + j)) : z;
    const __m256d a1 = (1 < cnt) ? _mm256_mul_pd(s1, _mm256_loadu_pd(rows[1] + j)) : z;
    const __m256d a2 = (2 < cnt) ? _mm256_mul_pd(s2, _mm256_loadu_pd(rows[2] + j)) : z;
    const __m256d a3 = (3 < cnt) ? _mm256_mul_pd(s3, _mm256_loadu_pd(rows[3] + j)) : z;
    __m256d c0, c1, c2, c3;
    transpose_4x4_pd_regs(a0, a1, a2, a3, c0, c1, c2, c3);
    _mm256_storeu_pd(dst[j + 0] + 0, c0);
    _mm256_storeu_pd(dst[j + 1] + 0, c1);
    _mm256_storeu_pd(dst[j + 2] + 0, c2);
    _mm256_storeu_pd(dst[j + 3] + 0, c3);

    if (cnt > 4) {
      const __m256d s4 = WithRowScale ? _mm256_mul_pd(rs4, cs) : cs;
      const __m256d s5 = WithRowScale ? _mm256_mul_pd(rs5, cs) : cs;
      const __m256d s6 = WithRowScale ? _mm256_mul_pd(rs6, cs) : cs;
      const __m256d s7 = WithRowScale ? _mm256_mul_pd(rs7, cs) : cs;
      const __m256d b0 = _mm256_mul_pd(s4, _mm256_loadu_pd(rows[4] + j));
      const __m256d b1 = (5 < cnt) ? _mm256_mul_pd(s5, _mm256_loadu_pd(rows[5] + j)) : z;
      const __m256d b2 = (6 < cnt) ? _mm256_mul_pd(s6, _mm256_loadu_pd(rows[6] + j)) : z;
      const __m256d b3 = (7 < cnt) ? _mm256_mul_pd(s7, _mm256_loadu_pd(rows[7] + j)) : z;
      __m256d d0, d1, d2, d3;
      transpose_4x4_pd_regs(b0, b1, b2, b3, d0, d1, d2, d3);
      _mm256_storeu_pd(dst[j + 0] + 4, d0);
      _mm256_storeu_pd(dst[j + 1] + 4, d1);
      _mm256_storeu_pd(dst[j + 2] + 4, d2);
      _mm256_storeu_pd(dst[j + 3] + 4, d3);
    } else {
      _mm256_storeu_pd(dst[j + 0] + 4, z);
      _mm256_storeu_pd(dst[j + 1] + 4, z);
      _mm256_storeu_pd(dst[j + 2] + 4, z);
      _mm256_storeu_pd(dst[j + 3] + 4, z);
    }
  }
  for (; j < N; ++j) {
    const double cj = col_scale[j];
    for (int p = 0; p < cnt; ++p) {
      const double sc = WithRowScale ? (row_scale[p] * cj) : cj;
      dst[j][p] = sc * rows[p][j];
    }
    for (int p = cnt; p < 8; ++p) dst[j][p] = 0.0;
  }
#else
  for (int j = 0; j < N; ++j) {
    const double cj = col_scale[j];
    for (int p = 0; p < cnt; ++p) {
      const double sc = WithRowScale ? (row_scale[p] * cj) : cj;
      dst[j][p] = sc * rows[p][j];
    }
    for (int p = cnt; p < 8; ++p) dst[j][p] = 0.0;
  }
#endif
}

// Transpose src[N][8] into 8 contiguous destination rows dst_rows[0..cnt-1][0..N-1].
// If Accumulate=true, adds (+=) to dst_rows instead of overwriting.
template <bool Accumulate = false>
inline void transpose_Nx8_to_8xN(
    const double (* __restrict src)[8], int cnt, int N,
    double* const dst_rows[8]) {
#if defined(__AVX2__)
  int j = 0;
  for (; j + 3 < N; j += 4) {
    __m256d c0, c1, c2, c3;
    transpose_4x4_pd_regs(
        _mm256_loadu_pd(src[j + 0] + 0), _mm256_loadu_pd(src[j + 1] + 0),
        _mm256_loadu_pd(src[j + 2] + 0), _mm256_loadu_pd(src[j + 3] + 0),
        c0, c1, c2, c3);
    if (Accumulate) {
      if (0 < cnt) _mm256_storeu_pd(dst_rows[0] + j, _mm256_add_pd(_mm256_loadu_pd(dst_rows[0] + j), c0));
      if (1 < cnt) _mm256_storeu_pd(dst_rows[1] + j, _mm256_add_pd(_mm256_loadu_pd(dst_rows[1] + j), c1));
      if (2 < cnt) _mm256_storeu_pd(dst_rows[2] + j, _mm256_add_pd(_mm256_loadu_pd(dst_rows[2] + j), c2));
      if (3 < cnt) _mm256_storeu_pd(dst_rows[3] + j, _mm256_add_pd(_mm256_loadu_pd(dst_rows[3] + j), c3));
    } else {
      if (0 < cnt) _mm256_storeu_pd(dst_rows[0] + j, c0);
      if (1 < cnt) _mm256_storeu_pd(dst_rows[1] + j, c1);
      if (2 < cnt) _mm256_storeu_pd(dst_rows[2] + j, c2);
      if (3 < cnt) _mm256_storeu_pd(dst_rows[3] + j, c3);
    }
    if (cnt > 4) {
      __m256d d0, d1, d2, d3;
      transpose_4x4_pd_regs(
          _mm256_loadu_pd(src[j + 0] + 4), _mm256_loadu_pd(src[j + 1] + 4),
          _mm256_loadu_pd(src[j + 2] + 4), _mm256_loadu_pd(src[j + 3] + 4),
          d0, d1, d2, d3);
      if (Accumulate) {
        _mm256_storeu_pd(dst_rows[4] + j, _mm256_add_pd(_mm256_loadu_pd(dst_rows[4] + j), d0));
        if (5 < cnt) _mm256_storeu_pd(dst_rows[5] + j, _mm256_add_pd(_mm256_loadu_pd(dst_rows[5] + j), d1));
        if (6 < cnt) _mm256_storeu_pd(dst_rows[6] + j, _mm256_add_pd(_mm256_loadu_pd(dst_rows[6] + j), d2));
        if (7 < cnt) _mm256_storeu_pd(dst_rows[7] + j, _mm256_add_pd(_mm256_loadu_pd(dst_rows[7] + j), d3));
      } else {
        _mm256_storeu_pd(dst_rows[4] + j, d0);
        if (5 < cnt) _mm256_storeu_pd(dst_rows[5] + j, d1);
        if (6 < cnt) _mm256_storeu_pd(dst_rows[6] + j, d2);
        if (7 < cnt) _mm256_storeu_pd(dst_rows[7] + j, d3);
      }
    }
  }
  for (; j < N; ++j) {
    for (int p = 0; p < cnt; ++p) {
      if (Accumulate) dst_rows[p][j] += src[j][p];
      else dst_rows[p][j] = src[j][p];
    }
  }
#else
  for (int j = 0; j < N; ++j) {
    for (int p = 0; p < cnt; ++p) {
      if (Accumulate) dst_rows[p][j] += src[j][p];
      else dst_rows[p][j] = src[j][p];
    }
  }
#endif
}

// In-register 4x4 transpose + FMA scatter for gate_adj accumulation:
// For each active p < cnt (with active[p] != 0):
//   dst_rows[p][mu] += (ci_row[mu] * gadd_rows[p][mu]) * src[mu][p]
// Eliminates vgatherdpd completely with zero extra stack buffers!
inline void transpose_Nx8_fma_scatter(
    const double (* __restrict src)[8],
    const double* __restrict ci_row,
    const double* const gadd_rows[8],
    double* const dst_rows[8],
    const unsigned char active[8],
    int cnt, int N) {
#if defined(__AVX2__) && defined(__FMA__)
  int j = 0;
  for (; j + 3 < N; j += 4) {
    const __m256d ci = _mm256_loadu_pd(ci_row + j);
    __m256d c0, c1, c2, c3;
    transpose_4x4_pd_regs(
        _mm256_loadu_pd(src[j + 0] + 0), _mm256_loadu_pd(src[j + 1] + 0),
        _mm256_loadu_pd(src[j + 2] + 0), _mm256_loadu_pd(src[j + 3] + 0),
        c0, c1, c2, c3);
    if (0 < cnt && active[0]) {
      const __m256d w = _mm256_mul_pd(ci, _mm256_loadu_pd(gadd_rows[0] + j));
      _mm256_storeu_pd(dst_rows[0] + j, _mm256_fmadd_pd(w, c0, _mm256_loadu_pd(dst_rows[0] + j)));
    }
    if (1 < cnt && active[1]) {
      const __m256d w = _mm256_mul_pd(ci, _mm256_loadu_pd(gadd_rows[1] + j));
      _mm256_storeu_pd(dst_rows[1] + j, _mm256_fmadd_pd(w, c1, _mm256_loadu_pd(dst_rows[1] + j)));
    }
    if (2 < cnt && active[2]) {
      const __m256d w = _mm256_mul_pd(ci, _mm256_loadu_pd(gadd_rows[2] + j));
      _mm256_storeu_pd(dst_rows[2] + j, _mm256_fmadd_pd(w, c2, _mm256_loadu_pd(dst_rows[2] + j)));
    }
    if (3 < cnt && active[3]) {
      const __m256d w = _mm256_mul_pd(ci, _mm256_loadu_pd(gadd_rows[3] + j));
      _mm256_storeu_pd(dst_rows[3] + j, _mm256_fmadd_pd(w, c3, _mm256_loadu_pd(dst_rows[3] + j)));
    }
    if (cnt > 4) {
      __m256d d0, d1, d2, d3;
      transpose_4x4_pd_regs(
          _mm256_loadu_pd(src[j + 0] + 4), _mm256_loadu_pd(src[j + 1] + 4),
          _mm256_loadu_pd(src[j + 2] + 4), _mm256_loadu_pd(src[j + 3] + 4),
          d0, d1, d2, d3);
      if (active[4]) {
        const __m256d w = _mm256_mul_pd(ci, _mm256_loadu_pd(gadd_rows[4] + j));
        _mm256_storeu_pd(dst_rows[4] + j, _mm256_fmadd_pd(w, d0, _mm256_loadu_pd(dst_rows[4] + j)));
      }
      if (5 < cnt && active[5]) {
        const __m256d w = _mm256_mul_pd(ci, _mm256_loadu_pd(gadd_rows[5] + j));
        _mm256_storeu_pd(dst_rows[5] + j, _mm256_fmadd_pd(w, d1, _mm256_loadu_pd(dst_rows[5] + j)));
      }
      if (6 < cnt && active[6]) {
        const __m256d w = _mm256_mul_pd(ci, _mm256_loadu_pd(gadd_rows[6] + j));
        _mm256_storeu_pd(dst_rows[6] + j, _mm256_fmadd_pd(w, d2, _mm256_loadu_pd(dst_rows[6] + j)));
      }
      if (7 < cnt && active[7]) {
        const __m256d w = _mm256_mul_pd(ci, _mm256_loadu_pd(gadd_rows[7] + j));
        _mm256_storeu_pd(dst_rows[7] + j, _mm256_fmadd_pd(w, d3, _mm256_loadu_pd(dst_rows[7] + j)));
      }
    }
  }
  for (; j < N; ++j) {
    const double cij = ci_row[j];
    for (int p = 0; p < cnt; ++p) {
      if (active[p]) dst_rows[p][j] += (cij * gadd_rows[p][j]) * src[j][p];
    }
  }
#else
  for (int p = 0; p < cnt; ++p) {
    if (!active[p]) continue;
    double* __restrict gd = dst_rows[p];
    const double* __restrict ga = gadd_rows[p];
    for (int j = 0; j < N; ++j) gd[j] += (ci_row[j] * ga[j]) * src[j][p];
  }
#endif
}

} // namespace fast_ops
} // namespace SUS2SL
} // namespace LAMMPS_NS

#endif
