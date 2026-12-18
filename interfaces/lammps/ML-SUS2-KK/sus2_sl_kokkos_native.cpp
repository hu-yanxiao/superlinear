// Compiled by the same Kokkos nvcc_wrapper and for the same target SM as
// LAMMPS. Serial / HIP builds remain independent of the CUDA runtime.
#ifdef LMP_KOKKOS
#include <Kokkos_Macros.hpp>
#endif
#ifdef KOKKOS_ENABLE_CUDA
#define SUS2_SL_KOKKOS_CUDA 1
#include "KOKKOS/sus2_sl_cuda.cu"
#endif
