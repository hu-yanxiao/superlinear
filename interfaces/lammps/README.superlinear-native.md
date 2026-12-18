# Superlinear native training and standalone LAMMPS

The native C++ trainer and the CPU and CUDA pair styles read the same fitted
coefficients. Select a backend when building and running LAMMPS. The model file
controls the graph, rank weights, radial sharing, activation, direction limits
and the order of the serialized response columns.

Each style applies the [saved ZBL interaction](../../docs/zbl-radii-v1.md)
once. The reader validates the ordered species and prepares the pair cutoffs
during setup. This also applies in radial table mode. Avoid adding a second
ZBL pair style to a potential with built-in repulsion.

## Build

Follow the [native build instructions](../../README.md#installation) for
`mlp-sus2`. Start a clean build after changing versions, including when
linking the native Python library. This revision adds a translation unit and
changes the layouts of the model and its neighborhood caches.

For LAMMPS, start with a **clean copy of 10 Dec 2025**. The two old-make targets
below use Intel classic MPI C++, MKL ILP64 and TBB. The CUDA target also
uses NVCC and GCC. Specify a writable source tree and replace `8` with the
number of allocated CPU slots. Use a separate tree for each build.

```bash
# Standalone CPU
bash interfaces/lammps/scripts/install_superlinear_embedded_cpu.sh "$LMP_CPU"
make -C "$LMP_CPU/src" -j8 ml_sus2_embedded_avx2
"$LMP_CPU/src/lmp_ml_sus2_embedded_avx2" -h | grep sus2/embedded

# Standalone CPU and native CUDA in one executable
bash interfaces/lammps/scripts/install_superlinear_embedded_cuda.sh "$LMP_CUDA"
make -C "$LMP_CUDA/src" -j8 ml_sus2_embedded_cuda
"$LMP_CUDA/src/lmp_ml_sus2_embedded_cuda" -h | grep sus2/embedded
```

The CUDA makefile accepts `CUDA_HOME`, `NVCC_HOST` and `SL_GENCODE` overrides.
Its default code generation targets SM 70, SM 80 and compute 80 PTX. The
numerical and throughput checks for this port used A100. Other targets
require separate qualification. For a different BLAS library on CPU,
`SUS2_SL_CBLAS` selects its standard C interface. The C++ loops still work
without the projection BLAS macros.

The [Kokkos installer](README.superlinear-kokkos.md) has a separate CMake
workflow. Rebuild the LAMMPS style registry with the new headers when changing
any pair object's layout. Reusing old factory objects can allocate an object
of the wrong size, even when the new pair implementation links successfully.

## Run a fitted potential

With `units metal`, `atom_style atomic`, `newton on` and atom types in model
order, choose one style after defining the simulation box.

```lammps
pair_style sus2/embedded radial_mode direct
pair_coeff * * model.sus2
```

```lammps
pair_style sus2/embedded/gpu radial_mode direct
pair_coeff * * model.sus2
```

The second spelling requests CUDA explicitly. Check the log for
`SUS2 embedded CUDA:` and `radial=direct_fp64`. The native CUDA style uses
the normal LAMMPS neighbor list and MPI decomposition. No Kokkos suffix
or package switch is needed. The optional `device auto` on `sus2/embedded`
selects the CPU path when the device or model cannot use CUDA. All ranks
must agree on this setting. For single visible-device allocations, GPU
indices are relative to the devices visible to each rank. Use
`SUS2_SL_CUDA_DEVICE=0` to select the first visible device.

For interpolation, see the [CPU table options](README.superlinear-embedded-cpu.md).
Direct evaluation is the reference for testing. Native CUDA evaluates FP64
radial functions directly. A table run requires a separate interpolation
error check. A zero table budget selects direct fallback behavior.

## Computation and model coverage

* **Static and conventional Effect.** C++ caches the geometry of immutable
  neighbor lists within a process budget. Force fitting reuses the forward
  work for the matching model and graph. Batched inner products and their
  adjoints operate on independent neighbors. CPU LAMMPS groups eight
  neighboring edges at a time. The fitted output rank is independent of the
  SIMD lane count.
* **Effect mix-basis.** The native training loop packs primal and tangent
  rows and their adjoints into dense matrix products. In the compatible
  no-direction case the same code runs with zero angular response. CPU
  LAMMPS shares the inner and outer basis where their parameter indices
  agree. A split cutoff keeps the radial and angular envelopes separate.
* **Adaptive.** Full, shared-o and shared-n keep their respective projection
  widths. The radial smoothness gradient can use a weighted Gram matrix
  of the projection rows, including optimizer scales. It still sums the
  original quadrature. Where the CUDA workspace permits, full and shared-o
  generate a weighted basis once per edge and contract it across outputs.
  Shared-n and diagonal projections use their own contraction order.
* **Direction.** Versions 1.14 through 1.23 retain their saved term sets.
  Version 1.24 uses `directional_gate_limits` and cross channels. The
  [column ordering](../../src/mlp/directional_options.h) and
  [coupling coefficients](../../dev_src/sus2_sl_cross.h) are shared.
  On CPU a verified reverse image can share a two-endpoint contraction.
  One-sided signals, ordered type factors and edge exclusions retain their
  orientation. Missing reverse images and exhausted caches have a direct
  path. The CPU BLAS implementation projects batches of independent
  or paired edges. A pair shares the symmetric columns and the sum of
  their two seeds. The one-sided columns still have separate seeds.
  For direct Effect with matching gate and outer warps, the outer pass
  can retain basis values, slopes and projected rows instead of both
  full radial tensors. This is selected when those arrays use at most
  3/8 of the corresponding full tensors and at least eight rows fit
  the 1 MiB tile. An uncached suffix follows the ordinary edge path.
  The CUDA implementation resolves angular components about the
  edge axis, propagating both endpoint adjoints and the derivative of the
  axis. Equal cutoffs and a shared scaling map (K or pair) allow
  CUDA to form the warp and envelope once per k. With split cutoffs
  or independent angular scales it keeps the full bank. Kokkos CUDA dispatches
  directional models to the same direct FP64 implementation.
* **Asymmetric warp.** The channel index `k` selects the fixed asymmetry.
  Even when two channels have the same fitted slope and shift, their
  evaluation blocks may differ. Contributions are summed into the original
  parameter indices on the reverse pass. The shared [warp](../../src/sus2_sl_warp.h)
  evaluates the value and first and second derivatives using stable
  expressions for large arguments.

The CPU blocked paths select compatible Chebyshev layouts with angular
order through 4 and at most 64 radial functions and 64 basis entries.
Other supported layouts retain general CPU execution. The native CUDA
reader checks the graph and physical layout before allocating work.
It accepts angular orders through 4. Several larger or asymmetric legacy
layouts use an equivalent contraction over explicitly ranked primitives.
Extended CUDA layouts use the model's actual channel sizes. The per-block
workspace must fit within 48 KiB and the device limit. CUDA checks the
workspace again with optional temporary arrays disabled. Explicit CUDA
requests report unsupported cases, including tensor messages, joint
readout, legacy full radial mixing and incompatible primitive layouts.
Use the CPU implementation for such models. The older fixed-size CUDA
loops have their own bounds of K ≤ 16, 64 radial functions, 64 basis
entries, 400 primitive components and ranks through 8.

## Reproducibility controls

Set variables before starting each process. Values ending in `_MB` are MiB.
A budget bounds its own buffer and excludes model parameters, the neighbor
list, MPI buffers and other working storage. Each process has its own budget.

| Scope | Setting | Effect |
|---|---|---|
| Native | `SUS2_FAST_DISABLE=1` | Disable conventional Static and Effect dense kernels |
| Native | `SUS2_SH_GEOM_CACHE_MB=128` | Immutable geometry budget. Zero uses scratch. A value of -1 permits unbounded storage |
| Native | `SUS2_SL_STREAM_MIX=0` | Use the separate non-directional mix code |
| Native | `SUS2_SL_WARP_BATCH=0` | Evaluate supported symmetric and asymmetric mix warps individually |
| Native | `SUS2_SL_MIX_BATCH_MB=4` | Limit packed training rows. Zero selects scalar accumulation |
| Native | `SUS2_SL_BATCH_INNER=0`, `SUS2_SL_PACK_ROWS=0` | Disable inner training batches or packed prediction rows |
| Native | `SUS2_SL_SMOOTH_REUSE=0` | Use direct regularization contractions |
| Native | `SUS2_SL_STEP_RADIAL_CACHE_MB=64` | Bound the tied step basis |
| Native | `SUS2_SL_STEP_ANGULAR_CACHE_MB=16` | Bound step-local angular rows |
| Native | `SUS2_SL_CROSS_PAIR_CACHE_MB=32` | Bound paired responses and adjoints |
| LAMMPS CPU | `SUS2_SL_CPU_FAST=0` | Disable packed and fused CPU paths |
| LAMMPS CPU | `SUS2_SL_ADAPTIVE_LANES=0`, `SUS2_SL_ADAPTIVE_PULL=0` | Disable ordinary Adaptive radial SIMD or the batched harmonic pullback |
| LAMMPS CPU | `SUS2_SL_PAIR_CROSS=0` | Evaluate each directed edge independently |
| LAMMPS CPU | `SUS2_SL_CROSS_PROJECTION=0` | Disable the tiled 1.24 directional projection |
| LAMMPS CPU | `SUS2_SL_CROSS_BATCH=0` | Retain full 1.24 Effect outer radial curves when caching |
| LAMMPS CPU | `SUS2_SL_GATE_BATCH=0` | Disable both the scalar and directional tiled projections |
| LAMMPS CPU | `SUS2_SL_STEP_RADIAL_CACHE_MB=128` | Bound the per-step cache. Zero recomputes radial work |
| LAMMPS CUDA | `SUS2_SL_CUDA_STEP_MB=128` | Cap cached directional edge data. Zero recomputes. Values up to 128 are accepted |
| LAMMPS CUDA | `SUS2_SL_CUDA_GRAPH_ROWS=0` | Disable grouped product rows |
| LAMMPS CUDA | `SUS2_SL_CUDA_GATE_TILE=0` or `1` | Disable or force tiling for compatible linear gate projections. Unset selects by dimensions and atom count |
| LAMMPS CUDA | `SUS2_SL_CUDA_PANEL=0` | Disable the Adaptive basis panel |
| LAMMPS CUDA | `SUS2_SL_CUDA_GATHER=0`, `SUS2_SL_CUDA_CROSS_ROWS=0` | Use atomic reduction alternatives |
| LAMMPS CUDA | `SUS2_SL_CUDA_PROFILE=1` | Report device stage timings |

The [test guide](../../native_tests/README.superlinear.md) describes the
independent native oracle and MPI comparisons. The conventional dense
trainer, CPU block code and first CUDA implementation were adapted from
the MPtrj Superlinear source snapshot `e7e41ca`. Preserve the project
[license](../../LICENSE) when using this code.
