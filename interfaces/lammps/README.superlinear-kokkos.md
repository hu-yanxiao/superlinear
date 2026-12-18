# superlinear Kokkos interface

`pair_style sus2/embedded/kk` shares the standalone reader and input mapping
with [`sus2/embedded`](README.superlinear-embedded-cpu.md). New typewise
exports default to [sl-zbl-radii-v1](../../docs/zbl-radii-v1.md). Saved
legacy, global and disabled settings remain in force on every reload.
Both CUDA evaluators use precomputed pair cutoffs and add ZBL once.
The historical `sus2mtp/kk` implementation targets a different SUS2-SH format.
Rebuild the LAMMPS style registry and pair sources together after any
changes to the pair class headers.

The portable implementation covers Static/plain, Effect/legacy neighbor gate, Pure-W,
and Adaptive coefficient families, with their serialized product graphs,
shared/species readouts, independent gate radial coefficients/warps, optional
joint readout and ZBL. Adaptive includes full/shared-n projections,
none/tanh activation, shared/species amplitudes and the supported tensor
signal channels. It rejects unsupported historical multi-layer/residual/
edge-L1 gate extensions at setup. Global virial and per-atom energy are
implemented; per-atom/centroid virial is unavailable.
Effect mix-basis (`version = 1.12.0`) supports linear and tanh gate
projections, K and LK warp sharing, and an independent angular cutoff for
`RBChebyshev_sss` and `RBLaguerre_log1p`.

The CUDA build also handles directional models through 1.24, asymmetric
Chebyshev warps and non-mix models with a separate angular cutoff. These
paths share the [native CUDA evaluator](README.superlinear-native.md) and use
the Kokkos device neighbor list and MPI feature exchange. The diagnostic
`SUS2_KOKKOS_NATIVE CUDA FP64 radial=direct_fp64` identifies direct evaluation,
including when `radial_mode table` is requested for one of these layouts.
The portable paths keep their original table policy. Use a clean rebuild
with the updated installer so the CUDA translation unit is included.

The launcher selects an installed `lmp-kokkos-v100.bin` for compute capability
7.0. Otherwise it runs `lmp-kokkos.bin`. Set `SUS2_LAMMPS_KOKKOS_BINARY`
to select an explicit executable.

## Build and run target

Use an **isolated, clean LAMMPS 10 Dec 2025 source tree**, with its bundled
Kokkos **4.7.1**. Do not reuse the maintained CPU source tree, old-make object
directories, a historical `sus2mtp` install, or another Kokkos build cache.
The [dedicated installer](scripts/install_superlinear_embedded_kokkos.sh)
checks this boundary and installs only the standalone CPU units plus the new
Kokkos pair/device headers:

```bash
bash interfaces/lammps/scripts/install_superlinear_embedded_kokkos.sh /path/to/isolated-lammps
```

The tested NVIDIA route uses CUDA 12.4, GCC 11.2, CUDA-aware MPI and A100
(`AMPERE80`). Select that toolchain before configuring a **new** build directory:

```bash
export OMPI_CC=gcc OMPI_CXX=g++ NVCC_WRAPPER_DEFAULT_COMPILER=g++
cmake -S /path/to/isolated-lammps/cmake -B /path/to/new-cuda-build \
  -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_STANDARD=17 \
  -D CMAKE_C_COMPILER=gcc \
  -D CMAKE_CXX_COMPILER=/path/to/isolated-lammps/lib/kokkos/bin/nvcc_wrapper \
  -D MPI_CXX_COMPILER="$(command -v mpicxx)" \
  -D MPIEXEC_EXECUTABLE="$(command -v mpirun)" \
  -D BUILD_MPI=ON -D BUILD_OMP=OFF -D PKG_KOKKOS=ON \
  -D Kokkos_ENABLE_SERIAL=ON -D Kokkos_ENABLE_OPENMP=OFF \
  -D Kokkos_ENABLE_CUDA=ON -D Kokkos_ENABLE_CUDA_LAMBDA=ON \
  -D Kokkos_ARCH_AMPERE80=ON -D KOKKOS_PREC=double
cmake --build /path/to/new-cuda-build --target lmp --parallel 8
```

On the maintained cluster, compilation and tests belong in a GPU allocation.
The installer only copies sources; installation alone is not a CUDA build or
a qualification result. Other GPU architectures need their matching Kokkos
architecture setting and separate validation.

A one-GPU invocation is:

```bash
mpirun -n 1 /path/to/isolated-build/lmp -k on g 1 -sf kk \
  -pk kokkos neigh half newton on comm device -in in.superlinear
```

Use `newton on` in the input, and explicitly select the new pair:

```lammps
pair_style sus2/embedded/kk radial_mode table tabstep 0.001 table_max_mb auto
pair_coeff * * model.sus2
```

The numbered and explicit `model_elements` mappings are the same as the CPU
interface. Model metadata selects the family. CUDA-aware MPI may use device
communication; the framework's staged communication path is also implemented
for feature/adjoint payloads. Executed multi-rank coverage is listed below;
it is not a claim for arbitrary MPI configurations.

## Official GPU entry (2026-11-15)

The maintained cluster entry is `/work/phy-weigw/app/superlinear/lmp-kokkos`.
It uses the accepted A100 executable with SHA256
`24b1b89820ad8e5a7c26ca4e5842041b50ec68373dc3ab9a18e178fa7700aa1e`,
built from implementation commit `400e1acdf8c9291ea4170e1f8d1218efc9118e42`.
The CPU entry remains `/work/phy-weigw/app/superlinear/lmp`.

```bash
source /work/phy-weigw/app/superlinear/env-kokkos.sh
mpirun -n 1 /work/phy-weigw/app/superlinear/lmp-kokkos -k on g 1 -sf kk \
  -pk kokkos neigh half newton on comm device -in in.superlinear
```

The [launcher](scripts/run_superlinear_kokkos.sh) defaults to
`TABLE_CONTEXT=1`, `TABLE_PACKED=1`, `FORWARD_ROLE_SPECIALIZE=1`,
`FORWARD_RADIAL_TILE=0`, `REVERSE_CENTER_REDUCE=0`, `GENERIC=0`,
`EFFECT_SEED_ROWS=1`.
Each variable has the `SUS2_SL_KOKKOS_` prefix and accepts an explicit override.
Carbon's measured configuration uses `FORWARD_RADIAL_TILE=1`; FeCN6 uses `0`.
The input still selects `radial_mode direct` or `radial_mode table`.

For a separate build, set `SUS2_LAMMPS_KOKKOS_BINARY=/path/to/build/lmp`
and invoke the launcher with the usual LAMMPS arguments. An optional adjacent
`env-kokkos.sh` can supply cluster runtime library paths. The installed
`lmp-kokkos.bin` is the unchanged tested binary; its compiled switches still
default to zero. The official launcher supplies the accepted execution policy.

The Effect seed update schedules independent atom/destination rows instead
of serializing all scalar destinations within one atom thread. Duplicate
destinations retain their original q/mu accumulation order; model parameters,
cutoffs and double precision are unchanged. Generic, gate-readout, Static,
Pure-W and Adaptive paths retain the previous seed implementation. Set
`SUS2_SL_KOKKOS_EFFECT_SEED_ROWS=0` to disable the new schedule.

On one A100, three interleaved NPT repeats compared the prior official binary,
the candidate disabled and the candidate enabled. Whole-loop milliseconds
per step exclude 100 warmup steps and time the following 100 steps:

| Atoms | Radial mode | Prior official | Candidate off | Candidate on | Speed increase |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,736 | Direct | 17.16860 | 17.17057 | 16.18260 | 6.09% |
| 1,736 | Table | 15.46867 | 15.47810 | 14.44930 | 7.05% |
| 13,888 | Direct | 111.64233 | 111.73967 | 111.21600 | 0.38% |
| 13,888 | Table | 102.85167 | 102.85567 | 102.38233 | 0.46% |

These are frozen FeCN6 Effect single-cutoff results, not universal gains.
CUDA qualification covers 30 helper cases and 96 complete-engine executions
against the native evaluator, including L=1..4, Direct/Table, duplicate
destinations, Generic and gate-readout fallback. The 36 real LAMMPS runs
passed absolute 1e-9 initial E/F/site-energy/global-virial and final E/F/position
comparisons. Another 24 single-rank CUDA runs check inactive Static, Pure-W,
Adaptive full and shared-n modes, with 16 old/off/on comparisons passing
the same absolute threshold. Their original comparator failure (padded thermo
header parsing) is preserved alongside the corrected independent replay.
The [seed evidence index](tests/kokkos_effect_seed_evidence_20261115.json)
binds reports, source and binary hashes. This update does not rerun or inherit
the older binary's full MPI 1/2/4 qualification; current update coverage is MPI 1.

## Optional execution variants

These environment switches accept only `0` or `1` and must be set before
launching MPI. Raw executables default to `0`; the official launcher defaults
are listed above. They change execution layout, not model parameters.

| Switch | Effect when `1` |
| --- | --- |
| `SUS2_SL_KOKKOS_FORWARD_RADIAL_TILE` | Reuse a bounded neighbor geometry/harmonic tile across channels. |
| `SUS2_SL_KOKKOS_FORWARD_ROLE_SPECIALIZE` | Separate Gate, Message and OuterRaw forward kernels. |
| `SUS2_SL_KOKKOS_REVERSE_CENTER_REDUCE` | Reduce reverse edge contributions within an owned center. |
| `SUS2_SL_KOKKOS_GENERIC` | Use the generic device reference path; override the other three switches. |
| `SUS2_SL_KOKKOS_TABLE_CONTEXT` | Reuse per-neighbor frozen-table routing and Hermite weights in the optimized raw forward/reverse paths. |
| `SUS2_SL_KOKKOS_TABLE_PACKED` | Pack immutable frozen knots in unpadded tiles of up to four channels. |
| `SUS2_SL_KOKKOS_EFFECT_SEED_ROWS` | Schedule non-generic Effect seed accumulation by atom and unique destination, except gate readout. |

Startup prints the effective `SUS2_KOKKOS_*` values. Role specialization
coexists with atom-by-product-row graph scheduling and does not whitelist
historical channel dimensions. Choose variants from matched measurements:
a faster Carbon setting is not automatically a faster FeCN6 setting. No
universal fastest combination is selected automatically.

The two Table switches do not change Direct evaluation.
Startup prints their requested values; `SUS2_KOKKOS_TABLE_ACTIVE` reports actual
activation after table setup. Context reuse selects separate Gate/OuterRaw
forward kernels even if the role switch is `0`. Generic reference scheduling
does not use contexts, but can read packed tables. Compare context variants
with role specialization enabled in both arms to isolate lookup reuse.
Packing preserves table admission, knot precision/count, deduplication and the
configured byte cap. Contexts are bounded per-neighbor tiles or thread-local
state, never an all-edges radial cache. Dynamic source coefficients are not
frozen, and generic basis-vector lookup is unchanged.
Forward contexts use typed structure-of-arrays shared storage with neighbors
contiguous. Packed frozen radial producers assign adjacent lanes to adjacent
channels; message/basis producers retain their original scheduling. Neighbor
accumulation and the force chain retain their original order.

## Radial paths and memory

`radial_mode direct` evaluates native formulas on the selected device.
`table` and `auto` build and qualify cubic Hermite value/derivative knots on
the host at setup or cache rebuild, then upload immutable device handles and
knots. Both use the derivative of the same interpolant. The 36 native basis
families retain their current warp, cutoff and historical derivative semantics;
`min_dist` defines the table domain, not a universal hard lower cutoff.

Effect mix-basis builds contracted tables by ordered species pair and shell.
The scalar and angular shells use their own cutoffs. The inner table includes
the fixed species factors and sums over input k. The outer table keeps k
separate so the device can apply the current source gate after lookup.
The host uploads each admitted shell directly into the final allocation.
For mix-basis, the hit and fallback counters count tiles of up to four
contraction rows.

Fixed Static/Effect and inner-gate contractions receive small scalar tables
first. Pure-W distance mixing and Adaptive outer coefficients use basis tables;
geometry-dependent Adaptive coefficients are never frozen. Legacy models with
a full distance mixer also request its basis tables. Rejected/unavailable
tables, nonfinite samples, capacity limits, and radii outside the table domain
fall back to **device Direct**. Device kernels do not call the CPU evaluator.
No fixed local B-array limits general basis widths; Shapeev retains its native
12-function coefficient storage limit.

`table_max_mb auto` bounds resident knot storage per MPI rank by 512 MiB;
on CUDA it uses `min(512 MiB, free_device_bytes/8)` measured during model setup.
An explicit nonnegative cap is used as supplied and is never enlarged. Tables
are pruned to the global union of species actually present in owned atoms and
ordered pairs between those species, rather than all serialized model types.
A changed species set rebuilds the cache. The knot cap does not bound graph,
feature, adjacency, parameter or communication storage.

`SUS2_KOKKOS_RADIAL` reports resident tables/bytes, hits, domain/capacity/invalid
Direct fallbacks and engine memory. Generic counters count basis-vector
requests at n=0; frozen counters count scalar contraction requests. By default
only the first force call after cache setup is counted, so contended global
counter updates do not distort ordinary timed steps. `profile_every N` enables
additional sampling. `counted_force_calls` and `counting=sampled` state this
scope; the counts are not totals over the whole trajectory or GPU qualification.

## Effect mix-basis parity check

Build the existing [kernel parity driver](tests/kokkos_kernel_parity.cpp)
against Kokkos 4.7.1. For a local Serial installation:

```bash
cd interfaces/lammps
c++ -std=c++17 -O2 -I"$KOKKOS_PREFIX/include" -IML-SUS2 -IML-SUS2-KK \
  tests/kokkos_kernel_parity.cpp ML-SUS2/sus2_sl_*.cpp \
  -L"$KOKKOS_PREFIX/lib" -lkokkoscore -lkokkoscontainers -o kokkos-kernel-parity
./kokkos-kernel-parity /path/to/small-mix-basis.sus2 direct
SUS2_TEST_REQUIRE_MIX_TABLE_HITS=1 \
  ./kokkos-kernel-parity /path/to/small-mix-basis.sus2 table
```

Run with small linear and tanh fixtures for both K and LK. Include a
dual-cutoff fixture to exercise edges inside each shell. The driver checks
energy, forces and global virial against the embedded CPU evaluator on dense
and simulated multi-owner cases. The table run also checks zero-budget
fallback against CPU Direct. The optional environment variable requires
resident hits on a fixture whose spacing and radial domain admit tables.
The driver deliberately prebuilds tables for all serialized species, so use
the actual LAMMPS pair for large models to exercise its active-species cache
and byte cap. Adaptive mix-basis (version 1.13.0) uses the same device pair style and
radial options. On a table hit it reads the base and response curves already
contracted over input channels. Direct evaluation reuses the radial basis
across response lanes. A source projection is computed per atom and used
by all its incident edges. The deterministic cross-engine check
`tests/kokkos_adaptive_mix_oracle.py` generates models and compares the
three projection layouts with native and PyTorch energies, forces and virials.

The execution marker reports the tested backend. A Serial
result establishes host parity.

## Ownership and communication

The pair copies the full owned-center neighbor list into a device CSR while
retaining skin neighbors. Every force evaluation checks the current distance
against the physical cutoff; prefiltering the CSR to a previous timestep's
force cutoff would miss entering pairs. Neighbor rebuilds, sorting/migration,
layout changes and model reloads invalidate the cached adjacency.

The staged chain is inner graph → forward signal exchange → owned outer
energies and reverse derivatives → reverse **signal-adjoint sum** → inner
reverse derivatives. Feature/adjoint buffers are distinct from atom forces.
Coordinate derivatives atomically accumulate both endpoints, including ghost
force slots; LAMMPS' standard atom-force reverse communication subsequently
returns those contributions to their owners. Global energy/virial reductions
count owned centers. `SUS2_KOKKOS_COMM` force exports are ghost slots handed to
LAMMPS, not a measured count of completed MPI force messages.

Product graphs run by dependency level with atom-by-product-row parallelism;
reverse rows group contributions by destination. Graph-node arrays use an
atom-contiguous layout for those graph launches. The optional forward-tile
variant shares a bounded 16-neighbor geometry/harmonic tile across channels.
Reverse kernels combine channel derivatives before endpoint updates; the
optional center-reduction variant further groups edge contributions. These
variants are opt-in, not the default layout or evidence that every model shape
has already been performance tuned.

LAMMPS uses integer communication counts and grows pair buffers by 1.5. The
adapter checks its callback payloads and its force-call layout against half
the signed-integer range. LAMMPS can allocate initial border buffers before
these checks; extreme halo capacities remain an upstream integer-storage
limit, not a qualified configuration or a whitelist of model channel sizes.

## Executed validation and scope

The standalone [radial test](../../tests/radial_test_device.cpp) passed with
the exact bundled Kokkos 4.7.1 **Serial** backend: all 36 basis families,
legacy/polynomial cutoff settings, B=12/65 (Shapeev B<=12), modern B=1,
k=0..5, fixed/dynamic contractions, independent gate coefficients/warps,
pair/K/L/LK maps, endpoints, domain/nonfinite/capacity fallbacks and cache
reconfiguration. Direct/CPU and Table/CPU-Table comparisons use
`3e-12*(1+abs(reference))`; Table/Direct errors are recorded separately.
Table admission preserves the CPU midpoint checks, not a global error bound.

The [kernel comparison](tests/kokkos_kernel_parity.cpp),
[native-oracle MPI qualification](tests/kokkos_qualification.py) and
[CPU/GPU benchmark harness](tests/kokkos_benchmark.py) are separate controls,
not the evidence of a completed campaign by themselves.

The earlier isolated A100 binary (`993ce7ff…`) passed a 368-run role-focused
CUDA/MPI raw replay, including MPI 1/2/4 and all eight role/tile/reverse
combinations. Its 100-case continuous Direct check also passed the declared
finite acceptance policy. That check uses plain L1/K6/body-3 fixtures, not
every model shape. The original CPU comparison remains 73 PASS, 7 FAIL and
20 unsupported; the separate fixed high-precision budgets accept the 40
Shapeev / `RBChebyshev_s_lmp` cases without rewriting those verdicts.

The same binary subsequently passed the complete recorded model/option matrix:
1,963 core plus 486 extension positive launches and six expected collective-safe
rejections, using CUDA and MPI 1/2/4. Another 163 smoke positives and six smoke
rejections are counted separately. A postrun read-only replay checked the raw
E/F/global-virial outputs, native binding, effective flags, GPU identity and
source receipts without rewriting the original reports.

The [evidence index](tests/kokkos_evidence_20261025.json) binds those results,
the separate finite Direct100 acceptance and the final performance measurements
to their sources and hashes. The full-model report retains its conservative
`MODEL_SCOPE_PASS_RADIAL_UNRESOLVED` label; the independently accepted finite
Direct100 contract is recorded separately, not used to relabel old strict
failures. These finite checks do not prove arbitrary inputs, high-order
Table100, long-time NVE conservation or untested memory capacities. The native
legal limits include L=0..4, tensor order <=2 and <=L, and Shapeev B<=12;
channel dimensions are runtime values, not a 2/4/8 whitelist.

The accepted Table update (`87c5eee6…`) additionally passed 35 targeted actual
CUDA lookup/kernel checks and 24 initial-geometry E/F/virial comparisons
against the prior GPU binary in the paired timing campaign. These checks cover the frozen Static, Effect and
FeCN6 models plus selected Legacy, Pure-W and Adaptive fixtures. The earlier
full CUDA/MPI matrix belongs to `993ce7ff…`; it was not rerun in full for this
Table update. The [Table evidence index](tests/kokkos_tableopt_evidence_20261025.json)
retains `gpu_qualified=false` and the original finite acceptance scope.

Campaign-specific role/AB scripts retain their original binary/hash guards;
they are not interchangeable reproduction commands for this candidate. Use
the separately identified sealed campaign runners and archives, not edited
guards in an older script. The index does not reclassify other historical
strict-radial failures.

## Measured throughput

The accepted Table update was measured on one A100-SXM4-80GB, using three
paired repeats against the earlier Table binary. Values are whole-loop
**atom·step/s**, with warmup excluded; `tabstep=0.001` Å is unchanged.

| Model | Atoms | Earlier GPU Table | Accepted GPU Table | Increase |
| --- | ---: | ---: | ---: | ---: |
| Carbon Static | 101,568 | 298,838 | 327,011 | 9.4% |
| Carbon Effect | 101,568 | 147,671 | 160,730 | 8.8% |
| FeCN6 | 13,888 | 118,085 | 135,133 | 14.4% |
| FeCN6 | 111,104 | 118,625 | 135,847 | 14.5% |

Both Table switches were enabled. Carbon used radial tile `1`; FeCN6 used `0`.
Carbon Static Direct measured 284,292 atom·step/s with the same 20-step warmup
and 100-step timing window: the accepted Table path was 15.0% faster.
FeCN6 Direct measured 123,935 atom·step/s in a shorter 20/100 window versus
Table's 50/500 window; its approximately 9.0% Table advantage is indicative,
not a matched-duration comparison. No new Effect or 111,104-atom FeCN6 Direct
timing is claimed. These are finite frozen-model results, not universal optima.

### Earlier CPU120/GPU comparison

One A100-SXM4-80GB versus 120 physical CPU cores on one `1t81c` node. Both
backends use the same frozen models, geometry, NVE input and radial mode;
warmup is excluded and each value uses three matched Loop-time repeats.
Speedup is `median CPU120 seconds / median GPU1 seconds`: below 1 means the
CPU is faster. These results describe the three frozen trained models, not
every model with the same family name.

| Model | Atoms | Direct speedup | Table speedup |
| --- | ---: | ---: | ---: |
| Carbon Static | 1,000 | 1.267 | 0.677 |
| Carbon Static | 9,600 | 1.068 | 0.590 |
| Carbon Static | 101,568 | 1.002 | 0.551 |
| Carbon Static | 1,000,000 | 0.922 | 0.483 |
| Carbon Effect | 1,000 | 1.267 | 0.665 |
| Carbon Effect | 9,600 | 1.060 | 0.556 |
| Carbon Effect | 101,568 | 0.984 | 0.526 |
| Carbon Effect | 1,000,000 | 0.923 | 0.466 |
| FeCN6 | 1,736 | 1.242 | 1.325 |
| FeCN6 | 13,888 | 1.173 | 1.029 |
| FeCN6 | 111,104 | 1.002 | 0.736 |

These earlier results use the pre-update `993ce7ff…` binary. All 66 GPU windows
completed and their original logs were replayed. The
independent cross-check reproduced all 22 groups' medians and ratios. Direct
is near CPU120 throughput at the larger sizes; Carbon's CPU Table path remains
faster. That earlier Table/Direct ranking does not describe the accepted Table
update above.

The measured Carbon settings are `GENERIC=0`, `FORWARD_RADIAL_TILE=1`,
`REVERSE_CENTER_REDUCE=0`, `FORWARD_ROLE_SPECIALIZE=1`; FeCN6 uses the same
settings except `FORWARD_RADIAL_TILE=0`. Apply the full `SUS2_SL_KOKKOS_`
prefix to each switch above. They were selected from the matched 100k-scale
experiment, not asserted to be universal optima; the compiled defaults remain
all zero.

The largest sampled whole-GPU peaks were 6,809 MiB (Static), 9,475 MiB
(Effect), and 4,977 MiB (FeCN6), including each card's baseline allocation.
These are sampled framebuffer values, not exact process allocation. CPU
total-rank peak RSS remains unknown. Secondary Pair timings are LAMMPS
rank-mean wall times, not CUDA kernel timings.

### Numerical acceptance

Keep the original CPU comparisons and their strict verdicts. For ill-conditioned
high-order radial functions, also compare energy, site energies, forces and
global virial to an independent high-precision mathematical reference. Declare
and propagate the rounding budget before examining backend errors; do not fit
a tolerance to an observed maximum or globally relax the original tests.
Coefficient bits, geometry, harmonic normalization, FMA evaluation and library
function errors must be accounted for. A finite tested library-function bound
is not a guarantee for all future inputs. A Serial witness or an independently
compiled CUDA probe does not establish the arithmetic path of another binary.

Report continuous Direct, Hermite Table and historical native linear-table
contracts separately. In particular, a high-precision continuous reference for
`RBChebyshev_s_lmp` does not demonstrate equivalence to its historical native
linear-table runtime. A numerical budget check and a conventional absolute/
relative check against a rounded reference are distinct verdicts. Qualification
must name the tested binary, model, inputs, radial contract and scope; an
unexecuted case remains unexecuted.

The preimplementation review used the official
[NequIP/Allegro interface](https://github.com/mir-group/pair_nequip_allegro),
[SevenNet distributed implementation](https://github.com/MDIL-SNU/SevenNet/blob/main/sevenn/pair_e3gnn/pair_e3gnn_parallel.cpp),
and native [SNAP Kokkos kernels](https://github.com/lammps/lammps/blob/develop/src/KOKKOS/pair_snap_kokkos_impl.h).
Allegro supplies local GPU graph/ownership lessons; its strictly local
algorithm cannot establish correctness for superlinear neighbor-message
paths. The official `pair_nequip` is single-rank. SevenNet supplies the relevant
forward-feature/reverse-adjoint pattern, and SNAP illustrates device layouts,
dependency staging, fused derivatives and bounded workspaces. These design
references do not transfer another implementation's validation to this one.
