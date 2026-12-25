# Self-contained superlinear LAMMPS CPU interface

`PairSUS2Embedded` / `pair_style sus2/embedded` is compiled directly into
LAMMPS, like the historical `PairSUS2MTP`. The model reader, radial functions,
spherical harmonics, product graphs, energy/force/global-virial evaluation and
MPI feature exchanges all live in this repository's `interfaces/lammps/ML-SUS2/`.
It does not call or link the training runtime, an external native inference
archive, Python, or an ASE calculator. No separate interface checkout is needed.

## ZBL in saved potentials

The [versioned radius table](../../docs/zbl-radii-v1.md) is selected by
the model header. No new pair-style argument is needed. Species mapping,
the maximum neighbor radius and pair cutoffs are checked on each load.
Radial interpolation affects only the learned part. ZBL uses its analytic
switch even in table mode. Keep the model header unchanged when restarting.

## Install and build

Use a separate LAMMPS source tree. The validated route is LAMMPS **10 Dec 2025**,
the old make workflow, Intel classic `mpiicpc`, Intel MPI, MKL and TBB, targeting
AVX2. This is not a claim of qualification with arbitrary LAMMPS versions or
compiler toolchains. For example, on the maintained cluster:

```bash
module load gcc/11.2.0 compiler/2022.1.0 mpi/2021.6.0 mkl/2022.2.0
```

The GCC module supplies the compatible C++ runtime; `mpiicpc` remains the
compiler. On another installation, initialize the corresponding Intel
environment so that `mpiicpc` and `MKLROOT` are available.

From the **superlinear repository root**:

```bash
LAMMPS_ROOT=/absolute/path/to/lammps
bash interfaces/lammps/scripts/install_superlinear_embedded_cpu.sh "$LAMMPS_ROOT"
make -C "$LAMMPS_ROOT/src" ml_sus2_embedded_avx2 -j4
"$LAMMPS_ROOT/src/lmp_ml_sus2_embedded_avx2" -h
```

Check that `sus2/embedded` appears in the pair-style list. The installer copies
the package-local sources to both `src/ML-SUS2/` and `src/`, and its two make
targets to `src/MAKE/OPTIONS/`; no `make yes-ML-SUS2` is required. Source files
remain maintained under **this model-code repository**, not in a temporary
benchmark directory or only in the downstream LAMMPS installation.

The installer preserves historical `sus2mtp` source/build files. It refuses a
tree containing the older `pair_sus2_superlinear.cpp` native wrapper; use a
separate tree rather than mixing the two implementations. Reinstallation
updates the installed embedded files, so keep local edits in the source
repository. No canonical server binary is automatically replaced.

The standalone CPU engine has a scalar fallback. The Intel LAMMPS make
target links MKL/TBB and enables the available dense projection kernels.

### Maintained cluster installation

The stable superlinear CPU LAMMPS executable is:

```text
/work/phy-weigw/app/superlinear/lmp
```

Load the Intel/GCC environment above before launching it with `mpirun`.
Use this executable for both `radial_mode direct` and `radial_mode table`.
The corresponding interface sources and installation scripts remain under
`interfaces/lammps/` in the superlinear repository. The cluster source mirror is
`/work/phy-weigw/20260321_Test/superlinear-radial-coefficient-gate-work-codex`;
the installed LAMMPS sources are under `/work/phy-weigw/apps/lammps-10Dec2025`.

For an update, synchronize the committed interface files, rerun the dedicated
installer, and rebuild `ml_sus2_embedded_avx2`. Reinstallation refreshes the
embedded sources; normal `make` recompiles them while reusing unchanged
LAMMPS core objects. Retain the target's `-fp-model precise` override for
`pair_sus2_embedded.o` and `sus2_sl_*.o`, and the existing Intel link settings.
Do not switch precision or remove optimization flags simply to shorten a build.

Before replacing the stable entry, run the native-reference E/F/virial
qualification, Direct/Table and numbered/explicit input checks, MPI and model
reload checks, and the provided carbon examples. Install only the passing
binary, back up an existing entry, and replace it atomically. Release provenance
is recorded beside it in `LAMMPS_PRODUCTION.json` (source commit, file hashes,
binary hash and qualification reports). The installer itself never publishes
the binary. A new installation does not restart existing jobs.

This is a separate superlinear entry: the historical
`/work/phy-weigw/cpu-lammps/lmp.ml-sus2_tabstep_intelmpi`, native training and
GPUMD executables are not replaced by this workflow. Interface/docs synchronization
does not imply updating unrelated training sources in an older server checkout.

## Directional coordination

Rebuild the CPU pair style before loading a directional Effect or
Adaptive mix-basis file (1.14.0 through 1.24.0). The model chooses the directional order
`J = directional_gate_l_max` in the range `1..sh_l_max` (up to 4). No additional
pair-style setting is required. The [Kokkos CUDA build](README.superlinear-kokkos.md)
routes these models to the direct native CUDA evaluator. Check the runtime
diagnostic if a table was requested.

For each directed edge the kernel contracts the source's inner moments with
the reverse-direction harmonics. It subtracts only the current reverse image
using the source-to-center radial parameters. A long radial edge still queries
all saved angular orders when the reverse contribution is outside the shorter
angular cutoff. Direct evaluation and radial tables use the same contraction
and differentiate the same respective radial functions.

Versions 1.16.0 and 1.17.0 also correlate the two endpoint moments projected
perpendicular to the bond harmonic. The kernel uses the existing halo width,
adds adjoints to both atoms and differentiates the projection with respect to
the bond direction. Only the axial term needs a reverse-pair radial slope.

Versions 1.18.0 and 1.19.0 resolve the transverse term by |m| for J up to 4.
The same endpoint buffers supply every sector. The CPU kernel replays at
most three generator powers in reverse to differentiate both endpoints and
the bond axis. The step cache retains the same dimensions. Include
`dev_src/sus2_sl_azimuth.h` when distributing source snapshots. Both CPU
and Kokkos installation scripts copy it into the standalone build tree.
Kokkos CUDA uses direct FP64 evaluation for these directional files.

Versions 1.20.0 and 1.21.0 also correlate distinct degrees within a common
|m| sector. The reverse pass differentiates each degree-lowering map.
Versions 1.22.0 and 1.23.0 additionally multiply the two axial responses
after subtracting the respective ordered direct pairs. These last two
versions cache both axial responses and the forward-pair slopes, adding
3 × J × G doubles per cached edge. All four versions keep the same ghost
exchange width and use the existing cache budget.

These versions also support `RBChebyshev_sss_asym` with either one or two
cutoffs. For both `K` and `LK` scaling, the fixed asymmetry parameters span
−0.75 to 0.75 across the K input channels (zero for K=1). Distinct channels
remain separate even where fitted slope and shift coincide.

Ghost exchange appends `G * ((J+1)^2 - 1)` values per atom in each direction
for the source moments and their adjoints. The existing step-cache budget also
covers the projected directional correction and reverse-pair slopes. Uncached
edges recompute these quantities. The Effect batch BLAS path is disabled for
directional models.

Version 1.24.0 stores independent endpoint channel pairs. The CPU pair
and [native CUDA pair](README.superlinear-native.md) share the channel
order in the model file. On CPU `SUS2_SL_PAIR_CROSS=0` disables local
reverse-pair reuse. Bilateral columns can share work when the two images
are proven to be opposite. The one-sided projections keep the appropriate
sender for each direction. For directional limits `J,H,lambda` the angular
exchange width uses `max(J,H)` for the highest stored order.

## CPU selection and memory

Keep the existing `pair_style sus2/embedded` input. The model file selects
basis, gate and cutoff conventions. Neither the input `radial_mode` nor
the exported potential is changed at run time. CPU kernels use double
precision. Different grouping of sums can change the last bits. In table
mode the comparison to a direct evaluation additionally includes the error
of the specified Hermite interpolation.

- For complete legacy/Effect and Static layouts the blocked path evaluates
  eight neighbors at a time. It supports equal and split shell cutoffs,
  K/LK, pair and L sharing, and both symmetric and asymmetric Chebyshev
  coordinates with the legacy envelope. It uses the radial input k for
  asymmetry even if the scale is shared. ZBL runs on this layout only if
  the neighbor list needs no extension beyond the ML cutoff.
- Blocked dispatch requires a supported graph, angular order at most four,
  at most 64 input radial functions and at most 64 basis terms. These are
  implementation limits of this layout. Valid larger models retain the
  general engine. For small split-shell frozen models (L ≤ 2, at most eight
  functions and 128 moments), fewer than three active neighbors per padded
  block selects scalar table lookup for this evaluation. The choice is
  re-evaluated when the neighbor list changes.
- Effect mix-basis evaluates shared warp coordinates once where possible.
  Tiled interpolation supports broad output rows and partial hits. A full
  table, a budget miss, a point outside the radial domain and a point
  outside the angular cutoff keep their respective interpolation, direct
  evaluation and zero-shell behavior. The order of first use matters for
  memory-limited tables.
  For eligible direct mix models with split cutoffs, up to 128 edges are
  grouped by shell for the radial calculation only. Long edges evaluate
  just the scalar radial terms. Results are written to the original slots
  before processing angular features, pairing or reducing adjoints.
- In 1.24.0 the CPU path with BLAS can process four independent image pairs
  per block. The two directed terms, their chemical ordering and their
  self subtractions remain distinct. Only proven opposite images can share
  their symmetric projection. Torques and directed radial slopes propagate
  through the reverse pass. Unpaired or uncached images have a scalar
  implementation. The opposite image may be owned by a different MPI rank.
  An AVX-enabled build vectorizes the rotation and its transpose across
  images. Other builds use the same recurrence with portable double arrays.
- For scalar Adaptive models the engine can forward the projected gate
  instead of raw source components. It applies the tanh adjoint where used
  and projects the summed adjoints back at the source. For Adaptive mix,
  it defaults to this exchange only if the payload does not grow. Tensor
  models retain raw communication. A rank can compute its local projection
  once per active source. A standard full linear projection may also cache
  the effective radial coefficients. Matching warp coefficients permit
  direct reuse of the inner basis by ordinary Adaptive.
- Split shells change the radial envelope, not which directional moments
  can be read from the source. All angular orders up to the configured
  directional limit remain available on a long scalar edge.

### Ordinary Adaptive coefficients

The outer basis depends on the ordered species pair and the physical
cutoff. Coefficients depend on the source atom and remain dynamic.
The table route binds a complete shell only after all of its scalar
tables have passed the ordinary midpoint and memory checks. It reuses
one set of Hermite weights for the shell. An asymmetric warp retains
its channel index even when two fitted scales and shifts coincide.
The scalar and angular grids remain distinct with split cutoffs.

Disjoint, unbound tables on one grid can be transposed once into a
distance-major panel. The old arrays are released. The temporary copy
must fit both the remaining knot budget and a 32 MiB limit. Otherwise
the kernel reads the original arrays. Shared or duplicate tables are
never copied for another pair. Missing, rejected or out-of-domain data
follow the scalar evaluator. Reconfiguration invalidates all panel views.

For a full linear Adaptive projection without tensor messages, a cached
MD edge can sum angular adjoints over the output channels before
differentiating each real harmonic. It keeps all ordered radial responses
and all source-feature adjoints. A request for the full Jacobian still
uses the general evaluator.

### Bounded storage and diagnostic options

Step records are invalidated on every force evaluation, including `run 0`,
migration and neighbor rebuilds. `SUS2_SL_STEP_RADIAL_CACHE_MB` controls the
logical edge-record budget per MPI rank (default 128 MiB). The automatic
blocked Static table route caps its use at 32 MiB. An explicit
`SUS2_SL_STEP_RADIAL_CACHE=1` requests the configured budget. Set the switch
to 0 or the budget to 0 to turn off this cache. The persistent radial
tables, allocator slack, projection scratch, neighbor lists and MPI buffers
are separate from this budget. For mix models with many edges, a compact
inner record can be retained while outer buffers are recycled over tiles
of whole centers. Ordinary Adaptive can process a complete group of
centers through the forward, product and reverse stages before reusing
the outer basis slots. A direct gate that already produced the outer
basis keeps its original prefix until it has been consumed. Once the
prefix has been processed, the slots can be reused. Unsorted lists
and budgets too small for one center use
the ordinary prefix cache and recompute the rest.

For ordinary Adaptive, one inner radial value and slope per channel
survive the two halo exchanges. The remaining budget is used to store
the wider outer basis only until the corresponding adjoint pass.
Sorted centers can reuse those rows in a ring. The direct path evaluates
up to eight independent ordered edges at once for the legacy cutoff and
both SSS warps (L through 4, up to 128 radial functions and the basis limit
in `fast_ops::kMaxFastR`). The pullback batches eight neighbors of one
receiver and accumulates a single seed per harmonic before applying its
derivative. Larger dimensions and incomplete gate batches use the scalar path.
Each periodic image keeps its own displacement and force contribution.

In table mode these same basis lanes can evaluate known capacity misses
and distances below the first knot. Within a tile of complete centers,
the probe reads only previously resolved keys. A partial group keeps its
analytical values and slopes for rejected channels and replaces table hits
with their normal Hermite interpolants. Unseen and invalid grids follow
the original admission and validation order. This leaves the spacing,
interpolation, allocation policy and memory, domain and invalid counters
unchanged. No new edge records are allocated for the fallback.

For direct Effect mix with the packed graph, a single thread, at least 16
owned centers and eligible grouped radial blocks, the kernel switches to an
eight-center outer window if more than one third of the blocks would miss
the step cache. The window must cover a complete batch. Each batch finishes
its local energy and adjoints before its outer records are reused. Gate
records still use the global edge order across MPI exchanges. Identical
asymmetric inner and outer warps can retain a prefix for joint evaluation.
Table mode keeps its normal cache layout. For an eligible shared single-cutoff
Effect mix table with 4, 8 or 16 outputs, the kernel keeps contiguous
interpolated output rows through the contraction. A partially covered
batch uses the ordinary table or direct fallback as a unit. The spacing,
hit checks and ordered species keys stay the same.

In the directional cross projector, the two ordered self terms may
belong to different MPI ranks or cache tiles. For unlike elements
with no matched reverse edge, the direct SIMD route batches the missing
angular curves using reversed species indices and the same cutoff.
The block includes the derivatives and skips the monopole. It does
not merge periodic images or average the two single-ended signals.

Adaptive mix broadcasts shared amplitude coefficients across the radial
batch. Element-specific amplitudes use a broadcast for a common source
species and independent lookups for heterogeneous batches.

For grouped Adaptive mix or directional Effect lists, the footprint
estimate uses the whole local edge list and the record width from the
loaded model. Above 16 MiB the kernel targets 576 KiB of outer records
per tile, rounded to accommodate the largest complete center and limited
by the configured budget. It can reconstruct low-order harmonics locally.
If retaining a warp also requires harmonic storage, both are charged.
Small lists that fit stay in one batch to retain more reverse-image pairs.
Each unpaired edge is evaluated with its own ordered radial data.

The direct 1.24 cross projection has a separate compact layout when a
short basis bank and its projected values fit the packing criterion.
It keeps a full list when possible, even above 16 MiB, so that the
inner and outer layers share a basis sweep and inverse images can stay
paired. A tight step budget still permits center tiles or a prefix cache.
During the reverse sweep each moment adjoint contributes to both the
radial contraction and the harmonic adjoint. The harmonic derivative is
applied once after reduction over all output channels. Basis sizes 8
and 10 have fixed-width loops, with a runtime-width loop for other sizes.
Use `SUS2_SL_CROSS_BATCH=0` to compare with the ordinary contraction.

For eligible output ranks 4 through 16, the general Effect mix route
contracts a contiguous row of outputs at once. The Adaptive mix table
route can use the same layout for scalar gates with at most 64 amplitude
lanes. The source projection is transposed once locally, and both values
and adjoints are restored before subsequent communication. A shared
output uses a broadcast. Wider and tensor projections keep their normal
loop. These optimizations leave the serialized model and MPI payload
unchanged.

The general mix table route can also batch previously resolved analytical
misses, using up to 8 edges at a time within a 256-edge window. The probe
reads only existing capacity rejections and the lower distance boundary.
A hit in the other shell still interpolates its own value and slope.
Unseen keys and invalid grids follow ordinary lookup in edge order.
The temporary storage shares the existing lane buffer. Shell-local
counters and table admission remain unchanged.

The following controls are for paired diagnostics. Leave them unset for
automatic selection. A value of 0 disables the indicated optimization.
A value of 1 cannot override a model or memory constraint.

| Variable | CPU work controlled |
| --- | --- |
| `SUS2_SL_CPU_FAST` | Blocked processing and related optimized loops |
| `SUS2_SL_PAIR_CROSS` | Local reverse-image reuse in 1.24.0 |
| `SUS2_SL_CROSS_SIMD` | Four-image directional transform and its adjoint |
| `SUS2_SL_MIX_LANES` | Eight-edge curve batches with at most 256 KiB of working rows |
| `SUS2_SL_MIX_CHANNEL_SIMD` | Contiguous output rows on eligible mix paths |
| `SUS2_SL_MIX_MISSES` | Batch known analytical misses in cached general mix tables |
| `SUS2_SL_MIX_TILES` | Complete-center outer tiles for eligible Effect, directional and Adaptive mix |
| `SUS2_SL_MIX_WARP_CACHE` | Retain eligible tiled coordinates and derivatives |
| `SUS2_SL_MIX_REDUCE` | Group angular pullbacks by degree |
| `SUS2_SL_MIX_BANKS` | Full-shell table index and fused evaluation of analytical misses |
| `SUS2_SL_ADAPTIVE_PROJECTED_COMM` | Forward projected Adaptive signals, subject to layout compatibility |
| `SUS2_SL_ADAPTIVE_COEFFICIENT_CACHE` | Full linear Adaptive coefficient cache |
| `SUS2_SL_ADAPTIVE_TABLE_BATCH` | Bind qualified ordinary Adaptive tables by shell |
| `SUS2_SL_ADAPTIVE_TILES` | Reuse ordinary Adaptive outer basis slots over complete centers |
| `SUS2_SL_ADAPTIVE_LANES` | Batch ordinary Adaptive direct radial evaluations, including eligible table misses |
| `SUS2_SL_ADAPTIVE_MISSES` | Batch known capacity and sub-grid misses within ordinary Adaptive table tiles |
| `SUS2_SL_ADAPTIVE_PULL` | Batch ordinary Adaptive inner harmonic adjoints on cached direct or table edges |
| `SUS2_SL_EFFECT_SOURCE_CACHE` | Per-source Effect modulation |
| `SUS2_SL_EFFECT_FORWARD_STREAM` | Streaming Effect moments |

Use the same environment on all ranks. `tests/embedded_cache_check.py`
covers optional routes and `tests/embedded_fast_check.py` compares a real
LAMMPS execution to an independent native program. For an additional
standalone regression with no MPI or BLAS requirement, run from the
repository root using a C++17 compiler:

```bash
iface=interfaces/lammps
c++ -O2 -std=c++17 -I"$iface/ML-SUS2" \
  "$iface/tests/embedded_cpu_routes_check.cpp" \
  "$iface"/ML-SUS2/sus2_sl_*.cpp -o /tmp/sus2-cpu-routes
/tmp/sus2-cpu-routes "$iface"/tests/fixtures/two_cutoff/fixtures_v2/*.mtp \
  "$iface"/tests/fixtures/effect-mix/*.sus2
c++ -O2 -std=c++17 -I"$iface/ML-SUS2" \
  "$iface/tests/embedded_adaptive_table_batch_check.cpp" \
  "$iface"/ML-SUS2/sus2_sl_model.cpp \
  "$iface"/ML-SUS2/sus2_sl_radial.cpp \
  "$iface"/ML-SUS2/sus2_sl_radial_math.cpp -o /tmp/sus2-basis-lookup
/tmp/sus2-basis-lookup
```

Append paths to native directional and Adaptive models to extend coverage.
The check varies neighbor density, image order, local/ghost endpoints,
cache capacity and interpolation. It also compares the lane warp and
slope against the scalar formula near zero, the branch boundary and large
arguments. Run the separate MPI checks before changing a production binary.

## Static carbon example

For a native-exported one-species carbon Static model named `model.sus2`
and a LAMMPS data file with atom type 1 = C, the key lines are:

```lammps
units metal
atom_style atomic
boundary p p p
newton on
read_data data.in
mass 1 12.0107
pair_style sus2/embedded model.sus2 radial_mode direct
pair_coeff * *
neighbor 1.0 bin
neigh_modify every 1 delay 0 check yes
run 0
```

These model/data filenames are user-supplied, not bundled trained weights.
Paths are resolved from the LAMMPS working directory. The model file selects
Static versus other supported architectures; there is no extra `static` flag.
Numbered mapping sends **LAMMPS type i to native model species i-1**. Neither
`Masses` nor data-file comments infer elements. The number of declared LAMMPS
types must not exceed the model species count: this selects only its prefix,
not an arbitrary subset. The user must match the model's native species order.

Alternatively put the filename in `pair_coeff`, without symbols:

```lammps
pair_style sus2/embedded radial_mode direct
pair_coeff * * model.sus2
```

Specify the filename in only one place, never both commands. For arbitrary
subsets/reordering, the existing explicit syntax is unchanged:

```lammps
pair_style sus2/embedded model_elements C radial_mode direct
pair_coeff * * model.sus2 C
```

Here `model_elements` gives the **full model species order**; the symbols after
the filename map each **LAMMPS atom type**. This C example is equivalent to the
numbered form. For multielement models give the full model list and one symbol
per LAMMPS type. NULL mappings remain unsupported.

Reinstall and rebuild to obtain the numbered shorthand; old binaries do not
support it. This syntax change does not change kernel mathematics.
[Direct](examples/static-carbon/in.direct) and [Table](examples/static-carbon/in.table)
templates use your `data.in` and `model.sus2`; no checkpoint is bundled. From
the repository root, with those files in the working directory:

```bash
mpirun -n 4 "$LAMMPS_ROOT/src/lmp_ml_sus2_embedded_avx2" \
  -in interfaces/lammps/examples/static-carbon/in.direct
# Or use in.table with the same files.
```

The repository also provides a [self-generating 2016-atom diamond input](examples/static-carbon/in.diamond)
(7 x 6 x 6 conventional cells, lattice parameter 3.56054 angstrom). It runs a
single-point initialization by default, without requiring a geometry file:

```bash
mpirun -n 4 "$LAMMPS_ROOT/src/lmp_ml_sus2_embedded_avx2" \
  -var model "/absolute/path/to/static-C.sus2" -var radial table \
  -in interfaces/lammps/examples/static-carbon/in.diamond
```

For this variable-based input, use a model path without whitespace and leave
`${model}` unquoted inside the LAMMPS input so that LAMMPS expands it.
Use `-var radial direct` to evaluate the same model without interpolation. The
lattice parameter is an example starting geometry, not a universal equilibrium
value. After a successful single-point check, an illustrative 300 K, 1 bar NPT
section is:

```lammps
velocity all create 300.0 172900 mom yes rot yes dist gaussian
timestep 0.0005                    # metal units: ps; 0.5 fs
fix integrate all npt temp 300.0 300.0 0.05 iso 1.0 1.0 0.5
thermo 50
thermo_style custom step temp pe ke etotal press vol
run 1000                          # 0.5 ps; a short check, not equilibration
```

## Direct and table evaluation

The CPU pair style reads both cutoffs from the model. For Chebyshev SSS and
log1p Laguerre models with a shorter `angular_max_dist`, the inner and outer
moments use `max_dist` for `l=0` and `angular_max_dist` for `l>=1`. The
two shells share the underlying radial basis and apply their respective smooth
envelopes. Both direct and tabulated evaluation use these cutoffs for energy,
force and virial. Omitting `angular_max_dist` selects the single-cutoff model.
Effect mix-basis also supports distinct cutoffs in the Kokkos pair style.

`radial_mode` accepts `direct`, `table`, or `auto`; the default is `direct`.
For an explicit analytical reference use:

```lammps
pair_style sus2/embedded model.sus2 radial_mode direct
pair_coeff * *
```

For an Effect `effect-mix-basis` checkpoint (native version 1.12.0), both
linear and tanh gates use the model's K or LK warps. For each ordered element
pair and angular shell, the inner table stores the sum over radial basis and
input channels, including the fixed element coefficients. The outer table
stores one contracted curve per input channel and outer rank. Each MD step
multiplies these curves by the current source atom's gate after ghost exchange.
The position derivative and the derivative through the source gate both
contribute to the forces and virial. Below `min_dist`, the engine evaluates
the analytical curves. The table budget applies to all inner and outer shells.
The bundled two-species fixtures cover a K/tanh model and a decoupled LK/linear
model. Run `tests/mix_basis_check.py --native /path/to/mlp-sus2 --embedded /path/to/embedded_efs`
to check their energy, forces and virial with one and two simulated domains.

Adaptive mix-basis checkpoints (version 1.13.0) work with the same pair
style and radial options. The inner table stores one curve per output
channel at each angular order. The outer table stores one base curve and one
response curve per independent gate component for each ordered species pair,
angular order and output channel. A full gate has one component per basis
index; `shared-o` reuses these components across output channels. A
`shared-n` gate uses its configured latent width. Contracting the input
channels into these curves leaves the source environment and its force
derivative dynamic at every MD step.

For scalar Adaptive mix, the CPU pair style exchanges the shorter of the
raw feature vector and the projected gate by default. Set
`SUS2_SL_ADAPTIVE_PROJECTED_COMM=0` to exchange raw features, or `1`
to exchange projected features. Tensor messages use raw features. The
owner accumulates the contributions from its ghost copies before applying
the remaining source derivatives.

Tables use cubic Hermite values and the derivative of the **same interpolant**.
Fixed inner/outer radial coefficient contractions are tabulated together with
their derivatives; identical complete requests share storage. Dynamic Adaptive
coefficients are not frozen into distance-only functions. `tabstep 0.001` is in
angstrom. The default `table_max_mb auto` allocates knot storage lazily for
actual requests, without a fixed 64 MiB cap. It does not reserve all tables in
advance. To impose an optional knot-storage limit, use a numeric value such as
`table_max_mb 64` (64 MiB **per MPI process**); `table_max_mb 0` disables knot
storage and evaluates directly. The limit does not cover total process memory
or request metadata. Out-of-domain, unsafe and over-budget requests, and failed
allocations, fall back to direct evaluation.

Frozen request metadata includes only ordered pairs of species actually present
among owned atoms across all MPI ranks. Declaring eight LAMMPS types does not
retain absent species: six present species produce 36 ordered pairs instead of
64, while preserving the original model species indices and input mapping.
The global presence set is refreshed at initialization and neighbor rebuilding,
covering type changes, atom creation/deletion, migration and repeated `run 0`.
Ranks with no owned atoms still participate. A new model clears the previous
selection. Knots remain lazy; pruning metadata alone does not claim savings for
unused tables that were never allocated.

Read-table mode is numerical interpolation and must be checked against direct
or native E/F/virial results for the chosen model and spacing. It is not always
faster. The initial `rank0_*` diagnostic is one rank's first evaluation, not a
whole-trajectory hit rate. Optional `profile_every 50` reports interval timing
and all-rank table counters; leave it at its default zero for fair speed tests.

## Supported scope and limits

- Native-exported Static, Legacy/Effect, Pure-W and Adaptive models, including
  supported inner/outer cross or diagonal graphs and species energy readout.
  Persisted native legality rules still apply, especially for Pure-W.
- `L`, `K`, `LK`, `pair` radial-coordinate sharing; supported separate inner
  coefficients/warps, Adaptive projections, joint/tensor paths and ZBL.
- `L=0..4`; valid K/radial/gate/outer dimensions follow native graph rules,
  not a benchmark-shape whitelist.
- CPU supports global virial, per-atom energy, symmetric six-component
  stress and full nine-component per-atom stress. Use the nine-component
  compute for the heat current as described below.
- Hybrid/NULL mappings, excluded or scaled neighborhoods, old residual,
  multilayer and old edge-L1 models are unsupported.
- Use `newton on` and complete full neighborhoods. Molecular atom styles need
  unscaled `special_bonds lj 1 1 1` environments.
- Restart files do not serialize this pair's model; after `read_restart`,
  reissue `pair_style` and `pair_coeff` with the original model file.

The reader checks layout, finite coefficients, enums and graph bounds. It does
not independently reconstruct every canonical joint Clebsch-Gordan topology;
use native-exported models rather than hand-editing model graphs.

## Site virials and heat current on the CPU

Use the **nine-component** pair virial to compute a many-body energy current.
The pure atomic CPU example [in.heat-current](examples/in.heat-current)
writes all three parts. The essential LAMMPS commands are

```lammps
compute sl_ke all ke/atom
compute sl_pe all pe/atom
compute sl_W  all centroid/stress/atom NULL virial
compute sl_J  all heat/flux sl_ke sl_pe sl_W
```

- `c_sl_J[1..3]` is the total extensive energy current. Components 4–6
  contain convection, including site potential energy. Subtract the latter
  vector to obtain the potential (interaction) current. In metal units the
  output is in eV Å/ps. Divide by the cell volume once for current density.
  No volume division goes into the extensive current. For diffusive mixtures,
  a thermal conductivity calculation may also need mass-current corrections.
- Specify `NULL virial` to exclude the kinetic stress. LAMMPS converts W to
  negative pressure times volume in its stress computes and reverses that
  conversion in `heat/flux`. Do not negate the output of `heat/flux`.
  For manual reconstruction from a stress dump, use W = −S / nktv2p
  (nktv2p = 1.6021765e6 in the tested metal build). The column order is
  xx, yy, zz, xy, xz, yz, yx, zx, zy. Multiply W by the velocity as a
  **column**, e.g. Jpot,x = Wxx vx + Wxy vy + Wxz vz for each atom.
- `compute sl_sym all stress/atom NULL virial` gives the first six columns
  of the symmetric part (W + transpose(W))/2 with the same stress conversion.
  Both computes can run on the same step. A symmetric total virial does
  not imply a symmetric site virial. Using only six components in
  `heat/flux` can discard a finite part of the instantaneous energy current.
- The site tensor here follows the GPUMD energy partition for the site's
  own energy readout. The LAMMPS centroid API carries its nine components.
  It does not imply a geometric centroid of a cluster. Other pair styles
  define their own partition. This feature is specific to the embedded
  CPU implementation. The native CUDA path explicitly rejects such requests.
- Per-atom storage and extra work are enabled on demand. Static models tally
  in the normal force pass. Two-layer models retain three spatial moments of
  the gate adjoint and run reverse communication for each moment on sampled
  steps. The optional fused primitive panel has a 64 MiB budget per rank.
  Unavailable panels use three individual pullbacks. The panel budget excludes
  other scratch and communication storage. Allocations can be reused later.
  Dump or sample at an appropriate interval. Thermodynamic output referencing
  the compute can add sampling steps as well.

### Definition and two-hop propagation

Let dᵢⱼ = xⱼ − xᵢ for the specific image in a directed neighborhood and let
Uᵢ be the potential energy read out at center i. In the unfolded graph the
site-energy definition is

```text
W_q = sum_i (x_i - x_q) ⊗ (∂U_i / ∂x_q)
Jpot = sum_q W_q v_q
J    = Jpot + sum_q (U_q + K_q) v_q
```

This sum includes the images of every energy center that depends on q.
A direct term goes to the neighbor j with lever −dᵢⱼ. For i → j → k and
g = (∂hⱼ/∂dⱼₖ)ᵀ (∂Uᵢ/∂hⱼ), the ordinary inner pullback supplies
−dⱼₖ ⊗ g on k. Add −dᵢⱼ ⊗ g on k and +dᵢⱼ ⊗ g on j. These two corrections
cancel in the global virial, but the velocities of j and k can differ.
Form the moments on each image before reducing adjoints to the owner. This
also handles self images, a second neighbor outside the direct cutoff and
periodic paths for which a single minimum-image distance is incorrect.
Center-only terms carry no outer lever. The ZBL energy is counted once.

See the [GPUMD derivation](https://gpumd.org/theory/heat_current.html),
[Fan et al. (2015)](https://doi.org/10.1103/PhysRevB.92.094301),
[Gabourie et al. (2021), Eqs. (8)–(10)](https://poplab.stanford.edu/pdfs/Gabourie-SpectralKthMoS2-prb21.pdf#page=2),
[Tai et al. (2025)](https://doi.org/10.1021/acs.jctc.4c01659) and the
[LAMMPS heat/flux interface](https://docs.lammps.org/compute_heat_flux.html).

### Run and verify

From the repository root, with LMP and MODEL set to absolute executable
and single-species Static C potential paths, respectively, run

```bash
d="$PWD/interfaces/lammps"
mpirun -n 4 "$LMP" -var model "$MODEL" -var radial table \
  -var current "$d/examples/in.heat-current" -in "$d/examples/static-carbon/in.heat"
python "$d/tests/embedded_atomic_virial.py" --lmp "$LMP" --potential "$MODEL" \
  --types 1 --geometry image --ranks 4 --radial direct
```

The short example produces a current file and a dump of both stress
representations. It is a smoke test only. The independent check displaces
one image in a replicated cell and takes a fourth-order central difference
of every site energy. It reconstructs the full site virial, forces and
current, checks the tensor sums and reports the effect of transposition and
symmetrization. It requires NumPy. Supply `--reference /path/to/old-lmp` for
an independent binary with a compatible site-energy implementation. For
multi-species models, use the one-based model indices in `--types`.
Use `--geometry chain` to probe two-hop paths, `--geometry skew` for boundary
crossings, and `--radial table` to compare an interpolated candidate to
direct reference site energies. Synthetic distances can be far from the
range of a particular model. Check energy scales and vary `--h` in case
of cancellation. This test targets the interface, not model accuracy.

## Verification and source provenance

The 2026-10-19 package includes the qualified inference source and Intel build
files. The numbered shorthand changes pair-input handling, not kernel
mathematics. The rebuilt numbered-input binary passed:

- 92 existing native-oracle/MPI checks and 3 expected error-input rejections;
- 56 numbered/explicit input checks and 12 expected error-input rejections,
  including Direct/Table, multiple model families, prefixes, reordered
  explicit symbols, atom migration and short NVE checks;
- 2 Direct/Table checks reloading H/O, C/N and H/O models into the same pair
  instance without retaining inferred element metadata;
- 4 four-rank runs of the Direct/Table templates and self-generated diamond
  example, each with 2016 atoms.

The original tolerances were retained (direct 1e-9, table 2e-6 in the native
oracle comparisons). Separately, the earlier Static/Effect carbon package
passed eight model/mode/rank E/F/virial checks and 24 short NPT runs on
2016-atom diamond. These are bounded qualifications, not proof of long-time
stability for arbitrary models.

For a local installer-only regression (not compilation or numerical proof):

```bash
python3 interfaces/lammps/tests/embedded_install_check.py
```

`tests/embedded_efs.cpp` is a portable evaluator for comparison against an
independent native oracle. `tests/cpu_qualification.py` accepts a real LAMMPS
binary and an external native fixture tool supporting `eval-efs MODEL CFG`;
the oracle and frozen test datasets are test inputs, not runtime dependencies.
`tests/embedded_input_check.py` and `tests/embedded_reload_check.py` add the
numbered-input and same-instance reload regressions using those external
fixtures. Run these MPI tools inside a four-core CPU allocation; they do not
submit scheduler jobs themselves.

For focused storage/selection checks, compile and run the standalone regression
with an external eight-species model (the fixture is never modified):

```bash
c++ -O2 -std=c++17 -Iinterfaces/lammps/ML-SUS2 \
  interfaces/lammps/tests/embedded_radial_selection_check.cpp \
  interfaces/lammps/ML-SUS2/sus2_sl_model.cpp \
  interfaces/lammps/ML-SUS2/sus2_sl_radial.cpp \
  interfaces/lammps/ML-SUS2/sus2_sl_radial_math.cpp \
  -o /tmp/embedded-radial-selection-check
/tmp/embedded-radial-selection-check /absolute/path/to/eight-species-model.mtp
```

This checks noncontiguous original species indices, lazy construction,
selection reset, explicit zero/finite caps and default storage above 64 MiB.
It does not replace actual MPI lifecycle or native-reference E/F/virial checks.

`tests/embedded_species_check.py` provides a bounded four-rank regression
against a frozen pre-change LAMMPS CPU binary:

```bash
python interfaces/lammps/tests/embedded_species_check.py \
  --candidate /absolute/path/to/new/lmp --reference /absolute/path/to/frozen/lmp \
  --model /absolute/path/to/eight-species-model.mtp \
  --cfg /absolute/path/to/fecn6-water.cfg --out /new/qualification/directory
```

It compares Direct/Table E/F/global virial/site energies for the six-species
FeCN6 geometry, then checks type changes, creation/deletion, repeated `run 0`,
migration, same-pair reload and explicit zero/small caps with empty MPI ranks.
The report retains the original `1e-9` direct and `2e-6` table tolerances.
Default/auto storage must avoid memory and invalid fallbacks; distances outside
the table domain must still use direct evaluation. `tests/embedded_efs.cpp`
also accepts optional storage budget and `present` species-selection arguments
and emits `RADIAL_STATS_JSON` for portable diagnostics.
