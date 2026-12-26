# PySuperlinear

Native C++ energy, forces and stress for ASE; phonopy/phono3py workflows use
the same calculator. Static, coordination-effect and Adaptive models support
shared and per-element readout. No training process or temporary CFG files are
needed for ASE evaluations.

The calculator reads the [saved ZBL interaction](../../docs/zbl-radii-v1.md).
Inspect `calc.metadata["zbl_radius_table"]` for `sl-zbl-radii-v1`, `legacy`,
`fixed` or `off`. Enabled models report `zbl_max_outer` in Å and typewise
models also report `zbl_typewise_cutoff_factor`. Supply model species in
the serialized order. Native and embedded evaluations each include the
interaction once, including when the ZBL cutoff exceeds the learned cutoff.

Adaptive `shared-o` is selected in the saved model, with no additional ASE
flag. Rebuild this extension from the updated source; `calculator.metadata["projection"]`
reports `"shared-o"`. See [the model configuration](../../docs/ADAPTIVE_SHARED_O.md).

## CPU execution backends

The default `SuperlinearCalculator(model, species)` uses analytic float64
radial functions. The native reader validates the saved model first. For
supported spherical-harmonic layouts, `backend="auto"` then uses the embedded
CPU kernel in the current process. This covers Static, Effect and Adaptive,
including grouped channels, regular and mix-basis variants, species readouts,
Adaptive full/shared-o/shared-n and Effect tanh-gate. For native layouts
outside the embedded subset (including older residual and multi-layer gates)
the native evaluator remains available. Check `calc.metadata["backend"]` and
`calc.metadata.get("backend_fallback_reason")`. Use `backend="embedded"` to
require the optimized path or `backend="native"` to compare against native
inference. All paths require a supported exported model and its complete
type mapping. Training checkpoints must be exported before inference.

The same calculator can follow changes of box shape, positions, periodicity
and composition. A 0.5 Å neighbor skin allows reuse for small displacements
even in a fixed slab or molecule. A change of periodicity invalidates the
neighbor list. Full-cell deformation uses the conservative contraction bound.
Keep `angular_max_dist` beside `max_dist` in the radial block. A misplaced
field that contradicts the native cutoff is rejected.

### Directional models

Versions 1.14.0 through 1.23.0 include directional Effect and Adaptive
mix-basis models. Versions 1.16, 1.18, 1.20 and 1.22 add transverse,
azimuth-resolved, cross-degree and joint directional terms, respectively.
The `joint` metadata key refers to a separate joint readout.
Version 1.24.0 supports independent endpoint channels and unequal angular
limits. Check `directional_channels_cross`, `directional_gate_limits`,
`directional_channel_width` and `directional_gate_weight_count`.
`cross_batch_active` reports the packed projection workspace for the current
frame. `batch_blas_active` reports the separate non-directional Effect mixer.
`blocked_kernel` and `mix_lanes` identify other CPU execution choices.
These choices preserve both ordered radial terms and periodic images.

### Effect mix-basis updates (PySuperlinear 0.3)

Load a C++ or PyTorch **exported potential** using the normal constructor.
The header and serialized weights select the update. Keep the species order
from training. No extra mode flags or model conversion are needed.

| Saved version | Update |
| --- | --- |
| `D4A1.wbn_plain` | WBN site update with no directional gate |
| `D4A1.wbn` | Directional gate and WBN |
| `D4A1.twoway` | SO(2) transport from both endpoints at absolute order 1 |
| `D4A1.sopair` | Two-end transport at all positive absolute orders |
| `D4A1.sowbn` | Full transport followed by WBN |
| `D4A1.wbnz` | WBN and a third factor from the same output channel |
| `D4A1.wbnzx` | WBN and a third factor from any channel |
| `D4A1.wbncross_plain`, `D4A1.wbncross` | Optional grouped WBN-Cross, plain or directional |

The directional exports use the cross-channel directional gate. WBN uses
a normalized bilinear increment B on the original outer moments Z. The
third-factor modes couple B to the original Z. Grouped WBN-Cross keeps Z
and B on separate lanes in each group and requires a matching exporter.
Changing the version string of a WBN file cannot produce that graph.
See [the trainer formats](../../TRAINERS.md).

`calc.metadata["model_version"]` gives the full header. `site_mode` gives
the update name (or `"none"`), `site_only_wbn` identifies a plain update,
and `wbn_cross` identifies paired graph lanes. `outer_rank` is the physical
channel count O. `outer_graph_channels` is 2O for WBN-Cross. The three
segment lengths `transport_weight_count`, `wbn_weight_count` and
`trilinear_weight_count` sum to `attention_weight_count`. The largest
transport order `so2_m_max` is independent of `directional_gate_limits`.

The analytic kernel shares the SO(2) frame and its pullback across the
outer channels. WBN can contract eight independent centers at once. It
packs a repeated outer graph only after checking the dependencies,
coefficients and readout of each group. `batched_wbn` and `packed_site_graph`
indicate eligibility. Small groups and tails still use scalar operations.

### Atomic descriptors

```python
from pysuperlinear import SuperlinearCalculator

calc = SuperlinearCalculator("model.mtp", species=["H", "O"])
D = calc.get_descriptors(atoms)
assert D.shape == (len(atoms), calc.metadata["descriptor_count"])
print(calc.metadata["model_version"], calc.metadata["family"])
```

Each row is a copy of the raw, unweighted scalar features for one atom,
in the same order as `mlp-sus2 calc-descriptors` with the leading type ID
removed. Width follows the saved graph, including any appended joint or
inner readout features. It cannot be inferred from the outer rank alone.
For a per-element readout the same columns are used for every element.
ZBL and constant energy offsets are outside these features. For raw NumPy
inputs use `calc.model.descriptors(numbers, positions, cell, pbc)`.

Pass `atoms` explicitly to evaluate its current geometry. With no argument
`get_descriptors()` uses the last structure evaluated for energy or forces.
It leaves ASE's E/F/stress results untouched. `descriptor_backend` reports
the direct graph traversal or native fallback. Even a table calculator
evaluates these descriptors analytically.

For forces and descriptors on the same frame, call

```python
result = calc.calculate_with_descriptors(atoms)
energy, forces = result["energy"], result["forces"]
D = result["descriptors"]
virial, stress = result["virial"], result["stress"]
```

This returns independent arrays, the cell `volume`, a 3×3 total virial,
ASE stress (or `None` for a zero-volume cell) and raw forces before ASE
constraints. It leaves `calc.results` and the ASE cache unchanged.
`calc.model.calculate_with_descriptors(numbers, positions, cell, pbc)`
accepts NumPy inputs. With `single_pass_descriptors=True` in the metadata
the calculator collects the rows in the same analytic pass as the energy
and forces. The native and table backends perform a separate analytic
descriptor evaluation. For descriptors alone, `get_descriptors` skips
the force pullback on the analytic embedded backend.

### Effective pair energies in 0.3.2

```python
import numpy as np

ep = calc.get_effective_pairs(atoms)
energy = ep["one_body"].sum() + ep["pair_energy"].sum()
np.testing.assert_allclose(energy, ep["energy"], rtol=1e-10, atol=1e-9)
```

Each `(i, j, shift)` row represents one periodic image pair. `from_i` and
`from_j` are the learned contributions to the two sites. Their sum is
`ep_energy`. `pair_energy` already includes `zbl_energy` once. Use
`np.add.at` to accumulate repeated atom indices, including self-images.
`calc.model.effective_pairs(numbers, positions, cell, pbc)` accepts NumPy
inputs. Calling `calc.get_effective_pairs()` without atoms uses the last
ASE geometry evaluated by the calculator.

The method returns independent arrays and preserves ASE's results cache.
`effective_pair_backend` reports `native-analytic` even for a calculator
with tabulated MD forces. The table can introduce interpolation differences.
See [energy accounting, units, shapes and the CLI](../../docs/effective-pairs.md).

### Tables and timings

For long trajectories, `backend="embedded-table"` explicitly selects cubic
Hermite interpolation with 0.001 Å spacing and a 256 MiB radial-table budget.
Mix-basis models populate small blocks on demand. Unsupported intervals
and blocks over budget use analytic evaluation. Measure startup and steady
state separately, since table construction can outweigh the savings.
`calc.metadata["radial_table_stats"]` reports storage, hits and fallbacks.

The embedded calculator has a per-step radial cache. Its default budget
is 128 MiB per instance. Set `radial_cache_mb=0` to disable this cache
or `radial_cache_mb=256` to try a larger working set. An explicit budget
overrides `SUS2_SL_STEP_RADIAL_CACHE_MB` for that instance. The global
switch `SUS2_SL_STEP_RADIAL_CACHE=0` still disables it. Read the effective
budget from `calc.metadata["radial_cache_mb"]`. This budget excludes
neighbor lists, graph workspaces, optional interpolation tables and
output arrays. Measure the time per frame on a representative cell with
the intended number of worker processes. A larger budget helps only when
it avoids repeating enough radial work.

Call `calc.model.set_profiling(True)`, evaluate the trajectory and read
`calc.model.profile`. Times are cumulative seconds for E/F/stress calls.
The embedded neighbor timer includes edge preparation and atom types.
The native kernel timer includes its internal neighbor search. Calling
`set_profiling` resets all counters. The embedded breakdown uses
`inner_seconds`, `projection_seconds`, `readout_seconds`,
`pullback_seconds` and `finish_seconds`. These stages are included in
`kernel_seconds`. Descriptor-only calls do not increment the E/F counters.

## Install

**Python ≥3.9**. Source builds require CMake 3.25+, C and C++17 compilers, LP64 BLAS with CBLAS and
Python development headers. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ./interfaces/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

### Built-in phonons in 0.3.1

One wheel includes Phonopy 2.45.1, Phono3py 3.21.0, spglib 2.7.0 and
symfc 1.5.4. The `[phonon]` extra remains valid for older installation
scripts. Ordinary ASE inference loads none of the four engines. The scientific
stack (ASE, NumPy, SciPy, PyYAML, h5py and Matplotlib) stays in the environment.

```python
from pysuperlinear import phonons

print(phonons.backend_versions())
from pysuperlinear.phonons import Phonopy, Phono3py, PhonopyAtoms
from pysuperlinear.phonons import run_band_structure, run_thermal_conductivity
```

Use `from pysuperlinear.phonons import phonopy, phono3py` for the included
module objects. Their Python modules, compiled extensions and data live inside
`pysuperlinear`. Existing installations of the upstream libraries keep their
own import names. The wheel installs no standalone phonon commands or public
aliases. Use one engine family consistently when exchanging Python objects.
For the installed Qiming build, source `/work/phy-weigw/app/superlinear/ase/env.sh`
in a Bash CPU job.

A source build obtains pinned archives from PyPI and checks each SHA-256
against [phonons.lock.json](build_support/phonons.lock.json). To build
offline, set `PYSUPERLINEAR_PHONON_ARCHIVES` to a directory containing those
inputs. With this variable set, missing or mismatched archives stop the build.
Supply the matching Linux x86-64 Phonopy and Phono3py wheels on CPython 3.10–3.13
when compatible, the symfc wheel, and the spglib source tarball. Other targets
use the pinned Phonopy and Phono3py source tarballs in place of those two
wheels. Use `-Ccmake.define.PYSUPERLINEAR_PHONONS_FROM_SOURCE=ON` to select the
source path explicitly. Install the build requirements in advance for
`pip wheel --no-build-isolation --no-deps` on an offline host. Installing
the finished wheel needs neither the archives nor a native build toolchain.

The build scopes absolute imports inside the package, compiles spglib with
private C++ types and preserves upstream notices in `_phonon_vendor/LICENSES`.
`_phonon_vendor/BUILD.json` identifies each input and its digest.

### CPU targets

The default build is portable. On x86-64 with a GNU-compatible compiler,
add `-Ccmake.define.PYSUPERLINEAR_CPU_DISPATCH=ON` to package the portable
and AVX2/FMA cores together. The extension checks CPU support at import.
Set `PYSUPERLINEAR_DISABLE_AVX2=1` before starting Python to force the
portable core in this build. For a dedicated AVX2/FMA installation, use
`-Ccmake.define.PYSUPERLINEAR_AVX2=ON` alone. The fixed-target build requires
AVX2/FMA on every host. Check `calc.metadata["cpu_target"]` for the loaded
target. Both implementations use float64 and the same model format.
A separate interface copy needs
`-Ccmake.define.SUPERLINEAR_SOURCE_DIR=/absolute/path/to/superlinear`.
The package is independent of `pysus2sh`.

## ASE and relaxation

The example uses **carbon diamond**. Replace `["C"]` with
your model's **full ordered species list**, even if the structure contains only
a subset. Supply the explicit type order saved with your training setup.

```python
import numpy as np
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.io import write
from ase.optimize import BFGS
from pysuperlinear import SuperlinearCalculator

atoms = bulk("C", "diamond", a=3.56)  # Two-atom primitive cell; starting geometry.
atoms.calc = SuperlinearCalculator("model.sus2", species=["C"])
print(atoms.get_potential_energy())  # eV, total
print(atoms.get_forces())            # eV/Angstrom
print(atoms.get_stress())            # eV/Angstrom^3, tensile-positive

# Relax positions and the full cell at zero external pressure.
converged = BFGS(FrechetCellFilter(atoms), logfile="relax.log", maxstep=0.05).run(
    fmax=1e-4, steps=1000,
)
force_max = np.linalg.norm(atoms.get_forces(), axis=1).max()
stress_max = np.abs(atoms.get_stress()).max()
if not converged or force_max > 1e-3 or stress_max > 1e-4:
    raise RuntimeError("Relaxation not accepted; inspect relax.log.")
write("relaxed.json", atoms)  # Preserve the exact geometry and masses.
```

Use `BFGS(atoms)` to relax positions at fixed cell instead; choose a suitable
stress criterion for fixed-cell or nonzero-pressure work.
ASE stress is `-PlusStress / abs(det(cell))`, in xx yy zz yz xz xy order.
Partial-PBC systems and molecules are supported by the calculator; stress is
unavailable for zero-volume structures.

## Phonons and thermal conductivity

Start from an accepted, fully periodic, unconstrained relaxed unit cell.
Phonon workflows do not relax it automatically. From the repository root:

```bash
python interfaces/python/examples/phonon_band.py \
  --model model.sus2 --species C --structure relaxed.json \
  --supercell 4 4 4 --displacement 0.03 --output band-C

python interfaces/python/examples/lattice_kappa.py \
  --model model.sus2 --species C --structure relaxed.json \
  --supercell 4 4 4 --fc2-supercell 4 4 4 --full-pairs \
  --mesh 21 21 21 --temperatures 300 --displacement 0.03 \
  --lbte --isotope --output kappa-C --dry-run
```

Inspect `kappa-C/metadata.json` for displacement counts and memory estimates.
Then repeat the thermal command with **`--resume` instead of `--dry-run`**.
The plan evaluates no forces or conductivity; the band command is a real
calculation. On a cluster, run relaxation, bands and transport on a CPU compute
allocation, not the login node.

Equivalent thermal API:

```python
from ase.io import read
from pysuperlinear.phonons import run_thermal_conductivity

if __name__ == "__main__":
    result = run_thermal_conductivity(
        read("relaxed.json"), "model.sus2", species=["C"], output="kappa-api",
        supercell=(4, 4, 4), fc2_supercell=(4, 4, 4),
        displacement=0.03, pair_cutoff=None, mesh=(21, 21, 21),
        temperatures=(300.0,), lbte=True, isotope=True, dry_run=True,
    )
    print(result["plan"])
```

- **Isotopes:** examples enable natural-abundance scattering with
  `isotope=True` / `--isotope`. Input masses are preserved. Omit the option
  (API default `False`) for a no-isotope comparison in a new output directory.
- **Solver:** `lbte=True` / `--lbte` selects direct LBTE; the API/CLI default
  is RTA. Direct LBTE can require large dense matrices.
- **Cell and range:** replication acts on the input cell; 4³ gives 128 atoms
  for a two-atom diamond primitive cell, or 512 for an eight-atom conventional cell.
  `pair_cutoff` / `--pair-cutoff` truncates displacement pairs, not the potential;
  `None` / `--full-pairs` includes all pairs in the finite supercell.
- **Bands:** ASE chooses the default path; use `--band-path` or `--path-json`
  for another path. Frequencies are THz. Modes below −0.1 THz stop transport;
  smaller negative modes remain reported. A sampled stability pass is not a
  proof of stability everywhere.
- **Physics:** three-phonon plus optional isotope scattering; no boundary,
  four-phonon, electronic contribution or NAC. All single-protocol results
  remain **unconverged** until cell size, displacement, FC range and q-mesh are checked.

## Outputs and restart

Outputs include force checkpoints, compact `fc2.hdf5`/`fc3.hdf5`,
band or kappa CSV/HDF5/PNG/PDF, stability data and `metadata.json`.
Kappa is in W/(m·K), tensor order xx yy zz yz xz xy.
Reference-force subtraction and per-displacement drift removal are enabled;
`--keep-reference-forces` / `--keep-force-drift` disable them.
Traditional FC symmetrization is default; `--symmetrization symfc` or `none`
selects another policy.

Use `resume=True` / `--resume` only with identical model, geometry, masses,
species order, protocol (including isotopes), engine and package versions.
The workflow verifies fingerprints, reuses force checkpoints and rebuilds
force constants; it does not load arbitrary cached FC files. Concurrent writers
are rejected. After a crash, confirm no process owns the run before removing
a stale `run.lock`.

Use a fresh output directory when switching from 0.3.0 or a preview wheel.
Each displacement worker primes its neighbor cache on the undisplaced
supercell. This also applies to a partial restart. A fully cached set needs no
new evaluations. For displacement calculations the ASE result cache requires
exact position and cell equality, including near-cancelling displacements.
The reported evaluated count covers pending force records and excludes internal
worker warm-up calls.

Increase `workers` / `--workers` within the CPU allocation for independent
force-evaluation processes. Keep the Python `__main__` guard and numerical
thread limits. Do not share a calculator across concurrent threads or modify
its loaded model file; use scheduler wall-time limits for untrusted inputs.

## Tests

```bash
python -m pip install './interfaces/python[test]'
python -m pytest interfaces/python/tests/test_phonons.py
```

For regression checks in a compute allocation, point
`PYSUPERLINEAR_TEST_BINARY` to the matching CLI and run
`python -m pytest interfaces/python/tests`. [Current-mode tests](tests/test_current_modes.py)
compare E/F/virial, descriptors and geometry derivatives. The [embedded tests](tests/test_embedded_mix.py)
exercise periodic images, directional limits, scalar output ownership and cache
invalidation. Additional model and phonon checks require the fixtures named
in their test modules. [Effect update tests](tests/test_effect_updates.py)
include nonzero and zero coefficients, stress and force finite differences,
SO(2) rotations and reflections, periodic inverse images, grouped readouts
and a separate ZBL increment. CLI-generated WBN-Cross cases require a
WBN-Cross-capable exporter. When using the six-mode production CLI, run
`pytest interfaces/python/tests -k "not wbncross and not cross_rejects"`.
