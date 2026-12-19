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

### Tables and timings

For long trajectories, `backend="embedded-table"` explicitly selects cubic
Hermite interpolation with 0.001 Å spacing and a 256 MiB radial-table budget.
Mix-basis models populate small blocks on demand. Unsupported intervals
and blocks over budget use analytic evaluation. Measure startup and steady
state separately, since table construction can outweigh the savings.
`calc.metadata["radial_table_stats"]` reports storage, hits and fallbacks.

Call `calc.model.set_profiling(True)`, evaluate the trajectory and read
`calc.model.profile`. Times are cumulative seconds for E/F/stress calls.
The embedded neighbor timer includes edge preparation and atom types.
The native kernel timer includes its internal neighbor search. Calling
`set_profiling` resets all counters.

## Install

**Python ≥3.9**. Build with a C++17 compiler, LP64 BLAS with CBLAS and
Python development headers. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install './interfaces/python[phonon]'
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

Use `./interfaces/python` without `[phonon]` for ASE only.
The phonon extra requires phonopy 2.x (≥2.45) and phono3py 3.x (≥3.21);
the workflow was checked with phonopy 2.45.1 and phono3py 3.21.0.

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

Increase `workers` / `--workers` within the CPU allocation for independent
force-evaluation processes. Keep the Python `__main__` guard and numerical
thread limits. Do not share a calculator across concurrent threads or modify
its loaded model file; use scheduler wall-time limits for untrusted inputs.

## Tests

```bash
python -m pip install './interfaces/python[test,phonon]'
python -m pytest interfaces/python/tests/test_phonons.py
```

For regression checks in a compute allocation, point
`PYSUPERLINEAR_TEST_BINARY` to the matching CLI and run
`python -m pytest interfaces/python/tests`. [Current-mode tests](tests/test_current_modes.py)
compare E/F/virial, descriptors and geometry derivatives. The [embedded tests](tests/test_embedded_mix.py)
exercise periodic images, directional limits, scalar output ownership and cache
invalidation. Additional model and phonon checks require the fixtures named
in their test modules.
