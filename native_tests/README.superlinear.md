# Native Superlinear verification

Run the tools from the repository root under the same MPI implementation as
the executables. The test scripts need Python 3. The LAMMPS checks also need
NumPy. Use a scratch directory with space for models, dumps and traces. No
training data or fitted parameters are committed here.

## Prepare two independent executables

Build the chosen reference revision and the candidate in separate source and
object directories. Use the same compiler and BLAS flags for both. Both
builds must support the requested model formats. For example, `3295315`
provides the native 1.24 cross-channel reference for this change.

Here is a link recipe for the Intel MPI and MKL builds. Set `candidate` and
`reference` to the checkout roots and specify the exact object directories
used by the two fresh `make mlp` invocations. Use this revision of the probe
sources on both sides and include headers from the corresponding checkout.
Keep temporary probe files outside either build directory.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_DYNAMIC=FALSE
scratch=$(mktemp -d)
tests="$PWD/native_tests"
link_probe() {
    local repo=$1 objects=$2 name=$3 output=$4
    local -a files
    mapfile -t files < <(find "$objects" -name '*.o' ! -name mlp.cpp.o ! -name mlp.o)
    mpiicpc -std=c++11 -O2 -DMLIP_MPI -DMLIP_DEV -DMLIP_INTEL_MKL \
      -I"$repo" -I"$MKLROOT/include" "$tests/$name.cpp" "${files[@]}" -mkl -o "$output"
}
link_probe "$reference" "$ref_obj" superlinear_cpu_compare "$scratch/before"
link_probe "$reference" "$ref_obj" superlinear_efs_oracle "$scratch/oracle"
link_probe "$candidate" "$new_obj" superlinear_cpu_compare "$scratch/after"
link_probe "$candidate" "$new_obj" superlinear_cache_and_shards "$scratch/cache"
link_probe "$candidate" "$new_obj" two_cutoff_seed_model "$scratch/seed"
link_probe "$candidate" "$new_obj" directional_pair_training "$scratch/pairs"
link_probe "$candidate" "$new_obj" directional_regularized_fit "$scratch/reg"
link_probe "$candidate" "$new_obj" directional_linear_components "$scratch/linear"
link_probe "$candidate" "$new_obj" zbl_evaluation_check "$scratch/zbl-eval"
link_probe "$candidate" "$new_obj" two_cutoff_predict "$scratch/predict"
link_probe "$candidate" "$new_obj" effective_pairs "$scratch/ep"
cli="$candidate/bin/mlp-sus2"
```

## Effective pairs

```bash
python dev_test/effective_pairs_check.py "$cli" --reference "$reference/bin/mlp-sus2"
"$scratch/ep" model.sus2 frames.cfg 3
```

The Python test runs on generated Static and Effect models with populated
coefficients. Pass a pre-projection executable for the optional four-column
q0 comparison. The test also runs without `--reference`. The C++ probe
accepts any supported potential and a CFG, compares each site's partition
with a separate native evaluation, and checks for changed inputs or forces
after analysis. The optional positive repeat count prints milliseconds per
call with an existing neighbor list. See [the format](../docs/effective-pairs.md).

## Prediction and training

```bash
python native_tests/superlinear_layout_cases.py "$cli" "$scratch/seed" "$scratch/models"
python native_tests/zbl_radius_table.py "$cli"
"$scratch/zbl-eval" native_tests/pure_w_regularization.cfg \
  "$scratch/models/ad-full.sus2" "$scratch/models/ad-shared.sus2" \
  "$scratch/models/asym-mix-zbl.sus2"
cfg="$scratch/models/layout.cfg"
args=()
for f in "$scratch"/models/*.sus2
do
    name=$(basename "$f" .sus2)
    args+=(--case "$name" "$f" "$cfg" 1)
done
python native_tests/superlinear_cpu_compare.py "$scratch/before" "$scratch/after" \
  --rounds 5 --repeats 2 "${args[@]}"
"$scratch/cache" "$scratch/models/limit-asymmetric.sus2" "$cfg"
SUS2_SH_GEOM_CACHE_MB=0 "$scratch/cache" "$scratch/models/static-asym.sus2" "$cfg"
python native_tests/asymmetric_warp_gradient_check.py "$cli" "$scratch/seed"
python native_tests/directional_gate_check.py "$cli" "$scratch/seed" "$scratch/predict" \
  --components "$scratch/linear"
python native_tests/directional_analytic_check.py "$cli" "$scratch/seed" "$scratch/pairs" \
  --regularized-probe "$scratch/reg" --wide --all-limits
```

The linear probe compares the zero-direction warmup to the full per-column
reference for every combination of force, virial and fixed-center flags.
It also checks the dispatch after in-place coefficient updates. Set
`SUS2_SL_DIRECTIONAL_REFERENCE=1` for the reference when debugging a small
model. Its work for coordinate derivatives scales with the head width.

The generated fixtures cover shared and independent scaling, asymmetric
warps, two cutoffs, ZBL, different projection layouts, wide ranks and
directional terms. The comparison checks the first and final evaluations.
It includes total energy, forces, full virial, the training loss and the full
parameter gradient. A missing training label is filled deterministically to
exercise derivative code. Timings measure the median milliseconds per frame
inside a process with prebuilt neighborhoods and exclude model I/O and MPI
startup. The `train` measurement evaluates the objective and gradient without
regularization. It measures one evaluation, which differs from one optimizer
iteration or training epoch.

For labelled slabs, add `--free-mask free.txt` to the comparison driver.
The mask contains one whitespace-separated 1 (free) or 0 (fixed) per atom
in frame order. Use the same frames for every case. This probe computes the
mean across frames of half the squared energy residual per atom plus half
the mean squared residual of free force components, with no stress term.
It compares the complete parameter gradient. All atoms stay in the graph
and the independent E/F/virial outputs still include them. A fixed-label
perturbation should leave both the masked loss and gradient unchanged.
This is a comparison-driver option, separate from the production trainer.

Use the command-line training comparison on actual labelled CFGs to include
I/O, optimizer, MPI reductions and writing out a fitted model. This example
also exercises ranks with no local frames when the input only has one frame.
Pass a fresh working directory to each run. A case name beginning with
`bfgs-` selects BFGS. Other names select L-BFGS.

```bash
python native_tests/superlinear_mpi_train_check.py "$reference/bin/mlp-sus2" "$cli" \
  "$scratch/fit" --reference-ranks 1 --ranks 1 4 --steps 2 \
  --case bfgs-small "$scratch/models/static-asym.sus2" "$cfg" \
  --case cross "$scratch/models/limit-asymmetric.sus2" "$cfg"
```

## LAMMPS

Use the [standalone installation](../interfaces/lammps/README.superlinear-native.md).
Set `lmp` to the corresponding executable. The native oracle includes the
learned site energies and the two half contributions of every ZBL pair.
The checker reads a frame, performs a zero-step evaluation and optionally
moves atoms for three integration steps. It compares total and per-atom
energies, all force components and the six global virial entries at the
actual coordinates dumped by LAMMPS. It also tests the site-energy sum.
CUDA tests require the log to confirm device execution.

```bash
python interfaces/lammps/tests/embedded_install_check.py
models=()
for f in "$scratch"/models/*.sus2
do
    models+=(--case "$(basename "$f" .sus2)" "$f" "$cfg")
done
for mode in cpu cuda
do
    python interfaces/lammps/tests/embedded_fast_check.py "$scratch/oracle" "$lmp" \
      --device "$mode" --out "$scratch/$mode" --ranks 1 2 --step "${models[@]}"
done
```

Use one visible GPU per rank for performance measurements. For a correctness
check with two MPI ranks sharing an allocation of one GPU, explicitly set
`SUS2_SL_CUDA_DEVICE=0`. Test the optional CPU interpolation separately with
`--radial table --table-mb 12 --tol 8e-6`. A zero table budget exercises the
direct fallback. Error reports use `abs(candidate-reference)/(1+abs(reference))`.
An absolute force tolerance should be chosen separately for a new dataset.

For an additional halo check, add `--ranks 2 --redistribute --reload`.
The checker translates all coordinates along the domain-decomposition
axis, moves one atom relative to its neighbors, rebuilds the list on
every step and repeats `pair_coeff` before a final evaluation.

For timing, warm up the executable, use the same MPI layout, atom count,
neighbor settings and timestep on one node, and alternate the two executables.
Keep diagnostic profiling off during the final timings. Exclude any backend
that cannot load the model or reproduce its physical observables.

For a paired MD timing after numerical qualification, use a fresh output
directory. The driver alternates order, drops the warm-up segment and writes
the individual timings, trajectory energy check and medians to `timing.json`.
A wrapper used with `--reference-launcher` can load the reference MPI runtime
when the two executables use different libraries. Use one GPU for the
`--reference-device kk` configuration.

```bash
python interfaces/lammps/tests/embedded_md_compare.py "$before_lmp" "$lmp" \
  "$model" "$frame" "$scratch/timing" --device cpu --replicate 3 3 2 \
  --ranks 8 --warmup 2 --steps 12 --repeats 2
```

For unusually stiff potentials, use `--lbfgs-initial-step` with
`superlinear_mpi_train_check.py` to set the same first trial step in both
executables. The test requires the requested number of accepted updates.

To exercise the two CPU cross-channel contractions independently, choose
a 1.24 Effect potential with direct K scaling, a common cutoff and enough
cached neighbors for a tile. Repeat with LK and a split cutoff. Include
a rank with unpaired ghost edges. The 1 MiB run should straddle the
cache boundary for a large input. The same oracle checks all runs.

```bash
for setting in SUS2_SL_CROSS_PROJECTION=0 SUS2_SL_CROSS_BATCH=0 \
               SUS2_SL_PAIR_CROSS=0 SUS2_SL_STEP_RADIAL_CACHE_MB=1 \
               SUS2_SL_STEP_RADIAL_CACHE_MB=0 SUS2_SL_CPU_FAST=0
do
    env "$setting" python interfaces/lammps/tests/embedded_fast_check.py \
      "$scratch/oracle" "$lmp" --device cpu --out "$scratch/$setting" \
      --ranks 2 --redistribute --reload --case cross "$model" "$frame"
done
```

For CUDA, compare both common and split cutoffs, then repeat the direct
test with `SUS2_SL_CUDA_STEP_MB=0` and with a basis size not divisible
by eight to reach the polynomial remainder.
