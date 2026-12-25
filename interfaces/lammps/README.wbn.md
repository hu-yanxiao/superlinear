# Experimental WBN site update in LAMMPS

Use the embedded CPU, embedded CUDA or Kokkos CUDA installers in
`scripts/`. These interfaces read trained FP64 Effect mix-basis exports.
Existing version numbers retain their existing behavior. The experimental
headers below require one flat `sl_attention_weights` array after the mixing
coefficients or, when present, the directional coefficients.

| Model version | Underlying Effect version | Outer graph input |
| --- | --- | --- |
| D4A1.wbn_plain | 1.12.0 | Z + B |
| D4A1.wbn | 1.24.0 | Z + B |
| D4A1.wbncross_plain | 1.12.0 | grouped pairs (Z, B) |
| D4A1.wbncross | 1.24.0 | grouped pairs (Z, B) |

The radial projection and halo exchange retain their original physical
channel counts. Each owned atom forms B from a snapshot of Z. For each
degree j, the RMS divisor is the square root of 0.25 plus the mean
squared component over channels and magnetic indices. Each output
degree is scaled by the reciprocal square root of its number of allowed
angular and channel pairs. The coefficient order matches the native
training program. In the grouped case q = 2o selects Z and q = 2o+1
selects B. The serialized graph determines the body cutoff and selected
scalar products. The reader verifies that each product stays inside one
physical output group. The reverse pass combines the direct Z adjoint
with both bilinear legs and the derivative of the RMS divisor.

The implementation accepts L from 1 to 4 and retains the existing engine
limits for the underlying radial basis, graph dimensions and index widths.
The CPU path preserves direct and tabulated radial evaluation and supports
per-atom virial requests. CUDA and Kokkos CUDA route through the same
direct FP64 device kernel. It uses one block per owned atom, with global
scratch for site workspaces above 32 KiB. GPU site virials and the portable
Kokkos host engine for these headers are unsupported. Use
`pair_style sus2/embedded` on CPU for centroid stresses.

## Independent comparisons

Run the following command with an installed CPU executable, a single
configuration with lower-triangular cell vectors, and an independent
FP64 reference in JSON. Reference fields are `energy`, `site_energies`,
`forces` and `stress`. The stress is the total 3 by 3 virial in eV.

```bash
python tests/embedded_wbn.py --exe /path/to/lmp --out audit \
  --model model.mtp --cfg sample.cfg --ref model.json --ranks 2
```

The CPU checks include the optimized and generic routes plus an MPI
run with per-atom virials. Positions are translated through a periodic
face and a processor boundary. For single-device tests, add
`--backend gpu` or `--backend kk`. The latter expects a launcher that
adds `-k on g 1 -sf kk -pk kokkos newton on neigh half comm device gpu/aware off`.
GPU checks also require the CUDA FP64 startup marker. Use
`tests/embedded_atomic_virial.py` separately to compare CPU per-atom
virials with a finite difference of site energies.

### Grouped import regression

For WBN-Cross only, the embedded reader verifies that every outer node
belongs to one physical group, that all contributions to each node precede
its first use, and that local product sequences, CG values and scalar
templates agree. Products of different groups can interleave. The scalar
map must be group-major. Validation runs at load time on the host for all
three embedded backends.

From this directory, set PT_ROOT to the WBN-Cross PyTorch repository and
CASES to the directory containing the multi-group boron and VO2 exports.

```bash
c++ -O2 -std=c++17 -I ML-SUS2 tests/embedded_model_check.cpp \
  ML-SUS2/sus2_sl_model.cpp -o embedded_model_check
./embedded_model_check "$CASES"/*.mtp "$CASES"/full/*.mtp
PYTHONPATH="$PT_ROOT" python -B tests/embedded_wbn_graph.py \
  ./embedded_model_check "$CASES"/*-wbncross.mtp
```
