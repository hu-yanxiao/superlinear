# Two-lane WBN-Cross in native Effect

Select `--effect-lab=wbncross` in `init-sh` with Effect mix-basis, ranked outer channels and `--sh-factor-pruning=same-k`. Set the inner gate pruning explicitly, e.g. `--two-layer-gate-factor-pruning=q-total`. A directional model additionally needs `--directional-channels=cross` and its limits. The experimental versions are `D4A1.wbncross_plain` over 1.12.0 and `D4A1.wbncross` over 1.24.0. For continued training pass the saved file and `--init-params=same`. The graph has a new readout shape, so the ordinary WBN flag for adding site weights to a fitted model cannot convert a fitted readout to WBN-Cross.

The physical rank O, all edge parameters, WBN RMS and CG paths, and the `sl_attention_weights` order match WBN. The virtual graph uses two lanes per output, q=2o for the raw Z and q=2o+1 for the bilinear B. Descending degree, descending q, ascending m puts B immediately before Z in each degree-channel block. The primitive count is 2O(L+1)². The file carries `outer_channel_mode = same-channel` and no block metadata.

One two-channel q-total template is bound in increasing output order. Every group's products and readout must match the same template on load. Both EFS and the mixed derivative use the existing on-site bilinear contraction once per atom. The raw lane receives its direct seed plus the derivative through B, while only the B seed enters the bilinear pullback. The reference program computes the two sets of primitives separately.

For a fresh untrained model the WBN weights stay zero at startup. If the warmup linear solve also leaves every coefficient multiplying a single B at zero, the gradient cannot activate the bilinear branch. Only in this case, the fresh-model trainer initializes those coefficients to 1/√n for n single-B columns per head. All those columns are identically zero at this point, including their coordinate derivatives. This preserves the initial EFS. Fitted checkpoints bypass this initialization.

## Reproduction

Build the native CLI and link `finite.cpp`, `columns.cpp` and `wbn_cross_bench.cpp` with the same object files excluding the CLI main. Use the matching MPI/BLAS flags and include the repository root. Run from this directory.

```sh
python -B wbn_cross_check.py /path/to/bin /fresh/scratch/path
python -B wbn_cross_init.py /path/to/bin/mlp-sus2 k4.sus2 base.sus2 wbn
python -B wbn_cross_init.py /path/to/bin/mlp-sus2 k4.sus2 cross.sus2 wbncross
```

The initialization helper accepts untrained same-channel Effect templates. It verifies the gate graph before transferring the new outer graph, retaining common coefficients, cutoffs, and species. The check covers L=1–4, K and LK maps, ordinary and asymmetric directional limits, shared and species readouts, single and dual cutoffs, two-step activation and continuation, zero and nonzero component columns, malformed group boundaries and independent finite differences.

For throughput use `wbn_cross_bench trained-wbn.sus2 trained-cross.sus2 val.cfg 32 8`. The final arguments select the maximum frame count and timed passes. Two warmups precede alternating order. The output fields are BENCH, mode, pass, order, frames, atoms, seconds, atoms/s, parameters, scalar count, site weights, nonzero site weights and a finite-value checksum. Timing covers native EFS on prebuilt neighborhoods. It excludes integrator and neighbor-list construction.

## CPU packing

Wide WBN-Cross graphs with O divisible by four and at least 4096 outer
products per channel can share one validated product template across
physical output channels in prediction and analytic mixed differentiation.
The mixed derivative packs tangent and value rows separately. Use
`SUS2_SL_WBNCROSS_PACK=0` to bypass packing or `1` to request it on smaller
compatible graphs as well. The grouped graph checks on load already guarantee the
same products, coefficients and readout ordering in each group. The packed
path gathers Z and B, uses the first group's node numbers for each lane,
then scatters only the scalar results. Its reverse pass gathers their seeds
and scatters the basic adjoints. Each lane keeps the original term order
including both updates for a squared operand. The original RMS, bilinear
contraction, readout coefficients, on-disk model and initialization are unchanged.

Packing requires WBN-Cross, no joint readout, even O, at least 64 product
terms per group and at most 8 MiB of additional workspace per invocation.
Use four lanes when O is divisible by four and two otherwise. Other cases
use the original graph. The workspace size is O times the index just after
the last node of group zero, multiplied by the scalar size and doubled for
derivatives. It is independent of the number of atoms. Compiler vectorization
and cache pressure affect speed, so measure on the target CPU before use.

Link `wbn_cross_packed.cpp` like `finite.cpp`. Run the extra suite separately
in a fresh directory. It trains tiny two- and four-lane cases and an odd O
fallback. It includes component columns, finite differences and continuation.

```sh
python -B wbn_cross_check.py /path/to/bin /fresh/packed/test --packed
/path/to/bin/wbn_cross_packed fitted.sus2 val.cfg 128 8
```

The probe needs labeled frames and nonzero WBN weights. It alternates the
two settings after two warmup passes on identical prebuilt neighborhoods.
PACK_TIME gives zero-based pass, order, requested packing, frames, atoms,
seconds, WBN width, nonzero count and scalar count. PACK_DIFF gives absolute
and normalized maxima for total energy, site energy, forces, virial and the
objective with its full gradient. The gradient uses the first two frames
(or one if only one is present). The guard is 5e-9 for |x-y|/(1+|x|+|y|).
