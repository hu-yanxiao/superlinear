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
