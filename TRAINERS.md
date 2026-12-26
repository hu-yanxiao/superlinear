# Superlinear training release · 2026-12-25

The C++ and PyTorch trainers share the release branch `codex/sl-wbn-standalone-20261224` in [superlinear](https://github.com/hu-yanxiao/superlinear/tree/codex/sl-wbn-standalone-20261224) and [SUS2-SH-PyTorch](https://github.com/hu-yanxiao/SUS2-SH-PyTorch/tree/codex/sl-wbn-standalone-20261224). Both trainers read and write the modes below. Preserve the model header when exchanging potentials.

The release keeps existing model defaults. Omit the mode argument to load a trained model with its saved architecture. All additions here are opt-in for Effect mix-basis with maximum angular degree 1 through 4. The C++ switch retains its original spelling `--effect-lab` for script compatibility. Other research options in the native lab are outside the shared training interface.

## Choosing a mode

| Mode | Required input layout | Update | Added coefficients at L3, Rg2, O4 |
| --- | --- | --- | ---: |
| `wbn` | Plain 1.12.0 or cross-directional 1.24.0 | Full bilinear site residual | 792 |
| `twoway` | 1.24.0 | SO(2) transport from both ends at absolute order 1 | 144 |
| `sopair` | 1.24.0 | SO(2) transport from both ends at all positive absolute orders | 224 |
| `sowbn` | 1.24.0 | Full two-end SO(2) transport followed by WBN | 1,016 |
| `wbnz` | 1.24.0 | WBN followed by a third factor in the output channel | 860 |
| `wbnzx` | 1.24.0 | WBN followed by a third factor in any channel | 1,064 |

WBN couples the normalized outer moments from all allowed input channel pairs. The two trilinear modes reuse the bilinear increment B. Both return Z + B + C, where C couples B to the original outer moment Z. A new third-factor block has zero gradient at the first step when B is also zero. Test its activation after the first update to B.

## Training and exchange

- **C++.** To create a topology, append `--effect-lab=MODE` to the usual `mlp-sus2 init-sh` options. For a cross-directional example use `--directional-limits=3,3,3 --directional-channels=cross` on an L3 or L4 Effect mix-basis topology. To add standalone WBN to an existing plain potential, pass `--init-params=same --effect-lab=wbn` to `mlp-sus2 train`. Keep the existing loss and optimizer settings appropriate for the data.
- **PyTorch.** Add `--site-mode MODE` to `superlinear-pytorch train` with a compatible `--model` or `--init-from-topology`. A trained directional WBN potential can be extended to `wbnz` or `wbnzx` while retaining its learned WBN block. A trained directional `wbn` or `sopair` can be extended to `sowbn`.
- **Restart.** Use a fresh optimizer when changing layouts. Start from the exported potential, preserve the original parameters and initialize new blocks at zero. Reuse optimizer state only with the matching layout. To continue an existing D4A1 potential, load that file without changing the mode.
- **Format.** Plain WBN uses `D4A1.wbn_plain`. Its one `sl_attention_weights` row follows `two_layer_gate_radial_mixing_coeffs`. The directional extensions use `D4A1.<mode>` with that row immediately after `directional_gate_weights`. Segments appear in the order transport, bilinear, third factor, omitting absent blocks. Preserve both the order and the count.

This release covers the two training and prediction programs. Check support for the exported header separately in each molecular dynamics interface. Use the same structure with energy, force and virial labels to verify a model exchange before running dynamics.

## Native CPU training resources

The native trainer selects the ordinary and directional gate penalty
paths, fixed-head derivatives and WBN projections automatically.
[Training controls and reference paths](docs/directional-gate.md#fixed-linear-heads)
describe their scopes. They preserve serialized coefficients and objective
terms. Floating-point reduction order can change a long BFGS trajectory.

The optimizer startup line reports `active_coordinates` and
`dense_hessian_max_rank_bytes`. With n active coordinates and p ranks
storing the inverse Hessian, the largest block takes
`8 * n * ceil(n/p)` bytes in double precision. A root-only or serial
optimizer uses p = 1. L-BFGS uses no dense matrix. Matrix sizes and
offsets are checked before allocating the rows. For an optional hard
limit on the largest block, set `SUS2_SL_BFGS_MAX_MB` in whole MiB on
all ranks. Exceeding this limit stops the fit with a diagnostic.
There is no default memory limit on the Hessian and no automatic
change of optimizer.

Budget separately for data, neighborhoods, the other optimizer arrays
and the temporary derivative buffers. `SUS2_SL_TRAIN_CACHE_MB` defaults
to 128 MiB per rank for the three large training edge buffers combined.
For memory-constrained nodes, lower this value, for example to 64.
Setting it to zero keeps the independent, uncached edge path.
`SUS2_MTPR_OPTIMIZER_PERF_COUNTERS=1` reports the numbers of objective
and gradient calls and accepted steps at the end of the fit.

Linear initialization creates its dense normal matrix only on demand.
An active linear solve with m columns takes 8 m² bytes per participating
rank for this matrix alone. The MPI reduction packs its upper triangle
in place. The root also needs solver workspace. The trainer releases the
linear buffers before nonlinear optimization and after a linear refresh.
Linear solves with m² exceeding the signed 32-bit solver indexing range
fail before allocation. This bound applies to the linear system, separately
from the number of nonlinear parameters.
