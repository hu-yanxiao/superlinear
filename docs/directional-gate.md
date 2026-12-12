# Bond-direction dependence of the coordination gate

The native Effect and Adaptive mix-basis models accept an optional angular
projection of the source environment. The following fragment enables orders
1 and 2 in an existing grouped model with `l_max >= 2`.

```yaml
model:
  radial:
    layout: mix-basis
    warp_sharing: LK
  coordination:
    directional_l_max: 2
```

The equivalent initialization flag is `--directional-gate-l-max=2`. A positive
value requires a mix-basis model and cannot exceed the model's `l_max`.
Omission or zero on creation keeps the original file format and evaluation.
A continuation uses the saved architecture. The directional weights B start
at zero and train in the physical coefficient coordinates. For selective
Adaptive continuation they belong to the `adaptive_weight` group.

An `init-sh` file can carry `scal_coeffs` from element radii before the
remaining parameters have been initialized. The corresponding Python
trainer accepts this file with `--init-from-topology`. Trained files
carry both `species_coeffs` and `moment_coeffs`. The directional reader
checks the pair and accepts scaling metadata immediately before or after
the complete readout.

## Definition

For a directed edge with displacement x_j − x_i (including its image shift),
set n = −(x_j − x_i)/r. Use the inner ordered radial amplitude f, including
both gate type coefficients. For each J and gate channel g the usual basic
moment is

```
z[j,g,J,M] = sum_t f(j→t,g,J) Y[J,M](rhat_jt).
D[ji,J,g] = 4π/(2J+1) sum_M z[j,g,J,M] Y[J,M](n) − f(j→i,g,J).
```

The subtraction removes just the reverse of the current edge. Other images
of that atom remain. By the addition theorem each remaining contribution is
the inner radial amplitude times the Legendre polynomial of the bond angle.
An isolated dimer has zero directional response. For a long scalar edge,
the angular inner cutoff can remove the subtracted term, while the query
still projects nearby source neighbors onto the direction of this edge.

The edge response for row p is the original projected source signal
(including its activation) plus `sum_{J,g} B[p,J,g] D[ji,J,g]`.
Effect applies this sum before the neighbor species affine transform.
Adaptive uses it before multiplying by the radial amplitudes. All other
mixing, tensor messages, invariant products and readouts keep their existing
meaning. No new elements, radial scales, angular reference values, or
three-neighbor lists are introduced.

| Format | Model | B dimensions, last axis contiguous |
| --- | --- | --- |
| 1.14.0 | Effect | (l_max+1, K, J_max, Rg) |
| 1.15.0 | Adaptive full | (l_max+1, O, N, J_max, Rg) |
| 1.15.0 | Adaptive shared-o | (l_max+1, N, J_max, Rg) |
| 1.15.0 | Adaptive shared-n | (l_max+1, O, T, J_max, Rg) |

The three required fields `directional_gate_l_max`,
`directional_gate_weight_count` and `directional_gate_weights` follow
`two_layer_gate_radial_mixing_coeffs` in that order. J runs from 1 to J_max.
K and Rg need not coincide. Use a reader supporting the new version even
if every B is zero.

The inner mixer maps K × N radial inputs to Rg channels per order. Only
the source supplies a radial channel in D. Summing over M leaves Rg × J_max
scalars per directed edge, reused for all output rows. With K = 8, Rg = 4,
L = J_max = 3 the Effect gate uses 12 scalars and 384 extra coefficients.
With K = Rg = 8 and L = J_max = 4 it uses 32 scalars and 1,280 coefficients.

Use a compatible superlinear reader for analysis and dynamics. The
[embedded CPU implementation](../interfaces/lammps/README.superlinear-embedded-cpu.md)
supports directional models. Kokkos rejects them. The corresponding GPUMD
overlay requires single-device FP64 and supports the scalar mix-basis
layouts. Existing executables may predate the new file versions.

## Native verification

The native training reference in `dev_src/mtpr_directional.inc` applies an
analytic force/virial tangent followed by a reverse parameter derivative.
It stores one local differentiation program at a time and replays the
inner pass for source adjoints. Force/stress linear fitting replays each
readout column separately. These choices favor bounded storage and reference
correctness. They have not been tuned for production simulation throughput.
Single-neighborhood methods, partial energy and body-order decomposition
are unsupported for these models. Use the configuration-level E/F/S API.

Build the standard native executable and the two existing helper programs
from `native_tests/two_cutoff_seed_model.cpp` and
`native_tests/two_cutoff_predict.cpp` against the same native objects.
Run

```sh
python3 native_tests/directional_gate_check.py bin/mlp-sus2 bin/two_cutoff_seed_model bin/two_cutoff_predict
```

The script checks opt-in behavior, zero-weight equivalence, the dimer limit,
nonzero sensitivity, malformed metadata, round trips, mixed derivatives and
individual B gradients for both families and all Adaptive projection layouts.
