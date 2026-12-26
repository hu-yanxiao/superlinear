# Bond-direction dependence of the coordination gate

## Effect training choices

### Angular limits

For an Effect fit, specify the two endpoint limits and the coupled
angular limit with `--directional-limits=Jmax,Hmax,lambda_max`. A single
integer `--directional-limits=3` gives `3,3,3`. In grouped input use
`training.directional_limits: "2,3,4"` with `model.kind: coordination-effect`
and `model.l_max: 4`. For example, a new L=4 topology and fit can use

```sh
bin/mlp-sus2 init-sh initial.sus2 --l-max=4 --directional-limits=2,3,4
bin/mlp-sus2 train initial.sus2 train.cfg --directional-limits=2,3,4 --optimizer=lbfgs
```

The limits satisfy 0 ≤ Jmax ≤ min(4,L), 1 ≤ Hmax ≤ min(4,L) and
0 ≤ lambda_max ≤ L. The physical bank extends through
s = max(Jmax,Hmax). If supplied, `--directional-gate-l-max` must equal s.
The coupling limit may exceed s. A selection without scalars is rejected.
Use only one selector and omit the per-block expansion switches.

The triple (J,H,λ) = (0,0,0) belongs to the original scalar gate and is
always excluded from this extra response. Positive equal ranks coupled
to zero remain valid. For example, `--directional-limits=3,3,0` gives
exactly (1,1,0), (2,2,0) and (3,3,0) per radial channel.

* The constant on the i endpoint admits the one-sided source response
  for 1 ≤ H ≤ min(Hmax,lambda_max). This row is ordered.
* For positive degrees, enumerate 1 ≤ J ≤ min(Jmax,Hmax) and J ≤ H ≤ s.
  Each unordered pair occurs once. Keep λ = H−J, H−J+2, … up to
  min(H+J,lambda_max), in lexicographic (J,H,λ) order after the one-sided
  rows. The radial channel g varies fastest.
* For equal limits s = 1, 2, 3, 4, the optimizer uses 2, 7, 14, 26
  columns per channel. The dense file stores 3, 9, 19, 34 respectively.

For the default same-channel basis the one-sided map is the identity. For each positive pair, the physical
m=0 slot is the axial product, and positive m slots are the resolved
transverse products. The native trainer maps coupled coordinates B to
these weights by b = M B, with the Condon–Shortley convention

```text
M[0,λ] = CG(J 0, H 0 | λ 0)
M[m,λ] = (-1)^(H+m) CG(J m, H -m | λ 0)  for m > 0.
```

Mᵀ diag(1,2,…,2) M is the identity. Reading back coefficients uses
Mᵀ diag(1,2,…,2), while gradients use Mᵀ alone. The saved format stays
Effect joint 1.22.0 and stores no selector. Repeat the same limits on
continuation (`training.profile: native-effect-v1` with `data.model`).
Omitting them releases the constraint. The loader validates s and the
coupled span before optimization. Omitted blocks must be exactly zero.
Within a selected pair, the projection residual may only be roundoff
relative to that pair in the same row and radial channel. To change s
or convert an earlier layout, first prepare a separate joint model.

### Independent endpoint radial channels

With angular limits, the default `--directional-channels=same` uses the
1.22.0 rule above. To couple distinct endpoint channels in native Effect
mix-basis training, add `--directional-channels=cross`. For example,

```sh
bin/mlp-sus2 init-sh cross.sus2 --l-max=4 --k-max=8 --two-layer-gate-k-rank=4 \
    --directional-limits=2,3,4 --directional-channels=cross
bin/mlp-sus2 train cross.sus2 train.cfg --optimizer=lbfgs
```

In a grouped Effect fit set `training.directional_channels: cross` and
`training.directional_limits: "2,3,4"` with L=4. The word `cross` here
selects radial channels. The existing `--directional-gate-cross` selects
a different angular topology and cannot be combined with limits.

After ordering the triples (J,H,λ) as above, use the following columns
for each triple at inner rank R, with channels numbered from zero.

* J=0 has only g3, in increasing order, using the original directed D.
  The constant (0,0,0) remains part of the original gate.
* J>0 uses increasing g1 then increasing g3. For J=H keep g1 ≤ g3.
  For J<H keep all R² pairs. Reversing the two factors swaps both
  degrees and channels. Write u=(J,g1), v=(H,g3).

```text
q0 = (di[u] dj[v] + di[v] dj[u]) / 2
qm = (ai[u,m] · bj[v,m] + (-1)^(H-J) ai[v,m] · bj[u,m]) / 2   (m>0)
feature[J,H,λ,g1,g3] = sum_m M[m,λ] qm
```

The axial terms retain the ordered self-image subtraction. The
transverse terms are two-component real harmonics in a common frame.
Each (ell,k) row maps these features to the existing additive response
before the unchanged distance mixer. At R=4 the common limits 2, 3, 4
give 64, 152, 302 columns. At L=4 and K=8 these add 2,560, 6,080,
12,080 weights respectively.

Only 1.24.0 stores the independent cross-channel coefficients directly,
in C order [ell,k,column]. Its directional fields are contiguous.

```text
directional_gate_l_max = 3
directional_gate_limits = {2,3,4}
directional_gate_weight_count = ...
directional_gate_weights = {...}
```

A continuation inherits these limits. Repeated settings must agree,
including the ordered endpoint limits. A 1.22.0 file cannot be relabeled
as 1.24.0. Deployment requires a reader that implements 1.24.0.

### Native CPU execution of 1.24.0

The predictor and the training derivative share the real bond frame,
the channel order and the same map from axial and transverse products
to allowed lambda columns. They build their views from the current
physical coefficients on each call. The changes below affect neither
the optimizer coordinates nor the file format.

For an exactly matched image pair, write the directional signals as

```text
s(i <- j) = h(j) + W_D D(j) + W_B B(i,j)
s(j <- i) = h(i) + W_D D(i) + W_B B(i,j)
```

Swapping endpoints swaps both angular ranks and their radial channels.
The transverse phase cancels the axis reversal in the symmetrized B.
Only B and its projection can use the same value on both edges. If
the two signals have adjoints a and b, their contribution to the B
adjoint is W_B^T (a+b). The two direct adjoints are W_D^T a and
W_D^T b. Both ordered exclusions, chemical factors and outer radial
mixers remain distinct. Matching is one-to-one with transposed types,
equal distances and exactly opposite vectors. A missing or mismatched
reverse and a periodic self image take the independent path.

The mixed parameter derivative is implemented in
`dev_src/mtpr_directional_train.inc`. For a force/virial loss direction
v, each primal carries (x, D_v x). The reverse stores the adjoints in
the order (dL/d(D_v x), dL/dx). For u=R z in a moving bond frame,

```text
du = R dz + S u
bar_z  = R^T (bar_u + S^T bar_du)
bar_dz = R^T bar_du
```

S uses the same two skew generators as the prediction torque. Rotation
around the axis drops out because the two real components of each
nonzero azimuthal order are contracted together. The scalar gate is
differentiated once per atom after collecting seeds from all neighbors.
With tied radial scaling, the inner and outer stages can share one
ordered radial evaluation and accumulate their adjoints before the
slope and shift pullback. Decoupled scaling uses separate banks.

The default `SUS2_SL_CROSS_TRAIN=analytic` applies to ordinary 1.24
Effect energy, force and virial objectives. The independent local tape
remains the oracle for `off`. On that tape, `dense` and `pair` enable the
respective projections and matched bonds, and `both` selects the earlier
combined path. Standalone gate penalty derivatives and extended readout
or tensor-message requests use the tape. `SUS2_SL_DIRECTIONAL_REFERENCE=1`
selects the tape for prediction and linear components. The order of
floating-point addition may differ across these paths.

#### Linear initialization with zero directional weights

A fresh directional fit starts with a zero directional projection. Stack
the angular features into `D_dir` and their weights into `W_dir`. The
response entering the outer stage has the form
`h = h_scalar + W_dir D_dir`. At fixed `W_dir = 0` the response and all
its coordinate derivatives equal those of the scalar gate. The native
trainer can therefore build the energy, force and virial columns together
using the ordinary mix-basis path. Each fit still performs its own rescaling
and readout solve from the specified seed.

For Effect mix-basis the inner gate moments use the contracted radial rows
`R[l,g] = sum_{k,n} W_in[l,g,k,n] z_i[k,l] z_j[k,l] f[k,l,n](r)`.
Their coordinate derivatives combine `R' r_hat Y` and `R grad(Y)` using the
same contractions and ordered-pair scaling as the forward pass. Both
ordinary and zero-direction linear fits reuse these cached values and
derivatives. A linear refit made with this correction can give a different
starting point from an older ordinary fit.

The optimization applies to standard two-layer Effect and Adaptive
mix-basis models with shared or species readout. The trainer checks the
live weight block on each call. Any nonzero entry selects the original
directional evaluation for the active update. A Wigner product with a
zero output map also vanishes for a fixed head, including its coordinate
derivatives. Extended readouts, tensor messages, residuals, multilayer
gates and edge-L1 gates retain their dedicated paths. The initial warmup
log reports the path and column count. The parameter derivative with respect to `W_dir`
still contains `D_dir` when `W_dir = 0`. Parameter gradients, penalties
and optimizer steps always keep the directional model.

#### Fixed linear heads

In a fresh matrix-mixer solve, the outer product graph can propagate the
tangents for all (k, l) on an edge in one traversal. This requires cached
mixing kernels, at least eight gate channels and at most 8 MiB for the
tangent matrix. Other layouts keep the individual tangent loop.
Use `SUS2_SL_LINEAR_GATE_BATCH=0` to select that loop.

For a nonzero cross-directional Effect or ordinary WBN update, the
diagonal efs-head initializer and standalone force/virial components
choose a Jacobian direction by shape. Each
force coordinate contributes one row and the virial contributes nine.
When these fit within the number of nonconstant columns, one tangent
per row evaluates all columns, including the selected species and
fixed-center factors. Larger frames keep the per-column adjoint.
`SUS2_SL_HEAD_JVP=0` selects the per-column implementation. Both choices
form the full head matrix. Actual dense normal-equation solves retain
the previous per-column adjoint for nonzero updates. In poorly conditioned
systems a switch in derivative orientation can amplify roundoff into a
different solution. Energy-only calculations retain their single traversal.

#### Regularized training and line searches

For 1.24 Effect and streamed ordinary Effect objectives, including WBN
on either layout, a positive `--gate-x-l2` uses
`TryDirectionalGateFit`. For each directed edge from sender species z
and each output row r, let s be the complete gate signal (ordinary plus
directional), a the additive gate coefficient and x = a s. The contribution
is w x², with w = coefficient / (number of active sender species × number
of rows × number of directed edges from z). Counts are per configuration.
Periodic images and the two directions of a paired bond count separately.
An empty neighborhood contributes zero. For the ordinary neighbor gate
the signal depends only on the sender. Its contribution and adjoint are
therefore weighted by its actual multiplicity as a sender. This counts
periodic images and works on incomplete neighbor lists.

Line search trials accumulate this value while predicting. When computing
the objective and gradient, including after a cached prediction, the
gradient pass accumulates it once and adds 2 w x s to the adjoint of a
and 2 w x a to the primal adjoint of s. There is no tangent seed from
this regularizer. Coefficient normalization, E/F/virial targets and the
file format are unchanged.

Distance-matrix smoothness groups rows with identical scaling coordinates,
basis index and radial cutoff. The two matrices can share a radial basis
evaluation when their coordinates are tied. Ordered species pairs, separate
row normalization, midpoint grid, physical coefficient scaling and both
mixed derivatives are preserved. Group indices live for one objective
evaluation. No radial values survive a parameter update. For at least
four species, groups of at least twice the basis width can precontract
the weighted row Gram matrix and the grid Gram matrix. This requires
a basis width at most 32, a grid at least twice the width and no more
than 1 MiB of matrix data. Each rank contributes its own quadrature
tiles. The scalar row algorithm remains available for every group.

The following optional controls help reproduce and diagnose performance.

- `SUS2_SL_TRAIN_CACHE_MB` sets a shared ceiling per MPI rank for
  one analytic mixed derivative. The default is 128 MiB. Valid integer
  values are 0 through 512. Three buffers share the ceiling, comprising
  the reverse-pair index and payload, the bilateral projection matrices
  and the tied radial cache. Only certified reverse images share computation.
  The uncached tail evaluates both ordered edges independently.
- `SUS2_SL_TRAIN_CACHE_REPORT=1` writes one diagnostic record per call
  to stderr. Use this only in short measurements. Total process memory
  also includes the model, data, neighborhood tables, optimizer and
  working arrays. Angular rows and the scalar gate projection each have
  a separate 16 MiB limit. The mixer panel has a 4 MiB default.
- `SUS2_SL_CROSS_BATCH=0` disables BLAS for the scalar gate and bilateral
  projection. Eligible matrices have at least four input rows and 512
  weights. The training matrix contains separate primal and tangent rows.
  Bilateral output tiles target 4 MiB and recycle the same buffer during
  the pullback. Prediction retains its 16 MiB projection limit.
- `SUS2_SL_CROSS_PREDICT=off` disables matched bonds in prediction.
  `SUS2_SL_CROSS_PAIR_CACHE_MB` can further reduce pair payload storage.
  Prediction retains the 32 MiB payload limit with separate pair indices.
- `SUS2_SL_STEP_RADIAL_CACHE_MB` lowers the radial budget.
  `SUS2_SL_STEP_RADIAL_CACHE=0` disables the cache. For the legacy cutoff
  with symmetric or asymmetric sss Chebyshev bases, the warp and its
  first two derivatives suffice to recover the basis pullback by recurrence.
  If the full Chebyshev cache cannot fit, each cached radial block
  retains only two pairs of doubles for the warp. The two linear
  pullbacks then accumulate separately. Other bases retain their own
  analytic derivative provider. Reusable radial scratch is limited to
  64 MiB per rank within the shared ceiling.
- Wide WBN-Cross readouts with at least 4096 outer products per channel,
  O divisible by four and no joint readout may pack disjoint groups into
  at most 8 MiB of call-local scratch. A lane represents one channel.
  `SUS2_SL_WBNCROSS_PACK=0` bypasses this path. Set it to `1` to request
  packing for smaller compatible graphs too.
- `SUS2_SL_WBN_BATCH=0` selects the direct bilinear loop. The native
  mixed derivative may otherwise batch dense WBN updates at output width
  16 through 32, angular degree at most 4, and up to 2 MiB of product
  and projection scratch. All allowed Clebsch-Gordan products are retained.
- `SUS2_SL_GATE_X_FUSION=0` restores the separate penalty traversal.
  `SUS2_SL_SMOOTH_GRAM=0` uses the direct row sums within shared radial
  groups. `SUS2_SL_SMOOTH_REUSE=0` selects the original quadrature.
  The penalties and their normalizations are unchanged.

Build `two_cutoff_seed_model.cpp`, `directional_pair_training.cpp` and
`directional_regularized_fit.cpp`
from `native_tests` against the same development objects as the main
binary. To compare all valid ordered caps at each L from 1 through 4,
including cache fallbacks, axis ties, periodic images and imperfect
neighbor lists, run

```sh
python3 native_tests/directional_analytic_check.py bin/mlp-sus2 \
    bin/two_cutoff_seed_model bin/directional_pair_training --all-limits --wide \
    --regularized-probe bin/directional_regularized_fit
```

### Training directional Effect and Adaptive models from 1.14 to 1.23

The parameter-gradient calculation records a rectangular projection for
each inner radial bank, scalar gate and directional response. Each output
keeps its original ordering. The scalar activation precedes the directional
correction. For Adaptive the outer bank records a block for each angular
order and output channel. Its weights use the source species amplitude
and the projected response. They are reconstructed from the same inputs
in the reverse pass, so no individual tape entries are needed for
intermediate latent products. Full, shared-o and shared-n keep their
respective projection indices. The tape is cleared between centers.

For comparisons, `SUS2_SL_DIRECTIONAL_DENSE=0` selects the scalar tape for
these parameter gradients. It leaves prediction and 1.24 training alone.
The optional `--pullbacks` argument of `native_tests/directional_gate_check.py`
takes the executable built from `native_tests/directional_pair_training.cpp`
to check both energy and mixed force/virial derivatives on periodic cells
and incomplete neighborhoods.

### Existing level and subset selectors

A fresh native Effect fit with `--directional-gate` uses D, T, A and X.
Choose a cumulative level with `--directional-gate=D`, `=T`, `=A`, `=X`
or `=P`. For example, `--directional-gate=P` enables all five terms.
Select an exact subset instead with `--directional-terms=D,X`. Use only
one selector. Both forms accept `--directional-gate-l-max=3` to set the
inner order. The order defaults to min(4,L) when a selector is used.
The selectors imply Effect mix-basis on a fresh topology. If omitted,
the interaction rank defaults to K for these new inputs. All old commands
and the existing per-block switches keep their previous meanings.

For grouped input, use `model.coordination.directional: X` or the exact
subset `training.directional_terms: DX`. A continuation from `data.model`
uses `training.profile: native-effect-v1` with `training.directional_terms`.
The saved layout must already cover the requested terms. Upgrade a copy
in the Python trainer to add missing blocks to a complete model.

| Level | Terms in the fit | Columns at Jmax=3, Rg=4 |
|---|---|---:|
| D | D | 12 |
| T | D,T | 24 |
| A | D,T,A | 36 |
| X | D,T,A,X | 52 |
| P | D,T,A,X,P | 76 |

For a fixed degree J, T ties the weights of the J transverse pairs.
A alone uses J−1 orthonormal Helmert contrasts with zero sum across m.
T and A together use J independent physical coefficients. The pullback
for T is a sum over m. For A it is multiplication by the transpose of
the contrast matrix. Subsets restrict the direction-dependent part of
the optimizer. All other active model coordinates continue to train.
The native BFGS and L-BFGS solvers operate on the reduced vectors.

`init-sh` always stores a dense physical topology. Repeat the selector
when fitting a subset, including on a later continuation. Omission on
continuation releases constraints. Every saved potential stores full
physical weights with excluded columns at zero. A fit refuses to drop
nonzero entries or violate a previously trained T or A constraint.
No reduced-coordinate metadata is needed for inference.

For a shared derivation, align both ranked moments to the same i→j axis.
Keep their m=0 scalars and the two real components for each positive
absolute m. Every term uses an equal-frequency inner product of the two
ends. Append 1 on the i side of m=0 for the one-ended D row. The other
m=0 rows give P. The positive-frequency diagonal gives T and A, and its
off-diagonal entries give X. The definitions below specify normalization,
ordered self-image removal, and the signs for odd degrees.

## Existing topology fields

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

Set `model.coordination.directional_transverse: true` next to a positive
`directional_l_max` for a two-endpoint response. For `init-sh`, pass
`--directional-gate-transverse` with `--directional-gate-l-max=2` for
orders 1 and 2. The default is false. A saved model determines its own
response layout, including during continuation.

Use `model.coordination.directional_azimuth: true` or the
`--directional-gate-azimuth` initialization flag for the |m| expansion.
This setting automatically enables the transverse response. It requires
`1 <= directional_l_max <= min(4,l_max)`. For example, the following
fragment selects 32 axial and 80 transverse columns per response row
when `model.l_max` is at least 4.

```yaml
model:
  radial:
    layout: mix-basis
    warp_sharing: LK
  coordination:
    channels: 8
    directional_l_max: 4
    directional_azimuth: true
```

Use `model.coordination.directional_cross: true` for correlations between
different degrees in the same |m| sector. Use
`model.coordination.directional_joint: true` to include the symmetric
axial products as well. The corresponding `init-sh` flags are
`--directional-gate-cross` and `--directional-gate-joint`. Joint implies
cross, cross implies azimuth and azimuth implies transverse. A higher
option enables the lower ones even when those are explicitly false.
Both options require `1 <= directional_l_max <= min(4,l_max)`.
The separate `model.readout.joint` option controls an Adaptive readout.

## Definition

For a directed edge with displacement x_j − x_i (including its image shift),
set n = (x_j − x_i)/r, pointing from i to j. Use the inner ordered radial amplitude f, including
both gate type coefficients. For each J and gate channel g the usual basic
moment is

```
z[j,g,J,M] = sum_t f(j→t,g,J) Y[J,M](rhat_jt).
D[ji,J,g] = 4π/(2J+1) sum_M z[j,g,J,M] Y[J,M](−n) − f(j→i,g,J).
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

The optional transverse response uses the same raw inner moments. For each
J and g let `u = z[i,g,J,:]`, `v = z[j,g,J,:]` in the **same global frame**,
`y = Y_J(rhat_ij)` and `c = 4π/(2J+1)`. The addition theorem gives
`c yᵀy = 1`, so `I − c yyᵀ` projects out the bond harmonic. For J = 1 this
is the ordinary transverse vector projection. Higher orders use the full
orthogonal complement in their own angular space.

```
T[ij,J,g] = c uᵀv − c² (uᵀy)(vᵀy)
h_edge[p] = h_source[p] + sum_{J,g} (B_D[p,J,g] D[ji,J,g] + B_T[p,J,g] T[ij,J,g])
```

The direct pair contributes only along y at each endpoint, including the
parity factor at the opposite end. The projector removes these contributions
without another self subtraction. T is symmetric on reversing the edge.
D still queries the source along the reverse direction. For a unit seed on T,
the gradients of u, v and y are `c(v − c y(vᵀy))`, `c(u − c y(uᵀy))` and
`−c²(u(vᵀy) + v(uᵀy))`. Both endpoint gradients accumulate even when
periodic images map to one atom.

## Resolving the transverse response

For each order J, decompose the transverse correlation into the J real
|m| sectors about the bond. Sector m = 1,…,J combines the sine and cosine
components of that order. It is invariant to rotation of either choice
of transverse coordinate axes when applied to both endpoints together.
The bond unit vector is `n = (Y₁₁, Y₁₋₁, Y₁₀) sqrt(4π/3)`.
Let G(n) be the real skew generator about n divided by J. With endpoint
moments written as rows, compute

```
u₀ = u,  v₀ = v,  t₀ = T[ij,J,g]
uₚ = uₚ₋₁ G(n),  vₚ = vₚ₋₁ G(n),  tₚ = c (uₚ · vₚ)   for 1 ≤ p < J
V[m,p] = (m/J)^(2p)                                    for 0 ≤ p < J
T[ij,J,m,g] = sum_p tₚ (V⁻¹)[p,m]                      for 1 ≤ m ≤ J
```

On each sector the generator acts as a planar skew rotation scaled by
m/J. Applying the same power to both endpoints weights that sector by
(m/J)^(2p). The constant inverse recovers the sector correlations, whose
sum equals the original T. Only the zeroth power requires an explicit
axial subtraction. All higher powers annihilate the axial component.
This calculation uses fixed tables in `dev_src/sus2_sl_azimuth.h` and
requires no bond-frame construction. Forces include both endpoint
derivatives and the derivative of G through n.

## Cross-degree and axial products

For a fixed channel g, let u and v be outward unit arms at i and j.
Both use the **same** polar axis n. Write x = n·u, y = n·v and Δφ for the
azimuthal separation about n. Q[J,H,m] is the sum over all arm pairs of

```
f(i→arm,g,J) f(j→arm,g,H) p[J,m](x) p[H,m](y) cos(m Δφ)
p[J,m](x) = sqrt(2 (J−m)! / (J+m)!) P_J^m(x)
```

The diagonal Q[J,J,m] gives the existing resolved T. Cross adds

```
X[J,H,m] = (Q[J,H,m] + (−1)^(H−J) Q[H,J,m]) / 2,  1 ≤ m ≤ J < H ≤ s.
```

The parity sign compensates for reversing the axis on exchanging the
endpoints. Each ordered contribution uses the radial amplitudes of its
own degrees. Direct bond arms vanish in these transverse sectors.
The implementation descends from H to J by repeated linear contractions
with n, then uses the degree-J sector resolver. Each descent from h to
h−1 contributes the factor sqrt(1−(m/h)²), which is divided out. The
reverse pass differentiates all these contractions, including the axis.
This avoids an explicit arm-pair list and handles collinear geometry.

Joint also uses the two ordered axial projections with independent
subtractions for the exact periodic image.

```
send[J] = D[ji,J,g]
recv[J] = 4π/(2J+1) sum_M z[i,g,J,M] Y[J,M](n) − f(i→j,g,J)
P[J,H] = (send[J] recv[H] + send[H] recv[J]) / 2,  1 ≤ J ≤ H ≤ s.
```

On long scalar edges beyond the angular cutoff both subtractions vanish.
The projections of the endpoint moments remain active. X and P append
columns to the same B matrix and use the same row convention and activation
placement as D and T.

## Serialization

| Format | Model | B dimensions, last axis contiguous |
| --- | --- | --- |
| 1.14.0 | Effect | (l_max+1, K, J_max, Rg) |
| 1.15.0 | Adaptive full | (l_max+1, O, N, J_max, Rg) |
| 1.15.0 | Adaptive shared-o | (l_max+1, N, J_max, Rg) |
| 1.15.0 | Adaptive shared-n | (l_max+1, O, T, J_max, Rg) |

For 1.16.0 (Effect) and 1.17.0 (Adaptive), replace J_max in the corresponding
row above by 2 × J_max. Each response row contains all D entries followed
by all T entries in the same (J,g) order. The file adds no extra keys.
To preserve a trained axial model, pad **each row** with J_max × Rg zeros
and update the version and count. With K = Rg = 8 and L = J_max = 4,
Effect has 40 response rows of length 64 and 2,560 directional weights.

For 1.18.0 (Effect) and 1.19.0 (Adaptive), the width per response row is
`(J_max + J_max*(J_max+1)/2)*Rg`. D remains first. The zero-based column
for sector m of J and channel g is
`(J_max + J*(J-1)/2 + m - 1)*Rg + g`, with `0 <= g < Rg`. To reproduce
a 1.16.0 or 1.17.0 model, copy its transverse weight for each J and g into
every sector m for that pair, separately for each row. For J_max = 1 the
two layouts coincide and the declared version is retained. For
K = Rg = 8 and L = J_max = 4, Effect has 40 rows of length 112 and
4,480 weights in this block.

For cross (Effect 1.20.0, Adaptive 1.21.0) and joint (Effect 1.22.0,
Adaptive 1.23.0), let s = J_max. In each row, serialize the following
blocks in order, with the gate channel g varying fastest within a block.
Each tuple is enumerated lexicographically in increasing order.

| Block | Indices | Count before multiplication by Rg |
| --- | --- | --- |
| D | J = 1…s | s |
| T | (J,m), 1 ≤ m ≤ J ≤ s | s(s+1)/2 |
| X | (J,H,m), 1 ≤ m ≤ J < H ≤ s | s(s−1)(s+1)/6 |
| P, joint only | (J,H), 1 ≤ J ≤ H ≤ s | s(s+1)/2 |

With s = 4 and Rg = 8 the cross and joint widths are 192 and 272.
For 40 response rows they use 7,680 and 10,880 coefficients, respectively.
Extend a resolved model by zero-padding **each response row**, updating
the version and count. For s = 1, X is empty and the cross version is
still retained. The version selects the layout. No extra text flags
are serialized.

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
and [native CUDA implementation](../interfaces/lammps/README.superlinear-native.md)
support directional models through 1.24. Kokkos rejects them. The corresponding GPUMD
overlay requires single-device FP64 and supports the scalar mix-basis
layouts. Existing executables may predate the new file versions.

## Native prediction and verification

For 1.14–1.24, ordinary configuration-level predictions use
`dev_src/mtpr_directional_fast.inc`. The native predictor reads current
coefficients at each call, including unsaved updates. For versions through 1.23 it shares the analytical
edge projection and its reverse pass with the embedded CPU kernel through
`dev_src/sus2_sl_azimuth.h`. Version 1.24 adds the cross-channel projection
described above. Energy-only calls skip the reverse pass.
Force and virial calls accumulate the seeds of both endpoints before
differentiating the inner gate. Per-edge outer derivatives are retained for
one neighborhood. A call-local cache stores up to 64 MiB of inner radial
values, derivatives and sorted edge indices. Reverse-pair reuse requires
identical ordered types and an exact distance match. Missing entries are
evaluated directly, including on asymmetric and periodic neighborhoods.

Set `SUS2_SL_STEP_RADIAL_CACHE=0` to disable this cache or
`SUS2_SL_STEP_RADIAL_CACHE_MB` to a smaller nonnegative integer budget.
Set `SUS2_SL_DIRECTIONAL_REFERENCE=1` to compare native predictions to
the training reference. The latter switch does not affect the embedded CPU
solver. Descriptors and the standalone gate penalty use their separate
paths. Active directional columns use the fixed-head dispatch above. Joint evaluation of the 1.24 Effect loss and its
parameter derivatives follows the selection described above.

Build `native_tests/directional_prediction.cpp` against the native objects
on POSIX and run `directional_prediction MODEL.sus2 DATA.cfg` to compare
all four combinations of force and virial flags on the first frame, including
site values and an in-memory coefficient perturbation.

The native training reference in `dev_src/mtpr_directional.inc` applies an
analytic force/virial tangent followed by a reverse parameter derivative.
It stores one local differentiation program at a time and replays the
inner pass for source adjoints. The directional reference replays each
readout column separately when fitting forces or virials. This bounds
reference storage at the cost of extra work for wide readouts.
Single-neighborhood methods, partial energy and body-order decomposition
are unsupported for these models. Use the configuration-level E/F/S API.

Build the standard native executable and the two existing helper programs
from `native_tests/two_cutoff_seed_model.cpp` and
`native_tests/two_cutoff_predict.cpp` against the same native objects.
Run

```sh
python3 native_tests/directional_gate_check.py bin/mlp-sus2 bin/two_cutoff_seed_model bin/two_cutoff_predict
```

The optional `--components` argument takes the executable built from
`native_tests/directional_linear_components.cpp`. It checks the zero-weight
linear components against the full directional reference, with both center
conventions and every force/virial combination.

The script checks opt-in behavior, zero-weight equivalence, the dimer limit,
nonzero sensitivity, malformed metadata, round trips, mixed derivatives and
individual B gradients for both families and all Adaptive projection layouts.
The resolved cases include tied-sector equivalence, J_max = 1 through 4,
and J_max below the outer angular cutoff order.
Append `--embedded /path/to/embedded-efs` to compare the transverse cases
with the standalone CPU solver using one and two domains, including periodic
self images. The build command is in `interfaces/lammps/tests/embedded_efs.cpp`.

The additional cross and joint cases test each new suffix, zero-padding,
activation and layout choices. Append `--probe /path/to/directional_prediction`
for in-memory prediction checks. The following standalone test compares
every block to independent Legendre polynomials, exchanges the endpoints
and checks the analytical edge pullback on generic and collinear inputs.

```sh
c++ -std=c++11 -O2 -I. native_tests/directional_harmonics.cpp -o bin/directional_harmonics
bin/directional_harmonics
```

## Optional common-axis CPU evaluation

Set `SUS2_SL_DIRECTIONAL_FRAME=1` to select an alternative analytical CPU
calculation of resolved T and X for 1.18.0–1.23.0 models with
`directional_gate_l_max >= 2`. Native prediction and the embedded CPU
kernel read the switch at the start of an evaluation. The default uses
the generator powers and degree reductions above. With maximum degree 1
there is only one transverse sector, so both settings use the original
projector. The model text, fitted parameters, axial terms D and P, halo
exchange, radial treatment and training derivatives stay unchanged.
The native reference switch takes precedence.

Construct one common right-handed frame (ex, ey, n) per directed bond.
Use the longer of two Cartesian cross products to normalize ex, then
set ey = n × ex. For degree J, rotate the two endpoint moments into this
frame and scale both by sqrt(4π/(2J+1)). The matrix column for m = 0 is
(4π/(2J+1)) Y_J(n). The real angular momentum ladder generates the
remaining columns. Let a and b be the transformed moments. Then

```
Q[J,H,m] = a[J,−m] b[H,−m] + a[J,m] b[H,m].
```

This supplies T for J = H, and both orderings in X for J < H. Changing
the common transverse axes rotates each ±m pair by the same angle at
both degrees, leaving this dot product invariant.

On the reverse pass, multiply the endpoint adjoints by the transpose
of the same transform. For the axis derivative, write τx and τy for
the derivatives with respect to rotations of the local frame about ex
and ey. These are contractions of the local moments and their adjoints
with the real skew generators, accumulated over both endpoints and all
channels and degrees. The tangential derivative is ex τy − ey τx.
Rotation about n gives zero, including where the chosen ex changes.
The existing derivative of the degree-one harmonics maps this tangent
to the Cartesian displacement. No azimuth angle or derivative of the
transverse-axis choice is needed.

The local matrices are rebuilt in reverse. Storage uses fixed-size
stack arrays through J = 4, with one channel of both endpoints active
at a time. This path also groups independent rows of the directional
matrix in eights and independent transpose columns in sixteens. Partial
blocks are evaluated individually. Floating-point rounding may differ
from the default calculation.

For a direct comparison of the two paths at the feature, projected
response and derivative levels, including axes and frame ties, run

```sh
c++ -std=c++11 -O3 -I. native_tests/directional_frame.cpp -o bin/directional_frame
bin/directional_frame
SUS2_SL_DIRECTIONAL_FRAME=1 bin/directional_harmonics
```
