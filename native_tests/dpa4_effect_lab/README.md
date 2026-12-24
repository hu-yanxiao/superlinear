# Effect experiments with local equivariant products and attention

This isolated C++ branch tests the destination-normalized attention of
[DPA4, Eqs. (20)–(24)](https://arxiv.org/html/2606.02419v4#S4.SS2.SSS3)
in an existing Effect mix-basis potential. For the first family only the weights of messages change.
Subsequent families test angular transport and site-local tensor products.
The radial basis and warp, two layers, directional coupling, outer spherical
harmonics, scalar contraction graph and loss definitions are preserved. This
is an adaptation. DPA4's full stack and pretrained weights are not used.

## Equations

Let \(v_{ij,o\ell}\) be the usual radial output after mixing, including the
original directional Effect response. Each head \(a=o\) is shared over degrees
unless explicitly resolved. Write \(x_i\) for the inner scalar channels divided
by \(\sqrt{0.01+\operatorname{mean}(z^2)}\). For the power variant include
\(\sqrt{0.01+\sum_m z_{\ell m}^2/(2\ell+1)}-0.1\) for each positive degree
before this normalization. For dimension \(d=\dim x\),

\[
 b_{ija}=\sum_{k=1}^6 b_{ak}T_k(\tanh[4(r_{ij}/R-0.36)])+
 \frac{u_a^T x_j}{\sqrt{d}}+\frac{x_i^T M_a x_j}{d},\qquad
 p_{ija}=\exp[4\tanh(b_{ija}/4)] .
\]

Here \(M_a\) folds a scalar query/key product into one unconstrained matrix.
It has a nonzero training Jacobian even at the all-zero initialization.
The distance term has its own weights. With \(c_{ij}=(1-r_{ij}/R)_+^2\)
and a unit null mass, the new moment is

\[
 Z_{io\ell m}=\left[1+\tanh(t_a^Tx_i/\sqrt{d})\right]
 \frac{1+\sum_j c_{ij}}{1+\sum_j c_{ij}p_{ija}}
 \sum_j p_{ija}v_{ij,o\ell}Y_{\ell m}(\hat r_{ij}).
\]

The existing radial value already contains a smooth cutoff. The numerator
preserves the coordination scale. At zero new weights this exactly embeds
the original model. Every factor multiplying a full irrep is invariant.
Each periodic image contributes to both the sum and its normalization.
Reverse differentiation includes the two normalizers, the cutoff, query,
key and output gate. E/F/virial and their parameter derivatives come from
one scalar energy. Gate-X keeps its original definition before the mixer.

## Running the pilot

### Reproducing a small experiment

Build the `mlp` target of this branch with the development sources enabled.
A Linux CPU build was tested with Intel MPI, the Intel C++ compiler and MKL.
The following example uses a separate build and a clean output directory.

```bash
make -j8 mlp OBJ_DIR="$PWD/lab-build/obj" BIN_DIR="$PWD/lab-build/bin" \
  CXXFLAGS="-DMLIP_MPI -DMLIP_INTEL_MKL -DMLIP_DEV -std=c++11 -O3 -march=core-avx2 -fp-model precise -diag-disable=10441 -MMD"
bin="$PWD/lab-build/bin/mlp-sus2"
lab=native_tests/dpa4_effect_lab
bash "$lab/run_small.sh" "$bin" train.cfg ref-run B ref 1 400 4
bash "$lab/run_small.sh" "$bin" train.cfg trial-run B wbnfull 1 400 4
"$bin" calc-efs trial-run/trained.sus2 val.cfg trial-run/predicted.cfg
```

The script accepts B or VO2. The expected type maps are B and O,V respectively.
Each run uses the full input file and assumes a previously fixed train/val split.
Inside an LSF Intel MPI allocation it uses the allocated ranks. Otherwise the
default is one process. Use input data with energies, forces and virials.
The last three arguments are the seed, the maximum number of accepted BFGS
steps and the common K/O width. The warmup, frozen shifts and energy, force
and virial weights match the pilot. Validation and checkpoint selection are
external to the optimizer.

For arbitrary compatible architectures, add `--effect-lab=wbn` or another
mode to the original `init-sh` options for `--effect-radial-layout=mix-basis`,
`--directional-channels=cross` and `--directional-limits=3,3,3` (choose
limits within the model's angular cutoff). Use the same training arguments
for compared architectures. For example `--init-params=random` starts a
fresh optimization. To resume, supply the saved file and
`--init-params=same`. Optimizer history is reinitialized on continuation.
A training flag cannot silently switch the experiment stored in the file.
`ref` is interpreted by the script, which omits the lab flag for a reference.

`mark.py` converts an existing 1.24.0 file into the new version under a
new name, preserving its predictions at zero residual. For the four
factorized Wigner variants the C++ and Python initializers use different
Gaussian generators, each with seed 288. Both have exactly zero output
projection. Use `mark.py` for the historical Wigner seeds. The remaining
modes have identical serialized starting blocks.

The optimized head assembly uses the analytic prediction adjoints for
one selected, unscaled basis function at a time, keeping the molecular
geometry, center factors and interactions fixed. It applies only to this
experimental model family and to derivative-bearing head solves. Set
`SUS2_SL_DIRECTIONAL_REFERENCE=1` to recompute using the independent
scalar program. The probe `columns.cpp` checks all three outputs per
column, including fixed centers and species-dependent readout.

### Model conversion and attention choices

Start from a native, 1.24.0, Effect mix-basis cross-channel potential.
Use a new filename, e.g. `python3 mark.py old.sus2 trial.sus2 full`.
The isolated formats are named `D4A1.<mode>`. No production executable
or previous potential is changed. Never strip the version to run the
new model with a production program.

|mode|nonzero-capable paths|
|---|---|
|rb|radial attention only|
|qk|source and receiver×source scores|
|out|output gate only|
|full|rb + qk + out|
|wide|full with a separate head per (degree, outer channel)|
|power|full with invariant norms of higher-degree channels|

Per head the coefficient order is radial, source, query-key with source
index fastest, output gate. Absent terms consume no coefficients. Train
and evaluate with the normal native commands in this branch, with the
same cutoffs and radial shift settings as the comparator. `--sigma` is only
for testing a nonzero block. The scanner `measure.cpp` uses unrounded
native outputs. `score.py` reports energy in meV/atom, force in meV/Å
and stress in GPa. Atom counts weight per-atom energy errors, every
Cartesian force component has equal weight, and the six independent
stress components of each frame have equal weight.

Link `finite.cpp` with the same objects as the native executable, omitting
the main translation unit. Run on a nonzero model and `check.cfg`. It
compares all parameter derivatives and E/F/W to the separate scalar tape,
checks rotation and reflection, stresses, force balance, file round-trip
and fourth-order numerical derivatives including the force loss.

## Angular logits

For a score conditioned on the direction of the bond, use the zero-frequency
projection in the frame of that bond. For directed edge \(e\) from a center
to one neighbor, let \(x_e=r_e/R\) and \(f_e=(1-2.25 x_e^2)_+^3\). Append
the following rotational scalars to the input of the logit

\[
 2f_e\sum_{t\ne e} f_t T_q(\tanh[5(x_t-1/3)])
                         P_J(\hat n_e\cdot\hat n_t)
\]

for \(q=0,1,2\). Only the auxiliary score has a shorter range. The
addition theorem permits one sum of harmonics per center, followed by
per-edge dot products and subtraction of the edge itself. A separate
pairwise implementation in the scalar tape computes the Legendre
polynomials directly, without this factorization.

* `axis` uses only these inputs up to the existing angular order.
* `lift` uses the same inputs up to twice that order, capped at 6.
* `axisfull` and `joint` combine the respective variants with `full`.
* `liftwide` combines `lift` with `wide`.

The higher auxiliary orders in the last three lifted modes must be
reported when comparing cost or angular capacity. They do not change
the order of the main outer tensor or the original product graph.

## Node coupling

In the spirit of [DPA-4, Eqs. (25)–(26)](https://arxiv.org/html/2606.02419v4#S4.SS2.SSS3),
the aggregated outer tensor can respond to the full orientation of the
receiver. Let \(Z\) denote the existing second-layer aggregate, with
optional attention. Normalize the first operand \(z\) per degree by
\(\sqrt{0.1+\sum_{gm}z_{gJm}^2/[G(2J+1)]}\), writing the result as \(u\).
Use one local update before evaluating the original scalar graph

\[
 Z'_{oD}=Z_{oD}+\frac{1}{2\sqrt G}
  \sum_{J>0,H,g} W_{JHDo g}[u_{gJ}\otimes Z_{oH}]_D .
\]

The native real Clebsch–Gordan convention is used with triangle and
even parity, including \(H=0\) and \(D=0\) where allowed. The degree
and channel bounds are unchanged. The second operand is always the
pre-update snapshot. For the first operand use the original inner
tensor (`cg`) or the outer tensor with \(G=O\) (`cgself`). `cgq` and
`cgatt` combine `cg` with `qk` and `full`, respectively. Coefficients
follow the attention block in J,H,D,o,g order. All added coefficients
start at zero. This is a single on-site bilinear contraction with
no new edge pass. The reverse pass includes the response of the RMS
denominator, both tensor operands and the original identity derivative.

## Edge competition

Here the focus axis of [DPA-4, Eqs. (17)–(18)](https://arxiv.org/html/2606.02419v4#S4.SS2.SSS3)
is represented by the outer channel. For one directed edge define
\(u_{\ell o}=v_{\ell o}/\sqrt{0.01+\sum_b v_{\ell b}^2/O}\).
These are the invariant radial amplitudes before multiplying by a
spherical harmonic. Let \(D=O\) use the scalar degree, or
\(D=(L+1)O\) use every degree in degree-major order.
The output is

\[
 b_o=4\tanh\left(W_o u_{[:D]}/(4\sqrt D)\right),\qquad
 a_o=0.05+0.95O\,\mathrm{softmax}_o(b),
\quad
 v'_{\ell o}=a_o v_{\ell o}\left[1+\tanh\left(
 \sum_{q=0}^L B_{\ell o q}u_{qo}/\sqrt{L+1}\right)\right].
\]

`focus` and `allfocus` use the two choices of D and no B.
`stack` uses B alone (all a are one). `route` uses all degrees and
both matrices. Each matrix is stored in row-major order, W followed
by B if both exist. The channel shares its weight across all m. All
gains are bounded. Zero parameters produce the original amplitude.

## Smooth logit bias

The two one-parameter-per-head variants replace the general radial
polynomial by a smooth radial bias. Let \(x=\nu r/R\) with
\(\nu=1\) in `s5` or 1.5 in `near`. Use the
[cutoff polynomial of DPA-4, Eq. (53)](https://arxiv.org/html/2606.02419v4)
\(s_5=(1-x)^4_+(1+4x+10x^2+20x^3+35x^4)\).
Add \(2\tanh(\xi_a/2)\log(0.025+0.975s_5^2)\) to the bounded score
before taking its exponential. A positive floor ensures that all
neighbors still contribute at the model's original cutoff. The cutoff
in v and the relative normalization are unchanged. The new weight is
last in each head. The variants `s5q` and `nearq` include the source
and receiver-source terms from `qk`.

## Transverse transport

[DPA-4, Eq. (15)](https://arxiv.org/html/2606.02419v4#S4.SS2.SSS3)
mixes degrees in each common bond-frame frequency. The baseline
amplitude times the zonal harmonic has only m=0 along a single
bond. Here we add |m|=1 without constructing or differentiating
a local frame. In the real degree-one basis define

\[
 (D_l)_{ma}(n) = \sqrt{2}\sum_k C^{lm}_{lk,1a}Y_{lk}(n),\quad
 D_l^TD_l=Y_{l0}(\hat z)^2(I-nn^T),\qquad D_l^T Y_l=0.
\]

The antisymmetric generators are proportional to the infinitesimal
rotations of the harmonics. For l>0 the angular factor of an edge
from neighbor j to center i, with n pointing from i to j, becomes

\[
 Y_l(n)+\frac{D_l(n)}{2\sqrt{R}}\sum_{s,J>0,g}
 W_{lo sJg}\,\frac{\sigma_s^J}{Y_{J0}(\hat z)}\,
 D_J(n)^T u_{s,gJ}.
\]

Use the same normalized inner tensor u as for node coupling.
Index s denotes the source (sign −1, `turn`), receiving atom
(sign +1, `tilt`), or both in that order (`twoway`). R counts
all (s,J,g) combinations. Serialized weight order is l,o,s,J,g.
No scalar gate or bond is removed. The extra branch is perpendicular
to the original single-edge harmonic. This enlarges the edge map
without proving a universal accuracy advantage for total energies.
A direct Cartesian derivative check in `transport_math.py` verifies
the generator map, orthogonality and projected metric up to degree 6.

### Normalized on-site bilinear layer

This variant takes the local bilinear update from
[DPA-4, Eqs. (27)–(32)](https://arxiv.org/html/2606.02419v4#S4.SS2.SSS3)
as inspiration. It operates once between the existing outer aggregation
and product graph. Use the same real CG convention as for node coupling.

\[
 U_{ajm}=Z_{ajm}/\sqrt{0.25+\left\langle Z_{ajm}^2\right\rangle_{a,m}},
 \qquad Z'_{od}=Z_{od}+\frac{G_o}{\sqrt{N_d}}
 \sum_{j,h,a,b} W_{jhdabo}[U_{aj}\otimes U_{bh}]_d.
\]

Use even parity and the triangle rule. Each block has one exchange
representative, with j≥h, and b≤a when j=h. Include the scalar square.
N_d counts the input channel pairs for each output degree over all paths.
The table traverses the scalar square, then the ordered NodeCG blocks
filtered by degree, then a, b, o (o varies fastest). All additional
weights start at zero. The following settings are available.

* `wbns` uses a=b, with all output channels.
* `wbn` uses every independent input pair.
* `wbng` also appends a matrix B in o,b order and computes
  \( G_o=1+\tanh(\sum_b B_{ob} U_{b00}/\sqrt{O}) \).
  All other variants use G=1.
* `wbnfull` uses the original full edge update followed by `wbn`.

The fast reverse includes both legs of the CG product, the degree
normalization, and the optional scalar gate. The scalar tape constructs
a separate reference for joint energy, force and virial derivatives.

### Local gate from tensor contractions

A scalar path can be used to drive the destination gate without an
extra neighbor pass. We take the degree-zero contraction in each
degree of the pre-readout moments, inspired by the normalized gate
and bilinear blocks in [DPA-4](https://arxiv.org/abs/2606.02419).
The same weights multiply all m values of a target irrep.

\[
 U_{ja} = Z_{ja}/\sqrt{0.04 + |Z_{ja}|^2/(2j+1)},\quad
 C_{jab} = U_{ja}\cdot U_{jb}/(2j+1),\quad
 Z'_{lo} = [1+\tanh(W_{h(lo)} C/\sqrt{\dim C})]\,Z_{lo}.
\]

There is one new matrix in (head,j,a,b) order with b≤a.
The first moments use (degree,output channel) order. No constant
bias is added. The factor equals one at initialization. `norm` maps
only the term (l,o,o) to its own head. `diag` uses all a=b.
`gram` also uses a≠b. The three variants resolve heads by (l,o).
`gramo` uses all pairs but a single head per o across degrees.
`gramfull` prepends the original `full` aggregation to `gramo`.
The backward pass includes the tanh response, both
terms of each Gram product and the two normalization derivatives.

### All nonzero bond-frame frequencies

In this one-pass modification of the angular factor, the lower limit M
is 1 for `soi` (receiver), `soj` (source) and `sopair` (source first,
receiver second), and 2 for the receiver-only `m2i` ablation. The
existing 1.24.0 native axis convention is used for degrees 1 through 4.
M must not exceed the angular cutoff. The unmodified angular factor
already contains the axial channel. Denote by \(R_{J,m}\) the two
orthonormal rows for ±m of the common bond rotation. The additional
angular factor at output (ℓ,o) is

\[
 {Y_{\ell 0}(\hat z)\over 2}\sum_{m=M}^{\ell}
 R_{\ell,m}^{T}
 \frac{\sum_{s,J\ge m,g} W_{m\ell o sJg}
         \sigma_s^J R_{J,m}\,u_{s,gJ}}
 {\sqrt{(L_{\max}+1-m)\,G\,N_s}}.
\]

Use the same normalized u and signs as for `tilt` and `turn`.
The same coefficient multiplies both real components, with g fastest.
On the optimized path the two generators perpendicular to the axis
give the derivative. Common roll cancels within each sector. The
independent reference differentiates the choice of tangent frame and
the ladder recursion. The first sector alone agrees with the Cartesian
generator construction. E/F/W support uses the same analytic energy.
No higher-order force constants are implemented by this experiment.

### Wigner product with a hidden frame axis

These modes test [DPA-4, Eqs. (28)–(30)](https://arxiv.org/html/2606.02419v4#S4.SS2.SSS3)
with the same on-site normalization, residual and output bounds as the other
bilinear modes. They retain the natural-parity part, preserving reflections.
The model uses its original invariant readout following the residual.

Use one hidden channel in wm1 or four in wm4. Appending full applies full
attention before the Wigner update. For hidden width \(\chi\), form

\[
 F^{A}_{c}(g)=\sum_{j,m,k,a} A_{jkca}U_{ajm}D^j_{mk}(g)
\]

and similarly for \(B\). Each frame index \(k\) runs from \(-j\) to \(j\).
With normalized Haar measure and the corresponding even-parity restriction,

\[
 Z'_{odm}=Z_{odm}+
 \frac{O}{\sqrt{2\chi(2d+1)N_d}}\sum_{p,c} C_{dpco}(2d+1)
 \int D^d_{mp}(g)\,F^A_c(g) F^B_c(g)\,dg .
\]

Only products with j+h+d even contribute. This differs from an unrestricted
weight for each channel triple. Both Wigner axes pass through the same real
CG table. The fast path contracts the frame CG with the three weight maps
once per configuration. It adds the exchanged term once for distinct
(degree,channel) inputs, then uses the normal unordered bilinear kernel.
The gradient is accumulated on that shared table and mapped back to A, B,
C once. An independent scalar tape explicitly builds all ordered frame
coefficients and products. Neither path evaluates a rotational grid.

The extra array contains optional full-attention weights, then A, B, C,
each with (lmax+1)^2 × chi × O entries ordered by degree, frame index,
hidden index, and channel. A and B use fixed Gaussian initialization with
variance 1/O when converting with mark.py. C starts at zero, as do all
attention weights. Initial predictions match the parent and the new output
weights can learn on the first step.

The standalone wigner_check.py takes the checkout root as its argument.
It tests the native coefficient convention against direct quadrature in
Euler angles, including all parity-allowed degree blocks up to six. For
physics.cpp supply a model and a periodic CFG of at least 164 frames. This
probe uses three fixed configurations to check atom reordering with types,
translation and lattice images, rotation and reflection, cell repetition,
net force and numerical derivatives. pair_probe.cpp accepts a dataset, frame
count, repeat count and one or more models of equal cutoff. With zero
repeats it prints all energy, force and virial values. Otherwise it reports
timings for cached neighbor lists, after warmup and with cyclic order.

### Composing the two operations

The lab also permits a comparison of complementary operations. twowbn
and twowbng apply twoway (two ends, first transverse sector), then wbn
or wbng at the center. sowbng uses sopair (all nonzero sectors) followed
by wbng. wbngfull evaluates full attention before wbng. In each case
the edge coefficients precede the site coefficients. Neither operation
adds another neighbor shell. When using the standard 1.24.0 input as a
starting point, all four added paths initially have zero amplitude.

### Optional bounded normalization after the residual

The experiments `rms`, `wbnrms`, `wbngrms` and `wbnrmsfull` append
one real parameter \(c_{\ell o}\) per irrep in degree-major order.
The first operates directly on the baseline moments and the others
apply the map after `wbn`, `wbng` or `wbnfull`, respectively.

\[
 q=\frac{\|X_{\ell o}\|^2}{(2\ell+1)s_\ell^2},\qquad
 Y_{\ell o}=X_{\ell o}\left(1+c_{\ell o}\frac{q}{\sqrt{1+q}}+
 c_{\ell o}^2 q\right)^{-1/2}.
\]

The dimensionless scales are 1 at degree zero and 0.25 otherwise,
fixed on both datasets using training-only moment magnitudes. The
denominator squared is at least \(1-q/(4+4q)\), strictly positive.
At \(c=0\) the map is the identity and its derivative in \(c\) is
\(-X q/(2\sqrt{1+q})\). For a nonzero fixed \(c\) each irrep norm
approaches a finite limit at large input amplitude. This is a local
experimental normalization. It gives no global force or stability
bound. It never clips a force label or filters an input frame.

### Local sensitivity diagnostic

Compile `tangent.cpp` with the same library objects as `mlp`, excluding
the executable entry point. Use a parent model and a `wbnfull` copy
created with `mark.py`. Run ranks numbered from zero with arguments
`PARENT COPY TRAIN RANK SIZE F_COMPONENTS JAC META active`.
Each independent rank writes a binary double file and a matching row
index. Gather them under `RANK.jac`, `RANK.meta` and `RANK.out`.
Run `python3 tangent_reduce.py DIR inputs SIZE active` for the 240
boron frames and 23 sampled force components per frame, or replace
`inputs` with `vo2` for the 120-frame experiment with up to 47
components. `parent` evaluates the original wider control, `all`
also includes frozen or unused coefficients.

The diagnostic checks equality of the parent predictions and original
derivatives and makes independent directional finite differences. For
non-negligible columns it uses Euclidean normalization before an exact
dense singular value decomposition. The absolute cutoff is applied to
the singular values of that normalized matrix. This compares local
directions in the physical coefficient space on the sampled rows. The
result is conditional on the operating point, units and numerical cutoff.
It does not measure test error or establish a function class theorem.

### Reusing the bilinear output

The site update is applied once, before scalar contractions. For degree \(j\)
normalize the input \(Z_{ajm}\) by
\(\sqrt{1/4+\operatorname{mean}_{a,m} Z_{ajm}^2}\) to get \(U_{ajm}\).
The full WBN result before adding the residual is
\[
 B_{od}=\frac{1}{\sqrt{N_d}}\sum_{j,h,a,b} W_{jhdabo}
       [U_{aj}\otimes U_{bh}]_d.
\]
The sum takes \(j\ge h\) and includes all input channels for \(j>h\).
For \(j=h\), take \(b\le a\). \(N_d\) counts the included channel pairs
with multiplicity over paths for output degree \(d\).

In both trilinear modes the new output is \(Z+B+C\), with
\[
 C_{o\ell}=\sum_{\lambda,J,c}P_{\lambda J\ell oc}
             [B_{o\lambda}\otimes Z_{cJ}]_\ell .
\]
Use the same snapshot of the original, unnormalized \(Z\) throughout.
The existing scale of \(B\) is retained. The second coupling has no extra
path-count factor. No additional edges or repeated application of the
residual are needed. The two arguments of this coupling have different
roles, so there is no exchange reduction. Both couplings enforce the
triangle inequalities and even total angular degree.

The new coefficients follow WBN in native order. Traverse \(\lambda\)
from 0 to \(\min(2,L)\), then \(J=0,\ldots,L\), then \(\ell\) in
ascending steps of two starting at \(|\lambda-J|\) through
\(\min(L,\lambda+J)\), and finally \(o\) then \(c\). The appended
block has 17 paths at \(L=3\).

* **wbnz** uses \(c=o\) only. It adds 68 weights at \(O=4,L=3\).
* **wbnzx** uses all \(c\) with \(c\) changing fastest. It adds 272
  weights at the same size.

Setting \(P=0\) recovers the underlying WBN model. Starting with both
blocks zero also makes the first gradient with respect to \(P\) zero.
Check activation after updating WBN. The adjoint for \(B\) includes
the direct residual and the first argument of the second coupling.
The original \(Z\) receives its direct gradient, the second argument
gradient and both normalized bilinear argument gradients. Check mixed
parameter and coordinate derivatives with both blocks nonzero.

Run `python -B wbnz_check.py --pt /path/to/SUS2-SH-PyTorch` with
a matching experimental PT tree and a C++ compiler. The reference
uses independent autodiff on synthetic inputs. The two native paths
include the streamlined evaluator and the training tape.
