# Versioned ZBL radii for Superlinear

For a fresh typewise ZBL correction, select `--zbl-elements=C,O --zbl-radius-table=sl-zbl-radii-v1`.
On a fresh model, specifying only `--zbl-elements=C,O` also selects V1. Use `--zbl-inner=0.7` without
a table or multiplier for the original global cutoff.
The default extra multiplier is 1 for V1 and 0.7 for `--zbl-radius-table=legacy`.
For example, explicitly choosing the V1 table with factor 0.7 would shrink the already scaled radii again.
An explicit global cutoff uses the original inner and outer radii without a typewise option.
ZBL remains opt-in on uncorrected potentials.

For V1 use `inner = 0` and `outer_ij = min(zbl_outer, factor * (rho_i + rho_j))` in Å.
The default cap is 1.4 Å. The screening function, switching function, learned coefficients, radial shifts
and the chemical radii used for initialization are unchanged. C–O cuts off at 1.0771 Å at the defaults.
Changing the table changes the physical energy and forces. Rebuild residuals, fit element reference
energies on training structures only and recompute the residual force normalization before training.
Do not change the table on a fitted potential or resume an incompatible checkpoint.

## Frozen table

The authoritative sequence contains effective radii for Z = 1 through 118 in units of 0.0001 Å.
The SHA-256 of the comma-joined decimal integers with no spaces or newline is
`efc7e4f2fb90982d4a00fcbd45b0939b9f48f19e389f3bee58927c9c0808349b`.
Start with 0.80 times [Pyykkö and Atsumi single-bond radii](https://doi.org/10.1002/chem.200800987).
For relative radii x = rho / p minimize the sum of squared differences from 0.80 under
0 < x <= 0.80 and a cutoff at most 97% of each of 176 selected short reference distances.
The active constraints are Be–O, B–O, N–N and C–C in acetylene.
After rounding down, the five changed radii are 0.7970, 0.6748, 0.5832, 0.5323 and 0.4939 Å
for Be, B, C, N and O. Both 0.80 and the margin are engineering choices.
This guard applies to the reference set. It is not a universal equilibrium-distance bound.

## Model file

The original ZBL header ends with the typewise flag and the multiplier. The V1 suffix is

```
zbl_radius_table = sl-zbl-radii-v1
zbl_atomic_numbers_v2 = {6, 8}
zbl_effective_radii = {5.832000000000000e-01, 4.939000000000000e-01}
```

The two lists follow model species order. Readers must validate the version, number of species,
atomic numbers and effective radii with an absolute tolerance of 1e-12 Å.
Legacy files retain `zbl_atomic_numbers` alone and use the stored factor with the original 94-element
table in typewise mode. A V1 file deliberately omits this legacy key so a pre-V1 reader cannot
silently evaluate it with different radii. Unknown and mixed table formats must fail.
