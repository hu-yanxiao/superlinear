# Site-local WBN without a directional edge block

Use `--effect-lab=wbn` in `init-sh` for an Effect mix-basis model. Leave directional limits unset for a plain site update. To extend an existing 1.12.0 or 1.24.0 potential, add `--init-params=same --effect-lab=wbn` to `train`. Only the new site weights start at zero. Further training of the resulting potential can infer the mode from its header. The option does not remove a directional block from an existing potential.

The extension of 1.12.0 is `D4A1.wbn_plain`, with one row of `sl_attention_weights` after `two_layer_gate_radial_mixing_coeffs` and no directional fields. The extension of 1.24.0 is the existing `D4A1.wbn`. The site update acts on completed outer moments before their scalar contractions. The original node gate and true radial distances remain in place. Use a reader that supports the saved header. See the [training release](../../TRAINERS.md) for the complete mode table.
