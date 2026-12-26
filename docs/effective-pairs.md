# Effective pair energies

Use effective pairs to inspect which neighbors contribute to each site's
energy at the **current geometry**. The same bond length can have different
energies in different environments. A pair value depends on the choice of
partition and cannot be differentiated in isolation to get a pair force.

## Energy accounting

At fixed geometry, write each primitive moment as a sum of directed rows
`x[i,b] = sum_e x[i,e,b]`. Evaluate the gates, adaptive radial coefficients,
transport and normalization on the complete neighborhood. Project the
scalar readouts back to coefficients `a[i,b]` of these rows. Each site
contributes `u[i,e] = sum_b a[i,b] x[i,e,b]` to edge `e`. This is a
value decomposition. A force adjoint would count a product once per factor.

For an image pair `e = (i,j,s)` and its reverse `e' = (j,i,-s)`, the output
satisfies

```text
from_i[e]      = u[i,e]
from_j[e]      = u[j,e']
ep_energy[e]   = from_i[e] + from_j[e]
pair_energy[e] = ep_energy[e] + zbl_energy[e]
energy         = sum(one_body) + sum(pair_energy) = sum(site_energies)
```

`one_body` includes the serialized site offset, the constant from the
element scale and any explicit inner-head constant with its actual scale.
In the shared parametrization the first two terms together are the
effective reference energy c. Do not add a second copy of c. Each endpoint
receives its own directed share plus half the ZBL energy. For a self-image
both shares accrue to the same atom.

* SH contractions use the historical q0 leg. Product operands are stored
  in graph order, so the projection recovers the tensor labels independent
  of magnetic order. Tied equivalent legs share the contribution. Cartesian
  products split by the degree of their two subtrees.
* The radial response and direction-dependent gate of the source atom are
  already inside the directed edge. A directly read inner scalar or joint
  term is projected once through its own graph. A gate used only as a
  modulator has no separate energy.
* RMS and Gram factors are evaluated at the actual site. WBN assigns half
  of a bilinear increment to each of its two input legs. A trilinear
  increment assigns one third to each leg. WBN-Cross keeps the two lanes
  separate until the projection. SO(2) transport is part of the edge row.
* The native evaluator checks each site against the scalar readout before
  adding repulsion. It never normalizes by a moment or the total energy and
  never redistributes an unmatched residual. A mismatch raises an error.
* Fixed and type-dependent ZBL cutoffs follow the saved potential, including
  the legacy and v1 tables. If the ZBL cutoff exceeds the learned cutoff,
  extra nonzero repulsion-only pairs have zero learned contributions.
  Their presence cannot change the coordination graph.

This applies to the existing native model formats including Static, Effect
(radial, pure-W and mix-basis), Adaptive (full, shared-n and shared-o),
directional gates, asymmetric and two-cutoff bases, tensor messages, joint
and species readouts, and D4A1 updates. The usual model compatibility rules
still apply. No conversion of trained models is needed.

## Geometry and units

Indices and species types start at zero. Types follow the model's species
order. Each row represents one pair of opposite directed edges. For
`i < j`, distinct images of the same atoms have separate rows. For
`i == j`, the first nonzero component of `shift` is positive. The zero
self-edge is excluded. Use `(i,j,sx,sy,sz)` as the key within a frame.
Row order can depend on neighbor-list construction.

```text
displacement = position[j] + shift @ cell - position[i]
distance     = norm(displacement)
```

Lattice vectors are rows of the cell. Nonperiodic axes have shift zero.
There is no minimum-image collapse. Distances and energies have the units
of the input model, normally Å and eV.

## Command line

```sh
mlp-sus2 calc-eij model.sus2 frames.cfg analysis.eij --extended
```

Each frame starts with a summary, an atom header, one commented line per
atom, then the header for the 16 numeric columns. The frame counter starts
at zero.

```text
# frame F atoms N pairs M energy E zbl Z
# atom index type one_body site_energy
# atom i t c_i E_i
# i j type_i type_j sx sy sz dx dy dz distance from_i from_j ep_energy zbl_energy pair_energy
```

Use a separate output file. With MPI only rank zero reads and writes this
ordered analysis stream. Omitting `--extended` preserves the legacy four
columns `min_type max_type distance ep_energy`. The legacy stream contains
only the learned interaction at the learned cutoff, with two separate
directed incidences per periodic self-image pair. It omits the atom
offsets and ZBL. Use the extended format to reconstruct the full energy.

## C++ API

```cpp
#include "dev_src/mtpr.h"

MLMTPR model("model.sus2");
EffectivePairs ep = model.CalcEffectivePairs(cfg);
double total = 0.;
for (double c : ep.one_body) total += c;
for (const auto& pair : ep.pairs) total += pair.total();
```

`ep.energy` is the direct readout including enabled ZBL. `ep.zbl_energy`
is the total repulsion. Each `EffectivePair` contains `i`, `j`, `shift`,
`displacement`, `distance`, `from_i`, `from_j` and `zbl`. Use `learned()`
for the sum of directed contributions and `total()` for the complete pair.
The returned vectors own their data. The call preserves input energies,
forces and stresses.

To reuse an existing full **native-order** list at `model.CutOff()`, call
`model.CalcEffectivePairs(cfg, neighbors, include_zbl)`. The explicit boolean
selects repulsion independently of the evaluator flag. Keep the list in
sync with the geometry. A half list or an independently reordered list
is unsuitable. Use a separate model instance for each concurrent worker.

## Python API

PySuperlinear 0.3.2 and later expose the same partition. Use the matching
Python release for the bindings.

```python
import numpy as np
from pysuperlinear import SuperlinearCalculator

calc = SuperlinearCalculator("model.sus2", species=["H", "O"])
ep = calc.get_effective_pairs(atoms)
np.testing.assert_allclose(ep["one_body"].sum() + ep["pair_energy"].sum(),
                           ep["energy"], rtol=1e-10, atol=1e-9)
site = ep["one_body"].copy()
for end in ("i", "j"):
    np.add.at(site, ep[end], ep["from_" + end] + 0.5 * ep["zbl_energy"])
np.testing.assert_allclose(site, ep["site_energies"], rtol=1e-10, atol=1e-9)
```

`calc.model.effective_pairs(numbers, positions, cell, pbc)` also accepts
NumPy arrays. `energy` is a scalar, `one_body` and `site_energies` have
shape `(N,)`, and `shift` and `displacement` have shape `(M,3)`. Remaining
fields match the CLI pair columns and have shape `(M,)`. In Python
`zbl_energy` is per pair. Even an isolated atom returns a valid site
energy and empty pair arrays.

Analysis always uses the analytic model. The explicit `embedded-table`
MD backend can show a small interpolation difference in its ASE energy.
Use `ep["energy"]` or an analytic calculator for the equality check. The
analysis leaves ASE's cached results intact.

## Computational cost

The algorithm projects the scalar graph once per site and contracts each
directed primitive row once. This avoids replaying all graph products
for each neighbor. Extra edge rows are buffered for one center at a time.
Ordinary reverse edges use a single linear scan. Periodic self-images use
a local translation map. The Python call reuses the neighbor cache and
requires no temporary files.

For eligible directional Effect mix-basis shapes a small matrix multiply
per angular shell reuses radial basis values across output channels. The
panel and its projected values have a 2 MiB admission limit. Other shapes
use the direct sum. Set `SUS2_SL_CROSS_BATCH=0` for reference comparisons.
This changes floating-point summation order only.
