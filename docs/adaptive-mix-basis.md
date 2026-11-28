# Adaptive mix-basis

Model version 1.13.0 serializes the mixed inner and outer radial matrices and the Adaptive source response. All contractions over input channels and basis functions act at fixed angular order.

For an edge from source atom \(j\) to center \(i\), let \(b_{ij,lkn}(r)\) include the warped radial basis, the shell envelope and the fixed element factors for that input channel. The inner bank uses its own element factors and its optional independent warp. Its moment channels use \(\sum_{kn} C_{lrkn} b^{\mathrm{in}}_{ij,lkn}\). These moments and their contracted scalars provide the source environment used to evaluate \(h_j\).

The scalar outer radial response for a full gate is

\[
f_{ij,lo}=\sum_{kn}b_{ij,lkn}\,[W_{lokn}+a_{Z_j,lokn}h_{j,oln}].
\]

With shared amplitudes the source-species index of \(a\) is omitted. With `shared-o`, substitute \(h_{j,ln}\); the baseline and amplitudes may still distinguish \(o\). With `shared-n` of width \(d\), the response is \(\sum_{t=1}^{d}a_{Z_j,loknt}h_{j,olt}\). This notation gives mathematical indices; the model writer stores projection rows with \(l\) outermost. Only the fixed mixer and amplitude acquire an input \(k\) index. The gate projection, its activation and its derivative use the same number of components as in ordinary Adaptive.

## Training

Set `model.kind: coordination-adaptive`, `model.radial.layout: mix-basis` and `model.radial.warp_sharing: K` or `LK` in grouped native input. See [the runnable shared-o example](../examples/grouped-native-adaptive-mix-shared-o.yaml). Use the example's initialization command to generate a topology; use a trained parameter export for simulation.

In the PyTorch trainer, start from the ordinary Adaptive training command and add `--adaptive-radial-layout mix-basis`. The corresponding shape options are `--scaling-map K` or `LK` and `--adaptive-radial-projection full`, `shared-o` or `shared-n`. `--angular-cutoff` configures the shorter shell, and omitting it uses one cutoff. A saved parameterized model carries the layout into subsequent training and simulation.

## Simulation

Both LAMMPS pair styles retain a distance-only base curve and a distance-only curve per independent gate response in their contracted tables. Each evaluation multiplies those curves by the source gate, propagates the adjoint through that gate, and uses the derivative of the same interpolant for coordinate forces. A zero table budget exercises direct evaluation. The CPU and Kokkos interface guides describe the pair styles, table limits and command-line controls.

The GPUMD implementation accepts scalar Adaptive gates with full, shared-o and shared-n projections, shared or species-specific outer readout, shared or independent inner warps and one or two shell radii. For GPUMD, export a model with the optional inner-energy readout, tensor messages and joint readout turned off.

## Cross-engine checks

[The Kokkos oracle driver](../interfaces/lammps/tests/kokkos_adaptive_mix_oracle.py) creates nonuniform, two-species fixtures and compares energy, atomic force components and global virial with the PyTorch and native evaluators. The embedded harness exercises domain exchange and capped tables. [The CPU table check](../interfaces/lammps/tests/mix_basis_check.py) also accepts an external geometry and a list of parameterized models.
