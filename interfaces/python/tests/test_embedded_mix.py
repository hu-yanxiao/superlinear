"""ASE embedded Effect mix parity on the tracked LAMMPS QA models."""
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from pysuperlinear import SuperlinearCalculator


@pytest.fixture(params=["tanh-k", "linear-lk"])
def model(request):
    fixtures = Path(__file__).resolve().parents[2] / "lammps/tests/fixtures/effect-mix"
    return fixtures / (request.param + ".sus2")


def calculator(model, backend):
    return SuperlinearCalculator(model, species=["H", "O"], backend=backend)


def evaluate(calc, atoms):
    return calc.model.calculate(atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc)


def check_efs(result, reference):
    for key in ("energy", "forces", "virial", "stress"):
        np.testing.assert_allclose(result[key], reference[key], atol=2e-10, rtol=2e-10,
                                   err_msg=key)


def geometry():
    # Cell shorter than the radial cutoff includes self-images and several
    # distinct images of the same neighbor. Start an atom close to a boundary.
    return Atoms("HOH", scaled_positions=[[.98, .16, .24], [.34, .27, .37], [.51, .72, .68]],
                 cell=[[3.7, .2, 0], [.12, 4.2, .23], [.3, 0, 4.1]], pbc=True)


def test_npt_trajectory(model):
    calc, native = calculator(model, "auto"), calculator(model, "native")
    assert calc.metadata["backend"] == "superlinear-embedded-in-process"
    is_single = model.stem == "tanh-k"
    assert calc.metadata["scaling_map"] == ("K" if is_single else "LK")
    assert (calc.metadata["angular_cutoff"] == calc.metadata["radial_cutoff"]) == is_single
    atoms = geometry()
    original_cell = atoms.cell.array.copy()
    scaled = atoms.get_scaled_positions()
    for t in range(150):
        deformation = np.eye(3)
        deformation[0, 0] += .07 * np.sin(.07*t)
        deformation[1, 2] = .09 * np.sin(.09*t)
        atoms.set_cell(original_cell @ deformation)
        moved = scaled.copy()
        moved[0, 0] += .006*t
        moved[1, 2] += .035*np.sin(.13*t)
        atoms.set_scaled_positions(moved)
        atoms.wrap()
        if t == 37:
            atoms.numbers[:2] = [8, 1]
        if t == 71:
            atoms.pbc = [True, False, True]
        if t == 79:
            atoms.pbc = True
        check_efs(evaluate(calc, atoms), evaluate(native, atoms))
    atoms.calc = calc
    atoms.get_potential_energy()
    count = calc.calls
    for _ in range(3):
        atoms.get_forces()
        atoms.get_stress()
        atoms.get_potential_energy()
    assert calc.calls == count


def test_energy_derivatives(model):
    check_derivatives(calculator(model, "embedded"))


def check_derivatives(calc):
    atoms = geometry()
    initial = evaluate(calc, atoms)
    h = 1e-5

    def difference(plus, minus):
        return (evaluate(calc, plus)["energy"] - evaluate(calc, minus)["energy"]) / (2*h)

    for i in range(len(atoms)):
        for a in range(3):
            plus, minus = atoms.copy(), atoms.copy()
            plus.positions[i, a] += h
            minus.positions[i, a] -= h
            np.testing.assert_allclose(-difference(plus, minus), initial["forces"][i, a],
                                       atol=2e-6, rtol=2e-4)
    for k, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
        strain = np.zeros((3, 3))
        strain[a, b] = strain[b, a] = h if a == b else .5*h
        plus, minus = atoms.copy(), atoms.copy()
        plus.set_cell(atoms.cell @ (np.eye(3)+strain), scale_atoms=True)
        minus.set_cell(atoms.cell @ (np.eye(3)-strain), scale_atoms=True)
        np.testing.assert_allclose(difference(plus, minus)/atoms.get_volume(),
                                   initial["stress"][k], atol=2e-7, rtol=2e-4)


def test_asymmetric_warp_embedded_parity(model, tmp_path):
    original = model.read_text()
    token = "radial_basis_type = RBChebyshev_sss\n"
    assert original.count(token) == 1
    path = tmp_path / "asymmetric.sus2"
    path.write_text(original.replace(token, "radial_basis_type = RBChebyshev_sss_asym\n"))
    native, auto = calculator(path, "native"), calculator(path, "auto")
    assert native.metadata["backend"] == "superlinear-cpp-in-process"
    assert auto.metadata["backend"] == "superlinear-embedded-in-process"
    assert not auto.metadata.get("backend_fallback_reason")
    reference = evaluate(native, geometry())
    for calc in (auto, calculator(path, "embedded")):
        check_efs(evaluate(calc, geometry()), reference)
    table = evaluate(calculator(path, "embedded-table"), geometry())
    for key in ("energy", "forces", "virial", "stress"):
        np.testing.assert_allclose(table[key], reference[key], atol=2e-6, rtol=1e-7)


def test_default_blas_dispatch_and_bounded_fallbacks(model, monkeypatch):
    for key in ("SUS2_SL_CPU_FAST", "SUS2_SL_EFFECT_BATCH_BLAS", "SUS2_SL_STEP_RADIAL_CACHE",
                "SUS2_SL_STEP_RADIAL_CACHE_MB"):
        monkeypatch.delenv(key, raising=False)
    atoms = geometry().repeat((2, 2, 2))
    reference = evaluate(calculator(model, "native"), atoms)
    automatic = calculator(model, "auto")
    check_efs(evaluate(automatic, atoms), reference)
    # Linear mix now uses the blocked CPU kernel. The tanh projection
    # still takes the batched route. Verify both automatic choices and
    # exercise the BLAS implementation independently of that policy.
    assert automatic.metadata["blocked_kernel"] == (model.stem == "linear-lk")
    assert automatic.metadata["batch_blas_active"] == (model.stem == "tanh-k")

    monkeypatch.setenv("SUS2_SL_CPU_FAST", "0")
    blas = calculator(model, "auto")
    check_efs(evaluate(blas, atoms), reference)
    assert not blas.metadata["blocked_kernel"] and blas.metadata["batch_blas_active"]

    monkeypatch.setenv("SUS2_SL_STEP_RADIAL_CACHE_MB", "0")
    limited = calculator(model, "auto")
    check_efs(evaluate(limited, atoms), reference)
    assert not limited.metadata["batch_blas_active"]

    monkeypatch.delenv("SUS2_SL_CPU_FAST")
    table = calculator(model, "embedded-table")
    result = evaluate(table, atoms)
    for key in ("energy", "forces", "virial", "stress"):
        np.testing.assert_allclose(result[key], reference[key], atol=2e-6, rtol=1e-7)
    assert table.metadata["radial_table_stats"]["blocks"] > 0


@pytest.fixture(params=["linear-lk", "tanh-k", "full", "shared-o", "shared-n"])
def directional_pair(request, tmp_path, transverse, azimuth, cross, joint):
    """Populate a small nonzero directional block on the tracked mixed graphs."""
    projection = request.param
    adaptive = projection in ("full", "shared-o", "shared-n")
    fixture = "linear-lk" if adaptive else projection
    fixtures = Path(__file__).resolve().parents[2] / "lammps/tests/fixtures/effect-mix"
    lines = (fixtures / (fixture + ".sus2")).read_text().splitlines()
    fields = dict(line.strip().split(" = ", 1) for line in lines if " = " in line)
    L, K = int(fields["sh_l_max"]) + 1, int(fields["sh_k_max"])
    G, O = int(fields["two_layer_gate_k_rank"]), int(fields["outer_k_rank"])
    N, Q = int(fields["radial_basis_size"]), len(fields["two_layer_gate_scalar_indices"].split(","))
    J = L - 1
    rng = np.random.default_rng(771)

    def weights(n):
        return "{" + ", ".join(f"{x:.17g}" for x in rng.normal(0, 0.3, n)) + "}"

    def after(name, values):
        idx = next(i for i, line in enumerate(lines) if line.startswith(name + " = "))
        lines[idx + 1:idx + 1] = values

    rows = L * K
    if adaptive:
        # Keep the exact inner and outer primitives. Only the scalar gate
        # parameterization changes, including the location of the activation.
        rank = 2 if projection == "shared-n" else 1
        lanes = rank if projection == "shared-n" else N
        rows = L * (1 if projection == "shared-o" else O) * lanes
        n_amp = L * O * K * N * rank * int(fields["species_count"])
        lines = [line for line in lines if not line.startswith("two_layer_gate_additive_")]
        lines[1] = "version = 1.13.0"
        for key, value in (("outer_radial_mode", "adaptive-mix-basis"),
                           ("two_layer_gate_weight_count", "0"), ("two_layer_gate_weights", "{}")):
            idx = next(i for i, line in enumerate(lines) if line.startswith(key + " = "))
            lines[idx] = f"{key} = {value}"
        after("two_layer_gate_type_coeffs", [f"two_layer_gate_scalar_count = {Q}"])
        after("readout_mode", [
            f"adaptive_radial_projection = {projection}",
            "adaptive_radial_amplitude_mode = species",
            f"adaptive_radial_shared_n_rank = {rank}",
            "adaptive_radial_activation = tanh",
            "tensor_message_lmax = 0",
            "joint_readout_enabled = false",
        ])
        after("two_layer_gate_radial_mixing_coeffs", [
            f"adaptive_radial_amplitude_count = {n_amp}",
            f"adaptive_radial_amplitudes = {weights(n_amp)}",
            f"adaptive_radial_weight_count = {rows * Q}",
            f"adaptive_radial_weights = {weights(rows * Q)}",
        ])
    base = tmp_path / "base.sus2"
    base.write_text("\n".join(lines) + "\n")
    lines[1] = "version = " + ("1.15.0" if adaptive else "1.14.0")
    if transverse:
        lines[1] = "version = " + ("1.17.0" if adaptive else "1.16.0")
    if azimuth:
        lines[1] = "version = " + ("1.19.0" if adaptive else "1.18.0")
    blocks = J+J*(J+1)//2 if azimuth else J*(2 if transverse else 1)
    if cross:
        lines[1] = "version = " + ("1.21.0" if adaptive else "1.20.0")
        blocks += J*(J-1)*(J+1)//6
    if joint:
        lines[1] = "version = " + ("1.23.0" if adaptive else "1.22.0")
        blocks += J*(J+1)//2
    count = rows * G * blocks
    after("two_layer_gate_radial_mixing_coeffs", [
        f"directional_gate_l_max = {J}",
        f"directional_gate_weight_count = {count}",
        f"directional_gate_weights = {weights(count)}",
    ])
    path = tmp_path / "directional.sus2"
    path.write_text("\n".join(lines) + "\n")
    return base, path, J


@pytest.mark.parametrize("asymmetric", [False, True])
@pytest.mark.parametrize("transverse,azimuth,cross,joint", [
    (False, False, False, False), (True, False, False, False), (True, True, False, False),
    (True, True, True, False), (True, True, True, True),
])
def test_directional_mix(directional_pair, asymmetric, transverse, azimuth, cross, joint):
    base, model, J = directional_pair
    if asymmetric:
        for path in (model, base):
            path.write_text(path.read_text().replace(
                "radial_basis_type = RBChebyshev_sss\n", "radial_basis_type = RBChebyshev_sss_asym\n"))

    calc = calculator(model, "auto")
    assert calc.metadata["directional_gate_l_max"] == J
    assert calc.metadata["directional_gate_transverse"] is transverse
    assert calc.metadata["directional_gate_azimuth"] is azimuth
    assert calc.metadata["directional_gate_cross"] is cross
    assert calc.metadata["directional_gate_joint"] is joint
    assert calc.metadata["backend"] == "superlinear-embedded-in-process"
    old = calculator(base, "native" if asymmetric else "embedded")
    dimer = Atoms("HO", positions=[[1, 2, 1], [2, 1, 3.1]], cell=30 * np.eye(3), pbc=True)
    check_efs(evaluate(calc, dimer), evaluate(old, dimer))
    atoms = geometry()
    initial = evaluate(calc, atoms)
    check_efs(initial, evaluate(calculator(model, "native"), atoms))
    assert abs(initial["energy"] - evaluate(old, atoms)["energy"]) > 1e-8
    table = evaluate(calculator(model, "embedded-table"), atoms)
    for key in ("energy", "forces", "virial", "stress"):
        np.testing.assert_allclose(initial[key], table[key], atol=2e-6, rtol=1e-7)
    check_derivatives(calc)
