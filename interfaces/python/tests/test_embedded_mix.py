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
    calc = calculator(model, "embedded")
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


def test_native_warp_fallback(model, tmp_path):
    original = model.read_text()
    token = "radial_basis_type = RBChebyshev_sss\n"
    assert original.count(token) == 1
    path = tmp_path / "asymmetric.sus2"
    path.write_text(original.replace(token, "radial_basis_type = RBChebyshev_sss_asym\n"))
    native, auto = calculator(path, "native"), calculator(path, "auto")
    assert auto.metadata["backend"] == native.metadata["backend"] == "superlinear-cpp-in-process"
    assert auto.metadata["backend_fallback_reason"]
    with pytest.raises((ValueError, RuntimeError)):
        calculator(path, "embedded")
    check_efs(evaluate(auto, geometry()), evaluate(native, geometry()))


def test_default_blas_dispatch_and_bounded_fallbacks(model, monkeypatch):
    for key in ("SUS2_SL_EFFECT_BATCH_BLAS", "SUS2_SL_STEP_RADIAL_CACHE",
                "SUS2_SL_STEP_RADIAL_CACHE_MB"):
        monkeypatch.delenv(key, raising=False)
    atoms = geometry().repeat((2, 2, 2))
    reference = evaluate(calculator(model, "native"), atoms)
    automatic = calculator(model, "auto")
    check_efs(evaluate(automatic, atoms), reference)
    assert automatic.metadata["batch_blas_active"]

    monkeypatch.setenv("SUS2_SL_STEP_RADIAL_CACHE_MB", "0")
    limited = calculator(model, "auto")
    check_efs(evaluate(limited, atoms), reference)
    assert not limited.metadata["batch_blas_active"]

    table = calculator(model, "embedded-table")
    result = evaluate(table, atoms)
    for key in ("energy", "forces", "virial", "stress"):
        np.testing.assert_allclose(result[key], reference[key], atol=2e-6, rtol=1e-7)
    assert table.metadata["radial_table_stats"]["blocks"] > 0
