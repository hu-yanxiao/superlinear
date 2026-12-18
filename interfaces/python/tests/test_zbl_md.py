"""C–O at 1 Å isolates the analytic increment from learned predictions."""
from pathlib import Path
import numpy as np
import pytest
from ase import Atoms
from pysuperlinear import SuperlinearCalculator

FIXTURES = Path(__file__).resolve().parents[2] / "lammps/tests/fixtures"
MODELS = [
    ("two_cutoff/fixtures_v2/" + kind + ".mtp", backend)
    for kind in ("static", "effect", "adaptive_full", "adaptive_shared-n")
    for backend in ("native", "embedded", "auto")
] + [("effect-mix/linear-lk.sus2", b)
     for b in ("native", "embedded", "embedded-table", "auto")]


def zbl_header(table):
    fixed = table == "fixed"
    v1 = table == "sl-zbl-radii-v1"
    lines = [
        "zbl_enabled = true",
        "zbl_inner = " + ("0.7" if fixed else "0"),
        "zbl_outer = 1.4",
        "zbl_typewise_cutoff_enabled = " + ("false" if fixed else "true"),
        "zbl_typewise_cutoff_factor = " + ("1" if v1 else "0.7"),
    ]
    if v1:
        lines.extend(["zbl_radius_table = sl-zbl-radii-v1",
                      "zbl_atomic_numbers_v2 = {6, 8}",
                      "zbl_effective_radii = {0.5832, 0.4939}"])
    else:
        lines.append("zbl_atomic_numbers = {6, 8}")
    return "\n".join(lines) + "\n"


def attach(tmp_path, source, header):
    anchor = "species_count = 2\n"
    raw = (FIXTURES / source).read_text()
    assert raw.count(anchor) == 1 and "zbl_" not in raw
    path = tmp_path / "co.mtp"
    path.write_text(raw.replace(anchor, anchor + header))
    return path


def evaluate(path, backend, expected):
    calc = SuperlinearCalculator(path, ["C", "O"], backend=backend)
    assert calc.metadata["zbl_radius_table"] == expected
    # Use a boundary-crossing bond and repeat at the switch and beyond.
    atoms = Atoms("CO", cell=(18, 18, 18), pbc=True, calculator=calc)
    results = []
    for distance in (1.0, 1.15, 1.0):
        atoms.positions[:] = [[17.75, 4, 4], [distance - 0.25, 4, 4]]
        results.append(np.r_[atoms.get_potential_energy(), atoms.get_forces().ravel(),
                             -atoms.get_volume() * atoms.get_stress()])
    return np.asarray(results)


@pytest.mark.parametrize("source, backend", MODELS)
def test_zbl_added_once(source, backend, tmp_path):
    base = evaluate(FIXTURES / source, backend, "off")
    # Reference increments from the independent analytic PT pair potential.
    for table, energy, force, far in [
        ("sl-zbl-radii-v1", 0.238382533566751, 6.98039042733314, 0.),
        ("legacy", 2.24144959399530, 22.6563022976741, 5.6677631705192),
        ("fixed", 11.5743139333442, 81.3724221034481, 33.6910564917039),
    ]:
        path = attach(tmp_path, source, zbl_header(table))
        delta = evaluate(path, backend, table) - base
        target = [energy, -force, 0, 0, force, 0, 0, force, 0, 0, 0, 0, 0]
        for i in (0, 2):
            np.testing.assert_allclose(delta[i], target, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(delta[1, [1, 4, 7]], [-far, far, 1.15 * far], atol=1e-9)
        if not far:
            np.testing.assert_allclose(delta[1], 0., atol=1e-10)


@pytest.mark.parametrize("backend", ["auto", "native", "embedded", "embedded-table"])
def test_zbl_mismatch_must_not_fall_back(backend, tmp_path):
    valid = zbl_header("sl-zbl-radii-v1")
    for header, symbols in [(valid.replace("0.5832", "0.5382"), ["C", "O"]),
                            (valid + "zbl_atomic_numbers = {6,8}\n", ["C", "O"]),
                            (valid, ["O", "C"])]:
        path = attach(tmp_path, "effect-mix/linear-lk.sus2", header)
        with pytest.raises((RuntimeError, ValueError), match="(?i)zbl"):
            SuperlinearCalculator(path, symbols, backend=backend)
