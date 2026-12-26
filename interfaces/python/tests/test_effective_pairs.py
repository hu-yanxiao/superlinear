"""Image-resolved partitions of native, embedded and site-update energies."""
from io import StringIO
import subprocess

import numpy as np
import pytest
from ase import Atoms
from ase.neighborlist import neighbor_list
from pysuperlinear import SuperlinearCalculator

from test_current_modes import CLI, current_model, helper, run
from test_effect_updates import MODES, example, generated
from test_embedded_mix import calculator, evaluate, geometry, model
from test_zbl_md import attach, zbl_header


def close(a, b):
    np.testing.assert_allclose(a, b, atol=3e-10, rtol=3e-10)


def keys(i, j, shifts):
    return [(int(a), int(b), *map(int, s)) for a, b, s in zip(i, j, shifts)]


def partition(calc, atoms, *, reference=None, cutoff=None):
    result = calc.get_effective_pairs(atoms)
    i, j, s = result["i"], result["j"], result["shift"]
    assert i.shape == j.shape == (len(i),) and s.shape == (len(i), 3)
    assert all(t.dtype.kind == "i" for t in (i, j, s))
    assert result["displacement"].shape == (len(i), 3)
    for a in ("from_i", "from_j", "ep_energy", "zbl_energy", "pair_energy", "distance"):
        assert result[a].shape == i.shape and result[a].dtype == np.float64
    for a in ("one_body", "site_energies"):
        assert result[a].shape == (len(atoms),)
    ids = np.asarray([calc.species.index(x) for x in atoms.get_chemical_symbols()])
    np.testing.assert_array_equal(result["type_i"], ids[i])
    np.testing.assert_array_equal(result["type_j"], ids[j])
    out = keys(i, j, s)
    assert len(set(out)) == len(i)
    if cutoff is None:
        cutoff = calc.metadata["radial_cutoff"]
    direct = keys(*neighbor_list("ijS", atoms, cutoff))
    selected = {v for v in direct if v[0] < v[1] or (v[0] == v[1] and v[2:] > (0, 0, 0))}
    assert set(out) == selected
    dr = atoms.positions[j] + s @ atoms.cell.array - atoms.positions[i]
    close(dr, result["displacement"])
    close(np.linalg.norm(dr, axis=1), result["distance"])
    close(result["from_i"] + result["from_j"], result["ep_energy"])
    close(result["ep_energy"] + result["zbl_energy"], result["pair_energy"])
    site = result["one_body"].copy()
    for t in ("i", "j"):
        np.add.at(site, result[t], result["from_" + t] + .5 * result["zbl_energy"])
    close(site, result["site_energies"])
    close(site.sum(), result["energy"])
    close(result["one_body"].sum() + result["pair_energy"].sum(), result["energy"])
    if reference is None:
        reference = evaluate(calc, atoms)["energy"]
    close(result["energy"], reference)
    return result


def directed_rows(result, mapping):
    values = {}
    for i, j, s, a, b in zip(*(result[k] for k in ("i", "j", "shift", "from_i", "from_j"))):
        values[(mapping[i], mapping[j], *s)] = a
        values[(mapping[j], mapping[i], *-s)] = b
    return values


def check_symmetry(calc, atoms):
    perm = np.arange(len(atoms))[::-1]
    original = partition(calc, atoms)
    ref = directed_rows(original, np.arange(len(atoms)))
    q, _ = np.linalg.qr(np.random.default_rng(821).normal(size=(3, 3)))
    b = atoms[perm]
    b.positions[:] = b.positions @ q + [.46, .71, -.09]
    b.cell = b.cell.array @ q
    alt = partition(calc, b)
    after = directed_rows(alt, perm)
    assert ref.keys() == after.keys()
    close(list(ref.values()), [after[k] for k in ref])
    close(alt["site_energies"], original["site_energies"][perm])
    return original


def test_per_site_and_cli(current_model):
    qa, path, atoms, mode, folder = current_model
    r = check_symmetry(atoms.calc, atoms)
    # Direct readout of the raw descriptors, separately for every atom.
    ids = np.array([0, 1, 0])
    text = path.read_text()
    q = int(qa.assignment(text, "alpha_scalar_moments"))
    phi = atoms.calc.get_descriptors(atoms)
    ref = qa.reconstruct(text, [row[None, :] for row in phi],
                         [dict(types=[t]) for t in ids], q, phi.shape[1]-q, mode[1])
    close(r["one_body"], (qa.numbers(text, "shift_coeffs") +
                          qa.numbers(text, "species_coeffs"))[ids])
    close(r["site_energies"], ref)
    cfg, dest = folder / "two.cfg", folder / "pairs.txt"
    cfg.write_text(qa.cfg_text(qa.fixture()))
    run("calc-eij", path, cfg, dest, "--extended")
    blocks = dest.read_text().split("# frame ")[1:]
    assert len(blocks) == 2 and blocks[1].startswith("1 ")
    lines = blocks[0].splitlines()
    close(float(lines[0].split()[6]), r["energy"])
    close([[float(x) for x in l.split()[4:]] for l in lines[2:5]],
          np.column_stack([r["one_body"], r["site_energies"]]))
    native = np.loadtxt(StringIO("\n".join(lines[1:])), ndmin=2)
    python = np.column_stack([r[k] for k in ("i", "j", "type_i", "type_j", "shift",
                              "displacement", "distance", "from_i", "from_j",
                              "ep_energy", "zbl_energy", "pair_energy")])
    def sorted_rows(x):
        return x[np.lexsort(x[:, (6, 5, 4, 1, 0)].T)]
    close(sorted_rows(native), sorted_rows(python))


@pytest.mark.parametrize("backend", ["auto", "embedded-table", "native"])
def test_images_and_cache(model, backend):
    calc = calculator(model, backend)
    assert calc.metadata["effective_pair_backend"] == "native-analytic"
    with pytest.raises(ValueError):
        calc.get_effective_pairs()
    a = geometry()
    a.calc = calc
    frozen = a.get_forces()
    original = calc.get_effective_pairs()
    assert np.any(original["i"] == original["j"])
    # Analytic EP is independent of the interpolation selected for MD.
    native = calculator(model, "native")
    for pbc in ((1, 1, 1), (0, 1, 1), (0, 0, 1), (1, 0, 1), (0, 0, 0)):
        b = a.copy()
        b.pbc = pbc
        for delta in (0., .03):
            b.positions[0] += delta
            b.cell[2, 1] += delta
            partition(calc, b, reference=evaluate(native, b)["energy"])
    solo = Atoms("H", positions=[[1, 2, 3]])
    empty = partition(calc, solo, reference=evaluate(native, solo)["energy"])
    assert len(empty["distance"]) == 0
    close(empty["one_body"], empty["site_energies"])
    raw = calc.model.effective_pairs(a.numbers, a.positions, a.cell.array, a.pbc)
    for key in original:
        close(raw[key], original[key])
    raw["pair_energy"][:] = np.nan
    close(calc.get_effective_pairs()["pair_energy"], original["pair_energy"])
    np.testing.assert_array_equal(frozen, a.get_forces())
    assert calc.calls == 1
    with pytest.raises(ValueError):
        calc.get_effective_pairs(Atoms("Si"))
    with pytest.raises((ValueError, RuntimeError)):
        calc.get_effective_pairs(Atoms("HO", positions=np.zeros((2, 3))))
    close(calc.get_effective_pairs()["energy"], original["energy"])


@pytest.mark.parametrize("mode", MODES)
def test_site_update(tmp_path, mode):
    path, _ = example(tmp_path, mode)
    check_symmetry(calculator(path, "auto"), geometry())


@pytest.mark.skipif(not CLI, reason="set PYSUPERLINEAR_TEST_BINARY")
@pytest.mark.parametrize("mode", [*MODES, "wbncross", "wbncross_plain"])
def test_live_update_weights(tmp_path, mode):
    path = generated(tmp_path, mode, 3, 8, 3, 4)
    r = check_symmetry(calculator(path, "embedded"), geometry())
    assert np.max(np.abs(r["from_i"] - r["from_j"])) > 1.e-12


@pytest.mark.parametrize("source", ["effect-mix/linear-lk.sus2",
                                    "two_cutoff/fixtures_v2/adaptive_full.mtp"])
@pytest.mark.parametrize("table,energy", [("sl-zbl-radii-v1", .238382533566751),
                                          ("legacy", 2.24144959399530),
                                          ("fixed", 11.5743139333442)])
def test_separate_repulsion(tmp_path, source, table, energy):
    path = attach(tmp_path, source, zbl_header(table))
    calc = SuperlinearCalculator(path, ["C", "O"])
    b = Atoms("CO", positions=[[17.75, 3, 3], [.75, 3, 3]], cell=[18]*3, pbc=True)
    r = partition(calc, b)
    close(r["zbl_energy"], [energy])
    np.testing.assert_array_equal(r["shift"], [[1, 0, 0]])
    # A self-image has two incidences on the same site, with one ZBL pair.
    cell = Atoms("C", positions=[[0, 0, 0]], cell=[1., 13., 14.], pbc=[1, 0, 0])
    mono = partition(calc, cell)
    dimer = partition(calc, Atoms("CC", positions=[[0, 0, 0], [1, 0, 0]]))
    close(mono["zbl_energy"].sum(), dimer["zbl_energy"].sum())


def test_repulsion_beyond_model(tmp_path):
    header = zbl_header("fixed").replace("zbl_outer = 1.4", "zbl_outer = 8.5")
    path = attach(tmp_path, "effect-mix/linear-lk.sus2", header)
    calc = SuperlinearCalculator(path, ["C", "O"])
    r0 = calc.metadata["radial_cutoff"]
    assert r0 < 8.5
    a = Atoms("CO", positions=[[0, 0, 0], [(r0+8.5)/2, 0, 0]])
    r = partition(calc, a, cutoff=8.5)
    assert r["zbl_energy"][0] > 0
    close(r["ep_energy"], [0.])


@pytest.mark.skipif(not CLI, reason="set PYSUPERLINEAR_TEST_BINARY")
@pytest.mark.parametrize("mode", ["wbncross", "wbnz", "sowbn"])
def test_radial_panel_odd_channels(tmp_path, monkeypatch, mode):
    path = generated(tmp_path, mode, 3, 7, 3, 7)
    calc = calculator(path, "native")
    atoms = geometry()
    monkeypatch.setenv("SUS2_SL_CROSS_BATCH", "0")
    ref = partition(calc, atoms)
    monkeypatch.setenv("SUS2_SL_CROSS_BATCH", "1")
    alt = check_symmetry(calc, atoms)
    for key in ref:
        close(alt[key], ref[key])


@pytest.mark.skipif(not CLI, reason="set PYSUPERLINEAR_TEST_BINARY")
def test_cli_protects_input_and_model(tmp_path):
    qa = helper()
    input_cfg = tmp_path / "frames.cfg"
    input_cfg.write_text(qa.cfg_text(qa.fixture()))
    path = generated(tmp_path, "wbn_plain", 2, 4, 2, 3)
    for i, target in enumerate((input_cfg, path)):
        frozen = target.read_bytes()
        alias = tmp_path / ("alias-%d" % i)
        alias.symlink_to(target)
        result = subprocess.run([CLI, "calc-eij", path, input_cfg, alias, "--extended"],
                                capture_output=True, text=True, timeout=60)
        assert result.returncode != 0
        assert "separate output" in result.stderr + result.stdout
        assert target.read_bytes() == frozen


@pytest.mark.skipif(not CLI, reason="set PYSUPERLINEAR_TEST_BINARY")
@pytest.mark.parametrize("kind", ["effect", "adaptive"])
def test_inner_constant_stays_one_body(tmp_path, kind):
    qa = helper()
    adaptive = kind == "adaptive"
    flags = qa.topology(kind, "shared", adaptive, adaptive)
    top, path = tmp_path / "top.sus2", tmp_path / "model.sus2"
    run("init-sh", top, *flags, "--inner-readout")
    run("roundtrip-model-dev", top, path)
    text = qa.populated(path.read_text(), "shared", adaptive, adaptive)
    key = "two_layer_gate_readout_coeffs"
    weights = np.linspace(.37, -.2, len(qa.numbers(text, key)))
    text = qa.put_numbers(text, key, weights)
    text = qa.put_numbers(text, "species_coeffs", [0., 1.4])
    path.write_text(text)
    calc = calculator(path, "native")
    atom = Atoms("O")
    isolated = partition(calc, atom)
    close(isolated["energy"], .43 + 1.4 * (1. + weights[0]))
    r = check_symmetry(calc, geometry())
    close(r["one_body"], [-.27, isolated["energy"], -.27])
    close(r["from_i"][r["type_i"] == 0], 0.)
    close(r["from_j"][r["type_j"] == 0], 0.)
