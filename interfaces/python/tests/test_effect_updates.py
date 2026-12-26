"""Nonzero Effect updates. No trained weights or CLI required for direct tests."""
from pathlib import Path
import re
import numpy as np
import pytest
from pysuperlinear import SuperlinearCalculator

from test_embedded_mix import calculator, check_derivatives, check_efs, evaluate, geometry, paired_model
from test_current_modes import CLI, helper, read_prediction, run
from test_zbl_md import test_zbl_added_once as _check_zbl

MODES = ("wbn_plain", "wbn", "twoway", "sopair", "sowbn", "wbnz", "wbnzx")
FIXTURES = Path(__file__).resolve().parents[2] / "lammps/tests/fixtures/effect-mix"


@pytest.mark.parametrize("mode", MODES)
def test_update_keeps_zbl_separate(tmp_path, mode):
    path, _ = example(tmp_path, mode)
    _check_zbl(path, "auto", tmp_path)


def test_cache_is_per_calculator(tmp_path, monkeypatch):
    path, _ = example(tmp_path, "sowbn")
    monkeypatch.setenv("SUS2_SL_STEP_RADIAL_CACHE_MB", "9")
    models = [SuperlinearCalculator(path, ["H", "O"], backend="embedded",
                                   radial_cache_mb=mb) for mb in (None, 0, np.int64(12))]
    assert [c.metadata["radial_cache_mb"] for c in models] == [9, 0, 12]
    ref = evaluate(models[0], geometry())
    for c in reversed(models):
        check_efs(c.calculate_with_descriptors(geometry()), ref)
    for value in (-1, True, 0.5, 2**60, "128"):
        with pytest.raises(ValueError, match="radial_cache_mb"):
            SuperlinearCalculator(path, ["H", "O"], radial_cache_mb=value)


def sizes(mode, L, g, o):
    # Count paths independently of C++ to catch a misordered block or a lost
    # triangular row. The third leg of WBNZ(X) is the unnormalized Z.
    turn = pair = third = 0
    if mode in {"twoway", "sopair", "sowbn"}:
        last = 1 if mode == "twoway" else L
        turn = sum(2*g*o*(L-m+1)**2 for m in range(1, last+1))
    if mode.startswith("wbn") or mode == "sowbn":
        for j in range(L+1):
            for h in range(j+1):
                for _ in range(j-h, min(L, j+h)+1, 2):
                    pair += o * (o*(o+1)//2 if h == j else o*o)
    if mode in {"wbnz", "wbnzx"}:
        for j in range(min(L, 2)+1):
            for h in range(L+1):
                for _ in range(abs(j-h), min(L, j+h)+1, 2):
                    third += o if mode == "wbnz" else o*o
    return turn, pair, third


def example(folder, mode, name="linear-lk", *, zero=False):
    source = FIXTURES / (name + ".sus2")
    L, g, o = (2, 2, 3) if name == "linear-lk" else (1, 2, 2)
    if not mode.endswith("_plain"):
        source, *_ = paired_model(source, folder, (1, L, L))
    text = source.read_text()
    count = sum(sizes(mode, L, g, o))
    weights = np.zeros(count) if zero else np.random.default_rng(329).normal(0, .18, count)
    pos = text.index("\nspecies_coeffs")
    row = "\nsl_attention_weights = {" + ", ".join(map(str, weights)) + "}"
    path = folder / (mode + ("-zero" if zero else "") + ".sus2")
    path.write_text(re.sub(r"(?m)^version = .+$", "version = D4A1." + mode, text[:pos] + row + text[pos:]))
    return path, source


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", ["linear-lk", "tanh-k"])
def test_effect_update(tmp_path, mode, name):
    path, _ = example(tmp_path, mode, name)
    calc, ref = calculator(path, "auto"), calculator(path, "native")
    md = calc.metadata
    assert md["backend"] == "superlinear-embedded-in-process"
    assert md["descriptor_backend"] == "embedded"
    assert md["site_mode"] == mode.split("_")[0]
    assert md["site_only_wbn"] == (mode == "wbn_plain")
    assert md["model_version"] == "D4A1." + mode
    assert md["outer_graph_channels"] == md["outer_rank"]
    expected = sizes(mode, md["L"], md["gate_rank"], md["outer_rank"])
    assert (md["transport_weight_count"], md["wbn_weight_count"], md["trilinear_weight_count"]) == expected
    assert md["attention_weight_count"] == sum(expected)
    assert md["so2_m_max"] == (1 if mode == "twoway" else md["L"] if expected[0] else 0)
    a = geometry()
    frozen = calc.get_descriptors(a)
    for b in (a, a.repeat((2, 1, 1)), a[[2, 0, 1]]):
        check_efs(evaluate(calc, b), evaluate(ref, b))
        np.testing.assert_allclose(calc.get_descriptors(b), ref.get_descriptors(b), atol=2e-10, rtol=2e-10)
    np.testing.assert_allclose(frozen, calc.get_descriptors(a), atol=2e-10, rtol=2e-10)
    check_derivatives(calc)


@pytest.mark.parametrize("mode", MODES)
def test_zero_update_returns_base_model(tmp_path, mode):
    path, base = example(tmp_path, mode, zero=True)
    zero, old = calculator(path, "embedded"), calculator(base, "embedded")
    a = geometry()
    check_efs(evaluate(zero, a), evaluate(old, a))
    np.testing.assert_allclose(zero.get_descriptors(a), old.get_descriptors(a), atol=2e-10, rtol=2e-10)
    live, _ = example(tmp_path, mode)
    active = calculator(live, "embedded")
    assert np.max(abs(active.get_descriptors(a)-zero.get_descriptors(a))) > 1e-12


@pytest.mark.parametrize("backend", ["auto", "native", "embedded"])
@pytest.mark.parametrize("damage", ["missing", "short", "long", "extra", "wrong-version", "nan"])
def test_reject_corrupt_update(tmp_path, backend, damage):
    path, _ = example(tmp_path, "sowbn")
    t = path.read_text()
    row = next(line for line in t.splitlines() if line.startswith("sl_attention_weights"))
    broken = {
        "missing": "", "short": row.rsplit(",", 1)[0] + "}", "long": row[:-1] + ", 0.}",
        "extra": row + "\n" + row, "wrong-version": row,
        "nan": row.split("{")[0] + "{nan," + row.split(",", 1)[1],
    }
    t = t.replace(row, broken[damage])
    if damage == "wrong-version":
        t = t.replace("D4A1.sowbn", "1.24.0")
    path.write_text(t)
    with pytest.raises((ValueError, RuntimeError)):
        calculator(path, backend)


@pytest.mark.parametrize("mode", (*MODES, "original"))
@pytest.mark.parametrize("backend", ["embedded", "native", "embedded-table"])
def test_combined_returns_independent_rows(tmp_path, mode, backend):
    model = (FIXTURES / "linear-lk.sus2") if mode == "original" else example(tmp_path, mode)[0]
    calc = calculator(model, backend)
    a = geometry()
    a.calc = calc
    a.get_forces()
    count = calc.calls
    b = a.repeat((3, 2, 1))
    combo = calc.calculate_with_descriptors(b)
    assert calc.metadata["single_pass_descriptors"] == (backend == "embedded")
    assert combo["descriptors"].flags.owndata
    rows = calc.get_descriptors(b)
    check_efs(combo, evaluate(calc, b))
    np.testing.assert_allclose(combo["descriptors"], rows, atol=2e-10, rtol=2e-10)
    a.get_forces()
    assert calc.calls == count
    combo["descriptors"].fill(0.)
    np.testing.assert_allclose(calc.calculate_with_descriptors(b)["descriptors"], rows,
                               atol=2e-10, rtol=2e-10)


def generated(tmp_path, mode, L, k, g, o):
    """A real exported graph. Include split cutoffs and independent G/O."""
    top, saved = tmp_path/"top.sus2", tmp_path/"test.sus2"
    tag = mode.split("_")[0]
    flags = ["--elements=H,O", f"--l-max={L}", f"--k-max={k}", "--cutoff=5.1",
             "--angular-cutoff=3.7", "--min-dist=1", "--scaling-map=K",
             "--scaling-init=element-radii", "--radial-basis-size=5", "--scaling=0.07",
             "--radial-basis-type=RBChebyshev_sss_asym", "--readout-mode=species",
             "--two-layer-gate", "--two-layer-gate-mode=mu-scalar-full",
             "--two-layer-gate-radial-mode=shared-radial", f"--two-layer-gate-k-rank={g}",
             "--two-layer-gate-body-order=3", "--two-layer-gate-factor-pruning=q-total",
             "--effect-radial-layout=mix-basis", f"--outer-k-rank={o}", "--body-order=4",
             "--sh-factor-pruning=same-k", "--effect-lab=" + tag]
    if not mode.endswith("_plain"):
        flags += ["--directional-limits=2,2,2", "--directional-channels=cross"]
    run("init-sh", top, *flags)
    run("roundtrip-model-dev", top, saved)
    text = saved.read_text()
    rng = np.random.default_rng(715)
    def nonzero(match):
        values = rng.normal(0, .067, len(match[2].split(",")))
        return match[1] + "{" + ", ".join(map(str, values)) + "}"
    text = re.sub(r"(?m)^((?:directional_gate_weights|sl_attention_weights|moment_coeffs) = )\{([^}]+)\}", nonzero, text)
    saved.write_text(text)
    return saved


@pytest.mark.skipif(not CLI, reason="set PYSUPERLINEAR_TEST_BINARY to the matching CLI")
@pytest.mark.parametrize("mode", [*MODES, "wbncross", "wbncross_plain"])
def test_exported_graph_against_cli(tmp_path, monkeypatch, mode):
    # The experimental WBN-Cross graph requires a CLI that exports its paired
    # lanes. Do not reinterpret a same-channel file by changing its header.
    path = generated(tmp_path, mode, 3, 8, 3, 4)
    atoms = geometry()
    cfg, pred, raw = tmp_path/"in.cfg", tmp_path/"out.cfg", tmp_path/"desc.txt"
    cfg.write_text(helper().cfg_text([dict(cell=atoms.cell.array, positions=atoms.positions, types=[0, 1, 0])]))
    run("calc-efs", path, cfg, pred, "--no-loss")
    run("calc-descriptors", path, cfg, raw)
    saved = np.loadtxt(raw, ndmin=2)[:, 1:]
    energy, forces, virial = read_prediction(pred)
    assert np.max(abs(forces)) > 1e-12 and np.max(abs(saved)) > 1e-12
    for mb in ("0", "128"):
        monkeypatch.setenv("SUS2_SL_STEP_RADIAL_CACHE_MB", mb)
        calc = calculator(path, "embedded")
        md = calc.metadata
        assert md["model_version"] == "D4A1." + mode
        assert md["outer_graph_channels"] == 4*(2 if mode.startswith("wbncross") else 1)
        result = calc.calculate_with_descriptors(atoms)
        for key, ref in (("energy", energy), ("forces", forces),
                         ("stress", -virial/atoms.get_volume()), ("descriptors", saved)):
            np.testing.assert_allclose(result[key], ref, atol=2e-9, rtol=2e-9)
        np.testing.assert_allclose(calc.get_descriptors(atoms), saved, atol=2e-9, rtol=2e-9)
        check_derivatives(calc)

        # Eight SIMD lanes plus an unpadded tail, with a periodic cell
        # containing multiple images. Replication preserves each scalar row.
        large = atoms.repeat((3, 1, 1))
        result = calc.calculate_with_descriptors(large)
        np.testing.assert_allclose(result["energy"], 3*energy, rtol=3e-9, atol=3e-9)
        np.testing.assert_allclose(result["forces"], np.tile(forces, (3, 1)), rtol=3e-9, atol=3e-9)
        np.testing.assert_allclose(result["descriptors"], np.tile(saved, (3, 1)), rtol=3e-9, atol=3e-9)
        np.testing.assert_allclose(result["descriptors"], calc.get_descriptors(large), rtol=3e-9, atol=3e-9)


@pytest.mark.skipif(not CLI, reason="needs the D4A1 exporter")
@pytest.mark.parametrize("mode", ["twoway", "sopair", "sowbn"])
def test_wide_so2_packed_and_unpacked(tmp_path, monkeypatch, mode):
    # L exceeds the directional cutoff. Both radial shells are live, and the
    # angular transport acts on the entire outer basis, not just on ranks 1,2.
    path = generated(tmp_path, mode, 4, 8, 3, 16)
    a = geometry()
    native = calculator(path, "native")
    ref = native.calculate_with_descriptors(a)
    for packed in (False, True):
        monkeypatch.setenv("SUS2_SL_CROSS_BATCH", str(int(packed)))
        monkeypatch.setenv("SUS2_SL_STEP_RADIAL_CACHE_MB", "128")
        calc = calculator(path, "embedded")
        result = calc.calculate_with_descriptors(a)
        assert calc.metadata["cross_batch_active"] == packed
        check_efs(result, ref)
        np.testing.assert_allclose(result["descriptors"], ref["descriptors"], atol=2e-10, rtol=2e-10)
        check_derivatives(calc)

        # A generic orthogonal change of basis and an inversion check both
        # signed azimuthal components, including force and stress pullbacks.
        rot, _ = np.linalg.qr(np.random.default_rng(9226).normal(size=(3, 3)))
        for sign in (1., -1.):
            q = sign * rot
            b = a.repeat((3, 1, 1))[[2, 1, 0, 5, 4, 3, 8, 7, 6]]
            b.set_cell(b.cell.array @ q, scale_atoms=True)
            actual = calc.calculate_with_descriptors(b)
            expected = {"energy": 3*ref["energy"], "virial": 3*q.T @ ref["virial"] @ q,
                        "forces": np.tile(ref["forces"][::-1] @ q, (3, 1)),
                        "descriptors": np.tile(ref["descriptors"][::-1], (3, 1))}
            for key, value in expected.items():
                np.testing.assert_allclose(actual[key], value, atol=3e-9, rtol=3e-9, err_msg=key)


@pytest.mark.skipif(not CLI, reason="needs the D4A1 exporter")
@pytest.mark.parametrize("mode", ["sowbn", "wbncross"])
def test_inverse_images_across_tiles(tmp_path, monkeypatch, mode):
    path = generated(tmp_path, mode, 3, 8, 3, 8)
    a = geometry().repeat((3, 3, 2))
    rng = np.random.default_rng(695)
    a = a[rng.permutation(len(a))]
    a.positions += rng.uniform(-.02, .02, size=a.positions.shape)
    ref = calculator(path, "native")
    full = evaluate(ref, a)
    descriptors = calculator(path, "embedded").get_descriptors(a)
    for simd in ("1", "0"):
        monkeypatch.setenv("SUS2_SL_CROSS_SIMD", simd)
        calc = SuperlinearCalculator(path, ["H", "O"], backend="embedded", radial_cache_mb=1)
        # Force partial tiles. Use the same calculator after a large shrink
        # and a change of periodicity so stale reverse indices are observable.
        for b in (a, geometry(), a[:5], a):
            if len(b) == 5:
                b.pbc = False
            combo = calc.calculate_with_descriptors(b)
            check_efs(combo, full if b is a else evaluate(ref, b))
            if b is a:
                np.testing.assert_allclose(combo["descriptors"], descriptors, rtol=2e-10, atol=2e-10)


@pytest.mark.skipif(not CLI, reason="needs the WBN-Cross exporter")
def test_cross_rejects_wrong_readout_order(tmp_path):
    path = generated(tmp_path, "wbncross_plain", 2, 4, 2, 3)
    text = path.read_text()
    match = re.search(r"(?m)^alpha_moment_mapping = \{([^}]+)\}", text)
    rows = match[1].split(",")
    rows[0], rows[-1] = rows[-1], rows[0]
    # Same length, legal indices. The readout now silently mixes groups
    # unless import validates the layout independently of scalar count.
    path.write_text(text[:match.start(1)] + ",".join(rows) + text[match.end(1):])
    for backend in ("native", "embedded", "auto"):
        with pytest.raises((ValueError, RuntimeError), match="(?i)WBN.CROSS|group.major"):
            calculator(path, backend)
