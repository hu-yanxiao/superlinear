#!/usr/bin/env python3
"""Check image pairs, site accounting and the historical q0 convention."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from descriptors_species_readout_check import (
    cfg_text, fixture, numbers, populated, predictions, put_numbers, topology,
)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=5e-10, atol=5e-10)


def extended(path, frames, energies):
    lines = iter(path.read_text().splitlines())
    learned = []
    for index, (frame, expected) in enumerate(zip(frames, energies)):
        n = len(frame["types"])
        header = next(lines).split()
        assert header[:6] == ["#", "frame", str(index), "atoms", str(n), "pairs"]
        assert header[7::2] == ["energy", "zbl"]
        count = int(header[6])
        close(float(header[8]), expected)
        assert next(lines) == "# atom index type one_body site_energy"
        site = np.zeros(n)
        one = np.zeros(n)
        for i in range(n):
            fields = next(lines).split()
            assert fields[:4] == ["#", "atom", str(i), str(frame["types"][i])]
            one[i], site[i] = map(float, fields[4:])
        assert next(lines).endswith("distance from_i from_j ep_energy zbl_energy pair_energy")
        rows = np.array([next(lines).split() for _ in range(count)], dtype=float)
        assert rows.shape == (count, 16) and np.isfinite(rows).all()
        ids = rows[:, :7].astype(np.int64)
        np.testing.assert_array_equal(ids, rows[:, :7])
        i, j, a, b = ids[:, :4].T
        shifts = ids[:, 4:7]
        assert np.all((0 <= i) & (i <= j) & (j < n))
        assert all(tuple(v) > (0, 0, 0) for v in shifts[i == j])
        assert len(set(map(tuple, ids))) == count
        np.testing.assert_array_equal(a, frame["types"][i])
        np.testing.assert_array_equal(b, frame["types"][j])
        dr = frame["positions"][j] + shifts @ frame["cell"] - frame["positions"][i]
        close(rows[:, 7:10], dr)
        close(rows[:, 10], np.linalg.norm(dr, axis=1))
        close(rows[:, 11] + rows[:, 12], rows[:, 13])
        close(rows[:, 13] + rows[:, 14], rows[:, 15])
        close(rows[:, 14].sum(), float(header[10]))
        close(one.sum() + rows[:, 15].sum(), expected)
        recovered = one.copy()
        np.add.at(recovered, i, rows[:, 11] + 0.5 * rows[:, 14])
        np.add.at(recovered, j, rows[:, 12] + 0.5 * rows[:, 14])
        close(recovered, site)
        close(site.sum(), expected)
        learned.extend(rows[:, 13])
    assert next(lines, None) is None
    return learned


def check_models(directory, cli, reference):
    def run(binary, *args, oracle=False):
        env = os.environ.copy()
        if oracle:
            env["SUS2_SH_CALC_EIJ_FAST"] = "0"
        subprocess.run([binary, *args], check=True, cwd=directory, env=env,
                       stdout=subprocess.DEVNULL, timeout=180)

    frames = fixture()
    for frame in frames:
        frame["positions"] = np.vstack([frame["positions"], [
            [1.2, 2.45, 3.18], [3.1, 4.6, 4.2], [3.67, 2.03, 3.1]]])
        frame["types"] = np.r_[frame["types"], [0, 1, 1]]
    (directory / "frame.cfg").write_text(cfg_text(frames))
    cases = [(model, compressed, order, mode, False)
             for model in ("static", "effect") for compressed in (False, True)
             for order, mode in [(3, "q-total"), (4, "q-total"), (5, "q-total"),
                                 (6, "q-total"), (6, "same-k")]]
    cases.append(("effect", False, 4, "q-total", True))
    max_error = 0.
    for model, compressed, order, mode, inner in cases:
        flags = topology(model, "shared", False, False)
        replace = ("--l-max", "--body-l-max", "--body-order", "--sh-factor-pruning",
                   "--outer-k-rank", "--two-layer-gate-k-rank", "--two-layer-gate-factor-pruning")
        flags = [f for f in flags if not f.startswith(replace)]
        flags += ["--l-max=2", f"--body-order={order}", f"--sh-factor-pruning={mode}"]
        if model == "effect":
            flags.append(f"--two-layer-gate-factor-pruning={mode}")
        if compressed:
            flags.append("--outer-k-rank=2")
        if inner:
            flags.append("--two-layer-gate-readout")
        run(cli, "init-sh", "top.sus2", *flags)
        run(cli, "roundtrip-model-dev", "top.sus2", "start.sus2")
        text = populated((directory / "start.sus2").read_text(), "shared", False, False)
        rng = np.random.default_rng(48)
        params = ["moment_coeffs"]
        if inner:
            params.append("two_layer_gate_readout_coeffs")
        for key in params:
            text = put_numbers(text, key, rng.normal(size=numbers(text, key).shape))
        (directory / "active.sus2").write_text(text)
        args = ["active.sus2", "frame.cfg"]
        run(cli, "calc-efs", *args, "ref.cfg", "--no-loss")
        energies = predictions(directory / "ref.cfg", frames)
        run(cli, "calc-eij", *args, "pairs", "--extended")
        values = extended(directory / "pairs", frames, energies)
        run(cli, "calc-eij", *args, "new.4")
        current = np.loadtxt(directory / "new.4", ndmin=2)
        assert np.std(current[:, 3]) > 1e-8
        # There are no self-images in these frames.
        close(current[:, 3], values)
        if reference:
            run(reference, "calc-eij", *args, "old.4", oracle=True)
            old = np.loadtxt(directory / "old.4", ndmin=2)
            close(old, current)
            max_error = max(max_error, float(np.max(np.abs(old - current))))
    print("Effective pair layouts checked", len(cases))
    if reference:
        print("Maximum absolute difference from historical rows", max_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        check_models(Path(work), args.binary.resolve(),
                     args.reference.resolve() if args.reference else None)
