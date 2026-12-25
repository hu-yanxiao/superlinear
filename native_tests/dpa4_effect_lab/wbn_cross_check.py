#!/usr/bin/env python3
"""Small native WBN-Cross activation, restart, column and derivative tests."""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
from wbn_cross_init import fields, initialize

HERE = Path(__file__).resolve().parent


def run(work, *cmd, reject=False):
    r = subprocess.run(cmd, cwd=work, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if (r.returncode != 0) != reject:
        raise RuntimeError((cmd, r.returncode, r.stdout[-2000:]))
    return r.stdout


def test(bin_dir, work, degree, rank, readout, directional, scaling, packed=False):
    work.mkdir(parents=True)
    exe = bin_dir / "mlp-sus2"
    cfg = work / "check.cfg"
    text = (HERE / "check.cfg").read_text()
    if readout == "species":
        text = re.sub(r"(?m)^ ([125]) 0 ", r" \1 1 ", text)
    cfg.write_text(text)
    opts = ["--elements=" + ("B" if readout == "shared" else "V,O"),
            "--scaling-init=element-radii", "--l-max=" + str(degree), "--k-max=2",
            "--cutoff=4", "--min-dist=1.3", "--scaling=0.05", "--scaling-map=" + scaling,
            "--radial-basis-size=5", "--radial-basis-type=RBChebyshev_sss_asym",
            "--effect-radial-layout=mix-basis", "--readout-mode=" + readout,
            "--two-layer-gate", "--two-layer-gate-mode=mu-scalar-full",
            "--two-layer-gate-radial-mode=shared-radial", "--two-layer-gate-k-rank=2",
            "--two-layer-gate-body-order=3", "--two-layer-gate-factor-pruning=q-total",
            "--outer-k-rank=" + str(rank), "--body-order=" + ("4" if packed else "3"), "--sh-factor-pruning=same-k"]
    if directional:
        opts.extend(["--directional-limits=" + directional, "--directional-channels=cross"])
    if scaling == "K":
        opts.append("--angular-cutoff=3.1")
    run(work, exe, "init-sh", "base.sus2", *opts)
    for mode in ("wbn", "wbncross"):
        source = work / (mode + ".sus2")
        initialize(exe, work / "base.sus2", source, mode)
        direct = work / (mode + "-direct.sus2")
        run(work, exe, "init-sh", direct, *opts, "--effect-lab=" + mode)
        assert fields(source.read_text().splitlines()) == fields(direct.read_text().splitlines())
    start = work / "wbncross.sus2"
    a = fields(start.read_text().splitlines())
    assert a["version"] == ("D4A1.wbncross" if directional else "D4A1.wbncross_plain")
    assert int(a["outer_k_rank1_basic_count"]) == 2*rank*(degree+1)**2
    if packed:
        products = int(a["sh_product_count"]) - int(a["outer_k_rank1_product_begin"])
        assert products >= 64*rank and products % rank == 0
    else:
        assert int(a["alpha_scalar_moments"]) == rank*(2+3*(degree+1))
    assert "outer_channel_block_size" not in a
    opts = ["--freeze-radial-shifts=true", "--skip-preinit", "--no-do-lin", "--optimizer=bfgs",
            "--optimizer-line-search=wolfe", "--optimizer-conv-tol=0",
            "--radial-parameterization=weight-norm", "--bfgs-coordinate-normalization=efs-head",
            "--curr-pot-name=current.sus2", "--best-pot-name=best.sus2", "--max-iter=2"]
    out = run(work, exe, "train", start, cfg, "--init-params=random", "--init-random-seed=11",
              "--trained-pot-name=trained.sus2", *opts)
    assert "WBN-Cross zero-weight warmup: seeded " in out
    trained = work / "trained.sus2"
    saved = trained.read_text()
    coeff = fields(saved.splitlines())["sl_attention_weights"]
    weights = list(map(float, coeff.strip("{}").split(",")))
    assert all(map(math.isfinite, weights)) and any(weights)
    result = run(work, bin_dir / "finite", trained, cfg)
    print(result.strip(), flush=True)
    if packed:
        print(run(work, bin_dir / "wbn_cross_packed", trained, cfg, "1", "2").strip(), flush=True)
    # All-zero site and directional weights may use the scalar linear-solve shortcut.
    z = re.sub(r"(?m)^((?:sl_attention_weights|directional_gate_weights) = )\{(.*)\}$",
               lambda m: m[1] + "{" + ", ".join(["0"] * (1+m[2].count(","))) + "}", saved)
    zero = work / "zero.sus2"
    zero.write_text(z)
    for pot in (zero, trained):
        for fixed in ("0", "1"):
            print(run(work, bin_dir / "columns", pot, cfg, fixed, "1", "1").strip(), flush=True)
    restart = run(work, exe, "train", trained, cfg, "--init-params=same",
                  "--trained-pot-name=resume.sus2", *opts)
    assert "WBN-Cross zero-weight warmup" not in restart
    if rank > 1:
        # Substitute another group's B for the first outer product's left input.
        p = int(a["outer_k_rank1_product_begin"])
        rows = a["sh_products"][1:-1].split("}, ")
        row = rows[p].lstrip("{").split(", ")
        row[0] = str(int(a["outer_k_rank1_basic_begin"]))
        rows[p] = "{" + ", ".join(row)
        bad = work / "bad.sus2"
        bad.write_text(start.read_text().replace(a["sh_products"], "{" + "}, ".join(rows) + "}"))
        refused = run(work, exe, "train", bad, cfg, "--init-params=random",
                      "--trained-pot-name=invalid.sus2", *opts, reject=True)
        assert "Grouped" in refused, refused[-500:]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bin", type=Path, help="directory containing mlp-sus2, finite and columns")
    cli.add_argument("out", type=Path, help="fresh scratch directory")
    cli.add_argument("--packed", action="store_true", help="run the optional two/four lane graph checks")
    args = cli.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if args.packed:
        os.environ["SUS2_SL_WBNCROSS_PACK"] = "1"
        for case in ((2, 2, "shared", "", "LK"), (3, 4, "species", "2,3,2", "K"),
                     (4, 3, "shared", "4", "LK")):
            test(args.bin.resolve(), args.out.resolve() / ("L%d" % case[0]), *case, packed=True)
        raise SystemExit(0)
    for case in ((1, 1, "shared", "", "K"), (2, 2, "shared", "2", "LK"),
                 (3, 3, "species", "2,3,2", "K"), (4, 2, "species", "", "LK")):
        test(args.bin.resolve(), args.out.resolve() / ("L%d" % case[0]), *case)
