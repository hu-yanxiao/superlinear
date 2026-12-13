"""Exercise the 1.24 CPU fast paths against the independent local derivative tape.

Build two_cutoff_seed_model.cpp, directional_pair_training.cpp and optionally
directional_regularized_fit.cpp against the same development objects as
mlp-sus2. Use --all-limits for all legal ordered limits at each supported l_max.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

FRAME = """BEGIN_CFG
 Size
 6
 AtomData: id type cartes_x cartes_y cartes_z fx fy fz
 1 0 0 0 0 .1 -.03 .01
 2 1 1.51 0 0 -.2 .01 .04
 3 0 0 1.43 0 .04 -.1 -.03
 4 1 0 0 1.63 .01 .01 .02
 5 0 1.32 1.32 1.23 -.01 .01 -.04
 6 1 -0.9 1.5 -2.18 .02 -.04 .01
 Energy
 -2.17
 PlusStress: xx yy zz yz xz xy
 .02 -.03 .01 .005 -.08 .001
END_CFG
"""
CELL = """ Supercell
  3.9 .21 .32
  .18 3.87 .14
  .15 0 3.92
"""


def execute(*argv):
    result = subprocess.run(list(map(str, argv)), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{argv}\n{result.stdout[-1800:]}")
    return result.stdout


def caps(all_limits):
    for lm in range(1, 5):
        for j in range(lm + 1):
            for h in range(1, lm + 1):
                for lam in range(lm + 1):
                    if j + lam == 0:
                        continue
                    if all_limits or (j, h, lam) in {
                        (lm, lm, lm), (0, lm, 1), (lm, 1, 0), (1, lm, lm), (lm, 1, lm)
                    }:
                        yield lm, (j, h, lam)


def run(args, root):
    cfg = root / "axes.cfg"
    periodic = root / "skew.cfg"
    cfg.write_text(FRAME)
    periodic.write_text(FRAME.replace(" AtomData", CELL + " AtomData"))
    maximum = [0., 0.]
    regularized = [0., 0., 0.]
    cases = list(caps(args.all_limits))
    if args.all_limits:
        assert len(cases) == 160
    shapes = [(2, 1, 1, 3), (3, 2, 4, 5), (5, 3, 2, 6), (3, 4, 5, 4), (5, 5, 3, 7)]
    tests = [(lm, cap, shapes[i % len(shapes)]) for i, (lm, cap) in enumerate(cases)]
    tests += [(4, (4, 3, 4), sz) for sz in [(7, 6, 3, 5), (9, 3, 7, 8), (2, 7, 9, 4)]]
    if args.wide:
        tests += [
            (4, (2, 3, 4), (50, 4, 3, 8)),
            (4, (4, 4, 4), (4, 25, 5, 6)),
            (4, (4, 2, 0), (7, 3, 64, 5)),
            (4, (0, 4, 4), (13, 7, 6, 16)),
        ]
    bases = ["RBChebyshev_sss", "RBChebyshev_sss_asym", "RBLaguerre_log1p"]
    for i, (lmax, cap, (k, rank, outer, n)) in enumerate(tests):
        raw, model = root / f"first-{i}.sus2", root / f"seeded-{i}.sus2"
        flags = []
        if i % 3 != 0:
            flags.append("--angular-cutoff=3.1")
        if i % 4 in (1, 2):
            flags.append("--two-layer-gate-decoupled-scaling")
        if i % 7 == 0:
            flags.append("--radial-cutoff-type=polynomial")
        if i % 2:
            flags.append("--effect-gate-projection=tanh-gate")
        if i % 5 in (2, 3):
            flags.append("--readout-mode=species")
        if i % 8 in (3, 5) and rank < 10:
            flags.append("--two-layer-gate-factor-pruning=q-total")
        if rank >= 10 or outer >= 10:
            flags.append("--sh-factor-pruning=same-k")
        execute(args.binary, "init-sh", raw, "--species-count=2", "--two-layer-gate",
                f"--l-max={lmax}", f"--k-max={k}", f"--outer-k-rank={outer}",
                f"--two-layer-gate-k-rank={rank}", "--body-order=3", "--two-layer-gate-body-order=3",
                "--directional-limits=" + ",".join(map(str, cap)), "--directional-channels=cross",
                "--scaling=0.075", "--cutoff=4.4", "--scaling-map=" + ("LK" if i % 4 < 2 else "K"),
                "--radial-basis-type=" + bases[(i // 2) % len(bases)], f"--radial-basis-size={n}", *flags)
        execute(args.seed, raw, model)
        frame = periodic if i % 10 == 1 else cfg
        result = execute(args.probe, model, frame)
        errors = [float(x) for x in re.findall(r"max_scaled=([0-9eE.+-]+)", result)]
        assert len(errors) == 2, result
        maximum = [max(a, b) for a, b in zip(maximum, errors)]
        if args.regularized_probe:
            check = execute(args.regularized_probe, model, frame)
            errors = [float(x) for x in re.findall(r"max_scaled=([0-9eE.+-]+)", check)]
            assert len(errors) == 3, check
            regularized = [max(a, b) for a, b in zip(regularized, errors)]
            result += check
        if args.verbose:
            print(lmax, cap, (k, rank, outer, n), result.strip(), flush=True)
    print(f"ordered_caps={len(cases)} models={len(tests)} "
          f"gradient_max_scaled={maximum[0]:.6g} prediction_max_scaled={maximum[1]:.6g}")
    if args.regularized_probe:
        print(f"gate_max_scaled={regularized[0]:.6g} smooth_max_scaled={regularized[1]:.6g} "
              f"fit_max_scaled={regularized[2]:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("binary", "seed", "probe"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--all-limits", action="store_true")
    parser.add_argument("--regularized-probe", type=Path, help="path to directional_regularized_fit")
    parser.add_argument("--wide", action="store_true", help="also test K=50, Rg=25, O=64, and N=16 separately")
    parser.add_argument("--verbose", action="store_true")
    with tempfile.TemporaryDirectory() as directory:
        run(parser.parse_args(), Path(directory))
