"""Build seeded two-species models for the native and LAMMPS comparison tools.

Use an independently compiled init-sh and two_cutoff_seed_model. The frame has
periodic images, oblique axes, both directions of unlike pairs and distances
on both sides of the angular cutoff. Writes one model per named case.
"""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import run, PIPE, STDOUT
from tempfile import TemporaryDirectory
import math
import re
from directional_analytic_check import FRAME, CELL


def layouts():
    for i, flag in enumerate(("", "transverse", "azimuth", "cross", "joint")):
        for ad in (False, True):
            options = ["--directional-gate-l-max=2"]
            if flag:
                options += ["--directional-gate-" + flag]
            if ad:
                options += ["--superlinear-mode=radial-coefficient-gate"]
                if i in (0, 3):
                    options += ["--adaptive-radial-projection=shared-o",
                                "--adaptive-radial-amplitude-mode=species",
                                "--adaptive-radial-activation=tanh"]
                if i in (1, 4):
                    options += ["--adaptive-radial-projection=shared-n",
                                "--adaptive-radial-shared-n-rank=2"]
                if i == 2:
                    options += ["--two-layer-gate-decoupled-scaling"]
            elif i in (1, 3):
                options += ["--effect-gate-projection=tanh-gate", "--readout-mode=species"]
            yield f"format-1-{14+2*i+int(ad)}", (2+i % 3, 3, 3, 2, 4), options
    for name, limits, shape, extras in [
        ("limit-zero-j", "0,3,1", (3, 2, 3, 4, 5), []),
        ("limit-zero-lambda", "3,2,0", (4, 4, 3, 5, 7), ["--readout-mode=species"]),
        ("limit-asymmetric", "3,4,3", (4, 8, 4, 8, 8), ["--radial-basis-type=RBChebyshev_sss_asym"]),
        ("limit-decoupled", "1,3,4", (4, 7, 4, 9, 5), ["--two-layer-gate-decoupled-scaling"]),
        ("limit-polynomial", "2,2,2", (3, 3, 2, 3, 5), ["--radial-cutoff-type=polynomial"]),
        ("limit-tanh", "4,3,2", (4, 5, 3, 4, 6), ["--effect-gate-projection=tanh-gate"]),
        ("limit-wide-k", "1,1,1", (2, 23, 2, 4, 4), []),
        ("limit-wide-g", "2,2,2", (2, 3, 9, 2, 4), []),
        ("limit-wide-o", "1,1,1", (3, 5, 2, 16, 4), []),
    ]:
        yield name, shape, ["--directional-limits="+limits, "--directional-channels=cross", *extras]
    for name, extras in (("effect", []), ("adaptive", ["--superlinear-mode=radial-coefficient-gate"])):
        yield name+"-asymmetric", (4, 8, 4, 8, 8), [
            "--radial-basis-type=RBChebyshev_sss_asym", *extras]
    yield "l1-dense", (1, 2, 3, 5, 4), []


def legacy():
    common = ["--species-count=2", "--l-max=3", "--k-max=5", "--outer-k-rank=3",
              "--radial-basis-size=5", "--body-order=3", "--cutoff=4.4",
              "--scaling=0.12", "--scaling-map=K"]
    gate = ["--two-layer-gate", "--two-layer-gate-k-rank=3",
            "--two-layer-gate-body-order=3", "--two-layer-gate-radial-mode=shared-radial"]
    asym = ["--angular-cutoff=3.1", "--radial-basis-type=RBChebyshev_sss_asym"]
    adaptive = gate + ["--superlinear-mode=radial-coefficient-gate"]
    zbl = ["--zbl-elements=H,O", "--zbl-inner=1.0", "--zbl-outer=5.0"]
    for name, extra in [
        ("ad-full", [*adaptive, "--adaptive-radial-amplitude-mode=species"]),
        ("ad-shared", [*adaptive, "--adaptive-radial-projection=shared-n",
                       "--adaptive-radial-shared-n-rank=2", "--adaptive-radial-activation=tanh",
                       "--two-layer-gate-decoupled-scaling", *asym]),
        ("ad-tanh", [*adaptive, "--adaptive-radial-activation=tanh", "--readout-mode=species"]),
        ("static-asym", asym),
        ("effect-asym", gate + asym),
        ("pure", [*gate, "--superlinear-mode=pure-w-channelwise", "--two-layer-gate-radial-mixing=full"]),
        ("combo", [*gate, "--two-layer-gate-mode=mu-body-linear-combo", "--readout-mode=species"]),
        ("effect-readout", [*gate, "--inner-readout"]),
        ("zbl", [*zbl, "--zbl-typewise-cutoff-factor=.7", "--readout-mode=species"]),
        ("asym-mix-zbl", [*gate, *asym, "--effect-radial-layout=mix-basis", *zbl]),
    ]:
        yield name, common + extra


def grouped():
    # Scaling sharing never identifies two asymmetric coordinates or cutoffs.
    gate = ["--two-layer-gate", "--two-layer-gate-k-rank=3", "--two-layer-gate-body-order=3",
            "--two-layer-gate-radial-mode=shared-radial"]
    asym = ["--radial-basis-type=RBChebyshev_sss_asym"]
    split = ["--angular-cutoff=3.1"]
    for name, mapping, k, extra in [
        ("static-asym-pair", "pair", 5, asym),
        ("gate-asym-l", "L", 5, gate + asym),
        ("static-split-poly", "K", 5, split + ["--radial-cutoff-type=polynomial"]),
        ("gate-split", "K", 5, gate + split),
        ("gate-rational", "K", 5, gate + ["--radial-basis-type=RBChebyshev_sss_rational"]),
        ("gate-asym-decoupled", "LK", 5, gate + split + asym + ["--two-layer-gate-decoupled-scaling"]),
        ("static-wide-k", "K", 19, split + asym),
    ]:
        yield name, ["--species-count=2", "--l-max=3", f"--k-max={k}", "--outer-k-rank=3",
                     "--radial-basis-size=5", "--body-order=3", "--cutoff=4.4", "--scaling=0.12",
                     "--scaling-map="+mapping, *extra]


def cases(family):
    if family in ("all", "mix"):
        for i, (name, (lm, k, g, o, n), extra) in enumerate(layouts()):
            yield name, ["--species-count=2", "--two-layer-gate",
                         "--effect-radial-layout=mix-basis", f"--l-max={lm}", f"--k-max={k}",
                         f"--two-layer-gate-k-rank={g}", f"--outer-k-rank={o}",
                         f"--radial-basis-size={n}", "--body-order=3", "--two-layer-gate-body-order=3",
                         "--cutoff=4.4", "--angular-cutoff=3.1", "--scaling=0.12",
                         "--scaling-map="+("K" if i % 3 == 0 else "LK"), *extra]
    if family in ("all","wide"):
        asym=["--radial-basis-type=RBChebyshev_sss_asym"]
        adaptive=["--superlinear-mode=radial-coefficient-gate"]
        for name,lm,k,g,o,n,scaling,extras in [
            ("mix-k16-o16",3,16,4,16,8,"K",[]),
            ("mix-wide-g",4,4,24,3,4,"LK",[]),
            ("mix-wide-o",4,5,4,26,5,"LK",asym),
            ("mix-asym-k",3,7,3,3,10,"K",asym),
            ("mix-asym-lk",3,7,3,3,10,"LK",asym),
            ("mix-asym-independent",4,7,4,9,6,"LK",[*asym,"--two-layer-gate-decoupled-scaling"]),
            ("mix-asym-split",3,6,3,3,5,"K",[*asym,"--angular-cutoff=3.1"]),
            ("mix-panel-species",3,9,3,7,6,"LK",[*adaptive,"--adaptive-radial-amplitude-mode=species"]),
            ("mix-panel-shared",3,9,3,7,6,"K",[*adaptive,"--adaptive-radial-projection=shared-o"]),
            ("mix-panel-axis",3,5,3,6,5,"LK",[*adaptive,"--directional-gate-l-max=2"]),
        ]:
            yield name, ["--species-count=2","--two-layer-gate","--effect-radial-layout=mix-basis",
                         f"--l-max={lm}",f"--k-max={k}",f"--two-layer-gate-k-rank={g}",
                         f"--outer-k-rank={o}",f"--radial-basis-size={n}","--body-order=3",
                         "--two-layer-gate-body-order=3","--cutoff=4.4","--scaling=0.12",
                         "--scaling-map="+scaling,*extras]
    if family in ("all", "legacy"):
        yield from legacy()
    if family in ("all", "grouped"):
        yield from grouped()


def execute(args):
    command = list(map(str, args))
    r = run(command, stdout=PIPE, stderr=STDOUT, text=True)
    if r.returncode:
        raise RuntimeError(f"{' '.join(command)}\n{r.stdout[-1300:]}")


def main():
    p = ArgumentParser(description=__doc__)
    for field in ("binary", "seed", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--family", choices=["all", "mix", "legacy", "grouped","wide"], default="all")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/"layout.cfg").write_text(FRAME.replace(" AtomData", CELL+" AtomData"))
    with TemporaryDirectory() as tmp:
        for name, flags in cases(args.family):
            model = args.out/(name+".sus2")
            init = Path(tmp)/(name+".sus2")
            execute([args.binary, "init-sh", init, *flags])
            execute([args.seed, init, model])
            text = model.read_text()
            match = re.search(r"(?m)^directional_gate_weight_count = (\d+)", text)
            if match:
                weights = [math.sin(.17+.87*q) for q in range(int(match[1]))]
                text = re.sub(r"(?m)^directional_gate_weights = .*",
                              "directional_gate_weights = {"+", ".join(map(str, weights))+"}", text)
                model.write_text(text)
            print("READY", name, flush=True)


if __name__ == "__main__":
    main()
