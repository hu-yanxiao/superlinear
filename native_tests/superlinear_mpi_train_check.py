"""Run full short native fits for a reference and a candidate MPI executable.

Every --case takes a label, a potential and a labelled CFG. One frame is enough
to exercise idle ranks. Compare the first six optimizer trace columns and
serialized coefficients. Output is isolated in the work directory. Use
superlinear_cpu_compare.py for independent energy, force and virial checks.
"""
import argparse
import csv
import math
from pathlib import Path
import re
import subprocess
import time


def fit(exe, model, cfg, folder, ranks, optimizer, steps, initial_step):
    folder.mkdir(parents=True, exist_ok=False)
    log = folder / "run.log"
    args = ["mpirun", "-n", str(ranks), str(exe), "train", str(model), str(cfg),
            "--init-params=same", "--skip-preinit", "--optimizer="+optimizer,
            "--max-iter="+str(steps), "--energy-weight=1", "--force-weight=0.5",
            "--stress-weight=0.1",
            "--optimizer-trace-file=trace.csv", "--trained-pot-name=fit.sus2"]
    if optimizer == "lbfgs" and initial_step is not None:
        args.append(f"--lbfgs-initial-step={initial_step}")
    # Honor the production Adaptive training profile. Legacy seeds may
    # have a negative leading coefficient, so preserve the input coordinates.
    header=model.read_text()
    if "outer_radial_mode = adaptive-" not in header:
        args += ["--radial-smooth=0.001","--radial-smooth-grid=7"]
        if "outer_radial_mode = effect-mix-basis" not in header:
            args.append("--radial-parameterization=weight-norm")
    start = time.monotonic()
    with log.open("w") as stream:
        proc = subprocess.run(args, cwd=folder, stdout=stream, stderr=subprocess.STDOUT)
    seconds = time.monotonic()-start
    if proc.returncode:
        raise ValueError(f"{log}: {log.read_text(errors='replace')[-850:]}")
    with (folder / "trace.csv").open() as f:
        rows = list(csv.reader(f))[1:]
    if not rows or len(rows) < steps:
        raise ValueError(f"{log}: only {len(rows)} optimizer rows")
    if any(len(row) < 6 for row in rows):
        raise ValueError("incomplete optimizer trace")
    trace = [float(x) for row in rows for x in row[:6]]
    text = (folder / "fit.sus2").read_text()
    fields = re.findall(r"(?m)^(\w+)\s*=\s*\{([^{}]+)\}", text)
    values = {k: [float(x) for x in v.split(",") if x.strip()]
              for k, v in fields if "coeff" in k or "weight" in k or "amplitude" in k}
    # The per-channel radial inputs and type factors are written as
    # anonymous braced rows, outside the named lists above.
    section = re.search(r"(?ms)^\s*radial_coeffs\s*$([\s\S]*?)^alpha_moments_count\s*=", text)
    if not section or not values:
        raise ValueError("missing parameter block")
    values["radial_coeffs"] = [
        float(x) for row in re.findall(r"\{([^{}]+)\}", section.group(1))
        for x in row.split(",") if x.strip()]
    if not values["radial_coeffs"]:
        raise ValueError("empty per-channel coefficients")
    return trace, values, seconds


def distance(a, b):
    if len(a)!=len(b):
        raise ValueError(f"length {len(a)} vs {len(b)}")
    worst=0.
    for x,y in zip(a,b):
        delta=abs(y-x)/(1.+abs(x))
        if not math.isfinite(delta):
            raise ValueError("nonfinite value")
        worst=max(worst,delta)
    return worst


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("reference","candidate","work"):
        p.add_argument(arg,type=Path)
    p.add_argument("--case",nargs=3,action="append",required=True)
    p.add_argument("--steps",type=int,default=2)
    p.add_argument("--lbfgs-initial-step", type=float, help="Set the same initial trial step in both L-BFGS runs")
    p.add_argument("--ranks",type=int,nargs="+",default=[1,4])
    p.add_argument("--reference-ranks",type=int,default=1)
    args=p.parse_args()
    if args.lbfgs_initial_step is not None and not (0.0 < args.lbfgs_initial_step < math.inf):
        p.error("initial trial step must be finite and positive")
    if min([args.steps,args.reference_ranks]+args.ranks)<1:
        p.error("positive step counts and MPI sizes required")
    errors=0
    for name,model,cfg in args.case:
        optimizer="bfgs" if name.startswith("bfgs-") else "lbfgs"
        try:
            def run(exe,tag,n):
                return fit(exe.resolve(),Path(model).resolve(),Path(cfg).resolve(),
                           args.work/name/tag,n,optimizer,args.steps,args.lbfgs_initial_step)
            trace,values,baseline=run(args.reference,"ref",args.reference_ranks)
            for n in args.ranks:
                data,coeffs,elapsed=run(args.candidate,"candidate-"+str(n),n)
                if values.keys()!=coeffs.keys():
                    raise ValueError("coefficient fields changed")
                t=distance(trace,data)
                w=max(distance(values[k],coeffs[k]) for k in values)
                if max(t,w)>1.e-8:
                    raise ValueError(f"{n} ranks trace={t:.5g} weights={w:.5g}")
                print(f"PASS {name} ranks={n} trace={t:.4g} weights={w:.4g} "
                      f"elapsed_s={baseline:.6g}/{elapsed:.6g} speedup={baseline/elapsed:.3f}",flush=True)
        except (OSError,ValueError) as e:
            errors+=1
            print("FAIL",name,str(e),flush=True)
    raise SystemExit(int(errors!=0))

if __name__=="__main__":
    main()
