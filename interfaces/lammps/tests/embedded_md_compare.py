"""Alternate two LAMMPS executables on the same replicated input.

Run embedded_fast_check.py separately on each backend before using timings.
The trajectory energy check below catches mismatched inputs at benchmark scale.
It does not replace the native per-atom force and virial oracle.
"""
import argparse
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import sys

from embedded_fast_check import geometry, run, write_data


def invoke(args, index, iteration):
    device = (args.reference_device or args.device, args.device)[index]
    binary = (args.reference, args.candidate)[index]
    folder = args.out / f"{('reference','candidate')[index]}-{iteration}"
    folder.mkdir(parents=True, exist_ok=False)
    g = geometry(args.cfg, folder)
    write_data(folder/"data", g, int(g.types.max()) + 1)
    style = {"cpu": "sus2/embedded", "cuda": "sus2/embedded/gpu",
             "kk": "sus2/embedded/kk"}[device]
    replica = " ".join(str(n) for n in args.replicate)
    lines = [
        "units metal", "boundary p p p", "atom_style atomic", "newton on",
        "atom_modify map array sort 0 0.0", "read_data data", "replicate " + replica,
        "mass * 12.0", f"pair_style {style} radial_mode direct",
        f'pair_coeff * * "{args.model}"', "neighbor 0.5 bin",
        "neigh_modify every 1 delay 0 check yes", "fix dynamics all nve",
        "timestep 0.0000001", "thermo 5000", "thermo_style custom step pe",
        "thermo_modify format float %.17g", f"run {args.warmup}",
    ] + [f"run {args.steps} pre no"] * 3
    (folder/"in").write_text("\n".join(lines) + "\n")
    launch = (args.reference_launcher or args.launcher, args.launcher)[index]
    command = (shlex.split(launch.replace("{ranks}", str(args.ranks))) if launch
               else (["mpirun", "-n", str(args.ranks)] if args.ranks > 1 else []))
    command.append(str(binary))
    if device == "kk":
        command += "-k on g 1 -sf kk -pk kokkos neigh half newton on comm device".split()
    screen = run(command + ["-in", "in", "-log", "none"], folder, "screen")
    cuda = "SUS2 embedded CUDA:" in screen and "radial=direct_fp64" in screen
    if cuda != (device == "cuda") or "SUS2_CUDA_PROF" in screen:
        raise ValueError(f"{folder}: inconsistent device or profiling enabled")
    loops = re.findall(r"Loop time of ([\d.eE+-]+) on (\d+) procs for (\d+) steps with (\d+) atoms", screen)
    energy = [(int(k), float(v)) for k, v in re.findall(
        r"^[ \t]*(\d+)[ \t]+([+\-0-9.eE]+)[ \t]*$", screen, re.M)]
    n = len(g.types) * math.prod(args.replicate)
    steps = [args.warmup] + [args.steps]*3
    if len(loops) != 4 or any((int(p),int(s),int(a)) != (args.ranks,steps[i],n)
                               for i,(_,p,s,a) in enumerate(loops)):
        raise ValueError(f"{folder}: wrong atom count, MPI size or run lengths")
    times = [float(t)*1000/args.steps for t,_,_,_ in loops[1:]]
    if not all(math.isfinite(x) and x>0 for x in times):
        raise ValueError(f"{folder}: invalid timing result")
    if not energy or energy[0][0] != 0 or energy[-1][0] != sum(steps):
        raise ValueError(f"{folder}: missing thermodynamic output")
    return n, times, energy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "candidate", "model", "cfg", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--reference-device", choices=["cpu", "cuda", "kk"])
    p.add_argument("--replicate", nargs=3, type=int, default=[1,1,1])
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--launcher", help="MPI launcher including {ranks}, without the executable")
    p.add_argument("--reference-launcher")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--tol", type=float, default=2.e-9)
    args = p.parse_args()
    if min(args.replicate+[args.ranks,args.warmup,args.steps,args.repeats]) < 1 or not 0 < args.tol < 1:
        p.error("positive counts and a relative tolerance between zero and one are required")
    for name in ("reference", "candidate", "model", "cfg"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    series = [[],[]]
    worst = 0.
    initial = None
    for i in range(args.repeats):
        for index in (i%2, 1-i%2):
            atoms, times, thermo = invoke(args, index, i)
            series[index].extend(times)
            if initial is None:
                initial = thermo
            if [k for k,_ in thermo] != [k for k,_ in initial]:
                raise ValueError("the two trajectories report different timesteps")
            for (_,x),(_,y) in zip(initial, thermo):
                err = abs(x-y)/(1.+abs(x))
                if not math.isfinite(err) or err > args.tol:
                    raise ValueError(f"trajectory energy mismatch {err}")
                worst = max(worst,err)
    before, after = map(statistics.median,series)
    result = dict(command=sys.argv, atoms=atoms, ranks=args.ranks,
                  steps=args.steps, max_scaled_energy=worst, reference_ms=series[0],
                  candidate_ms=series[1], median_ms=[before,after],
                  speedup=before/after)
    report = json.dumps(result, indent=2, allow_nan=False)
    (args.out/"timing.json").write_text(report+"\n")
    print(report)


if __name__ == "__main__":
    main()
