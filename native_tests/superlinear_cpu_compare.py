"""Same-node FP64 parity and paired timings for superlinear_cpu_compare.cpp.

Each --case takes name, model, config and number of structures. Inputs are
read-only. Keep first-call and repeated-call parity checks distinct, including
when a cache is enabled. The executable's timer excludes model I/O and MPI init.
"""
import argparse
import array
import math
from pathlib import Path
import statistics
import subprocess
import tempfile

def read(prefix, mode, iteration):
    a = array.array("d")
    a.frombytes(Path(f"{prefix}.{mode}.{iteration}").read_bytes())
    return a

def compare(lhs, rhs, label, tolerance):
    if not lhs or len(lhs) != len(rhs):
        raise ValueError(f"{label} length {len(lhs)} vs {len(rhs)}")
    worst, pos, absolute = 0., 0, 0.
    for i, (x,y) in enumerate(zip(lhs, rhs)):
        diff = abs(x-y)
        scaled = diff/(1.+abs(x))
        if not math.isfinite(scaled):
            raise ValueError(f"{label} non-finite at {i}")
        absolute = max(absolute,diff)
        if scaled > worst:
            worst, pos = scaled, i
    if worst > tolerance:
        raise ValueError(f"{label} index {pos} scaled={worst:.4g} ref={lhs[pos]:.17g} new={rhs[pos]:.17g}")
    return worst, absolute

def measure(args, folder, case):
    name, model, cfg, count = case
    modes = ("EFS","train","E")
    prefixes = [folder/"ref",folder/"new"]
    times = [[[] for _ in modes] for _ in prefixes]
    error = {k: 0. for k in modes}
    absolute = error.copy()
    for rep in range(args.repeats):
        for n in (rep%2,1-rep%2):
            program = args.reference if n==0 else args.candidate
            command = [program,model,cfg,prefixes[n],str(args.rounds),count]
            if args.free_mask is not None:
                command.append(args.free_mask)
            proc = subprocess.run(command,
                                  text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError(f"{program} exit {proc.returncode} {proc.stdout[-700:]}")
            log = next(line for line in proc.stdout.splitlines() if line.startswith("TIMES "))
            stats = dict(field.split("=") for field in log.split()[1:])
            for k,m in enumerate(modes):
                times[n][k].append(float(stats[m]))
        for m in modes:
            ref = read(prefixes[0],m,"first")
            for n,it in ((0,"last"),(1,"first"),(1,"last")):
                e,d = compare(ref,read(prefixes[n],m,it),f"{name} {n}/{m}/{it}",args.tol)
                error[m] = max(error[m],e)
                absolute[m] = max(absolute[m],d)
    print(f"PASS {name} atoms={stats['atoms']} frames={stats['frames']} params={stats['params']}",end="")
    if args.free_mask is not None:
        print(f" free={stats['free']}",end="")
    for k,m in enumerate(modes):
        a,b = (statistics.median(t[k]) for t in times)
        print(f" {m}={a:.6g}/{b:.6g}/{a/b:.3f}x scaled={error[m]:.3g} abs={absolute[m]:.3g}",end="")
    print(flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--case",nargs=4,action="append",required=True)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--rounds",type=int,default=7)
    p.add_argument("--free-mask", type=Path, help="0 fixed / 1 mobile per atom, shared by the cases")
    p.add_argument("--tol",type=float,default=1.e-9)
    args=p.parse_args()
    if min(args.repeats,args.rounds)<1 or not (0<args.tol<1):
        p.error("invalid repeats, rounds or tolerance")
    failed=0
    with tempfile.TemporaryDirectory() as temp:
        for case in args.case:
            try:
                measure(args,Path(temp),case)
            except (ValueError,RuntimeError,StopIteration) as e:
                failed+=1
                print("FAIL",case[0],e,flush=True)
    if failed:
        raise SystemExit(f"{failed} failed cases")
if __name__=="__main__":
    main()
