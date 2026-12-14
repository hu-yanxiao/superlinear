"""Test real MPI LAMMPS on each MODEL/CFG, against a separate native executable.

Use --device cuda for the native CUDA pair style. Such a run must report active
GPU evaluation. Use --ranks 1 2 for both serial and distributed ghost exchange.
"""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import numpy as np
from cpu_qualification import (
    Geometry, METAL_NKTV2P, read_cfg, read_dump, restricted, validate_ranks,
    write_cfg, write_data,
)


def geometry(cfg, folder):
    block = re.search(r"BEGIN_CFG(.*?)END_CFG", cfg.read_text(), re.S)[1]
    if "Supercell" in block:
        return restricted(read_cfg(cfg))
    # Nonperiodic molecules get a box with no interactions between images.
    tmp = folder/"isolated.cfg"
    cell = "Supercell\n 1000 0 0\n 0 1000 0\n 0 0 1000\n "
    tmp.write_text("BEGIN_CFG"+block.replace("AtomData:",cell+"AtomData:")+"END_CFG\n")
    g = read_cfg(tmp)
    p = g.positions - g.positions.min(axis=0)
    return Geometry(np.diag(p.max(axis=0)+40.),p+20.,g.types)


def run(command, folder, name):
    log = folder/(name+".log")
    with log.open("w") as out:
        proc = subprocess.run(command,stdout=out,stderr=subprocess.STDOUT,cwd=folder)
    output = log.read_text(errors="replace")
    if proc.returncode:
        raise RuntimeError(f"{name} exit {proc.returncode}, {log} {output[-550:]}")
    return output


def evaluate(args, model, cfg, rank, folder):
    folder.mkdir(parents=True,exist_ok=True)
    geom = geometry(cfg,folder)
    write_data(folder/"data",geom,int(geom.types.max()+1))
    style = "sus2/embedded/gpu" if args.device=="cuda" else "sus2/embedded"
    radial="radial_mode "+args.radial
    if args.table_mb is not None:
        radial+=f" table_max_mb {args.table_mb:.17g}"
    if args.tabstep is not None:
        radial+=f" tabstep {args.tabstep:.17g}"
    lines = [
        "units metal","atom_style atomic","boundary p p p","newton on",
        f"processors {rank} 1 1", "atom_modify map array sort 0 0.0",
        "read_data data","mass * 12.0",f"pair_style {style} {radial}",
        f'pair_coeff * * "{model}"',"neighbor 0.5 bin",
        "neigh_modify delay 0 every 1 check yes",
        "compute site all pe/atom pair","compute pp all pressure NULL pair",
    ]
    lines += [f"variable w{k} equal c_pp[{k}]*vol/{METAL_NKTV2P:.17g}" for k in range(1,7)]
    lines += ["thermo 1","thermo_style custom step pe "+" ".join(f"v_w{k}" for k in range(1,7)),
              "thermo_modify format float %.17g", "timestep 0.000001","fix dyn all nve"]
    states = (("start",0),("moved",3)) if args.step else (("start",0),)
    if args.reload:
        states += (("reloaded",0),)
    for name,n in states:
        if name=="moved" and args.redistribute:
            # A rigid shift moves atoms between x domains. One local
            # displacement also changes bond lengths and the gate.
            lines+=["neigh_modify delay 0 every 1 check no",
                    f"displace_atoms all move {0.47*geom.cell[0,0]:.17g} 0 0 units box",
                    "group probe id 1","displace_atoms probe move 0.04 -0.02 0.01 units box"]
        if name=="reloaded":
            lines+=[f'pair_coeff * * "{model}"']
        lines += [f"dump snap all custom 1 {name}.dump id type x y z fx fy fz c_site",
                  "dump_modify snap sort id format float %.17g first yes",
                  f"run {n}",'print "OBS '+name+' $(pe:%.17g) '+
                  " ".join(f"$(v_w{k}:%.17g)" for k in range(1,7))+'"',"undump snap"]
    (folder/"in.test").write_text("\n".join(lines)+"\n")
    cmd = [args.lammps,"-in","in.test","-log","none"]
    if rank>1:
        cmd=shlex.split(args.mpiexec)+["-n",str(rank)]+cmd
    screen=run(cmd,folder,"screen")
    if (args.device=="cuda") != ("radial=direct_fp64" in screen and "SUS2 embedded CUDA:" in screen):
        raise RuntimeError("unexpected execution device")
    errors={}
    for label,n in states:
        obs=next(s for s in screen.splitlines() if s.startswith("OBS "+label+" "))
        e,xx,yy,zz,xy,xz,yz=map(float,obs.split()[2:])
        w=np.asarray([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])
        dump=read_dump(folder/(label+".dump"))
        x=np.column_stack([dump[k] for k in "xyz"])
        f=np.column_stack([dump["f"+k] for k in "xyz"])
        t=dump["type"].astype(int)-1
        path=folder/(label+".cfg")
        write_cfg(path,Geometry(geom.cell,x,t))
        output=run([args.native,"eval-efs",model,path],folder,label)
        oracle=json.loads(next(s.split("NATIVE_EFS_JSON",1)[1] for s in output.splitlines()
                               if s.startswith("NATIVE_EFS_JSON")))
        for key,actual in (("energy",e),("forces",f),("virial",w),("site_energies",dump["c_site"])):
            ref=np.asarray(oracle[key])
            diff=np.abs(actual-ref)
            if not np.all(np.isfinite(diff)):
                raise ValueError("non-finite prediction")
            errors[key]=max(errors.get(key,0.),float(diff.max()))
            errors["scaled"]=max(errors.get("scaled",0.),float(np.max(diff/(1.+np.abs(ref)))))
        errors["sum"]=max(errors.get("sum",0.),abs(e-np.sum(dump["c_site"]))/(1.+abs(e)))
    metrics=" ".join(f"{k}={v:.5g}" for k,v in errors.items())
    if max(errors["scaled"],errors["sum"])>args.tol:
        raise ValueError(metrics)
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path)
    p.add_argument("lammps",type=Path)
    p.add_argument("--case",nargs=3,action="append",required=True,metavar=("NAME","MODEL","CFG"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--radial",choices=("direct","table","auto"),default="direct")
    p.add_argument("--table-mb",type=float)
    p.add_argument("--tabstep",type=float)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--step",action="store_true")
    p.add_argument("--redistribute",action="store_true",help="move x domains and rebuild neighbors each step")
    p.add_argument("--reload",action="store_true",help="also reissue pair_coeff and check run 0")
    p.add_argument("--ranks",type=int,nargs="+",default=[1])
    p.add_argument("--mpiexec",default="mpirun")
    p.add_argument("--tol",type=float,default=2.e-9)
    args=p.parse_args()
    validate_ranks(args.ranks)
    if args.redistribute:
        args.step=True
    if not (0.<args.tol<1.):
        p.error("invalid --tol")
    if args.table_mb is not None and not (0.<=args.table_mb<np.inf):
        p.error("invalid table capacity")
    if args.tabstep is not None and not (0.<args.tabstep<np.inf):
        p.error("invalid interpolation step")
    args.native=args.native.resolve()
    args.lammps=args.lammps.resolve()
    failed=0
    for name,model,cfg in args.case:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+",name):
            p.error("invalid case name")
        for r in args.ranks:
            label=f"{name}-r{r}"
            try:
                stats=evaluate(args,Path(model).resolve(),Path(cfg).resolve(),r,args.out.resolve()/label)
                print("PASS",label,stats,flush=True)
            except Exception as exc:
                failed+=1
                print("FAIL",label,str(exc),flush=True)
    if failed:
        raise SystemExit(f"{failed} failed tests")
if __name__=="__main__":
    main()
