#!/usr/bin/env python3
"""Check sus2/embedded site virials and energy current against *site energies*.

No force, pressure or virial enters the numerical reference. Use --reference
with an older binary that only implements pe/atom for an independent check.
Numbered atom types are one-based. Override --types to select actual species.
All files are created in a temporary directory. Requires numpy and LAMMPS.
"""
import argparse
from pathlib import Path
import itertools
import json
import os
import re
import subprocess
import tempfile

import numpy as np

METAL_NKTV2P = 1.6021765e6
LAMMPS_ORDER = [0, 4, 8, 1, 2, 5, 3, 6, 7]


def sample(types, geometry, cutoff):
    # No symmetry. Includes a short bond, off-axis triplets, and a path
    # connecting two sites outside each other's direct neighborhood.
    xyz = np.array([[.11, .21, .35], [1.06, .38, .22], [1.89, 1.55, .86],
                    [-1.32, .70, 1.07], [3.26, .38, 1.22], [4.83, -.46, 1.66],
                    [6.74, .62, 1.08], [1.46, -.69, -1.24]])
    n = len(xyz)
    rng = np.random.RandomState(113)
    vel = rng.uniform(-3.1, 2.3, (n, 3))
    large = max(40., 4.2 * cutoff + 10.)
    cell = np.eye(3) * large
    if geometry == "chain":
        xyz = xyz[:5].copy()
        xyz[:, 0] = cutoff*np.array([-1.25, -.66, -.035, .59, 1.22])
        xyz[:, 1:] *= .51
    if geometry == "pair":
        xyz = xyz[:2]
    if geometry == "image":
        # Several images of one ID, including self images if cutoff > 4.51.
        cell[0, 0] = 4.51
        xyz = xyz[:5]
    if geometry in ("skew", "image", "dense"):
        if geometry == "dense":
            cell = np.diag([4.51, 4.98, 5.19])
            xyz = xyz[:5]
        cell[1, 0], cell[2, 0], cell[2, 1] = .92, -.66, .60
        # Split the cluster across three periodic faces.
        frac = xyz @ np.linalg.inv(cell) + [-.007, -.012, -.014]
        xyz = (frac - np.floor(frac)) @ cell
    else:
        xyz = xyz + np.diag(cell)/2. - [1.68, .11, .17]
    n = len(xyz)
    return cell, xyz, vel[:n], np.resize(np.array(types, dtype=int), n)


def numbers(xs):
    return " ".join("%.17g" % x for x in xs)


def data(path, cell, xyz, velocity, types):
    lines = ["Site virial audit", "", f"{len(types)} atoms", f"{max(types)} atom types", ""]
    for axis,d in zip("xyz",np.diag(cell)):
        lines.append("0 %.17g %slo %shi" % (d, axis, axis))
    if np.any(np.tril(cell,-1)):
        lines.append(numbers([cell[1,0],cell[2,0],cell[2,1]])+" xy xz yz")
    lines += ["","Atoms # atomic",""]
    lines += [f"{i+1} {t} "+numbers(r) for i,(t,r) in enumerate(zip(types,xyz))]
    lines += ["","Velocities",""]
    lines += [f"{i+1} "+numbers(v) for i,v in enumerate(velocity)]
    (path/"geom.data").write_text("\n".join(lines)+"\n")


def run(path, exe, commands, ranks, env=None):
    (path/"in").write_text("\n".join(commands)+"\n")
    cmd = (["mpirun","-n",str(ranks)] if ranks>1 else [])+[str(exe),"-log","none","-in","in"]
    result = subprocess.run(cmd, cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=env, text=True, timeout=1200)
    if result.returncode:
        raise RuntimeError("LAMMPS failed\n"+result.stdout[-2500:])
    return result.stdout


def dumps(path, name):
    with (path/name).open() as f:
        while True:
            line=f.readline()
            if not line:
                return
            assert line.startswith("ITEM: TIMESTEP")
            t=int(f.readline())
            assert f.readline().startswith("ITEM: NUMBER")
            n=int(f.readline())
            for _ in range(5):
                f.readline()
            arr=np.loadtxt([f.readline() for _ in range(n)],ndmin=2)
            assert np.array_equal(arr[:,0],np.arange(1,n+1))
            assert np.isfinite(arr).all()
            yield t,arr[:,1:]


def inputs(model, mode, nproc=1):
    radial = f"radial_mode {mode}"
    if mode!="direct":
        radial+=" tabstep 0.00025 table_max_mb 96"
    return ["units metal", "atom_style atomic", "newton on", "boundary p p p",
            "atom_modify map array", f"processors {nproc} 1 1", "read_data geom.data",
            "mass * 12.25", f'pair_style sus2/embedded "{model}" '+radial, "pair_coeff * *",
            "neighbor 0.5 bin", "neigh_modify every 1 delay 0 check yes",
            "compute peA all pe/atom", "compute keA all ke/atom",
            "compute pg all pressure NULL virial", "thermo 1"]


def predict(path,exe,model,frame,mode,ranks,request="both",env=None):
    path.mkdir(parents=True)
    data(path,*frame)
    commands=inputs(model,mode,ranks)
    six=request in ("both","six")
    nine=request in ("both","nine")
    if six:
        commands.append("compute s6 all stress/atom NULL virial")
    if nine:
        commands += ["compute s9 all centroid/stress/atom NULL virial",
                     "compute jf all heat/flux keA peA s9"]
    keys="step pe vol "+" ".join(f"c_pg[{k}]" for k in range(1,7))
    fields="id fx fy fz c_peA c_keA"
    if six:
        fields+=" c_s6[*]"
    if nine:
        fields+=" c_s9[*]"
        keys+=" "+" ".join(f"c_jf[{k}]" for k in range(1,7))
    commands += ["thermo_style custom "+keys, "thermo_modify norm no format float %.17g flush yes",
                 "dump sample all custom 1 sample.dump "+fields,
                 "dump_modify sample sort id format float %.17g", "run 0"]
    out=run(path,exe,commands,ranks,env)
    [(step,a)]=list(dumps(path,"sample.dump"))
    rows=[line.split() for line in out.splitlines()
          if re.fullmatch(r"\s*0(?:\s+[-+.0-9Ee]+){"+str(14 if nine else 8)+r"}\s*",line)]
    if len(rows)!=1:
        raise RuntimeError("Unexpected thermo output\n"+out[-2300:])
    t=np.array(rows[0],float)
    pressure=t[3:9]*t[2]/METAL_NKTV2P
    w6=-a[:,5:11]/METAL_NKTV2P if six else None
    w9=(-a[:,-9:]/METAL_NKTV2P)[:,np.argsort(LAMMPS_ORDER)].reshape(-1,3,3) if nine else None
    return dict(energy=t[1],pressure=pressure,force=a[:,:3],e=a[:,3],ke=a[:,4],
                w6=w6,w=w9,heat=t[9:],screen=out)
def derivative(path,exe,model,frame,cutoff,h=1.6e-4):
    """Unfold up to the full two-hop receptive field around every target.

    Displace one image only. dU_i/dx_q is then distinguishable even if
    several periodic copies of q are in the same receptive field of i.
    A nearest image between endpoints is safe only in this expanded cell.
    """
    path.mkdir(parents=True)
    cell,x,v,types=frame
    face_heights=1/np.linalg.norm(np.linalg.inv(cell),axis=0)
    mult=np.floor((4*cutoff+.1)/face_heights).astype(int)+1
    mult+=(mult+1)%2
    offsets=list(itertools.product(*(range(int(m)) for m in mult)))
    box=np.diag(mult)@cell
    target=offsets.index(tuple(mult//2))*len(x)
    images=np.vstack([x+np.dot(o,cell) for o in offsets])
    data(path,box,images,np.tile(v,(len(offsets),1)),np.tile(types,len(offsets)))
    # Repeated run 0 also tests neighbor rebuilding. Each sample is
    # evaluated at the displayed absolute position, not by adding offsets.
    commands=inputs(model,"direct")+["thermo_style custom step pe","thermo_modify norm no"]
    t=0
    shifts=[-1.,-.5,.5,1.]
    for q in range(target,target+len(x)):
        for axis,coord in enumerate("xyz"):
            for scale in shifts:
                t+=1
                commands += [f"set atom {q+1} {coord} {images[q,axis]+scale*h:.17g}",
                             f"reset_timestep {t}","dump fd all custom 1 e.dump id c_peA",
                             "dump_modify fd sort id format float %.17g append yes first yes",
                             "run 0 post no","undump fd"]
            commands.append(f"set atom {q+1} {coord} {images[q,axis]:.17g}")
    run(path,exe,commands,1)
    energy=np.array([a[:,0] for _,a in dumps(path,"e.dump")])
    assert energy.shape==(t,len(images)),energy.shape
    e=energy.reshape(len(x),3,4,len(images))
    d=(8*(e[:,:,2]-e[:,:,1])-(e[:,:,3]-e[:,:,0]))/(6*h)
    force=-d.sum(2)
    w=np.empty((len(x),3,3))
    for q in range(len(x)):
        lever=(images-images[target+q])@np.linalg.inv(box)
        lever=(lever-np.rint(lever))@box
        # GPUMD: W_q = sum_i r_qi outer dU_i / d r_iq
        w[q]=lever.T@d[q].T
    return dict(w=w,force=force,replicas=list(map(int,mult)),jac=d,xyz=images,target=target)


def err(x,y):
    return float(np.max(np.abs(np.asarray(x)-np.asarray(y))))


def metrics(pred,ref,frame):
    cell,x,v,types=frame
    w=pred["w"]
    sym=.5*(w+w.transpose(0,2,1))
    s=sym.reshape(-1,9)[:,LAMMPS_ORDER[:6]]
    conv=((pred["e"]+pred["ke"])@v)
    measured=pred["heat"][:3]-pred["heat"][3:]
    jf=lambda tensor:np.einsum("nab,nb->a",tensor,v)
    pf=ref["force"]
    results=dict(
        max_W=err(w,0),max_F=err(pf,0),max_J=err(jf(ref["w"]),0),
        W_fd=err(w,ref["w"]),F_fd=err(pred["force"],pf),
        J_fd=err(measured,jf(ref["w"])),J_total_fd=err(pred["heat"][:3],conv+jf(ref["w"])),
        J_convection=err(pred["heat"][3:],conv),J_contract=err(measured,jf(w)),
        W_antisym=err(w,sym),J_wrong_symmetric=err(measured,jf(sym)),
        J_wrong_transpose=err(measured,jf(w.transpose(0,2,1))),
        W_global=err(w.sum(axis=0).flatten()[LAMMPS_ORDER],pred["pressure"][[0,1,2,3,4,5,3,4,5]]),
        W6_global=err(pred["w6"].sum(axis=0),pred["pressure"]),W6_sym=err(s,pred["w6"]),
        E_site=abs(float(pred["e"].sum()-pred["energy"])),replicas=ref["replicas"])
    assert all(np.isfinite(a).all() for a in results.values())
    return results


def passed(m):
    # Energy differencing is cancellation-limited for large reference offsets.
    return (m["W_fd"]<2e-7*(1+m["max_W"])
            and m["F_fd"]<2e-7*(1+m["max_F"])
            and max(m["J_fd"],m["J_total_fd"])<2e-6*(1+m["max_J"])
            and max(m[k] for k in ("W_global","W6_global","W6_sym")) < 3e-10*(1+m["max_W"])
            and max(m[k] for k in ("J_convection","J_contract"))<2e-9*(1+m["max_W"]+m["max_J"]))


def audit(folder,exe,reference,potential,types,geometry,ranks,env=None,h=.00016,radial="direct"):
    src=potential.read_text()
    cutoff=max([float(x) for x in re.findall(
        r"(?m)^\s*(?:max_dist|zbl_outer|angular_max_dist)\s*=\s*([0-9eE+.-]+)",src)])
    frame=sample(types,geometry,cutoff)
    ref=derivative(folder/"fd",reference,potential,frame,cutoff,h)
    val=predict(folder/"check",exe,potential,frame,radial,ranks,env=env)
    m=metrics(val,ref,frame)
    if not passed(m):
        print("site diagnostic",np.argmax(np.abs(val["w"]-ref["w"])),np.abs(val["w"]-ref["w"]).max((1,2)))
        np.savez(folder/"debug.npz",expected=ref["w"],actual=val["w"],jac=ref["jac"],v=frame[2])
    return m


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp",type=Path,required=True)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--potential",type=Path,required=True)
    parser.add_argument("--types",type=int,nargs="+",default=[1])
    parser.add_argument("--ranks",type=int,default=1)
    parser.add_argument("--geometry",choices=("cluster","pair","chain","skew","image","dense"),default="skew")
    parser.add_argument("--radial", choices=("direct", "table"), default="direct",
                        help="candidate mode, always compared to direct site energies")
    parser.add_argument("--h", type=float, default=1.6e-4, help="outer stencil displacement in angstrom")
    args=parser.parse_args()
    if args.ranks < 1 or min(args.types) < 1 or not (np.isfinite(args.h) and args.h > 0):
        parser.error("ranks, one-based atom types and finite --h must be positive")
    with tempfile.TemporaryDirectory() as temp:
        result=audit(Path(temp),args.lmp.resolve(),(args.reference or args.lmp).resolve(),
                     args.potential.resolve(),args.types,args.geometry,args.ranks,
                     h=args.h,radial=args.radial)
        print(json.dumps(result,indent=2,allow_nan=False))
        if not passed(result):
            raise SystemExit("virial or heat-current check failed")
