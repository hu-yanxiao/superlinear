#!/usr/bin/env python3
"""Compare embedded CPU against independent PT exports and MPI decompositions."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import embedded_atomic_virial as audit


def read_frame(cfg):
    lines = [x.strip() for x in cfg.read_text().split("END_CFG", 1)[0].splitlines()]
    n = int(lines[lines.index("Size") + 1])
    h = lines.index("Supercell") + 1
    cell = np.array([line.split() for line in lines[h:h+3]], float)
    if np.any(np.triu(cell, 1)):
        raise ValueError("Require a restricted lower-triangular LAMMPS cell")
    i = next(i for i, x in enumerate(lines) if x.startswith("AtomData:"))
    keys = lines[i].split()[1:]
    arr = np.array([line.split() for line in lines[i+1:i+n+1]], float)
    xyz = arr[:, [keys.index("cartes_"+q) for q in "xyz"]]
    return cell, xyz, np.zeros_like(xyz), arr[:, keys.index("type")].astype(int)+1


def assess(folder, exe, model, cfg, reference, ranks, backend):
    frame = read_frame(cfg)
    cell, xyz, v, types = frame
    # Shift the cloud across both the x processor boundary and a periodic face.
    shift = (.5, .0, .5) - np.mean(xyz @ np.linalg.inv(cell), axis=0)
    frame = cell, ((xyz @ np.linalg.inv(cell)+shift) % 1.) @ cell, v, types
    ref = json.loads(reference.read_text()) if reference.exists() else None
    results = []
    baseline = None
    routes = [(1, 1, "none"), (0, 1, "none"), (1, ranks, "both")]
    if backend != "cpu":
        routes = [(1, 1, "none")]
    for fast, nr, request in routes:
        tag = f"fast{fast}-mpi{nr}-{request}"
        env = dict(os.environ, SUS2_SL_CPU_FAST=str(fast))
        got = audit.predict(folder/tag, exe, model, frame, "direct", nr, request, env)
        (folder/tag/"screen").write_text(got["screen"])
        if backend != "cpu":
            marker = "SUS2_KOKKOS_NATIVE CUDA" if backend == "kk" else "SUS2 embedded CUDA:"
            if marker not in got["screen"] or "direct_fp64" not in got["screen"]:
                raise RuntimeError("Expected CUDA FP64 backend was not used")
        if baseline is None:
            baseline = got
        values = {key: baseline[key] for key in ("energy", "force", "pressure", "e")}
        if ref is not None:
            values.update(energy=ref["energy"], force=ref["forces"], e=ref["site_energies"],
                          pressure=np.array(ref["stress"]).ravel()[[0, 4, 8, 1, 2, 5]])
        errors = {k: float(np.max(abs(got[k]-np.asarray(x)))) for k, x in values.items()}
        if got["w"] is not None:
            errors["Wsite"] = float(np.max(abs(got["w"].sum(axis=0).ravel()[[0,4,8,1,2,5]]-got["pressure"])))
        errors["Esite"] = float(abs(got["e"].sum()-got["energy"]))
        record = dict(model=model.name, route=tag, external=ref is not None, errors=errors)
        print(json.dumps(record), flush=True)
        results.append(record)
        if not all(np.isfinite(e) and e < 2e-8 for e in errors.values()):
            raise ValueError(record)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases", type=Path, default=Path("cases"))
    ap.add_argument("--model", type=Path)
    ap.add_argument("--cfg", type=Path)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument("--backend", choices=("cpu", "gpu", "kk"), default="cpu")
    args = ap.parse_args()
    if args.backend != "cpu":
        inputs = audit.inputs
        def gpu_inputs(*a, **kw):
            return [s.replace("pair_style sus2/embedded ", "pair_style sus2/embedded/"+args.backend+" ")
                    for s in inputs(*a, **kw)]
        audit.inputs = gpu_inputs
    if args.model:
        if not args.cfg:
            ap.error("--cfg required with --model")
        pairs = [(args.model, args.cfg)]
    else:
        pairs = [(args.cases/f"{system}-{kind}-{mode}.mtp", args.cases/f"{system}.cfg")
                 for system in ("b", "vo2") for kind in ("plain", "dir")
                 for mode in ("wbn", "wbncross")]
    results = []
    for model, cfg in pairs:
        ref = args.ref or model.with_suffix(".json")
        if not args.model or args.ref:
            assert ref.is_file(), ref
        results.extend(assess(args.out/model.stem, args.exe.resolve(), model.resolve(),
                              cfg, ref, args.ranks, args.backend))
    (args.out/"summary.json").write_text(json.dumps(results, indent=2)+"\n")
    print(f"Passed {len(results)} checks")


if __name__ == "__main__":
    main()
