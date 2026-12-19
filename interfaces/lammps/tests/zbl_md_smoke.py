"""Exercise ZBL reloads on a compute node with the supplied MD executable.

Examples:
    python zbl_md_smoke.py cpu /path/to/lmp --launch 'mpirun -n 2' --table
    python zbl_md_smoke.py kk /path/to/lmp-kokkos --launch 'mpirun -n 1'
    python zbl_md_smoke.py gpumd /path/to/gpumd
"""
import argparse
import math
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


# Analytical C-O energy and force on O for r=1.0 and 1.15 angstrom.
# C is to the left of O across the periodic boundary.
EXPECTED = {
    "off": ((0., 0.), (0., 0.)),
    "legacy": ((2.241449593995305, 22.65630229767412), (0.3227634135517822, 5.6677631705192)),
    "v1": ((0.238382533566751, 6.980390427333144), (0., 0.)),
    "scaled": ((0., 0.), (0., 0.)),
    "fixed": ((11.57431393334417, 81.37242210344812), (3.256102292485738, 33.6910564917039)),
}
SEQUENCE = ("off", "legacy", "v1", "fixed", "scaled", "off", "v1")
RADII = "zbl_effective_radii = {0.5832, 0.4939}\n"


def header(kind):
    if kind == "off":
        return ""
    use_v1 = kind in ("v1", "scaled")
    fields = [
        "zbl_enabled = true",
        "zbl_inner = " + ("0.7" if kind == "fixed" else "0"),
        "zbl_outer = 1.4",
        "zbl_typewise_cutoff_enabled = " + ("false" if kind == "fixed" else "true"),
        "zbl_typewise_cutoff_factor = " + ({"v1": "1", "scaled": "0.85"}.get(kind, "0.7")),
    ]
    if use_v1:
        fields += ["zbl_radius_table = sl-zbl-radii-v1", "zbl_atomic_numbers_v2 = {6, 8}"]
    else:
        fields += ["zbl_atomic_numbers = {6, 8}"]
    return "\n".join(fields) + "\n" + (RADII if use_v1 else "")


def call(cmd, path, reject=False):
    p = subprocess.run(cmd, cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       encoding="utf8", errors="replace", timeout=180)
    if reject:
        if p.returncode == 0 or "Superlinear ZBL" not in p.stdout:
            raise RuntimeError("Malformed header did not give a ZBL error\n" + p.stdout[-1200:])
    elif p.returncode:
        raise RuntimeError(p.stdout[-1600:])
    return p.stdout


def lammps(args, cmd, path):
    style = {"cpu": "sus2/embedded", "cuda": "sus2/embedded/gpu", "kk": "sus2/embedded/kk"}
    cmd += ["-in", "in.test", "-log", "none"]
    if args.backend == "kk":
        cmd += "-k on g 1 -sf kk -pk kokkos neigh half newton on comm device gpu/aware off".split()
    lines = [
        "units metal", "atom_style atomic", "boundary p p p", "newton on",
        "atom_modify map array sort 0 0.0", "region box block 0 18 0 18 0 18 units box",
        "create_box 2 box", "create_atoms 1 single 17.75 3 4 units box",
        "create_atoms 2 single 0.75 3 4 units box", "mass 1 12", "mass 2 16",
        "pair_style " + style[args.backend] + " model_elements C,O radial_mode " +
        ("table" if args.table else "direct"),
        "compute pv all pressure NULL pair", "thermo_style custom step pe c_pv[1]",
    ]
    for n, kind in enumerate(SEQUENCE):
        lines.append("pair_coeff * * " + kind + ".mtp C O")
        for i, value in enumerate(("0.75", "0.90")):
            lines.extend(["set atom 2 x " + value, "run 0 post no",
                          f'print "OBS {n} {i} $(pe:%.17g) $(fx[2]:%.17g) '
                          '$(c_pv[1]*vol/1.6021765e6:%.17g)"'])
    (path / "in.test").write_text("\n".join(lines) + "\n")
    output = call(cmd, path)
    if args.backend == "kk" and "SUS2_KOKKOS_BACKEND CUDA" not in output:
        raise RuntimeError("Expected Kokkos CUDA execution")
    if args.backend == "cuda" and "radial=direct_fp64" not in output:
        raise RuntimeError("Expected native CUDA execution")
    observed = {}
    for line in output.splitlines():
        if line.startswith("OBS "):
            _, n, i, e, f, w = line.split()
            observed[int(n), int(i)] = float(e), float(f), float(w)
    (path / "in.test").write_text((path / "in.test").read_text().replace("v1.mtp", "bad.mtp"))
    call(cmd, path, reject=True)
    return observed


def gpumd(cmd, path):
    observed = {}
    for n, kind in enumerate(SEQUENCE):
        for i, value in enumerate(("0.75", "0.90")):
            (path / "model.xyz").write_text(
                '2\nLattice="18 0 0 0 18 0 0 0 18" pbc="T T T" '
                'Properties=species:S:1:pos:R:3:mass:R:1\nC 17.75 3 4 12\n'
                f'O {value} 3 4 16\n')
            (path / "run.in").write_text(
                f'potential {kind}.mtp C O sus2_float=0\nvelocity 200 seed 5\n'
                'time_step 0\nensemble nve\ndump_exyz 1 0 1 1 0\nrun 1\n')
            dump = path / "dump.xyz"
            dump.unlink(missing_ok=True)
            call(cmd, path)
            _, info, carbon, oxygen = dump.read_text().splitlines()
            w = float(re.search(r' virial="(\S+)', info).group(1))
            e = float(carbon.split()[7]) + float(oxygen.split()[7])
            observed[n, i] = e, float(oxygen.split()[4]), w
    (path / "run.in").write_text((path / "run.in").read_text().replace("v1.mtp", "bad.mtp"))
    call(cmd, path, reject=True)
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "cuda", "kk", "gpumd"))
    parser.add_argument("binary", type=Path)
    parser.add_argument("--launch", default="")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    if args.table and args.backend in ("cuda", "gpumd"):
        parser.error("table is only available on cpu and kk")
    cmd = shlex.split(args.launch) + [str(args.binary.absolute())]
    template = Path(__file__).parent / "fixtures/effect-mix/linear-lk.sus2"
    src = template.read_text()
    anchor = "species_count = 2\n"
    if src.count(anchor) != 1 or "zbl_" in src:
        raise ValueError(f"Unexpected fixture layout in {template}")
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)
        for kind in EXPECTED:
            (path / (kind + ".mtp")).write_text(src.replace(anchor, anchor + header(kind)))
        (path / "bad.mtp").write_text((path / "v1.mtp").read_text().replace(RADII, "zbl_atomic_numbers = {6, 8}\n"))
        observed = gpumd(cmd, path) if args.backend == "gpumd" else lammps(args, cmd, path)
        atol = 1e-7 if args.backend == "gpumd" else 1e-8
        for n, kind in enumerate(SEQUENCE):
            for i, (e, f) in enumerate(EXPECTED[kind]):
                target = e, f, f * (1.0 if not i else 1.15)
                for j, want in enumerate(target):
                    got = observed[n, i][j] - observed[0, i][j]
                    if not math.isclose(got, want, abs_tol=atol, rel_tol=1e-10):
                        raise ValueError((args.backend, kind, i, j, got, want))
    print("PASS", args.backend, "C-O E/F/W at 1.00 and 1.15 A plus malformed header")


if __name__ == "__main__":
    main()
