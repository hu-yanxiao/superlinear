"""Exercise native Effect selectors through init-sh, BFGS/L-BFGS and reload."""
from itertools import combinations
from pathlib import Path
import math
import re
import subprocess
import sys
import tempfile


def weights(path):
    match = re.search(r"(?m)^directional_gate_weights = \{([^}]*)\}", path.read_text())
    return [float(x) for x in match[1].split(",")]


def check_physical(path, terms):
    w = weights(path)
    assert len(w) == 8 * 19 * 3 and all(map(math.isfinite, w))
    nonzero = set()
    for a in range(8):
        for g in range(3):
            r = w[57 * a + g : 57 * (a + 1) : 3]
            for label, segment in (("D", r[:3]), ("X", r[9:13]), ("P", r[13:])):
                if any(segment):
                    nonzero.add(label)
            for v in (r[3:4], r[4:6], r[6:9]):
                if abs(sum(v)) > 4.e-15 * sum(map(abs, v)):
                    nonzero.add("T")
                if max(v) != min(v):
                    nonzero.add("A")
    assert nonzero == set(terms), (terms, nonzero)


def run(binary, root):
    def cmd(*args, reject=False):
        p = subprocess.run([binary, *args], cwd=root, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
        assert (p.returncode > 0 if reject else p.returncode == 0), (args, p.stdout[-1600:])
        return p.stdout

    cfg = Path(__file__).with_name("pure_w_regularization.cfg").read_text()
    (root / "t.cfg").write_text(cfg.replace("2.47 1.19 3.06", "2.32 1.36 2.01")
                               .replace("3.81 2.68 1.97", "2.02 2.89 1.47")
                               .replace("5.08 3.33 4.44", "3.75 3.41 2.81"))
    shape = ["--species-count=2", "--scaling-map=LK", "--l-max=3", "--k-max=2",
             "--two-layer-gate-k-rank=3", "--outer-k-rank=2", "--radial-basis-size=3",
             "--two-layer-gate", "--body-order=3", "--two-layer-gate-body-order=3",
             "--cutoff=4.4", "--scaling=0.5"]
    args = ["--effect-radial-layout=mix-basis", "--directional-gate-l-max=3"]
    names = "DTAXP"
    for n, term in enumerate(names):
        low = ([], ["--directional-gate-transverse"], ["--directional-gate-azimuth"],
               ["--directional-gate-cross"], ["--directional-gate-joint"])[n]
        a, b = term + ".sus2", "legacy" + term + ".sus2"
        cmd("init-sh", a, *shape, "--directional-gate", term)
        cmd("init-sh", b, *shape, *args, *low)
        assert (root / a).read_bytes() == (root / b).read_bytes()
    cmd("init-sh", "default.sus2", *shape, "--directional-gate")
    assert (root / "default.sus2").read_bytes() == (root / "X.sus2").read_bytes()
    cmd("init-sh", "minimal.sus2", "--directional-gate", "--body-order=3")
    assert "version = 1.20.0" in (root / "minimal.sus2").read_text()
    cmd("init-sh", "k16.sus2", "--l-max=3", "--k-max=16", "--two-layer-gate-k-rank=4",
        "--outer-k-rank=16", "--directional-gate", "--body-order=3", "--two-layer-gate-body-order=3",
        "--sh-factor-pruning=same-k", "--scaling-map=K")
    assert len(weights(root / "k16.sus2")) == 3328
    cmd("init-sh", "plain.sus2", *shape, "--effect-radial-layout=mix-basis")
    assert "directional_gate" not in (root / "plain.sus2").read_text()
    for flags in (["--directional-terms=DD"], ["--directional-gate=DT"],
                  ["--directional-gate", "--directional-terms=D"], ["--directional-terms=A,,T"],
                  ["--directional-gate", "--directional-gate-cross"],
                  ["--directional-gate", "--directional-gate-l-max=0"],
                  ["--directional-terms=AX", "--directional-gate-l-max=1"],
                  ["--directional-gate", "--superlinear-mode=radial-coefficient-gate"],
                  ["--directional-gate", "--effect-radial-layout=legacy"]):
        cmd("init-sh", "rejected.sus2", *shape, *flags, reject=True)

    base = cmd("train", "P.sus2", "t.cfg", "--init-params=random", "--init-random-seed=2316",
               "--max-iter=0", "--skip-preinit", "--optimizer=lbfgs", "--trained-pot-name=zero.sus2")
    assert not any(weights(root / "zero.sus2"))
    other = int(re.search(r"num_of_parameters: (\d+)", base)[1]) - 8 * 19 * 3
    fixed = ["--init-params=same", "--max-iter=2"]
    count = 0
    for n in range(1, 6):
        for group in combinations(names, n):
            terms = "".join(group)
            width = 3 * sum(dict(D=3, T=3, A=3, X=4, P=6)[c] for c in group)
            op = "lbfgs" if count % 2 else "bfgs"
            target = "subset" + terms + ".sus2"
            msg = cmd("train", "zero.sus2", "t.cfg", *fixed, "--optimizer=" + op,
                      "--directional-terms", ",".join(reversed(group)).lower(),
                      "--trained-pot-name=" + target)
            assert f"directional_terms={terms} columns={width} active_weights={8*width} stored_weights=456" in msg
            assert f"active_coordinates={other + 8*width}\n" in msg
            check_physical(root / target, terms)
            if terms in ("AX", "TX", "AP", "TP"):
                cmd("train", target, "t.cfg", *fixed, "--optimizer=lbfgs",
                    "--directional-terms=" + terms, "--trained-pot-name=resume.sus2")
                check_physical(root / "resume.sus2", terms)
            count += 1
    for prev, terms in [("AX", "TX"), ("TX", "AX"), ("DX", "X"), ("P", "D")]:
        cmd("train", f"subset{prev}.sus2", "t.cfg", *fixed, "--directional-terms=" + terms,
            "--trained-pot-name=drop.sus2", reject=True)
    assert not (root / "drop.sus2").exists()
    msg = cmd("train", "subsetAX.sus2", "t.cfg", *fixed, "--optimizer=bfgs",
              "--directional-terms=A,X", "--bfgs-coordinate-normalization=efs-gn",
              "--bfgs-coordinate-probes=2", "--trained-pot-name=normalized.sus2")
    assert "optimizer coordinate physical roundtrip verified" in msg
    check_physical(root / "normalized.sus2", "AX")
    cmd("train", "X.sus2", "t.cfg", *fixed, "--directional-terms=P", reject=True)
    config = """schema_version: 1
model:
  kind: coordination-effect
  elements: [O, V]
  l_max: 3
  radial_channels: 2
  neighbor_cutoff: 4.4
  radial:
    basis_size: 3
  coordination:
    channels: 3
    body_order: 3
  interaction:
    channels: 2
    body_order: 3
"""
    (root / "topology.yaml").write_text(config.replace("  coordination:\n", "  coordination:\n    directional: X\n")
                                       + "output:\n  model: grouped.sus2\n")
    cmd("init-sh", "topology.yaml")
    assert len(weights(root / "grouped.sus2")) == 312
    (root / "train.yaml").write_text(config + """data:
  train: t.cfg
training:
  directional_terms: DX
  iterations: 1
output:
  directory: testdx
""")
    cmd("train", "train.yaml", "--check-config")
    result = cmd("train", "train.yaml")
    assert "directional_terms=DX columns=21 active_weights=168 stored_weights=312" in result
    assert len(weights(root / "testdx/final.sus2")) == 312
    (root / "continue.yaml").write_text("""schema_version: 1
training:
  profile: native-effect-v1
  directional_terms: DX
  iterations: 1
data:
  model: testdx/final.sus2
  train: t.cfg
output:
  directory: next
""")
    result = cmd("train", "continue.yaml")
    assert "directional_terms=DX columns=21 active_weights=168 stored_weights=312" in result
    assert len(weights(root / "next/final.sus2")) == 312
    print("native_effect_levels=5 trained_subsets=", count, "reloads=4 grouped_yaml=ok")

    # The coupled selector always deploys a joint physical bank. Only the
    # optimizer dimension and its basis depend on the three limits.
    def make_shape(l):
        return [f"--l-max={l}" if x.startswith("--l-max") else x for x in shape]

    for s, cols in enumerate((2, 7, 14, 26), 1):
        joint = f"joint{s}.sus2"
        cmd("init-sh", joint, *make_shape(s), "--directional-gate=P")
        new = f"lim{s}.sus2"
        cmd("init-sh", new, *make_shape(s), "--directional-limits", str(s))
        assert (root / new).read_bytes() == (root / joint).read_bytes()
        assert "version = 1.22.0" in (root / new).read_text()
        result = cmd("train", new, "t.cfg", "--init-params=random", "--init-random-seed=2316",
                     "--skip-preinit", "--max-iter=1", "--optimizer=lbfgs", f"--directional-limits={s}",
                     f"--trained-pot-name=fit{s}.sus2")
        assert f"directional_limits={s},{s},{s} columns={3*cols} active_weights={6*(s+1)*cols}" in result

    for value in ("", "0", "0,0,0", "-1", "1.0", "true", "1,,2", "3,", ",3,3", "1,2",
                  "1,2,3,4", "0,2,0", "2,0,2", "3,4,1", "2,1,4", "x", "9"*40):
        cmd("init-sh", "bad.sus2", *shape, "--directional-limits="+value, reject=True)
    for conflict in ("--directional-gate", "--directional-terms=D", "--directional-limits=2",
                     "--directional-gate-transverse=false", "--directional-gate-azimuth",
                     "--directional-gate-cross", "--directional-gate-joint",
                     "--directional-gate-l-max=1", "--effect-radial-layout=legacy",
                     "--superlinear-mode=radial-coefficient-gate"):
        cmd("init-sh", "bad.sus2", *shape, "--directional-limits=3", conflict, reject=True)
    cmd("init-sh", "bad.sus2", *shape, "--directional-limits", reject=True)
    assert not (root / "bad.sus2").exists()
    cmd("train", "X.sus2", "t.cfg", *fixed, "--directional-limits=3", reject=True)
    cmd("train", "zero.sus2", "t.cfg", *fixed, "--directional-limits=2", reject=True)
    cmd("train", "zero.sus2", "t.cfg", *fixed, "--directional-limits=2,3,4", reject=True)

    for lim, cols in (("0,3,2", 2), ("3,3,0", 3), ("1,3,2", 6), ("3,1,2", 5), ("3", 14)):
        target = f"lim-{lim}.sus2"
        msg = cmd("train", "zero.sus2", "t.cfg", *fixed, "--optimizer=lbfgs",
                  "--directional-limits="+lim, "--trained-pot-name="+target)
        assert f"columns={3*cols} active_weights={24*cols} stored_weights=456" in msg
        assert f"active_coordinates={other+24*cols}\n" in msg
        w = weights(root / target)
        assert len(w) == 456 and all(map(math.isfinite, w)) and any(w)
        for a in range(8):
            for g in range(3):
                row = w[57*a+g:57*(a+1):3]
                if lim == "0,3,2":
                    assert not any(row[2:])
                if lim == "3,3,0":
                    # (0,0,0) stays in the base gate. The three positive
                    # equal-rank (J,J,0) scalars survive, one per J and g.
                    assert all(row[k] for k in (13, 16, 18))
                    assert not any(row[:3]+row[9:13]+row[14:16]+row[17:18])
                    for j, axial, transverse in [(1,13,row[3:4]), (2,16,row[4:6]), (3,18,row[6:9])]:
                        for v in transverse:
                            assert math.isclose(v, (-1)**j*row[axial], rel_tol=3e-15)
        cmd("train", target, "t.cfg", "--max-iter=0", "--directional-limits="+lim,
            "--trained-pot-name=identity.sus2")
        assert w == weights(root / "identity.sus2")
        msg = cmd("train", target, "t.cfg", *fixed, "--optimizer=bfgs", "--directional-limits="+lim,
                  "--bfgs-coordinate-normalization=efs-gn", "--bfgs-coordinate-probes=2",
                  "--trained-pot-name=normalized.sus2")
        assert "optimizer coordinate physical roundtrip verified" in msg
    before = (root / "lim-3.sus2").read_bytes()
    cmd("init-sh", "lim-3.sus2", *shape, "--directional-limits=3", reject=True)
    cmd("train", "lim-3.sus2", "t.cfg", *fixed, "--directional-limits=3,3,2", reject=True)
    assert (root / "lim-3.sus2").read_bytes() == before
    cmd("train", "lim-3,3,0.sus2", "t.cfg", *fixed, "--directional-limits=3", "--trained-pot-name=expanded.sus2")
    cmd("train", "t.cfg", *shape, "--skip-preinit", "--max-iter=2", "--directional-limits=1,2,3",
        "--optimizer=lbfgs", "--trained-pot-name=inline.sus2")
    assert len(weights(root / "inline.sus2")) == 8*9*3

    (root / "limits.yaml").write_text(config + """training:
  directional_limits: "2,3,3"
output:
  model: grouped-limits.sus2
""")
    cmd("init-sh", "limits.yaml")
    assert len(weights(root / "grouped-limits.sus2")) == 456
    (root / "limits.yaml").write_text(config + """training:
  directional_limits: "2,3,3"
  iterations: 2
data:
  train: t.cfg
output:
  directory: fitlimits
""")
    cmd("train", "limits.yaml", "--check-config")
    cmd("train", "limits.yaml", "--check-config", "--directional-terms=X", reject=True)
    cmd("train", "limits.yaml", "--check-config", "--training.directional_limits=2,3,4", reject=True)
    assert "directional_limits=2,3,3 columns=36" in cmd("train", "limits.yaml")
    resume = """schema_version: 1
training:
  profile: native-effect-v1
  directional_limits: "2,3,3"
  iterations: 2
data:
  model: fitlimits/final.sus2
  train: t.cfg
output:
  directory: resumelimits
"""
    (root / "limits.yaml").write_text(resume.replace("2,3,3", "2,3,2"))
    cmd("train", "limits.yaml", reject=True)
    (root / "limits.yaml").write_text(resume)
    assert "directional_limits=2,3,3 columns=36" in cmd("train", "limits.yaml")
    print("limits=2,7,14,26 asymmetric=ok continuation=ok grouped=ok")

    # 1.24 uses direct [ell,k,column] coordinates. Repeating the selector
    # is optional for a saved checkpoint, but cannot change its meaning.
    cross = "--directional-channels=cross"
    cmd("init-sh", "same.sus2", *shape, "--directional-limits=3", "--directional-channels=same")
    assert (root / "same.sus2").read_bytes() == (root / "P.sus2").read_bytes()
    for s, width in ((2,64), (3,152), (4,302)):
        dest = f"wide{s}.sus2"
        cmd("init-sh", dest, "--l-max=4", "--k-max=8", "--two-layer-gate-k-rank=4",
            "--outer-k-rank=8", "--body-order=3", "--two-layer-gate-body-order=3",
            "--sh-factor-pruning=same-k", cross, f"--directional-limits={s}")
        text = (root / dest).read_text()
        assert "version = 1.24.0" in text and f"directional_gate_limits = {{{s},{s},{s}}}" in text
        assert len(weights(root / dest)) == 40*width and not any(weights(root / dest))
    for bad in ([cross], [cross,"--directional-gate=P"], [cross,"--directional-terms=DX"],
                ["--directional-limits=2","--directional-channels=bad"],
                ["--directional-limits=2",cross,"--superlinear-mode=radial-coefficient-gate"]):
        cmd("init-sh", "bad.sus2", *shape, *bad, reject=True)
    cmd("train", "zero.sus2", "t.cfg", *fixed, cross, "--directional-limits=3", reject=True)
    cmd("train", "t.cfg", *shape, "--directional-limits=3", "--directional-channels", "cross",
        "--init-params=random", "--init-random-seed=2316", "--skip-preinit", "--max-iter=2",
        "--optimizer=lbfgs", "--trained-pot-name=cross.sus2")
    bank = weights(root / "cross.sus2")
    assert len(bank) == 8*90 and all(map(math.isfinite,bank)) and any(bank)
    cmd("train", "cross.sus2", "t.cfg", "--max-iter=0", "--trained-pot-name=copy.sus2")
    assert weights(root / "copy.sus2") == bank
    info = cmd("train", "cross.sus2", "t.cfg", *fixed, "--optimizer=bfgs", "--trained-pot-name=re.sus2")
    assert "directional_channels=cross directional_limits=3,3,3 columns=90 active_weights=720 stored_weights=720" in info
    assert f"active_coordinates={other+720}\n" in info
    assert weights(root / "re.sus2") != bank
    for incompatible in ("--directional-limits=3,3,2", "--directional-channels=same", "--directional-gate=P",
                         "--directional-gate-joint", "--directional-gate-l-max=2", "--directional-terms=P"):
        cmd("train", "cross.sus2", "t.cfg", *fixed, incompatible, "--trained-pot-name=drop.sus2", reject=True)
    assert weights(root / "cross.sus2") == bank and not (root / "drop.sus2").exists()

    original = (root / "cross.sus2").read_text()
    field = "directional_gate_limits = {3,3,3}\n"
    for malformed in [original.replace(field,replacement) for replacement in
                      ("", field*2, field.replace("3,3,3","3"), field.replace("3,3,3","2,2,2"),
                       field.replace("3,3,3","3,3,4"), field.replace("3,3,3","3,0,1"),
                       field.replace("3,3,3","1,3,2"), field.replace("3,3,3","3,3,3,3"))] + [
            original.replace("1.24.0","1.22.0"), original.replace("1.24.0","1.23.0"),
            original.replace("directional_gate_weight_count = 720","directional_gate_weight_count = 719"),
            original.replace("directional_gate_weights = {", "directional_gate_weights = {nan,")]:
        (root / "malformed.sus2").write_text(malformed)
        cmd("roundtrip-model-dev", "malformed.sus2", "forbidden.sus2", reject=True)
    (root / "channels.yaml").write_text(config + """training:
  directional_channels: cross
  directional_limits: "2,3,3"
  iterations: 2
data:
  train: t.cfg
output:
  directory: crossdir
""")
    cmd("train", "channels.yaml", "--check-config")
    cmd("train", "channels.yaml")
    (root / "channels.yaml").write_text(resume.replace("fitlimits","crossdir")
                                      .replace("resumelimits","resumechannels").replace('  directional_limits: "2,3,3"\n',""))
    assert "directional_channels=cross directional_limits=2,3,3" in cmd("train", "channels.yaml")
    print("cross_channels=64,152,302 direct_weights=2560,6080,12080 reload=ok malformed=ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(sys.argv[1]).resolve(), Path(tmp))
