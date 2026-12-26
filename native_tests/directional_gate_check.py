"""Native mixed-derivative, I/O, source orientation and dimer regression checks."""
import argparse
import json
import math
from pathlib import Path
import re
from subprocess import run, PIPE, STDOUT
from tempfile import TemporaryDirectory


def invoke(*command, reject=False):
    result = run(command, stdout=PIPE, stderr=STDOUT, text=True)
    if reject:
        assert result.returncode > 0, (command, result.stdout)
    else:
        assert result.returncode == 0, (command, result.stdout)
    return result.stdout


def series(line):
    return list(map(float, line.strip("{}").split(",")))


def compare(a, b):
    assert len(a) == len(b) and all(math.isfinite(n) for n in a+b)
    return max(abs(x-y) for x, y in zip(a, b))


def predict(path, cfg):
    out = path.with_suffix(".json")
    invoke(args.predict, path, cfg, out)
    row = json.loads(out.read_text())["records"][0]
    return [row["energy"]] + sum(row["forces"]+row["plus_stress"], [])


def check(tmp, name, options, projection_width, order=2, transverse=False, jmax=None, azimuth=False, cross=False, joint=False):
    jmax = order if jmax is None else jmax
    base = tmp / f"{name}.sus2"
    model = tmp / f"{name}-seed.sus2"
    baseline = tmp / "old.sus2"
    off = tmp / "zero.sus2"
    restored = tmp / "restored.sus2"
    cmd = ["--effect-radial-layout=mix-basis", "--species-count=2", "--scaling-map=LK",
           f"--l-max={order}", "--k-max=2", "--two-layer-gate-k-rank=3", "--outer-k-rank=2",
           "--radial-basis-size=3", "--two-layer-gate", "--body-order=3",
           "--two-layer-gate-body-order=3", "--cutoff=4.4", "--angular-cutoff=2.1",
           "--scaling=0.5", *options]
    direction = [f"--directional-gate-l-max={jmax}"]
    if transverse:
        direction.append("--directional-gate-transverse")
    if azimuth:
        direction.append("--directional-gate-azimuth")
    if joint:
        direction.append("--directional-gate-joint")
    elif cross:
        direction.append("--directional-gate-cross")
    cross = cross or joint
    azimuth = azimuth or cross
    invoke(args.binary, "init-sh", base, *cmd, *direction)
    invoke(args.binary, "init-sh", off, *cmd, "--directional-gate-l-max=0")
    invoke(args.binary, "init-sh", baseline, *cmd)
    assert off.read_bytes() == baseline.read_bytes()
    header = dict(row.split(" = ", 1) for row in base.read_text().splitlines() if " = " in row)
    adaptive_mode = "--superlinear-mode=radial-coefficient-gate" in cmd
    version = "1." + str(14 + int(adaptive_mode) + (8 if joint else 6 if cross else 4 if azimuth else 2*int(transverse))) + ".0"
    assert header["version"] == version
    row_width = 3*(jmax+jmax*(jmax+1)//2) if azimuth else 3*jmax*(2 if transverse else 1)
    azimuth_width = row_width
    if cross:
        row_width += 3*jmax*(jmax-1)*(jmax+1)//6
    cross_width = row_width
    if joint:
        row_width += 3*jmax*(jmax+1)//2
    expected = (order+1)*projection_width*row_width
    assert int(header["directional_gate_weight_count"]) == expected
    assert series(header["directional_gate_weights"]) == [0.0]*expected
    invoke(args.seed, base, model)
    if args.components and "--inner-readout" not in cmd and "--joint-readout" not in cmd:
        print(name, invoke(args.components, model, tmp / "cluster.cfg").strip())
    text = model.read_text()
    # Exercise a sizable directional response and unequal ordered-pair scales.
    weights = [math.sin(0.17+0.87*i) for i in range(expected)]
    text = re.sub(r"(?m)^directional_gate_weights = .*",
                  "directional_gate_weights = {"+", ".join(map(str, weights))+"}", text)
    model.write_text(text)
    invoke(args.binary, "roundtrip-model-dev", model, restored)
    off.write_text(re.sub(r"(?m)^directional_gate_weights = .*",
                          "directional_gate_weights = "+header["directional_gate_weights"], text))
    old = re.sub(r"(?m)^directional_gate_.*\n", "", text)
    old = old.replace("version = "+version, "version = "+("1.13.0" if adaptive_mode else "1.12.0"))
    baseline.write_text(old)
    if args.pullbacks:
        invoke(args.pullbacks, model, tmp / "periodic.cfg")
    if args.probe and cross:
        invoke(args.probe, model, tmp / "periodic.cfg")
    ref = predict(baseline, tmp / "cluster.cfg")
    assert compare(predict(off, tmp / "cluster.cfg"), ref) < 1e-10
    assert compare(predict(model, tmp / "dimer.cfg"), predict(baseline, tmp / "dimer.cfg")) < 1e-10
    active = predict(model, tmp / "cluster.cfg")
    assert compare(active, predict(restored, tmp / "cluster.cfg")) < 1e-10
    diff = compare(active, ref)
    assert diff > 1e-11, (name, diff)
    if transverse or azimuth:
        width = jmax*3
        def write_block(path, content, coeffs):
            content = re.sub(r"(?m)^directional_gate_weight_count = .*",
                             f"directional_gate_weight_count = {len(coeffs)}", content)
            path.write_text(re.sub(r"(?m)^directional_gate_weights = .*",
                            "directional_gate_weights = {"+", ".join(map(str, coeffs))+"}", content))
        axial = tmp / "axial.sus2"
        single = "1.15.0" if adaptive_mode else "1.14.0"
        write_block(axial, text.replace("version = "+version, "version = "+single),
                    [v for k,v in enumerate(weights) if k % row_width < width])
        write_block(off, text, [v if k % row_width < width else 0. for k,v in enumerate(weights)])
        axial_ref = predict(axial, tmp / "cluster.cfg")
        assert compare(axial_ref, predict(off, tmp / "cluster.cfg")) < 1e-10
        difference = compare(active, axial_ref)
        assert difference > 1e-12, (name, difference)
        print(name, "transverse change", difference)
        if cross:
            # Removing each new suffix and changing the version must agree
            # with padding the matching prefix in the new version with zero.
            widths = [(azimuth_width, 18)]
            if joint:
                widths.append((cross_width, 20))
            for keep, v in widths:
                prior = f"1.{v+int(adaptive_mode)}.0"
                prefix = tmp / "prefix.sus2"
                write_block(prefix, text.replace("version = "+version, "version = "+prior),
                            [w for k,w in enumerate(weights) if k % row_width < keep])
                write_block(off, text, [w if k % row_width < keep else 0. for k,w in enumerate(weights)])
                for cfg in ("cluster.cfg", "periodic.cfg"):
                    old_result = predict(prefix, tmp / cfg)
                    assert compare(predict(off, tmp / cfg), old_result) < 1e-10
                if keep < row_width:
                    assert compare(active, predict(off, tmp / "cluster.cfg")) > 1e-14
                    off.write_text(text.replace("version = "+version, "version = "+prior))
                    invoke(args.binary, "roundtrip-model-dev", off, restored, reject=True)
            for bad_key in ("directional_gate_cross", "directional_gate_joint"):
                off.write_text(text+"\n"+bad_key+" = true\n")
                invoke(args.binary, "roundtrip-model-dev", off, restored, reject=True)
                if args.embedded:
                    invoke(args.embedded, off, tmp / "cluster.cfg", reject=True)
        if azimuth:
            # Every 1.16/17 model embeds exactly by tying the m weights
            # within each J of each response row. J=1 has identical width.
            aggregate = tmp / "aggregate.sus2"
            tied = tmp / "tied.sus2"
            previous = "1.17.0" if adaptive_mode else "1.16.0"
            collapsed, expanded = [], []
            for first in range(0,expected,row_width):
                row = weights[first:first+2*width]
                collapsed.extend(row)
                expanded.extend(row[:width])
                for j in range(jmax):
                    expanded.extend(row[width+j*3:width+(j+1)*3]*(j+1))
                expanded.extend([0.]*(row_width-azimuth_width))
            write_block(aggregate, text.replace("version = "+version, "version = "+previous), collapsed)
            write_block(tied, text, expanded)
            assert ("version = "+version+"\n") in restored.read_text()
            for cfg in ("cluster.cfg", "periodic.cfg"):
                reference = predict(aggregate, tmp / cfg)
                assert compare(reference, predict(tied, tmp / cfg)) < 1e-10
            if jmax > 1:
                assert compare(active, predict(tied, tmp / "cluster.cfg")) > 1e-12
                off.write_text(text.replace("version = "+version,"version = "+previous))
                invoke(args.binary, "roundtrip-model-dev", off, restored, reject=True)
                if args.embedded:
                    invoke(args.embedded, off, tmp / "cluster.cfg", reject=True)
        for bad in [text.replace("version = "+version,"version = "+single),
                    text + "\nversion = " + version + "\n",
                    text + "\ndirectional_gate_transverse = true\n",
                    text + "\ndirectional_gate_l_max = 1\n",
                    text.replace("directional_gate_l_max =", "\ndirectional_gate_l_max ="),
                    re.sub(r"(?m)^directional_gate_weight_count = .*\n", "", text),
                    re.sub(r"directional_gate_weights = \{[^,]+,", "directional_gate_weights = {nan,", text),
                    axial.read_text().replace("version = "+single, "version = "+version)]:
            off.write_text(bad)
            invoke(args.binary, "roundtrip-model-dev", off, restored, reject=True)
            if args.embedded:
                invoke(args.embedded, off, tmp / "cluster.cfg", reject=True)
        if args.embedded:
            for cfg in ("cluster.cfg", "periodic.cfg"):
                reference = predict(model, tmp / cfg)
                for domains in (1,2):
                    out = invoke(args.embedded, model, tmp / cfg, str(domains))
                    row = json.loads(out.split("NATIVE_EFS_JSON ")[1].splitlines()[0])
                    value = [row["energy"]] + sum(row["forces"]+row["virial"], [])
                    err = compare(reference, value)
                    assert err < 1e-9, (name, cfg, domains, err)
    flags = ["--energy-weight=1", "--force-weight=0.5", "--stress-weight=0.4",
             "--gate-x-l2=0" if adaptive_mode else "--gate-x-l2=0.5",
             "--displacement=2e-6", "--abs-tolerance=1e-7", "--rel-tolerance=1e-5"]
    report = invoke(args.binary, "check-loss-gradient-direction-dev", model, tmp / "cluster.cfg", *flags)
    start = int(re.search(r"directional_gate_begin=(\d+)", report)[1])
    end = int(re.search(r"directional_gate_end=(\d+)", report)[1])
    assert end-start == expected
    invoke(args.binary, "check-loss-gradient-dev", model, tmp / "cluster.cfg", *flags,
           f"--coeff-start={start}", f"--coeff-end={end}")
    print(name, "B count", expected, "EFS change", diff, report.split("abs_err=")[-1].strip())
    if name == "full":
        # A topology with element initialization may store its metadata
        # before either readout field. Never silently substitute default weights.
        before = predict(model, tmp / "cluster.cfg")
        metadata = "scaling_elements = {O, V}\nscaling_init = element-radii\n"
        for key in ("species_coeffs =", "moment_coeffs ="):
            moved = text.replace(key, metadata + key, 1)
            assert moved != text
            model.write_text(moved)
            assert compare(predict(model, tmp / "cluster.cfg"), before) < 1e-10
        for bad in (re.sub(r"(?m)^species_coeffs = .*$", "", moved),
                    re.sub(r"(?m)^moment_coeffs = .*$", "", moved),
                    moved + "\nspecies_coeffs = {1, 1}\n"):
            assert bad != moved
            model.write_text(bad)
            invoke(args.binary, "roundtrip-model-dev", model, restored, reject=True)
        model.write_text(text)
    if name == "effect":
        for flag in ("--directional-gate-cross", "--directional-gate-joint"):
            invoke(args.binary, "init-sh", restored, *cmd, flag, reject=True)
            invoke(args.binary, "init-sh", restored, *cmd, flag+"=bad", "--directional-gate-l-max=2", reject=True)
        for invalid in ("--directional-gate-azimuth", "--directional-gate-azimuth=bad"):
            invoke(args.binary, "init-sh", restored, *cmd, invalid, reject=True)
        invoke(args.binary, "init-sh", restored, *cmd, "--directional-gate-azimuth",
               "--directional-gate-l-max=5", reject=True)
        for invalid in ["true", "bad"]:
            invoke(args.binary, "init-sh", restored, *cmd, f"--directional-gate-transverse={invalid}", reject=True)
        for bad in [text.replace("1.14.0", "1.12.0"),
                    text.replace("directional_gate_l_max = 2", "directional_gate_l_max = 3"),
                    text.replace("directional_gate_l_max = 2", "directional_gate_l_max = 1.2"),
                    text.replace("directional_gate_weight_count = ", "directional_gate_weight_count = 2"),
                    text.replace("directional_gate_weights = {", "directional_gate_weights = {nan, "),
                    text.replace("directional_gate_weights = {", "directional_gate_weights = {1, "),
                    text+"directional_gate_l_max = 1\n", text+"\ndirectional_gate_l_max = 1\n", text+"\ndirectional_gate_extra = 1\n",
                    re.sub(r"(?m)^directional_gate_weights = .*\n", "", text)]:
            model.write_text(bad)
            invoke(args.binary, "roundtrip-model-dev", model, restored, reject=True)
        for invalid in ["-1", "1.5", "3"]:
            invoke(args.binary, "init-sh", restored, *cmd, f"--directional-gate-l-max={invalid}", reject=True)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
parser.add_argument("seed", type=Path, help="compiled two_cutoff_seed_model.cpp")
parser.add_argument("predict", type=Path, help="compiled two_cutoff_predict.cpp")
parser.add_argument("--embedded", type=Path, help="optional embedded_efs.cpp domain check")
parser.add_argument("--probe", type=Path, help="optional directional_prediction.cpp AD comparison")
parser.add_argument("--pullbacks", type=Path, help="optional directional_pair_training.cpp mixed-gradient probe")
parser.add_argument("--components", type=Path, help="optional directional_linear_components.cpp probe")
args = parser.parse_args()
adaptive = ["--superlinear-mode=radial-coefficient-gate"]
with TemporaryDirectory() as temp:
    tmp = Path(temp)
    cfg = Path(__file__).with_name("pure_w_regularization.cfg").read_text()
    cfg = cfg.replace("2.47 1.19 3.06", "2.32 1.36 2.01").replace("3.81 2.68 1.97", "2.02 2.89 1.47")
    cfg = cfg.replace("5.08 3.33 4.44", "3.75 3.41 2.81")
    (tmp / "cluster.cfg").write_text(cfg)
    dimer = re.sub(r"(?m)^ [34] [01] .*\n", "", cfg.replace("       4\n", "       2\n"))
    (tmp / "dimer.cfg").write_text(dimer)
    (tmp / "periodic.cfg").write_text(cfg.replace("9.0000000000", "3.9000000000"))
    check(tmp, "effect", [], 2)
    check(tmp, "effect-tanh", ["--effect-gate-projection=tanh-gate", "--readout-mode=species"], 2, 4)
    check(tmp, "full", adaptive+["--two-layer-gate-decoupled-scaling"], 6)
    check(tmp, "shared-o", adaptive+["--adaptive-radial-projection=shared-o",
          "--adaptive-radial-activation=tanh", "--adaptive-radial-amplitude-mode=species"], 3)
    check(tmp, "rank-one", adaptive+["--adaptive-radial-projection=shared-n", "--inner-readout"], 2)
    check(tmp, "shared-n", adaptive+["--adaptive-radial-projection=shared-n",
          "--adaptive-radial-shared-n-rank=2", "--tensor-message-lmax=2", "--joint-readout"], 4)
    check(tmp, "transverse-linear", [], 2, transverse=True)
    check(tmp, "transverse-tanh", ["--effect-gate-projection=tanh-gate", "--readout-mode=species"],
          2, 4, transverse=True, jmax=3)
    check(tmp, "transverse-full", adaptive+["--two-layer-gate-decoupled-scaling"], 6, transverse=True)
    check(tmp, "transverse-shared-o", adaptive+["--adaptive-radial-projection=shared-o",
          "--adaptive-radial-activation=tanh", "--adaptive-radial-amplitude-mode=species"], 3, transverse=True)
    check(tmp, "transverse-rank-one", adaptive+["--adaptive-radial-projection=shared-n",
          "--inner-readout"], 2, transverse=True)
    check(tmp, "transverse-shared-n", adaptive+["--adaptive-radial-projection=shared-n",
          "--adaptive-radial-shared-n-rank=2", "--tensor-message-lmax=2", "--joint-readout"], 4, transverse=True)
    check(tmp, "azimuth-j1", [], 2, jmax=1, azimuth=True)
    check(tmp, "azimuth-linear", [], 2, 4, azimuth=True)
    check(tmp, "azimuth-tanh", ["--effect-gate-projection=tanh-gate", "--readout-mode=species"],
          2, 4, transverse=True, jmax=3, azimuth=True)
    check(tmp, "azimuth-full", adaptive+["--two-layer-gate-decoupled-scaling"], 6, azimuth=True)
    check(tmp, "azimuth-shared-o", adaptive+["--adaptive-radial-projection=shared-o",
          "--adaptive-radial-activation=tanh", "--adaptive-radial-amplitude-mode=species"], 3, 3, azimuth=True)
    check(tmp, "azimuth-rank-one", adaptive+["--adaptive-radial-projection=shared-n",
          "--inner-readout"], 2, azimuth=True)
    check(tmp, "azimuth-shared-n", adaptive+["--adaptive-radial-projection=shared-n",
          "--adaptive-radial-shared-n-rank=2", "--tensor-message-lmax=2", "--joint-readout"], 4, azimuth=True)

    for suffix in ("cross", "joint"):
        mode = {suffix: True}
        check(tmp, suffix+"-j1", [], 2, jmax=1, **mode)
        check(tmp, suffix+"-linear", [], 2, 4, **mode)
        check(tmp, suffix+"-tanh", ["--effect-gate-projection=tanh-gate",
              "--readout-mode=species"], 2, 4, jmax=3, **mode)
        check(tmp, suffix+"-full", adaptive+["--two-layer-gate-decoupled-scaling"], 6, **mode)
        check(tmp, suffix+"-shared-o", adaptive+["--adaptive-radial-projection=shared-o",
              "--adaptive-radial-activation=tanh", "--adaptive-radial-amplitude-mode=species"], 3, 3, **mode)
        check(tmp, suffix+"-rank-one", adaptive+["--adaptive-radial-projection=shared-n",
              "--inner-readout"], 2, **mode)
        check(tmp, suffix+"-shared-n", adaptive+["--adaptive-radial-projection=shared-n",
              "--adaptive-radial-shared-n-rank=2", "--tensor-message-lmax=2", "--joint-readout"], 4, **mode)

    # 1.24 optimizes coupled columns directly. Check nonzero channels on
    # both ends, mixed force/stress derivatives, short shells and self images.
    for limits, width, projection in [("1,2,2", 14, "linear"), ("2,2,0", 6, "tanh-gate"),
                                      ("0,2,1", 2, "linear"), ("2,1,3", 16, "tanh-gate")]:
        base = tmp / ("channels"+limits+".sus2")
        seeded = tmp / "seeded-channels.sus2"
        old = tmp / "channels-base.sus2"
        restored = tmp / "channels-copy.sus2"
        invoke(args.binary, "init-sh", base, "--directional-limits="+limits,
               "--directional-channels=cross", "--species-count=2", "--l-max=3", "--k-max=2",
               "--effect-gate-projection="+projection, "--readout-mode=species",
               "--two-layer-gate-k-rank=2", "--outer-k-rank=2", "--radial-basis-size=3",
               "--two-layer-gate-body-order=3", "--body-order=3", "--cutoff=4.4",
               "--angular-cutoff=2.1", "--scaling=0.5")
        invoke(args.seed, base, seeded)
        if args.components:
            print(limits, invoke(args.components, seeded, tmp / "periodic.cfg").strip())
        text = seeded.read_text()
        assert f"directional_gate_weight_count = {8*width}\n" in text
        old.write_text(re.sub(r"(?m)^directional_gate_.*\n", "", text)
                       .replace("version = 1.24.0", "version = 1.12.0"))
        invoke(args.binary, "roundtrip-model-dev", seeded, restored)
        assert compare(predict(seeded,tmp/"dimer.cfg"), predict(old,tmp/"dimer.cfg")) < 1.e-10
        active = predict(seeded,tmp/"periodic.cfg")
        assert compare(active, predict(restored,tmp/"periodic.cfg")) < 1.e-10
        assert compare(active, predict(old,tmp/"periodic.cfg")) > 1.e-12
        if args.probe:
            invoke(args.probe, seeded, tmp/"periodic.cfg")
        flags = ["--energy-weight=1", "--force-weight=0.5", "--stress-weight=0.4",
                 "--gate-x-l2=0.5", "--displacement=2e-6", "--abs-tolerance=1e-7", "--rel-tolerance=1e-5"]
        report = invoke(args.binary, "check-loss-gradient-direction-dev", seeded, tmp/"cluster.cfg", *flags)
        start = int(re.search(r"directional_gate_begin=(\d+)", report)[1])
        invoke(args.binary,"check-loss-gradient-dev",seeded,tmp/"cluster.cfg",*flags,
               f"--coeff-start={start}",f"--coeff-end={start+8*width}")
        print("channel-pairs",limits,"B count",8*width,report.split("abs_err=")[-1].strip())
