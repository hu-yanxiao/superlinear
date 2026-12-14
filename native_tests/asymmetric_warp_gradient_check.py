"""Check E/F/stress and regularization gradients for each radial sharing layout."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
parser.add_argument('seed_helper', type=Path, help='compiled two_cutoff_seed_model.cpp')
args = parser.parse_args()
binary = args.binary.resolve()
config = Path(__file__).with_name("pure_w_regularization.cfg").resolve()

with TemporaryDirectory() as temp:
    for layout, sharing in (("mix", "LK"), ("mix", "K"), ("separate", "L"), ("separate", "pair"), ("effect-mix", "LK"),
                            ("legacy-effect", "L"), ("legacy-effect", "pair"),
                            ("legacy-static", "pair")):
        seed = Path(temp) / f"{layout}-{sharing}.sus2"
        options = ["--effect-radial-layout=mix-basis"] if "mix" in layout else []
        if layout in ("mix", "separate"):
            options.append("--superlinear-mode=radial-coefficient-gate")
        gate = [] if layout == "legacy-static" else [
            "--two-layer-gate-k-rank=2", "--two-layer-gate-body-order=2", "--two-layer-gate"]
        subprocess.run([binary, "init-sh", seed, *options, f"--scaling-map={sharing}",
                        "--radial-basis-type=RBChebyshev_sss_asym",
                        "--species-count=2",
                        "--l-max=1", "--k-max=3", "--radial-basis-size=3",
                        "--body-order=2", *gate,
                        "--outer-k-rank=2",
                        "--cutoff=4", "--angular-cutoff=3.5"], check=True)
        trained = seed.with_suffix(".trained.sus2")
        subprocess.run([args.seed_helper.resolve(), seed, trained], check=True)
        result = subprocess.run([binary, "check-loss-gradient-dev", trained, config,
                                 "--energy-weight=1", "--force-weight=0.5", "--stress-weight=0.1",
                                 "--radial-smooth=0.00001", "--radial-smooth-grid=8",
                                 "--gate-x-l2=0", "--displacement=1e-6",
                                 "--abs-tolerance=1e-7", "--rel-tolerance=1e-4"],
                                check=True, text=True, stdout=subprocess.PIPE)
        print(layout, sharing, result.stdout.splitlines()[-1])
