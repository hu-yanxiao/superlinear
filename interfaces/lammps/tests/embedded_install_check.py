#!/usr/bin/env python3
"""Verify the standalone installer leaves historical source/config intact."""
from pathlib import Path
import subprocess
import tempfile

installer = Path(__file__).resolve().parents[1]/"scripts/install_superlinear_embedded_cpu.sh"
with tempfile.TemporaryDirectory(prefix="sus2-embedded-install-") as temporary:
    root=Path(temporary)
    (root/"src/MAKE/OPTIONS").mkdir(parents=True)
    (root/"src/ML-SUS2").mkdir()
    (root/"src/pair.h").write_text("// LAMMPS test sentinel\n")
    protected={"src/sus2_mtp_zbl.h":"historical zbl\n",
               "src/ML-SUS2/sus2_mtp_zbl.h":"historical package zbl\n",
               "src/pair_sus2_mtp.cpp":"historical pair\n",
               "src/MAKE/OPTIONS/Makefile.ml_sus2_avx2":"historical make\n"}
    for path,text in protected.items(): (root/path).write_text(text)
    for repeat in range(2):
        subprocess.run(["bash",str(installer),str(root)],check=True,capture_output=True,text=True)
        for path,text in protected.items():
            assert (root/path).read_text()==text,path
    assert (root/"src/pair_sus2_embedded.cpp").exists()
    assert (root/"src/sus2_sl_zbl.h").exists()
    package = installer.parents[1]
    repo = installer.parents[3]
    shared = [repo/"dev_src/sus2_sl_azimuth.h", repo/"dev_src/sus2_sl_cross.h",
              repo/"src/sus2_sl_warp.h", repo/"src/mlp/directional_options.h"]
    cpu = [*shared, *(package/"ML-SUS2").glob("sus2_sl_*.inc"),
           *(package/"ML-SUS2").glob("sus2_sl_*.h")]
    gpu = [package/"ML-SUS2/sus2_sl_cuda.cu",
           package/"ML-SUS2/sus2_sl_cuda_graph.cuh", package/"ML-SUS2/sus2_sl_cuda_mix.cuh"]
    for directory in (root/"src", root/"src/ML-SUS2"):
        for header in cpu:
            assert (directory/header.name).read_bytes() == header.read_bytes(), header
        assert not (directory/"sus2_sl_cuda.cu").exists()
    cuda = installer.with_name("install_superlinear_embedded_cuda.sh")
    for repeat in range(2):
        subprocess.run(["bash",str(cuda),str(root)],check=True,capture_output=True,text=True)
        for path,text in protected.items():
            assert (root/path).read_text()==text,path
        for directory in (root/"src", root/"src/ML-SUS2"):
            for header in cpu+gpu:
                assert (directory/header.name).read_bytes() == header.read_bytes(),header
        target=Path("MAKE/OPTIONS/Makefile.ml_sus2_embedded_cuda")
        assert (root/"src"/target).read_bytes() == (package/target).read_bytes()
    assert not (root/"lib").exists(),"Unexpected external library installation"
    (root/"src/pair_sus2_superlinear.cpp").write_text("native wrapper sentinel\n")
    rejected=subprocess.run(["bash",str(installer),str(root)],capture_output=True,text=True)
    assert rejected.returncode!=0 and "separate source tree" in rejected.stderr
print("PASS: repeatable standalone CPU/CUDA install, historical files untouched, wrapper conflict rejected")
