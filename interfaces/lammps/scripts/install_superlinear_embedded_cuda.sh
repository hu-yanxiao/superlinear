#!/usr/bin/env bash
# Installs both standalone backends into an isolated LAMMPS source tree.
# The CUDA kernels use the runtime API directly and do not require Kokkos.
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "Usage: $0 /path/to/isolated/lammps-source" >&2
  exit 2
fi
pkg_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
lammps_root=$(cd "$1" && pwd -P)
files=("$pkg_root/ML-SUS2/sus2_sl_cuda_wbn.cuh" "$pkg_root/ML-SUS2/sus2_sl_cuda.cu" "$pkg_root/ML-SUS2/sus2_sl_cuda_mix.cuh" "$pkg_root/ML-SUS2/sus2_sl_cuda_graph.cuh")
makefile="$pkg_root/MAKE/OPTIONS/Makefile.ml_sus2_embedded_cuda"
for file in "${files[@]}" "$makefile"; do
  [[ -f "$file" ]] || { echo "Missing standalone CUDA source: $file" >&2; exit 2; }
done
bash "$pkg_root/scripts/install_superlinear_embedded_cpu.sh" "$lammps_root"
cp "${files[@]}" "$lammps_root/src/"
cp "${files[@]}" "$lammps_root/src/ML-SUS2/"
cp "$makefile" "$lammps_root/src/MAKE/OPTIONS/"
echo "CUDA build: make -C $lammps_root/src ml_sus2_embedded_cuda -j 4"
echo "The CUDA executable also includes sus2/embedded for CPU runs."
