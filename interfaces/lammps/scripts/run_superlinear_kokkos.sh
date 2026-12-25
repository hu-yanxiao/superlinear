#!/usr/bin/env bash
# Launch the native superlinear GPU backend with the accepted Table policy.
set -euo pipefail
task_script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -f "$task_script_dir/env-kokkos.sh" ]]; then
  source "$task_script_dir/env-kokkos.sh"
fi
task_binary=${SUS2_LAMMPS_KOKKOS_BINARY:-"$task_script_dir/lmp-kokkos.bin"}
if [[ -z ${SUS2_LAMMPS_KOKKOS_BINARY:-} && -x "$task_script_dir/lmp-kokkos-v100.bin" ]] &&
   command -v nvidia-smi >/dev/null 2>&1; then
  # A Kokkos build targets a single CUDA architecture. Query only at
  # startup, once per process, and preserve any explicit binary override.
  task_first_gpu=${CUDA_VISIBLE_DEVICES:-0}
  task_cap=$(nvidia-smi --id="${task_first_gpu%%,*}" --query-gpu=compute_cap \
             --format=csv,noheader,nounits 2>/dev/null || true)
  if [[ $task_cap == 7.0 ]]; then
    task_binary="$task_script_dir/lmp-kokkos-v100.bin"
  fi
fi
if [[ ! -x "$task_binary" ]]; then
  printf 'GPU executable not found: %s\nSet SUS2_LAMMPS_KOKKOS_BINARY to the built LAMMPS executable.\n' "$task_binary" >&2
  exit 2
fi
export SUS2_SL_KOKKOS_TABLE_CONTEXT=${SUS2_SL_KOKKOS_TABLE_CONTEXT:-1}
export SUS2_SL_KOKKOS_TABLE_PACKED=${SUS2_SL_KOKKOS_TABLE_PACKED:-1}
export SUS2_SL_KOKKOS_FORWARD_ROLE_SPECIALIZE=${SUS2_SL_KOKKOS_FORWARD_ROLE_SPECIALIZE:-1}
export SUS2_SL_KOKKOS_FORWARD_RADIAL_TILE=${SUS2_SL_KOKKOS_FORWARD_RADIAL_TILE:-0}
export SUS2_SL_KOKKOS_REVERSE_CENTER_REDUCE=${SUS2_SL_KOKKOS_REVERSE_CENTER_REDUCE:-0}
export SUS2_SL_KOKKOS_GENERIC=${SUS2_SL_KOKKOS_GENERIC:-0}
export SUS2_SL_KOKKOS_EFFECT_SEED_ROWS=${SUS2_SL_KOKKOS_EFFECT_SEED_ROWS:-1}
exec "$task_binary" "$@"
