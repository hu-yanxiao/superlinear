#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 && ( $# != 2 || ${2:-} != --cmake ) ]]; then
  echo "Usage: $0 /path/to/lammps [--cmake]" >&2
  exit 2
fi

LAMMPS_ROOT="$(cd "$1" && pwd)"
LAMMPS_SRC="$LAMMPS_ROOT/src"
PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -d "$LAMMPS_SRC" ]; then
  echo "LAMMPS source directory not found: $LAMMPS_SRC" >&2
  exit 2
fi

install -d "$LAMMPS_SRC/ML-SUS2"
install -d "$LAMMPS_SRC/KOKKOS"
install -d "$LAMMPS_SRC/MAKE/OPTIONS"

# The embedded and historical readers share one ZBL metadata parser. Copy
# the dependencies used by the embedded translation units along with them.
support=("$PKG_ROOT"/ML-SUS2/*.{cpp,h,inc}
         "$PKG_ROOT/../../dev_src/sus2_sl_ordered_rows.inc"
         "$PKG_ROOT/../../dev_src/sus2_sl_azimuth.h"
         "$PKG_ROOT/../../dev_src/sus2_sl_cross.h"
         "$PKG_ROOT/../../src/mlp/directional_options.h"
         "$PKG_ROOT/../../src/sus2_sl_warp.h")
for file in "${support[@]}"; do
  [[ -f "$file" ]] || { echo "Missing interface dependency: $file" >&2; exit 2; }
done
cp "${support[@]}" "$LAMMPS_SRC/ML-SUS2/"
if [[ ${2:-} != --cmake ]]; then
  # The traditional make route also installs sources in src/. Upstream
  # CMake explicitly rejects that layout, even if the copies are identical.
  cp "${support[@]}" "$LAMMPS_SRC/"
fi
cp "$PKG_ROOT"/ML-SUS2-KK/pair_sus2_mtp_kokkos.cpp \
   "$PKG_ROOT"/ML-SUS2-KK/pair_sus2_mtp_kokkos.h \
   "$PKG_ROOT"/ML-SUS2-KK/sus2_mtp_gate_cache_layout.h \
   "$PKG_ROOT"/ML-SUS2-KK/sus2_mtp_rank_phase_layout.h \
   "$LAMMPS_SRC/KOKKOS/"
cp "$PKG_ROOT"/MAKE/OPTIONS/Makefile.ml_sus2_* \
   "$LAMMPS_SRC/MAKE/OPTIONS/"

CMAKE_LIST="$LAMMPS_ROOT/cmake/CMakeLists.txt"
if [ -f "$CMAKE_LIST" ] && ! grep -Eq '^[[:space:]]*ML-SUS2[[:space:]]*$' "$CMAKE_LIST"; then
  tmp_file="$(mktemp)"
  awk '
    { print }
    /^[[:space:]]*ML-UF3[[:space:]]*$/ && ! inserted {
      print "  ML-SUS2"
      inserted = 1
    }
    END {
      if (! inserted) {
        exit 7
      }
    }
  ' "$CMAKE_LIST" > "$tmp_file" || {
    rm -f "$tmp_file"
    echo "Could not insert ML-SUS2 into $CMAKE_LIST; add it to the standard package list manually." >&2
    exit 7
  }
  cp "$CMAKE_LIST" "$CMAKE_LIST.bak_ml_sus2_$(date +%Y%m%d%H%M%S)"
  mv "$tmp_file" "$CMAKE_LIST"
fi

echo "Installed ML-SUS2 LAMMPS interface into $LAMMPS_ROOT"
if [[ ${2:-} == --cmake ]]; then
  echo "Configure the clean source with -DPKG_ML-SUS2=ON -DPKG_KOKKOS=ON"
else
  echo "CPU source files: $LAMMPS_SRC/ML-SUS2 and $LAMMPS_SRC"
fi
echo "Kokkos files: pair_sus2_mtp_kokkos.{cpp,h}, sus2_mtp_gate_cache_layout.h, and sus2_mtp_rank_phase_layout.h"
