#!/usr/bin/env bash
# round 245: rebuild build-kokkos-strict-mpi SU2_CFD at HEAD (NP=2 gate needs the MPI binary)
# r243 attempt failed: mesonbuild import failed -> set PYTHONPATH to vendored meson (verified with ninja -n)
set -u
cd "$(dirname "$0")" || exit 2
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export PYTHONPATH="$PWD/externals/meson${PYTHONPATH:+:$PYTHONPATH}"
OUT=validation_logs/2026-11-29_item2-lambda/build-lam-strict-mpi-r245.log
ninja -C build-kokkos-strict-mpi -j10 SU2_CFD/src/SU2_CFD > "$OUT" 2>&1
rc=$?
echo "BUILD rc=$rc (see $OUT)" >> "$OUT"
echo "BUILD rc=$rc"
tail -5 "$OUT"
exit $rc
