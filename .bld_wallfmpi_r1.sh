#!/usr/bin/env bash
# round 261: rebuild build-kokkos-strict-mpi SU2_CFD at HEAD (review-52 step 5, NP=2 gate)
set -u
cd "$(dirname "$0")" || exit 2
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export PYTHONPATH="$PWD/externals/meson${PYTHONPATH:+:$PYTHONPATH}"
OUT=validation_logs/2026-11-29_2a-force/build-wallf-strict-mpi-r1.log
ninja -C build-kokkos-strict-mpi -j10 SU2_CFD/src/SU2_CFD > "$OUT" 2>&1
rc=$?
echo "BUILD rc=$rc (see $OUT)"
tail -5 "$OUT"
exit $rc
