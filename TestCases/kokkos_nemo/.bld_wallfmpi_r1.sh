#!/usr/bin/env bash
# round 262: rebuild build-kokkos-strict-mpi SU2_CFD at HEAD (review-52 step 5, NP=2 gate)
# Lives under TestCases/kokkos_nemo/ (per review 53); resolve the repo root from here.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)" || exit 2
cd "$ROOT" || exit 2
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export PYTHONPATH="$ROOT/externals/meson${PYTHONPATH:+:$PYTHONPATH}"
OUT="$ROOT/validation_logs/2026-11-29_2a-force/build-wallf-strict-mpi-r1.log"
ninja -C "$ROOT/build-kokkos-strict-mpi" -j10 SU2_CFD/src/SU2_CFD > "$OUT" 2>&1
rc=$?
echo "BUILD rc=$rc (see $OUT)"
tail -5 "$OUT"
exit $rc
