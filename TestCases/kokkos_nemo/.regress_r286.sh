#!/usr/bin/env bash
# review-57 step 6 (r286): strict regress, default 19-case list, new viscous Jacobian on both sides.
T0=$(cd "$(dirname "$0")/../.." && pwd)
cd "$T0"
export SU2_ROOT=$T0
export MESH_DIR=$HOME/software/AgenticTest/kk/meshes
export RUN_DIR=$HOME/software/AgenticTest/kk/runs
export BIN=$T0/build-kokkos-strict/SU2_CFD/src/SU2_CFD
export REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
OUT=${1:-validation_logs/2026-11-29_viscjac/g1-viscjac-regress-r1.log}
shift || true
bash TestCases/kokkos_nemo/check.sh "$@" > "$OUT" 2>&1
rc=$?
echo "regress rc=$rc $(date -Is)" >> "$OUT"
echo "$OUT: regress rc=$rc"
exit "$rc"
