#!/usr/bin/env bash
# review-57 step 7 (r287): rerun 4.6-AnalyzeInv queue step 2 with the fixed check.sh, -r2 logs.
# Usage: .anlz_r2.sh <out-log> <case> <marker-token: exit|wall>
T0=$(cd "$(dirname "$0")/../.." && pwd)
cd "$T0"
export SU2_ROOT=$T0
export MESH_DIR=/home/mpr7366/software/AgenticTest/kk/meshes
export RUN_DIR=/home/mpr7366/software/AgenticTest/kk/runs
export BIN=$T0/build-kokkos-strict/SU2_CFD/src/SU2_CFD
export REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
OUT=${1:?out log}
CASE=${2:?case}
MARK=${3:?marker token}
case "$MARK" in
  exit) EXTRA='MARKER_ANALYZE= ( Exit );MARKER_ANALYZE_AVERAGE= AREA;HISTORY_OUTPUT= (ITER, RMS_RES, FLOW_COEFF)' ;;
  wall) EXTRA='MARKER_ANALYZE= ( Exit, Wall );MARKER_ANALYZE_AVERAGE= AREA;HISTORY_OUTPUT= (ITER, RMS_RES, FLOW_COEFF)' ;;
  *) echo "unknown marker token $MARK" >&2; exit 2 ;;
esac
echo "== G1-ANLZ r2 (review-57 step 7; fixed check.sh) case=$CASE start $(date -Is) ==" > "$OUT"
RUN_TAG=_anlz EXTRA_CFG="$EXTRA" bash TestCases/kokkos_nemo/check.sh "$CASE" >> "$OUT" 2>&1
echo "check rc=$? $(date -Is)" >> "$OUT"
python3 TestCases/kokkos_nemo/cmp_outputs.py \
  "$RUN_DIR/chk_${CASE}_anlz_NO" "$RUN_DIR/chk_${CASE}_anlz_YES" >> "$OUT" 2>&1
echo "cmp_outputs rc=$? $(date -Is)" >> "$OUT"
echo "done: $OUT"
