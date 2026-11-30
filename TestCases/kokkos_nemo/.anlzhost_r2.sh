#!/usr/bin/env bash
# review-57 step 7 (r289): rerun 4.6-AnalyzeInv queue step 3 (control) with the fixed check.sh, -r2 log.
# Usage: .anlzhost_r2.sh <out-log>
T0=$(cd "$(dirname "$0")/../.." && pwd)
cd "$T0"
export SU2_ROOT=$T0
export MESH_DIR=/home/mpr7366/software/AgenticTest/kk/meshes
export RUN_DIR=/home/mpr7366/software/AgenticTest/kk/runs
export BIN=$T0/build-kokkos-strict/SU2_CFD/src/SU2_CFD
export REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
OUT=${1:?out log}
ANLZ='MARKER_ANALYZE= ( Exit );MARKER_ANALYZE_AVERAGE= AREA;HISTORY_OUTPUT= (ITER, RMS_RES, FLOW_COEFF)'
echo "== G1-ANLZHOST r2 (review-57 step 7 / review-56 step 3; control SU2_KOKKOS_NEMO_ANALYZE_HOST=1) start $(date -Is) ==" > "$OUT"
SU2_KOKKOS_NEMO_ANALYZE_HOST=1 RUN_TAG=_anlzhost EXTRA_CFG="$ANLZ" bash TestCases/kokkos_nemo/check.sh invwedge_ausm >> "$OUT" 2>&1
echo "check rc=$? $(date -Is)" >> "$OUT"
echo "done: $OUT"
