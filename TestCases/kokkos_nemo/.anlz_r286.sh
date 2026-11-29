#!/usr/bin/env bash
# review-57 step 7 (r286): rerun 4.6-AnalyzeInv queue (review-56 steps 2-7) with the fixed check.sh, -r2 logs.
# Substep: G1 analyze invwedge_ausm (ANLZ marker) + cmp_outputs NO vs YES.
T0=$(cd "$(dirname "$0")/../.." && pwd)
cd "$T0"
export SU2_ROOT=$T0
export MESH_DIR=$HOME/software/AgenticTest/kk/meshes
export RUN_DIR=$HOME/software/AgenticTest/kk/runs
export BIN=$T0/build-kokkos-strict/SU2_CFD/src/SU2_CFD
export REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
OUT=${1:?out log}
shift
bash TestCases/kokkos_nemo/check.sh "$@" >> "$OUT" 2>&1
rc=$?
echo "check.sh rc=$rc $(date -Is)" >> "$OUT"
if [ "$1" = invwedge_ausm ]; then :; fi
case "$1" in
  invwedge_ausm)
    python3 TestCases/kokkos_nemo/cmp_outputs.py \
      "$RUN_DIR/chk_invwedge_ausm_anlz_NO" "$RUN_DIR/chk_invwedge_ausm_anlz_YES" >> "$OUT" 2>&1
    echo "cmp_outputs rc=$? $(date -Is)" >> "$OUT" ;;
  axi_visccone)
    python3 TestCases/kokkos_nemo/cmp_outputs.py \
      "$RUN_DIR/chk_axi_visccone_anlz_NO" "$RUN_DIR/chk_axi_visccone_anlz_YES" >> "$OUT" 2>&1
    echo "cmp_outputs rc=$? $(date -Is)" >> "$OUT" ;;
esac
echo "done: $OUT"
exit "$rc"
