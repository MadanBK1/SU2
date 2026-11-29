#!/bin/bash
# review-56 4.6-AnalyzeInv step 2: G1 analyze runs (strict, REF_MODE=HOST, RES_TOL=0 FIELD_TOL=0)
export SU2_ROOT=/home/mpr7366/software/AgenticTest/SU2
export MESH_DIR=/home/mpr7366/software/AgenticTest/kk/meshes
export RUN_DIR=/home/mpr7366/software/AgenticTest/kk/runs
export BIN=$SU2_ROOT/build-kokkos-strict/SU2_CFD/src/SU2_CFD
export REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
T=$SU2_ROOT/TestCases/kokkos_nemo
OUT=$SU2_ROOT/validation_logs/2026-11-29_anlz
mkdir -p "$OUT"
rm -f "$OUT/.g1-anlz-r1.done" "$OUT/.g1-anlz-visc-r1.done"  # no stale markers survive a rerun
ANLZ='MARKER_ANALYZE= ( Exit );MARKER_ANALYZE_AVERAGE= AREA;HISTORY_OUTPUT= (ITER, RMS_RES, FLOW_COEFF)'
ANLZV='MARKER_ANALYZE= ( Exit, Wall );MARKER_ANALYZE_AVERAGE= AREA;HISTORY_OUTPUT= (ITER, RMS_RES, FLOW_COEFF)'

echo "== G1-ANLZ start $(date -Is) ==" >> "$OUT/g1-anlz-r1.log"
RUN_TAG=_anlz EXTRA_CFG="$ANLZ" bash $T/check.sh invwedge_ausm >> "$OUT/g1-anlz-r1.log" 2>&1; rc1=$?
python3 $T/cmp_outputs.py "$RUN_DIR/chk_invwedge_ausm_anlz_NO" "$RUN_DIR/chk_invwedge_ausm_anlz_YES" >> "$OUT/g1-anlz-r1.log" 2>&1; rc2=$?
echo "G1-ANLZ check rc=$rc1 cmp rc=$rc2" >> "$OUT/g1-anlz-r1.log"
[ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] && touch "$OUT/.g1-anlz-r1.done"

echo "== G1-ANLZ-VISC start $(date -Is) ==" >> "$OUT/g1-anlz-visc-r1.log"
RUN_TAG=_anlz EXTRA_CFG="$ANLZV" bash $T/check.sh axi_visccone >> "$OUT/g1-anlz-visc-r1.log" 2>&1; rv1=$?
python3 $T/cmp_outputs.py "$RUN_DIR/chk_axi_visccone_anlz_NO" "$RUN_DIR/chk_axi_visccone_anlz_YES" >> "$OUT/g1-anlz-visc-r1.log" 2>&1; rv2=$?
echo "G1-ANLZ-VISC check rc=$rv1 cmp rc=$rv2" >> "$OUT/g1-anlz-visc-r1.log"
[ $rv1 -eq 0 ] && [ $rv2 -eq 0 ] && touch "$OUT/.g1-anlz-visc-r1.done"
rc=0; for x in $rc1 $rc2 $rv1 $rv2; do [ "$x" -ne 0 ] && rc=1; done
echo "ANLZ-G1 DONE rc=$rc $(date -Is)" >> "$OUT/g1-anlz-r1.log"
exit $rc
