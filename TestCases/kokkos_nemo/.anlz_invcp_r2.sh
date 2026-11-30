#!/usr/bin/env bash
# review-57 step 7 (r290): 4.6-AnalyzeInv r2 substep 4 (inverse design) with the fixed check.sh.
# 4a: _tgt run -> surface_flow.csv (NO run, REF_MODE=HOST all-host) -> TargetCp.dat (scale 1.05)
# 4b: _invcp run (INV_DESIGN_CP= YES, EXTRA_FILES=TargetCp.dat) + cmp_outputs NO vs YES
# Usage: .anlz_invcp_r2.sh <out-log>
T0=$(cd "$(dirname "$0")/../.." && pwd)
cd "$T0"
export SU2_ROOT=$T0
export MESH_DIR=/home/mpr7366/software/AgenticTest/kk/meshes
export RUN_DIR=/home/mpr7366/software/AgenticTest/kk/runs
export BIN=$T0/build-kokkos-strict/SU2_CFD/src/SU2_CFD
export REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
TC=$T0/TestCases/kokkos_nemo
OUT=${1:?out log}
{
echo "== G1-TGT r2 (4.6-AnalyzeInv substep 4a: surface CSV for TargetCp; RUN_TAG=_tgt) start $(date -Is) =="
RUN_TAG=_tgt EXTRA_CFG="OUTPUT_FILES= (RESTART, SURFACE_CSV)" bash $TC/check.sh invwedge_ausm
echo "4a rc=$? $(date -Is)"
echo "== make_targetcp.py (scale 1.05) from chk_invwedge_ausm_tgt_NO/surface_flow.csv =="
python3 $TC/make_targetcp.py $RUN_DIR/chk_invwedge_ausm_tgt_NO/surface_flow.csv $T0/validation_logs/2026-11-29_anlz/TargetCp.dat 1.05
echo "targetcp rc=$? $(date -Is)"
echo "== G1-INVCP r2 (4.6-AnalyzeInv substep 4b: INV_DESIGN_CP YES; RUN_TAG=_invcp) start $(date -Is) =="
EXTRA_FILES=$T0/validation_logs/2026-11-29_anlz/TargetCp.dat RUN_TAG=_invcp EXTRA_CFG="INV_DESIGN_CP= YES;HISTORY_OUTPUT= (ITER, RMS_RES, CP_DIFF);OUTPUT_FILES= (RESTART, SURFACE_CSV)" bash $TC/check.sh invwedge_ausm
echo "4b rc=$? $(date -Is)"
echo "== cmp_outputs _invcp NO vs YES (expect CP_DIFF non-zero and identical) =="
python3 $TC/cmp_outputs.py $RUN_DIR/chk_invwedge_ausm_invcp_NO $RUN_DIR/chk_invwedge_ausm_invcp_YES
echo "cmp rc=$? $(date -Is)"
} >> "$OUT" 2>&1
echo "done: $OUT"
