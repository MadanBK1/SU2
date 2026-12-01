#!/usr/bin/env bash
# Review 58 step 2: G1 inverse-design CP gate (bitwise NO vs YES), invwedge_ausm.
set -u
cd "$(dirname "$0")/../.." || exit 1
export SU2_ROOT=/home/mpr7366/software/AgenticTest/SU2
export RUN_DIR=/home/mpr7366/software/AgenticTest/kk/runs
export BIN=$SU2_ROOT/build-kokkos-strict/SU2_CFD/src/SU2_CFD
export REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
export EXTRA_FILES=$RUN_DIR/TargetCp_invwedge.dat
export RUN_TAG=_invcp
export EXTRA_CFG="INV_DESIGN_CP= YES;HISTORY_OUTPUT= (ITER, RMS_RES, CP_DIFF)"
D=validation_logs/2026-12-01_invcp
LOG=$D/g1-invcp-r3.log
T=TestCases/kokkos_nemo
mkdir -p "$D"
{
  echo "### g1-invcp-r3 (review 58 step 2)"
  echo "### $(date)"
  echo "### env: BIN=$BIN REF_MODE=HOST RES_TOL=0 FIELD_TOL=0"
  echo "### EXTRA_FILES=$EXTRA_FILES RUN_TAG=_invcp"
  echo "### EXTRA_CFG=$EXTRA_CFG"
  echo "### git sha: $(git -C . log --oneline -1)"
  echo "===== check.sh invwedge_ausm ====="
  bash "$T/check.sh" invwedge_ausm
  echo "check.sh rc=$?"
  echo "===== cmp_outputs.py (NO vs YES) ====="
  python3 "$T/cmp_outputs.py" "$RUN_DIR/chk_invwedge_ausm_invcp_NO" "$RUN_DIR/chk_invwedge_ausm_invcp_YES"
  echo "cmp_outputs rc=$?"
  echo "===== last 2 rows of convergence.dat (NO) ====="
  tail -2 "$RUN_DIR/chk_invwedge_ausm_invcp_NO/convergence.dat"
  echo "===== last 2 rows of convergence.dat (YES) ====="
  tail -2 "$RUN_DIR/chk_invwedge_ausm_invcp_YES/convergence.dat"
  echo "### DONE rc=$?"
} > "$LOG" 2>&1
echo "log written: $LOG (helper rc=$?)"
