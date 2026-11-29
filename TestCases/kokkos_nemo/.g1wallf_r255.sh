#!/usr/bin/env bash
# review 52 step 2: G1 + force gate (super_cat, strict, RUN_TAG=_wallf) + cmp_outputs bitwise
set -u
cd "$(dirname "$0")/../.." || exit 2
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export SU2_ROOT="$PWD"
export MESH_DIR="$HOME/software/AgenticTest/kk/meshes"
export RUN_DIR="$HOME/software/AgenticTest/kk/runs"
FX="HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF, HEAT);OUTPUT_PRECISION= 17;OUTPUT_FILES= (RESTART_ASCII, PARAVIEW_ASCII, SURFACE_CSV)"
OUT="$PWD/validation_logs/2026-11-29_2a-force"
LOG="$OUT/g1-wallf-super_cat-r1.log"
mkdir -p "$OUT"
env BIN="$PWD/build-kokkos-strict/SU2_CFD/src/SU2_CFD" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 \
  RUN_TAG=_wallf EXTRA_CFG="$FX" \
  timeout 3600 bash TestCases/kokkos_nemo/check.sh super_cat > "$LOG" 2>&1
rc1=$?
env SU2_ROOT="$SU2_ROOT" MESH_DIR="$MESH_DIR" RUN_DIR="$RUN_DIR" \
  python3 TestCases/kokkos_nemo/cmp_outputs.py "$RUN_DIR/chk_super_cat_wallf_NO" "$RUN_DIR/chk_super_cat_wallf_YES" >> "$LOG" 2>&1
rc2=$?
echo "g1 rc=$rc1 cmp rc=$rc2"
tail -25 "$LOG"
exit $(( rc1 != 0 || rc2 != 0 ))
