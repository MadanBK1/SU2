#!/usr/bin/env bash
# review-52 step 6: wallf ledger (super_cat, strict, SU2_KOKKOS_LEDGER=1, RUN_TAG=_wallf)
set -u
cd "$(dirname "$0")/../.." || exit 2
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export SU2_ROOT="$PWD"
export MESH_DIR="$HOME/software/AgenticTest/kk/meshes"
export RUN_DIR="$HOME/software/AgenticTest/kk/runs"
FX="HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF, HEAT);OUTPUT_PRECISION= 17;OUTPUT_FILES= (RESTART_ASCII, PARAVIEW_ASCII, SURFACE_CSV)"
OUT="$PWD/validation_logs/2026-11-29_2a-force"
mkdir -p "$OUT"
env BIN="$PWD/build-kokkos-strict/SU2_CFD/src/SU2_CFD" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 \
  RUN_TAG=_wallf EXTRA_CFG="$FX" SU2_KOKKOS_LEDGER=1 \
  timeout 3600 bash TestCases/kokkos_nemo/check.sh super_cat > "$OUT/ledger-wallf-super_cat-r1.log" 2>&1
rc=$?
echo "ledger-wallf rc=$rc"
tail -25 "$OUT/ledger-wallf-super_cat-r1.log"
exit $rc
