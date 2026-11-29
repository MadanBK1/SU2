#!/usr/bin/env bash
# review-54 queue step 5 (4.6-ILUn): ledger device vs host ILU(n>0) build.
set -u
export SU2_ROOT=${SU2_ROOT:-/home/mpr7366/software/AgenticTest/SU2}
S=$SU2_ROOT/TestCases/kokkos_nemo
STRICT=$SU2_ROOT/build-kokkos-strict/SU2_CFD/src/SU2_CFD
D=$SU2_ROOT/validation_logs/2026-11-29_ilun
F1="LINEAR_SOLVER_ILU_FILL_IN= 1"
export RUN_DIR=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
export MESH_DIR=${MESH_DIR:-/home/mpr7366/software/AgenticTest/kk/meshes}
SU2_KOKKOS_LEDGER=1 BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_ilun1 EXTRA_CFG="$F1" bash $S/check.sh super_cat > "$D/ledger-ilun1-r1.log" 2>&1
echo "check.sh rc=$?" >> "$D/ledger-ilun1-r1.log"
tail -12 "$D/ledger-ilun1-r1.log"
SU2_KOKKOS_LEDGER=1 SU2_KOKKOS_ILUN_HOST=1 BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_ilun1host EXTRA_CFG="$F1" bash $S/check.sh super_cat > "$D/ledger-ilun1host-r1.log" 2>&1
echo "check.sh rc=$?" >> "$D/ledger-ilun1host-r1.log"
tail -12 "$D/ledger-ilun1host-r1.log"
