#!/usr/bin/env bash
# review-54 queue step 4 (4.6-ILUn): A/B precond verify (non-bitwise must be 0).
set -u
export SU2_ROOT=${SU2_ROOT:-/home/mpr7366/software/AgenticTest/SU2}
S=$SU2_ROOT/TestCases/kokkos_nemo
STRICT=$SU2_ROOT/build-kokkos-strict/SU2_CFD/src/SU2_CFD
D=$SU2_ROOT/validation_logs/2026-11-29_ilun
F1="LINEAR_SOLVER_ILU_FILL_IN= 1"
export RUN_DIR=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
export MESH_DIR=${MESH_DIR:-/home/mpr7366/software/AgenticTest/kk/meshes}
SU2_KOKKOS_PRECOND_VERIFY=1 BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_ilun1ab EXTRA_CFG="$F1" bash $S/check.sh super_cat > "$D/ab-ilun1-r1.log" 2>&1
echo "check.sh rc=$?" >> "$D/ab-ilun1-r1.log"
tail -25 "$D/ab-ilun1-r1.log"
