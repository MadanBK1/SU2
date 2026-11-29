#!/usr/bin/env bash
# review-54 queue step 2 (4.6-ILUn): G1 strict bitwise for ILU(n>0) device build.
# F1 fill_in=1 on super_cat + invwedge_ausm; F2 fill_in=2 on super_cat.
set -u
export SU2_ROOT=${SU2_ROOT:-/home/mpr7366/software/AgenticTest/SU2}
S=$SU2_ROOT/TestCases/kokkos_nemo
STRICT=$SU2_ROOT/build-kokkos-strict/SU2_CFD/src/SU2_CFD
D=$SU2_ROOT/validation_logs/2026-11-29_ilun
F1="LINEAR_SOLVER_ILU_FILL_IN= 1"
F2="LINEAR_SOLVER_ILU_FILL_IN= 2"
export RUN_DIR=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
export MESH_DIR=${MESH_DIR:-/home/mpr7366/software/AgenticTest/kk/meshes}
BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_ilun1 EXTRA_CFG="$F1" bash $S/check.sh super_cat invwedge_ausm > "$D/g1-ilun1-r1.log" 2>&1
echo "check.sh rc=$?" >> "$D/g1-ilun1-r1.log"
tail -12 "$D/g1-ilun1-r1.log"
BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_ilun2 EXTRA_CFG="$F2" bash $S/check.sh super_cat > "$D/g1-ilun2-r1.log" 2>&1
echo "check.sh rc=$?" >> "$D/g1-ilun2-r1.log"
tail -12 "$D/g1-ilun2-r1.log"
