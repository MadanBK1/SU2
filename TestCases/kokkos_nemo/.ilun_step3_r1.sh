#!/usr/bin/env bash
# review-54 queue step 3 (4.6-ILUn): kernel variant + host control for ILU(n>0) device build.
set -u
export SU2_ROOT=${SU2_ROOT:-/home/mpr7366/software/AgenticTest/SU2}
S=$SU2_ROOT/TestCases/kokkos_nemo
STRICT=$SU2_ROOT/build-kokkos-strict/SU2_CFD/src/SU2_CFD
D=$SU2_ROOT/validation_logs/2026-11-29_ilun
F1="LINEAR_SOLVER_ILU_FILL_IN= 1"
export RUN_DIR=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
export MESH_DIR=${MESH_DIR:-/home/mpr7366/software/AgenticTest/kk/meshes}
SU2_KOKKOS_ILU_BUILD=row BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_ilun1row EXTRA_CFG="$F1" bash $S/check.sh super_cat > "$D/g1-ilun1row-r1.log" 2>&1
echo "check.sh rc=$?" >> "$D/g1-ilun1row-r1.log"
tail -12 "$D/g1-ilun1row-r1.log"
SU2_KOKKOS_ILUN_HOST=1 BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_ilun1host EXTRA_CFG="$F1" bash $S/check.sh super_cat > "$D/g1-ilun1host-r1.log" 2>&1
echo "check.sh rc=$?" >> "$D/g1-ilun1host-r1.log"
tail -12 "$D/g1-ilun1host-r1.log"
