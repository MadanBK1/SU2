#!/usr/bin/env bash
# review-54 queue step 6 (4.6-ILUn): NP=2 strict-mpi G1.
set -u
export SU2_ROOT=${SU2_ROOT:-/home/mpr7366/software/AgenticTest/SU2}
S=$SU2_ROOT/TestCases/kokkos_nemo
MPIBIN=$SU2_ROOT/build-kokkos-strict-mpi/SU2_CFD/src/SU2_CFD
D=$SU2_ROOT/validation_logs/2026-11-29_ilun
F1="LINEAR_SOLVER_ILU_FILL_IN= 1"
export RUN_DIR=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
export MESH_DIR=${MESH_DIR:-/home/mpr7366/software/AgenticTest/kk/meshes}
NP=2 BIN=$MPIBIN REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_ilun1np2 EXTRA_CFG="$F1" bash $S/check.sh super_cat > "$D/g1-ilun1np2-r1.log" 2>&1
echo "check.sh rc=$?" >> "$D/g1-ilun1np2-r1.log"
tail -12 "$D/g1-ilun1np2-r1.log"
