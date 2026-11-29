#!/usr/bin/env bash
# review-54 queue step 7b (4.6-ILUn): NF super_cat with F1 (r2: r1 was killed by the loop's 10-min background limit; r1 kept archived).
set -u
export SU2_ROOT=${SU2_ROOT:-/home/mpr7366/software/AgenticTest/SU2}
S=$SU2_ROOT/TestCases/kokkos_nemo
D=$SU2_ROOT/validation_logs/2026-11-29_ilun
export RUN_DIR=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
export MESH_DIR=${MESH_DIR:-/home/mpr7366/software/AgenticTest/kk/meshes}
CASE=super_cat K=10 ITERS="11 100" EXTRA_CFG="LINEAR_SOLVER_ILU_FILL_IN= 1" bash $S/check_noisefloor.sh > "$D/nf-ilun1-r2.log" 2>&1
echo "nf rc=$?" >> "$D/nf-ilun1-r2.log"
tail -8 "$D/nf-ilun1-r2.log"
