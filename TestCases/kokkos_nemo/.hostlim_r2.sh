#!/bin/bash
# hostlim rerun (review-46 step 3): invwedge_roe must print the HOST limiter
export SU2_ROOT=/home/mpr7366/software/AgenticTest/SU2
export STRICT=/home/mpr7366/software/AgenticTest/SU2/build-kokkos-strict/SU2_CFD/src/SU2_CFD
export MESH_DIR=/home/mpr7366/software/AgenticTest/kk/meshes
export RUN_DIR=/home/mpr7366/software/AgenticTest/kk/runs
mkdir -p "$RUN_DIR"
cd /home/mpr7366/software/AgenticTest/SU2
BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_hostlim SU2_KOKKOS_NEMO_HOST=lim \
  bash TestCases/kokkos_nemo/check.sh invwedge_roe > validation_logs/2026-11-28_zc2b-devsym/g1-hostlim-r2.log 2>&1
echo rc=$?
