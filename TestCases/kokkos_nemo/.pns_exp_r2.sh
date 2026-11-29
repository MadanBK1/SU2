#!/usr/bin/env bash
# rerun of g1-pns-exp-r1 with the new EXPECT key viscper_ausm_exp (review 37 step 4a fallback)
set -u
cd "$(dirname "$0")/../.." || exit 2
export SU2_ROOT="$PWD"
export MESH_DIR="$HOME/software/AgenticTest/kk/meshes"
export RUN_DIR="$HOME/software/AgenticTest/kk/runs"
OUT="$PWD/validation_logs/2026-11-27_4.6-PeriodicNS"
env BIN="$PWD/build-kokkos-strict/SU2_CFD/src/SU2_CFD" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 \
  RUN_TAG=_exp EXTRA_CFG="TIME_DISCRE_FLOW= EULER_EXPLICIT" \
  bash TestCases/kokkos_nemo/check.sh viscper_ausm > "$OUT/g1-pns-exp-r2.log" 2>&1
echo "RC=$?"
