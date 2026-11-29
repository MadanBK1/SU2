#!/usr/bin/env bash
# Round 227: review-44 step 4 — single-case FAIL (g1-limfix-hostlim, "expected stage line
# missing: stage limiter (VENKATAKRISHNAN): host") rerun with SU2_KOKKOS_STAGE_VERIFY=1.
set -u
cd "$(dirname "$0")/../.." || exit 2
# check.sh defaults (SU2/M/MESH/RUN) point at /home/claude/* — export the local ones, as the queues do.
export SU2_ROOT="$PWD" MESH_DIR="$HOME/software/AgenticTest/kk/meshes" RUN_DIR="$HOME/software/AgenticTest/kk/runs"
env BIN="$PWD/build-kokkos-strict/SU2_CFD/src/SU2_CFD" \
    REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 \
    RUN_TAG=_hostlim SU2_KOKKOS_NEMO_HOST=lim SU2_KOKKOS_STAGE_VERIFY=1 \
    bash TestCases/kokkos_nemo/check.sh invwedge_roe
