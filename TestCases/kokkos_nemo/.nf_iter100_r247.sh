#!/usr/bin/env bash
# r247: NF ITER 100 part of nf-lam-invwedge_lax (r1 run died at teardown after ITER 11 PASS).
set -u
SU2_ROOT=/home/mpr7366/software/AgenticTest/SU2
MESH_DIR=/home/mpr7366/software/AgenticTest/kk/meshes
RUN_DIR=/home/mpr7366/software/AgenticTest/kk/runs
export SU2_ROOT MESH_DIR RUN_DIR
cd "$SU2_ROOT"
ITERS=100 CASE=invwedge_lax bash TestCases/kokkos_nemo/check_noisefloor.sh \
  > validation_logs/2026-11-29_item2-lambda/nf-lam-invwedge_lax-iter100-r2.log 2>&1
rc=$?
touch validation_logs/2026-11-29_item2-lambda/.nf-lam-invwedge_lax-iter100-r2.done
tail -3 validation_logs/2026-11-29_item2-lambda/nf-lam-invwedge_lax-iter100-r2.log
echo "NF-iter100 rc=$rc"
exit $rc
