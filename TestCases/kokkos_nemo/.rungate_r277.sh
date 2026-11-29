#!/usr/bin/env bash
# r277: in-session runner mirroring .mgmpi_queue_r1.sh step() semantics for ONE gate:
#   step g1-mgnp2-r1 1800 rung1 g1-mgnp2-r1 invwedge_mg _mgnp2
# Usage: bash .rungate_r277.sh <name> <case> <runtag> [ENV=VAL ...]   (strict-MPI NP=2)
set -u
cd "$(dirname "$0")/../.." || exit 2
export SU2_ROOT="$PWD"
export MESH_DIR="$HOME/software/AgenticTest/kk/meshes"
export RUN_DIR="$HOME/software/AgenticTest/kk/runs"
NAME=$1 CASE_=$2 RT=$3; shift 3
OUT="$PWD/validation_logs/2026-11-29_mgmpi"
MPIS="$PWD/build-kokkos-strict-mpi/SU2_CFD/src/SU2_CFD"
mkdir -p "$RUN_DIR"
echo "$(date -Is) START $NAME (code $(git rev-parse --short HEAD), in-session r277)" >> "$OUT/QUEUE_STATUS.txt"
t0=$(date +%s)
env BIN="$MPIS" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 NP=2 RUN_TAG="$RT" "$@" \
  bash TestCases/kokkos_nemo/check.sh "$CASE_" > "$OUT/$NAME.log" 2>&1
rc=$?
echo "check.sh rc=$rc" >> "$OUT/$NAME.log"
for m in NO YES; do
  if [ -f "$RUN_DIR/chk_${CASE_}${RT}_${m}/log.txt" ]; then
    cp "$RUN_DIR/chk_${CASE_}${RT}_${m}/log.txt" "$OUT/${NAME}__${CASE_}_${m}.log"
  fi
done
summ=$(grep -E "OVERALL|expected stage line missing|NOISEFLOOR" "$OUT/$NAME.log" | tail -3 | tr '\n' ' ')
echo "$(date -Is) END   $NAME rc=$rc wall=$(( $(date +%s) - t0 ))s :: ${summ:-<no summary line; see log>}" >> "$OUT/QUEUE_STATUS.txt"
touch "$OUT/.$NAME.done"
exit $rc
