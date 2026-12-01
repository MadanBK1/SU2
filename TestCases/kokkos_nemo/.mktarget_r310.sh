#!/usr/bin/env bash
# Review 58 step 1: generate synthetic TargetCp from the invwedge mesh, log it.
set -u
cd "$(dirname "$0")/../.." || exit 1
M=/home/mpr7366/software/AgenticTest/kk/meshes
RUN=/home/mpr7366/software/AgenticTest/kk/runs
D=validation_logs/2026-12-01_invcp
LOG=$D/mktarget-invwedge-r1.log
T=TestCases/kokkos_nemo
mkdir -p "$D"
OUT=$RUN/TargetCp_invwedge.dat
{
  echo "### mktarget-invwedge-r1"
  echo "### $(date)"
  echo "### CMD: python3 $T/make_targetcp.py --mesh $M/invwedge.su2 --marker Euler,Wall $OUT"
  python3 "$T/make_targetcp.py" --mesh "$M/invwedge.su2" --marker Euler,Wall "$OUT"
  echo "rc=$?"
  echo "### head -3:"
  head -3 "$OUT"
  echo "### line count:"
  wc -l "$OUT"
} > "$LOG" 2>&1
echo "log written: $LOG (rc=$?)"
