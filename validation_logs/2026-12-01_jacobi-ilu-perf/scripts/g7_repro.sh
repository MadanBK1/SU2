#!/usr/bin/env bash
# Stage 0: reproduce the 3 GPU noise-floor failures on the unchanged base build vs the Jacobi branch build, 2 rounds.
L=~/software/AgenticTest/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/g7_repro
mkdir -p $L
until grep -q BASE_BUILD_DONE ~/base_build.out; do sleep 30; done
grep -q "build cuda 0" ~/base_build.out && grep -q "build strict 0" ~/base_build.out || { echo "base build failed" >> $L/STATUS.txt; exit 1; }
while pgrep -x SU2_CFD > /dev/null; do sleep 20; done
for r in 1 2; do
  for tree in SU2-base SU2; do
    cd ~/software/AgenticTest/$tree
    echo "$(date -Is) start $tree r$r ($(git rev-parse --short HEAD))" >> $L/STATUS.txt
    BUILD=0 CASES="invwedge_mg invwedge_dyn invwedge_lax" OUT=$L/${tree}_r$r RUN_DIR=$HOME/software/AgenticTest/kk/runs_g7repro_${tree} \
      bash TestCases/kokkos_nemo/g7_all.sh > $L/${tree}_r$r.out 2>&1
    echo "$(date -Is) done $tree r$r rc=$?" >> $L/STATUS.txt
  done
done
echo "$(date -Is) ALL DONE" >> $L/STATUS.txt
