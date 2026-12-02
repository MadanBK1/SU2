#!/usr/bin/env bash
# Linear-iteration slope at fixed nonlinear work: s/it vs LINEAR_SOLVER_ITER, cool GPU start for each run.
# Usage: MESH=0.5M ITER=25 KS="2 10 20" ENVS="..." TAG=name slope.sh
set -u
K=$HOME/software/AgenticTest/kk/refine_large
GPU=${GPU:-$HOME/software/AgenticTest/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD}
declare -A MF=([0.5M]=cyl_1001x501_A3B8_b25_e20 [1M]=cyl_1415x707_A3B8_b25_e20 [2M]=cyl_2001x1001_A3B8_b25_e20)
MESH=${MESH:-0.5M}; ITER=${ITER:-25}; KS=${KS:-"2 10 20"}; TAG=${TAG:-base}; ENVS=${ENVS:-}
cool() { while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt ${TMAX:-55} ]; do sleep 5; done; }
for k in $KS; do
  d=$K/slope/${MESH}_${TAG}_k$k; rm -rf $d; mkdir -p $d
  sed -e "s/^ITER=.*/ITER= $ITER/" -e "s/^LINEAR_SOLVER_ITER=.*/LINEAR_SOLVER_ITER= $k/" \
      -e "s/^LINEAR_SOLVER_RESTART_FREQUENCY=.*/LINEAR_SOLVER_RESTART_FREQUENCY= $k/" \
      -e "s#^MESH_FILENAME=.*#MESH_FILENAME= $K/meshes/${MF[$MESH]}.su2#" $K/speedup_clean/0.5M_mg0_gpu/run.cfg > $d/run.cfg
  cool; t0=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)
  (cd $d && env ${ENVS//,/ } taskset -c 9 $GPU run.cfg > log.txt 2>&1)
  t1=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)
  awk -F, -v k=$k -v tag=$TAG -v a=$t0 -v b=$t1 'NR>7 {s+=$4; n++; l=$15} END {printf "%s k=%d s/it %.4f linits %d temp %s->%s\n", tag, k, s/n, l, a, b}' $d/history.csv
done
