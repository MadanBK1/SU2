#!/usr/bin/env bash
# invwedge_dyn noise floor with the hybrid ILU threshold pinned (WIDE=1 vs 64), base vs branch build.
L=~/software/AgenticTest/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/g7_repro/nf_wide
mkdir -p $L
for w in 1 64; do
  for tree in SU2-base SU2; do export SU2_ROOT=$HOME/software/AgenticTest/$tree MESH_DIR=$HOME/software/AgenticTest/kk/meshes;
    cd ~/software/AgenticTest/$tree
    SU2_KOKKOS_ILU_WIDE=$w CASE=invwedge_dyn ITERS=16 BIN=$PWD/build-kokkos-cuda/SU2_CFD/src/SU2_CFD \
      BIN_STRICT=$PWD/build-kokkos-strict/SU2_CFD/src/SU2_CFD RUN_DIR=$HOME/software/AgenticTest/kk/runs_nfwide_${tree}_w$w \
      bash TestCases/kokkos_nemo/check_noisefloor.sh > $L/${tree}_wide$w.log 2>&1
    echo "$(date -Is) $tree WIDE=$w: $(grep -h ratio $L/${tree}_wide$w.log | tail -1)" >> $L/RESULT.txt
  done
done
echo DONE >> $L/RESULT.txt
