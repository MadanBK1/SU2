#!/usr/bin/env bash
# G7 noise-floor gates with the deterministic edge loop (SU2_KOKKOS_NEMO_EDGE=color), SU2 tree, HIST_FLOOR fix, 2 rounds.
A=~/software/AgenticTest; L=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/g7_repro/nf_color; mkdir -p $L
cd $A/SU2; export SU2_ROOT=$PWD MESH_DIR=$A/kk/meshes
for r in 1 2; do for c in invwedge_lax invwedge_mg invwedge_dyn; do
  SU2_KOKKOS_NEMO_EDGE=color CASE=$c BIN=$PWD/build-kokkos-cuda/SU2_CFD/src/SU2_CFD BIN_STRICT=$PWD/build-kokkos-strict/SU2_CFD/src/SU2_CFD \
    RUN_DIR=$A/kk/runs_nfcolor bash TestCases/kokkos_nemo/check_noisefloor.sh > $L/${c}_r$r.log 2>&1
  grep -h ratio $L/${c}_r$r.log | sed "s/^/r$r /" >> $L/RESULT.txt
done; done; echo DONE >> $L/RESULT.txt
