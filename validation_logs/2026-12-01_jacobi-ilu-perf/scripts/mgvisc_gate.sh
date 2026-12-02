#!/usr/bin/env bash
# Bitwise gate (strict build, REF_MODE=HOST) for device viscous multigrid: cases x MG settings.
A=~/software/AgenticTest; cd $A/SU2-perf; export SU2_ROOT=$PWD MESH_DIR=$A/kk/meshes
L=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/mg_visc; mkdir -p $L; : > $L/GATE.txt
run() { # tag case extra
  BIN=$PWD/build-kokkos-strict/SU2_CFD/src/SU2_CFD REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_DIR=$A/kk/runs_mgvisc_$1 \
    EXTRA_CFG="$3" bash TestCases/kokkos_nemo/check.sh $2 > $L/$1.log 2>&1
  echo "$1 [$2 | $3]: $(grep -h "OVERALL" $L/$1.log) $(grep -h "MG level 1 device-resident" $A/kk/runs_mgvisc_$1/chk_$2_YES/log.txt | head -1 | cut -c1-70)" >> $L/GATE.txt
}
run sc_mg1 super_cat "MGLEVEL= 1"
run sc_mg2 super_cat "MGLEVEL= 2"
run sc_mg2w super_cat "MGLEVEL= 2;MGCYCLE= W_CYCLE"
run sc_mg1_fgmres super_cat "MGLEVEL= 1;LINEAR_SOLVER= FGMRES"
run axi_mg1 axi_visccone "MGLEVEL= 1"
run pcat_mg1 partial_cat "MGLEVEL= 1"
echo DONE >> $L/GATE.txt
