#!/usr/bin/env bash
A=~/software/AgenticTest; cd $A/SU2-perf; export SU2_ROOT=$PWD MESH_DIR=$A/kk/meshes
L=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/mg_visc
run() { BIN=$PWD/build-kokkos-strict/SU2_CFD/src/SU2_CFD REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_DIR=$A/kk/runs_mgvisc_$1 \
    EXTRA_CFG="$3" bash TestCases/kokkos_nemo/check.sh $2 > $L/$1.log 2>&1
  echo "$1 [$2 | $3]: $(grep -h OVERALL $L/$1.log) | $(grep -h "device-resident state" $A/kk/runs_mgvisc_$1/chk_$2_YES/log.txt | cut -c1-60 | tr "\n" ";")" >> $L/GATE.txt; }
run sc_fmg2 super_cat "MGLEVEL= 2;MGCYCLE= FULLMG_CYCLE;ITER= 250;CONV_STARTITER= 300"
#run iw_mg invwedge_ausm "MGLEVEL= 2"
run iw_fmg invwedge_ausm "MGLEVEL= 2;MGCYCLE= FULLMG_CYCLE;ITER= 250;CONV_STARTITER= 300"
echo DONE3 >> $L/GATE.txt
