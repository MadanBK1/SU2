#!/usr/bin/env bash
# Converge the frozen AIR-5 Mach 3 cylinder (cyl_1001x501, 0.5M points, AUSM + Venkatakrishnan 0.05) on the GPU.
# Same case as tts/gpu_mg0 (which stalled at rms Rho_0 -5.5 from freestream: bow shock still moving + CFL halving).
# Stage 1: first order (MUSCL off) to rms Rho_0 -8 (moves the bow shock into place cheaply and robustly).
# Stage 2: restart, second order (the case's own MUSCL + Venkatakrishnan), limiter frozen after LIMITER_ITER, to -10.
# Both: Jacobi ILU (1 sweep) + adaptive CFL (0.5, 1.05, 1, 25), FGMRES(20) 1e-4, MG0, numbered VTK every 500.
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; D=$R/cyl_converge; BIN=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
L=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/cyl_converge; mkdir -p $L
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
log() { echo "$(date -Is) $*" | tee -a $L/STATUS.txt; }
base() {
  sed -e "/^ITER=/d;/^CFL_NUMBER=/d;/^CFL_ADAPT/d;/^CONV_STARTITER/d;/^CONV_RESIDUAL_MINVAL/d;/^HISTORY_OUTPUT/d;/^SCREEN_OUTPUT/d" \
      -e "/^OUTPUT_FILES/d;/^OUTPUT_WRT_FREQ/d;/^WRT_/d;/^MUSCL_FLOW/d;/^RESTART_SOL/d;/^SOLUTION_FILENAME/d;/^LIMITER_ITER/d;/^VOLUME_OUTPUT/d;/^TABULAR_FORMAT/d;/^CONV_FILENAME/d" \
      $R/tts/gpu_mg0/run.cfg
  cat << CFG
CFL_NUMBER= ${CFLMIN:-5.0}
CFL_ADAPT= YES
CFL_ADAPT_PARAM= ( 0.5, 1.05, ${CFLMIN:-5.0}, 25.0 )
HISTORY_OUTPUT= (ITER, RMS_RES, WALL_TIME, HEAT, AERO_COEFF, CFL_NUMBER, LINSOL)
SCREEN_OUTPUT= (INNER_ITER, WALL_TIME, RMS_DENSITY_0, RMS_ENERGY, RMS_ENERGY_VE, TOTAL_HEATFLUX, AVG_CFL, LINSOL_ITER, LINSOL_RESIDUAL)
OUTPUT_FILES= (RESTART, PARAVIEW, SURFACE_PARAVIEW, SURFACE_CSV)
VOLUME_OUTPUT= (COORDINATES, SOLUTION, PRIMITIVE, AUXILIARY, RESIDUAL)
OUTPUT_WRT_FREQ= 500
WRT_VOLUME_OVERWRITE= NO
WRT_SURFACE_OVERWRITE= NO
WRT_RESTART_OVERWRITE= YES
TABULAR_FORMAT= CSV
CFG
}
run() { (cd $1 && while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 60 ]; do sleep 5; done; env $J taskset -c 9 $BIN run.cfg > log.txt 2>&1); }
s1=$D/stage1_first_order; rm -rf $D; mkdir -p $s1
{ base; printf "MUSCL_FLOW= NO\nRESTART_SOL= NO\nITER= 8000\nCONV_RESIDUAL_MINVAL= -8\nCONV_STARTITER= 1000\n"; } > $s1/run.cfg
log "stage 1 start (first order, GPU Jacobi ILU, adaptive CFL ${CFLMIN:-5}..25, to -8)"
run $s1; rc=$?
log "stage 1 end rc=$rc it,rho0: $(tail -1 $s1/history.csv | cut -d, -f3,6 | tr -s ' ')"
[ -s $s1/restart_flow.dat ] || { log "stage 1 failed"; echo DONE >> $L/STATUS.txt; exit 1; }
s2=$D/stage2_second_order; mkdir -p $s2; cp $s1/restart_flow.dat $s2/solution_stage1.dat
{ base; printf "MUSCL_FLOW= YES\nRESTART_SOL= YES\nSOLUTION_FILENAME= solution_stage1.dat\nLIMITER_ITER= 2000\nITER= 20000\nCONV_RESIDUAL_MINVAL= -10\nCONV_STARTITER= 50\n"; } > $s2/run.cfg
log "stage 2 start (second order, Venkatakrishnan frozen after 2000, to -10)"
run $s2; rc=$?
log "stage 2 end rc=$rc it,rho0: $(tail -1 $s2/history.csv | cut -d, -f3,6 | tr -s ' ')"
echo DONE >> $L/STATUS.txt
