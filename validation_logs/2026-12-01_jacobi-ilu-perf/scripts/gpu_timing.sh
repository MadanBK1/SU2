#!/usr/bin/env bash
# GPU (Kokkos CUDA, V100) fixed-iteration timing of the frozen AIR-5 Mach 3 cylinder on the fixed mesh (601x251),
# first order, Roe, FGMRES(40), CFL <= 25, MG1 V-cycle, 200 iterations. Host process pinned to hw thread 19.
set -u
ROOT=$HOME/software/AgenticTest/SU2
R=$HOME/software/AgenticTest/kk/refine_large
M=$R/meshes/cyl_601x251_A3B8_b25_e20.su2
BIN=$ROOT/build-kokkos-cuda/SU2_CFD/src/SU2_CFD
d=$R/gpu_timing_M3_first_order
log() { echo "$(date -Is) $*"; }
pgrep -x ollama > /dev/null && { log "ABORT: ollama running"; exit 4; }
rm -rf "$d"; mkdir -p "$d"
sed -e "s/@FROZEN@/YES/;s/@KOKKOS@/YES/;s#@MESH@#$M#;s/@WRT@/1000000/;s/@ITER@/200/;s/@MINVAL@/-20/" \
    -e "s/^MACH_NUMBER=.*/MACH_NUMBER= 3.0/" -e "s/^CONV_NUM_METHOD_FLOW=.*/CONV_NUM_METHOD_FLOW= ROE/" \
    -e "s/^MUSCL_FLOW=.*/MUSCL_FLOW= NO/" \
    -e "s/^CFL_ADAPT_PARAM=.*/CFL_ADAPT_PARAM= ( 0.5, 1.05, 1.0, 25.0 )/" \
    -e "s/^LINEAR_SOLVER=.*/LINEAR_SOLVER= FGMRES/" -e "s/^LINEAR_SOLVER_ITER=.*/LINEAR_SOLVER_ITER= 40/" \
    -e "s/^OUTPUT_FILES=.*/OUTPUT_FILES= (RESTART, SURFACE_CSV)/" \
    -e "s/^HISTORY_OUTPUT=.*/HISTORY_OUTPUT= (ITER, RMS_RES, WALL_TIME, HEAT, CFL_NUMBER, LINSOL)/" \
    -e "s/^SCREEN_OUTPUT=.*/SCREEN_OUTPUT= (INNER_ITER, WALL_TIME, RMS_DENSITY_0, RMS_ENERGY, RMS_ENERGY_VE, TOTAL_HEATFLUX, AVG_CFL, MIN_CFL, LINSOL_ITER, LINSOL_RESIDUAL)/" \
    -e "\$ a LINEAR_SOLVER_RESTART_FREQUENCY= 40" -e "\$ a MGLEVEL= 1" -e "\$ a MGCYCLE= V_CYCLE" \
    "$ROOT/TestCases/kokkos_nemo/bench/cylinder_base.cfg" > "$d/run.cfg"
cd "$d" || exit 2
log "gpu run start"
t0=$(date +%s.%N)
SU2_KOKKOS_ILU_APPLY=hybrid taskset -c 19 "$BIN" run.cfg > log.txt 2>&1; rc=$?
log "gpu run end rc=$rc wall=$(echo "$(date +%s.%N) - $t0" | bc)s"
