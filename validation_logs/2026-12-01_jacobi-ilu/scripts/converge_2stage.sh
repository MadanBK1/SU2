#!/usr/bin/env bash
# Two-stage convergence of the frozen AIR-5 Mach 3 cylinder (fixed mesh 601x251, arc +-20 deg, beta 2.5), original SU2,
# 10 MPI ranks. Stage 1: first order (no MUSCL/limiter), full-multigrid start, FGMRES(40), CFL <= 25, to rms[Rho_0] -8.
# Stage 2: restart from stage 1, MUSCL + VENKATAKRISHNAN_WANG (K=0.05) frozen after 1500 iters, V-cycle MG1, CFL <= 25,
# to rms[Rho_0] -10. Numbered VTK every 500 iterations, CFL + linear-solver columns.
set -u
ROOT=$HOME/software/AgenticTest/SU2
R=$HOME/software/AgenticTest/kk/refine_large
M=$R/meshes/cyl_601x251_A3B8_b25_e20.su2
BIN=$ROOT/build-cpu-mpi/SU2_CFD/src/SU2_CFD
D=$R/converge_M3
log() { echo "$(date -Is) $*"; }
[ -s "$M" ] && [ -x "$BIN" ] || { log "missing mesh or binary"; exit 2; }
base() {  # common config
  sed -e "s/@FROZEN@/YES/;s/@KOKKOS@/NO/;s#@MESH@#$M#;s/@WRT@/500/" \
      -e "s/^MACH_NUMBER=.*/MACH_NUMBER= 3.0/" -e "s/^CONV_NUM_METHOD_FLOW=.*/CONV_NUM_METHOD_FLOW= ROE/" \
      -e "s/^CFL_ADAPT_PARAM=.*/CFL_ADAPT_PARAM= ( 0.5, 1.05, 1.0, 25.0 )/" \
      -e "s/^LINEAR_SOLVER=.*/LINEAR_SOLVER= FGMRES/" -e "s/^LINEAR_SOLVER_ITER=.*/LINEAR_SOLVER_ITER= 40/" \
      -e "s/^OUTPUT_FILES=.*/OUTPUT_FILES= (RESTART, PARAVIEW, SURFACE_PARAVIEW, SURFACE_CSV)/" \
      -e "s/^HISTORY_OUTPUT=.*/HISTORY_OUTPUT= (ITER, RMS_RES, WALL_TIME, HEAT, CFL_NUMBER, LINSOL)/" \
      -e "s/^SCREEN_OUTPUT=.*/SCREEN_OUTPUT= (INNER_ITER, WALL_TIME, RMS_DENSITY_0, RMS_ENERGY, RMS_ENERGY_VE, TOTAL_HEATFLUX, AVG_CFL, MIN_CFL, LINSOL_ITER, LINSOL_RESIDUAL)/" \
      -e "\$ a LINEAR_SOLVER_RESTART_FREQUENCY= 40" -e "\$ a WRT_VOLUME_OVERWRITE= NO" \
      -e "\$ a WRT_SURFACE_OVERWRITE= NO" -e "\$ a WRT_RESTART_OVERWRITE= YES" \
      "$ROOT/TestCases/kokkos_nemo/bench/cylinder_base.cfg"
}
run() { (cd "$1" && OMP_NUM_THREADS=1 mpirun -np 10 --bind-to core --map-by core -x OMP_NUM_THREADS "$BIN" run.cfg > log.txt 2>&1); }

# ---- stage 1: first order
s1=$D/stage1_first_order; rm -rf "$D"; mkdir -p "$s1"
base | sed -e "s/@ITER@/4000/;s/@MINVAL@/-8/" -e "s/^MUSCL_FLOW=.*/MUSCL_FLOW= NO/" \
           -e "s/^CONV_STARTITER=.*/CONV_STARTITER= 1000/" -e "\$ a MGLEVEL= 2" -e "\$ a MGCYCLE= FULLMG_CYCLE" > "$s1/run.cfg"
log "stage 1 start (first order, FMG2, FGMRES40, CFL<=25)"
run "$s1"; rc=$?
log "stage 1 end rc=$rc last: $(tail -1 "$s1/history.csv" | cut -d, -f3,6 | tr -s ' ')"
[ "$rc" -eq 0 ] && [ -s "$s1/restart_flow.dat" ] || { log "stage 1 failed; stopping"; exit 1; }

# ---- stage 2: second order from stage 1
s2=$D/stage2_second_order; mkdir -p "$s2"
cp "$s1/restart_flow.dat" "$s2/solution_stage1.dat"
base | sed -e "s/@ITER@/20000/;s/@MINVAL@/-10/" -e "s/^MUSCL_FLOW=.*/MUSCL_FLOW= YES/" \
           -e "s/^SLOPE_LIMITER_FLOW=.*/SLOPE_LIMITER_FLOW= VENKATAKRISHNAN_WANG/" \
           -e "s/^VENKAT_LIMITER_COEFF=.*/VENKAT_LIMITER_COEFF= 0.05/" \
           -e "s/^RESTART_SOL=.*/RESTART_SOL= YES/" -e "s/^CONV_STARTITER=.*/CONV_STARTITER= 50/" \
           -e "\$ a SOLUTION_FILENAME= solution_stage1.dat" -e "\$ a LIMITER_ITER= 1500" \
           -e "\$ a MGLEVEL= 1" -e "\$ a MGCYCLE= V_CYCLE" > "$s2/run.cfg"
log "stage 2 start (MUSCL + Venkat-Wang frozen at 1500, MG1 V, FGMRES40, CFL<=25)"
run "$s2"; rc=$?
log "stage 2 end rc=$rc last: $(tail -1 "$s2/history.csv" | cut -d, -f3,6 | tr -s ' ')"
