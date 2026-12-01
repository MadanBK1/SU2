#!/usr/bin/env bash
# Frozen AIR-5 cylinder, Mach 3, Roe + MUSCL, MGLEVEL=1, fixed mesh (601x251, arc +-20 deg past shoulders, beta 2.5),
# original SU2 (no Kokkos) with 8 MPI ranks x 2 OpenMP threads (build-cpu-mpi-omp).
# VTK every 500 iterations, numbered per write (flow_001000.vtu); CFL and linear-solver stats in screen + history.
set -u
ROOT=$HOME/software/AgenticTest/SU2
R=$HOME/software/AgenticTest/kk/refine_large
M=$R/meshes/cyl_601x251_A3B8_b25_e20.su2
BIN=$ROOT/build-cpu-mpi/SU2_CFD/src/SU2_CFD
d=$R/cpu_M3_roe_fmg2_fgmres
log() { echo "$(date -Is) $*"; }
[ -s "$M" ] || { log "mesh missing: $M"; exit 2; }
[ -x "$BIN" ] || { log "binary missing: $BIN"; exit 2; }
rm -rf "$d"; mkdir -p "$d"
sed -e "s/@FROZEN@/YES/;s/@ITER@/20000/;s/@MINVAL@/-10/;s/@KOKKOS@/NO/;s#@MESH@#$M#;s/@WRT@/500/" \
    -e "s/^MACH_NUMBER=.*/MACH_NUMBER= 3.0/" -e "s/^CONV_NUM_METHOD_FLOW=.*/CONV_NUM_METHOD_FLOW= ROE/" \
    -e "s/^OUTPUT_FILES=.*/OUTPUT_FILES= (RESTART, PARAVIEW, SURFACE_PARAVIEW, SURFACE_CSV)/" \
    -e "s/^HISTORY_OUTPUT=.*/HISTORY_OUTPUT= (ITER, RMS_RES, WALL_TIME, HEAT, CFL_NUMBER, LINSOL)/" \
    -e "s/^SCREEN_OUTPUT=.*/SCREEN_OUTPUT= (INNER_ITER, WALL_TIME, RMS_DENSITY_0, RMS_ENERGY, RMS_ENERGY_VE, TOTAL_HEATFLUX, AVG_CFL, MIN_CFL, LINSOL_ITER, LINSOL_RESIDUAL)/" \
    -e "s/^LINEAR_SOLVER=.*/LINEAR_SOLVER= FGMRES/" -e "s/^LINEAR_SOLVER_ITER=.*/LINEAR_SOLVER_ITER= 40/" -e "\$ a LINEAR_SOLVER_RESTART_FREQUENCY= 40" -e "\$ a MGLEVEL= 2" -e "\$ a MGCYCLE= FULLMG_CYCLE" -e "s/^CONV_STARTITER=.*/CONV_STARTITER= 2000/" -e "\$ a WRT_VOLUME_OVERWRITE= NO" -e "\$ a WRT_SURFACE_OVERWRITE= NO" -e "\$ a WRT_RESTART_OVERWRITE= YES" \
    "$ROOT/TestCases/kokkos_nemo/bench/cylinder_base.cfg" > "$d/run.cfg"
cd "$d" || exit 2
log "run start (10 MPI ranks x 1 thread; NEMO hangs with OpenMP threads)"
OMP_NUM_THREADS=1 \
  mpirun -np 10 --bind-to core --map-by core \
  -x OMP_NUM_THREADS "$BIN" run.cfg > log.txt 2>&1
log "run end rc=$?"
