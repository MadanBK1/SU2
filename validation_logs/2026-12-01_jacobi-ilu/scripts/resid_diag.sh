#!/usr/bin/env bash
# Residual-location diagnostic: wait for stage-1 restart (iter 500), stop the two-stage script, then restart from it
# (first order, same settings, V-cycle MG1) for 100 iterations writing VTK with RESIDUAL fields every 25 iterations.
set -u
ROOT=$HOME/software/AgenticTest/SU2
R=$HOME/software/AgenticTest/kk/refine_large
S1=$R/converge_M3/stage1_first_order
d=$R/resid_diag_M3
log() { echo "$(date -Is) $*"; }
until [ -s "$S1/restart_flow.dat" ] && [ "$(tail -1 "$S1/history.csv" | cut -d, -f3 | tr -d ' ')" -ge 505 ] 2>/dev/null; do sleep 20; done
log "stage-1 restart found; stopping two-stage script and stage 1"
pkill -f "kk/refine_large/converge_2stage.sh$"; sleep 1
P=$(pgrep -x mpirun); [ -n "$P" ] && kill $P
for i in $(seq 1 15); do pgrep -x SU2_CFD > /dev/null || break; sleep 2; done
rm -rf "$d"; mkdir -p "$d"
cp "$S1/restart_flow.dat" "$d/solution_s1.dat"
sed -e "s/^ITER=.*/ITER= 100/" -e "s/^RESTART_SOL=.*/RESTART_SOL= YES/" -e "s/^OUTPUT_WRT_FREQ=.*/OUTPUT_WRT_FREQ= 25/" \
    -e "s/^MGCYCLE=.*/MGCYCLE= V_CYCLE/" -e "s/^MGLEVEL=.*/MGLEVEL= 1/" -e "s/^CONV_RESIDUAL_MINVAL=.*/CONV_RESIDUAL_MINVAL= -20/" \
    -e "s/^VOLUME_OUTPUT=.*/VOLUME_OUTPUT= (COORDINATES, SOLUTION, PRIMITIVE, RESIDUAL)/" \
    -e "s/^OUTPUT_FILES=.*/OUTPUT_FILES= (PARAVIEW)/" \
    -e "\$ a SOLUTION_FILENAME= solution_s1.dat" "$S1/run.cfg" > "$d/run.cfg"
cd "$d" || exit 2
log "diag run start"
OMP_NUM_THREADS=1 mpirun -np 10 --bind-to core --map-by core -x OMP_NUM_THREADS \
  "$ROOT/build-cpu-mpi/SU2_CFD/src/SU2_CFD" run.cfg > log.txt 2>&1
log "diag run end rc=$?"
