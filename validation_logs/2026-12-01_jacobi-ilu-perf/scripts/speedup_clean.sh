#!/usr/bin/env bash
# Clean CPU vs GPU speed-up: frozen AIR-5 Mach 3 cylinder, AUSM + MUSCL (Venkatakrishnan), fixed CFL 5 (no adaptation),
# FGMRES + ILU exactly 10 iterations (tolerance 1e-14), 100 iterations, mean s/iter over iters 10..99.
# Variants: mesh 0.15M / 0.5M x MGLEVEL 0 / 1 x CPU (10 MPI ranks, build-cpu-mpi) / GPU (V100, build-kokkos-cuda, hybrid ILU).
set -u
ROOT=$HOME/software/AgenticTest/SU2
R=$HOME/software/AgenticTest/kk/refine_large
OUT=$R/speedup_clean; mkdir -p "$OUT"
SUM=$OUT/summary.txt
log() { echo "$(date -Is) $*" | tee -a "$SUM"; }
if pgrep -x SU2_CFD > /dev/null || pgrep -x mpirun > /dev/null || pgrep -x ollama > /dev/null; then
  log "ABORT: machine not idle"; pgrep -af "SU2_CFD|mpirun|ollama" | grep -v pgrep >> "$SUM"; exit 3
fi
M1=$R/meshes/cyl_601x251_A3B8_b25_e20.su2
M2=$R/meshes/cyl_1001x501_A3B8_b25_e20.su2
[ -s "$M2" ] || python3 "$R/make_cylinder_mesh_ext.py" 1001 501 "$M2" 0.05 3.0 8.0 2.5 20 >> "$SUM"
CPU=$ROOT/build-cpu-mpi/SU2_CFD/src/SU2_CFD
GPU=$ROOT/build-kokkos-cuda/SU2_CFD/src/SU2_CFD
echo "mesh mg hw s_per_iter wall_s rc" > "$OUT/timings.txt"
cfg() {  # $1 mesh $2 mglevel $3 kokkos
  sed -e "s/@FROZEN@/YES/;s/@KOKKOS@/$3/;s#@MESH@#$1#;s/@WRT@/1000000/;s/@ITER@/100/;s/@MINVAL@/-20/" \
      -e "s/^MACH_NUMBER=.*/MACH_NUMBER= 3.0/" -e "s/^CONV_NUM_METHOD_FLOW=.*/CONV_NUM_METHOD_FLOW= AUSM/" \
      -e "s/^CFL_ADAPT=.*/CFL_ADAPT= NO/" -e "s/^CFL_NUMBER=.*/CFL_NUMBER= 5.0/" \
      -e "s/^LINEAR_SOLVER=.*/LINEAR_SOLVER= FGMRES/" -e "s/^LINEAR_SOLVER_ITER=.*/LINEAR_SOLVER_ITER= 10/" \
      -e "s/^LINEAR_SOLVER_ERROR=.*/LINEAR_SOLVER_ERROR= 1E-14/" \
      -e "s/^OUTPUT_FILES=.*/OUTPUT_FILES= (SURFACE_CSV)/" \
      -e "s/^HISTORY_OUTPUT=.*/HISTORY_OUTPUT= (ITER, RMS_RES, WALL_TIME, LINSOL)/" \
      -e "\$ a LINEAR_SOLVER_RESTART_FREQUENCY= 10" -e "\$ a MGLEVEL= $2" -e "\$ a MGCYCLE= V_CYCLE" \
      "$ROOT/TestCases/kokkos_nemo/bench/cylinder_base.cfg"
}
for m in M1 M2; do
  mesh=${!m}; tag=$([ $m = M1 ] && echo 0.15M || echo 0.5M)
  for mg in 0 1; do
    for hw in cpu gpu; do
      d=$OUT/${tag}_mg${mg}_${hw}; rm -rf "$d"; mkdir -p "$d"
      if [ $hw = cpu ]; then cfg "$mesh" $mg NO > "$d/run.cfg"; else cfg "$mesh" $mg YES > "$d/run.cfg"; fi
      t0=$(date +%s.%N)
      if [ $hw = cpu ]; then
        (cd "$d" && OMP_NUM_THREADS=1 mpirun -np 10 --bind-to core --map-by core -x OMP_NUM_THREADS "$CPU" run.cfg > log.txt 2>&1)
      else
        (cd "$d" && SU2_KOKKOS_ILU_APPLY=hybrid taskset -c 9 "$GPU" run.cfg > log.txt 2>&1)
      fi
      rc=$?; w=$(echo "$(date +%s.%N) - $t0" | bc)
      spi=$(awk -F, 'NR>12 {gsub(/ /,"",$4); s+=$4; n++} END {if (n) printf "%.3f", s/n; else print "nan"}' "$d/history.csv" 2>/dev/null)
      echo "$tag $mg $hw ${spi:-nan} $(printf '%.1f' "$w") $rc" >> "$OUT/timings.txt"
      log "$tag MG$mg $hw: s/iter=${spi:-nan} wall=$(printf '%.1f' "$w")s rc=$rc"
      [ $hw = gpu ] && grep -E "host fallback|: host|KOKKOS_NEMO_PERF\] (device preconditioner|MG fine)" "$d/log.txt" | head -4 >> "$SUM"
    done
  done
done
log "=== done"
