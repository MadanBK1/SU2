#!/usr/bin/env bash
# NEMO performance + accuracy benchmark: 20-core CPU (production SU2, MPI) vs 1 V100 (Kokkos CUDA), hypersonic
# cylinder, AIR-5 two-temperature, reacting ("chem") and frozen ("frozen", FROZEN_MIXTURE= YES), increasing mesh size.
#
#   bash TestCases/kokkos_nemo/bench/nemo_benchmark.sh <stage>
#     setup    configure + build the CPU production MPI build (build-cpu-mpi; -j$JOBS) if missing
#     mesh     generate the meshes (SIZES)
#     time     fixed TIME_ITER iterations from freestream, CPU (NP ranks) and GPU -> time per iteration
#     converge run each case to CONV_RESIDUAL_MINVAL=MINVAL (or MAXITER) -> time to solution + physics comparison
#     report   compare CPU vs GPU per case (physics + speed) and write REPORT.md
#     all      setup mesh time converge report
# Detached: setsid nohup bash TestCases/kokkos_nemo/bench/nemo_benchmark.sh all > ~/bench.out 2>&1 < /dev/null &
# Progress: tail validation_logs/<date>_nemo-bench/SUMMARY.txt
#
# Env: SIZES ("501x251 1001x501 1415x707 2001x1001" = 0.13M 0.5M 1M 2M points), VARIANTS ("frozen chem"),
#      NP (20), JOBS (20), TIME_ITER (300), MAXITER (40000), MINVAL (-10), TOL (1e-5, physics),
#      GPU_ENV (extra env of the GPU runs, e.g. "SU2_KOKKOS_SPMV=row SU2_KOKKOS_ILU_APPLY=hybrid" once the refine
#      timings say so), CPU_BIN, GPU_BIN, RUN_DIR, OUT, MPIRUN_OPTS ("--bind-to core --map-by core").
# Memory: AIR-5 2D implicit needs roughly 6-8 kB per point on the GPU (Jacobian + ILU); 2M points fits a 32 GB V100,
#         4M does not with ILU. Ni must be odd (stagnation line exactly at y = 0).
set -u
stage=${1:-all}
cd "$(dirname "$0")/../../.." || exit 2
ROOT=$PWD
B=$ROOT/TestCases/kokkos_nemo/bench
JOBS=${JOBS:-20}
NP=${NP:-20}
SIZES=${SIZES:-"501x251 1001x501 1415x707 2001x1001"}
VARIANTS=${VARIANTS:-"frozen chem"}
TIME_ITER=${TIME_ITER:-300}
MAXITER=${MAXITER:-40000}
MINVAL=${MINVAL:--10}
TOL=${TOL:-1e-5}
GPU_ENV=${GPU_ENV:-}
MPIRUN_OPTS=${MPIRUN_OPTS:---bind-to core --map-by core}
GXX=${GXX:-/opt/rh/gcc-toolset-12/root/usr/bin/g++}
GCC=${GCC:-/opt/rh/gcc-toolset-12/root/usr/bin/gcc}
CPU_BIN=${CPU_BIN:-$ROOT/build-cpu-mpi/SU2_CFD/src/SU2_CFD}
GPU_BIN=${GPU_BIN:-$ROOT/build-kokkos-cuda/SU2_CFD/src/SU2_CFD}
RUN=${RUN_DIR:-$HOME/software/AgenticTest/kk/bench_runs}
OUT=${OUT:-$ROOT/validation_logs/$(date +%F)_nemo-bench}
mkdir -p "$OUT" "$RUN" "$RUN/meshes" "$OUT/json" "$OUT/plots"
SUM=$OUT/SUMMARY.txt
note() { echo "$(date -Is) $*" | tee -a "$SUM"; }
exec 9> "$ROOT/.nemo_benchmark.lock"
flock -n 9 || { echo "another nemo_benchmark.sh is running; exiting"; exit 3; }
if [ -z "${MESON:-}" ]; then
  if command -v meson > /dev/null; then MESON=meson
  elif [ -f "$ROOT/externals/meson/meson.py" ]; then MESON="python3 $ROOT/externals/meson/meson.py"
  else MESON="python3 $ROOT/meson.py"; fi
fi
note "=== stage $stage, HEAD $(git rev-parse --short HEAD), SIZES=[$SIZES] VARIANTS=[$VARIANTS] NP=$NP GPU_ENV=[$GPU_ENV]"

do_setup() {
  if [ ! -f build-cpu-mpi/build.ninja ]; then
    CXX=mpicxx CC=mpicc $MESON setup build-cpu-mpi -Denable-kokkos=true -Denable-autodiff=false -Denable-directdiff=false \
      -Denable-tecio=false -Denable-cgns=false -Dbuildtype=release -Dkokkos-backend=serial -Dkokkos-arch=none \
      -Dwith-mpi=enabled > "$OUT/setup-build-cpu-mpi.log" 2>&1
    note "SETUP build-cpu-mpi rc=$? (production: release, fast-math, -march=native, MPI; runs with ENABLE_KOKKOS= NO)"
  fi
  local t0=$(date +%s)
  ninja -C build-cpu-mpi -j"$JOBS" SU2_CFD/src/SU2_CFD > "$OUT/build-cpu-mpi.log" 2>&1
  note "BUILD build-cpu-mpi rc=$? wall=$(( $(date +%s) - t0 ))s"
  [ -x "$GPU_BIN" ] || note "WARNING: no GPU binary $GPU_BIN (build build-kokkos-cuda first)"
  { lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|NUMA node\(s\)'; nvidia-smi -L; mpirun --version | head -1; } \
    > "$OUT/hardware.txt" 2>&1
}

do_mesh() {
  for s in $SIZES; do
    local ni=${s%x*} nj=${s#*x} m=$RUN/meshes/cyl_$s.su2
    [ -f "$m" ] || python3 "$B/make_cylinder_mesh.py" "$ni" "$nj" "$m" >> "$OUT/mesh.log" 2>&1
    note "MESH $s -> $(tail -1 "$OUT/mesh.log" 2>/dev/null | cut -c1-120)"
  done
}

# run <size> <variant> <cpu|gpu> <phase> : one SU2 run, wall time in wall_seconds.txt
run_case() {
  local s=$1 v=$2 dev=$3 ph=$4
  local d=$RUN/${s}_${v}_${dev}_${ph}
  rm -rf "$d"; mkdir -p "$d"; ln -sf "$RUN/meshes/cyl_$s.su2" "$d/mesh.su2"
  local frozen=NO; [ "$v" = frozen ] && frozen=YES
  local iter=$TIME_ITER minval=-99 kok=NO
  [ "$ph" = conv ] && { iter=$MAXITER; minval=$MINVAL; }
  [ "$dev" = gpu ] && kok=YES
  sed -e "s|@MESH@|mesh.su2|" -e "s|@FROZEN@|$frozen|" -e "s|@ITER@|$iter|" -e "s|@WRT@|$iter|" \
      -e "s|@MINVAL@|$minval|" -e "s|@KOKKOS@|$kok|" "$B/cylinder_base.cfg" > "$d/run.cfg"
  local t0=$(date +%s.%N) rc
  if [ "$dev" = cpu ]; then
    ( cd "$d" && mpirun $MPIRUN_OPTS -np "$NP" "$CPU_BIN" run.cfg > log.txt 2>&1 ); rc=$?
  else
    ( cd "$d" && env $GPU_ENV "$GPU_BIN" run.cfg > log.txt 2>&1 ); rc=$?
  fi
  echo "$(echo "$(date +%s.%N) - $t0" | bc)" > "$d/wall_seconds.txt"
  local last=$(grep -E '^\|' "$d/log.txt" | tail -1 | tr -s ' ' | cut -c1-110)
  note "RUN $s $v $dev $ph rc=$rc wall=$(printf '%.0f' "$(cat "$d/wall_seconds.txt")")s last: $last"
  grep -h 'device-resident state\|kernel species capacity\|ILU device apply\|ILU update map\|NaN\|nan\|diverg' "$d/log.txt" \
    | sort | uniq -c | head -12 > "$d/startup_lines.txt"
  if [ "$dev" = gpu ]; then
    note "  GPU: $(grep -m1 -o 'device-resident state (Step 6): [A-Z]*.*' "$d/log.txt" | cut -c1-120)"
  fi
}

do_phase() {
  local ph=$1
  for s in $SIZES; do for v in $VARIANTS; do
    run_case "$s" "$v" gpu "$ph"
    run_case "$s" "$v" cpu "$ph"
  done; done
}

do_report() {
  for s in $SIZES; do for v in $VARIANTS; do for ph in time conv; do
    local c=$RUN/${s}_${v}_cpu_$ph g=$RUN/${s}_${v}_gpu_$ph
    [ -d "$c" ] && [ -d "$g" ] || continue
    python3 "$B/nemo_bench_compare.py" compare "$c" "$g" "$OUT/json/${s}_${v}_$ph.json" --R 0.05 --tol "$TOL" \
      --plots "$OUT/plots/${s}_${v}_$ph" > "$OUT/compare_${s}_${v}_$ph.txt" 2>&1
    note "COMPARE $s $v $ph rc=$? $(tr -d '\n ' < "$OUT/compare_${s}_${v}_$ph.txt" | cut -c1-160)"
    # keep the small evidence files of each run with the report (logs, history, surface; not the volume restart)
    for dd in "$c" "$g"; do
      mkdir -p "$OUT/runs/$(basename "$dd")"
      cp "$dd"/{log.txt,history.csv,surface.csv,run.cfg,wall_seconds.txt,startup_lines.txt} "$OUT/runs/$(basename "$dd")/" 2>/dev/null
    done
  done; done; done
  python3 "$B/nemo_bench_compare.py" report "$OUT/json" "$OUT/REPORT.md" >> "$SUM" 2>&1
  note "REPORT -> $OUT/REPORT.md"
}

case $stage in
  setup) do_setup ;;
  mesh) do_mesh ;;
  time) do_phase time ;;
  converge) do_phase conv ;;
  report) do_report ;;
  all) do_setup; do_mesh; do_phase time; do_report; do_phase conv; do_report ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
note "=== done stage $stage -> $OUT"
