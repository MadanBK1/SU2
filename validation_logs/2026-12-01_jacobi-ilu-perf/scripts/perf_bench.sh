#!/usr/bin/env bash
# Perf benchmark (perf workspace build): frozen AIR-5 Mach 3 cylinder, fixed work per iteration (CFL 5, no CFL
# adaptation, FGMRES exactly 10 its, MG0). Mean s/iter over iterations 10..ITER-1 and mean log10 linear residual.
# Usage: MESHES="0.5M 1M 2M" REPS=5 ITER=60 VARIANTS="name|hw|env ..." OUT=<dir> perf_bench.sh
# Rounds are interleaved (every variant once per round) so drift does not bias one variant.
set -u
K=$HOME/software/AgenticTest/kk/refine_large
GPU=${GPU:-$HOME/software/AgenticTest/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD}
CPU=${CPU:-$HOME/software/AgenticTest/SU2/build-cpu-mpi/SU2_CFD/src/SU2_CFD}
OUT=${OUT:-$HOME/software/AgenticTest/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/bench}
MESHES=${MESHES:-"0.5M"}; REPS=${REPS:-1}; ITER=${ITER:-60}
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16"
DEFAULT_VARIANTS="g_exact|gpu| g_j1|gpu|$J,SU2_KOKKOS_ILU_SWEEPS=1 g_j2|gpu|$J,SU2_KOKKOS_ILU_SWEEPS=2"
read -r -a VARS <<< "${VARIANTS:-$DEFAULT_VARIANTS}"
mkdir -p "$OUT"; RAW=$OUT/raw.txt; [ -f "$RAW" ] || echo "mesh variant rep s_per_iter linres rc" > "$RAW"
declare -A MESHF=([0.15M]=cyl_601x251_A3B8_b25_e20 [0.5M]=cyl_1001x501_A3B8_b25_e20
                  [1M]=cyl_1415x707_A3B8_b25_e20 [2M]=cyl_2001x1001_A3B8_b25_e20)
pgrep -x ollama > /dev/null && { echo "ABORT: ollama running"; exit 4; }
for r in $(seq 1 "$REPS"); do
  for mesh in $MESHES; do
    for v in "${VARS[@]}"; do
      IFS='|' read -r name hw envs <<< "$v"; envs=${envs//,/ }
      d=$K/perf_bench/${mesh}_${name}_r$r; rm -rf "$d"; mkdir -p "$d"
      sed -e "s/^ITER=.*/ITER= $ITER/" -e "s#^MESH_FILENAME=.*#MESH_FILENAME= $K/meshes/${MESHF[$mesh]}.su2#" \
        "$K/speedup_clean/0.5M_mg0_${hw}/run.cfg" > "$d/run.cfg"
      if [ "$hw" = gpu ]; then
        # optional cool start (V100S throttles at ~80 C): TMAX=<C> waits until the GPU is at or below TMAX
        [ -n "${TMAX:-}" ] && while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt "$TMAX" ]; do sleep 5; done
        (cd "$d" && env $envs taskset -c 9 "$GPU" run.cfg > log.txt 2>&1)
      else
        (cd "$d" && OMP_NUM_THREADS=1 mpirun -np 10 --bind-to core --map-by core -x OMP_NUM_THREADS "$CPU" run.cfg > log.txt 2>&1)
      fi
      rc=$?
      res=$(awk -F, 'NR==1 {for (k=1;k<=NF;k++) {h=$k; gsub(/[" ]/,"",h); if (h=="LinSolRes") l=k}}
                     NR>12 {gsub(/ /,"",$4); s+=$4; n++; if (l) {lr+=$l; m++}}
                     END {if (n) printf "%.4f %.2f", s/n, (m?lr/m:0); else print "nan nan"}' "$d/history.csv" 2>/dev/null)
      echo "$mesh $name $r ${res:-nan nan} $rc" | tee -a "$RAW"
    done
  done
done
python3 - "$RAW" > "$OUT/SUMMARY.txt" << 'EOF'
import sys, statistics as st
rows = [l.split() for l in open(sys.argv[1]).read().splitlines()[1:] if l.strip()]
d = {}
for mesh, name, rep, spi, lr, rc in rows:
    if rc == "0" and spi != "nan":
        d.setdefault((mesh, name), []).append((float(spi), float(lr)))
print("%-5s %-16s %2s %8s %8s %8s %6s %8s %10s %10s" % ("mesh", "variant", "n", "median", "min", "max", "CV%", "linres", "vs g_exact", "vs c_np10"))
for (mesh, name), v in sorted(d.items()):
    s = [a for a, _ in v]; med = st.median(s); cv = 100 * (st.pstdev(s) / st.mean(s) if len(s) > 1 else 0)
    ge = d.get((mesh, "g_exact")); cp = d.get((mesh, "c_np10"))
    f = lambda ref: st.median([a for a, _ in ref]) / med if ref else float("nan")
    print("%-5s %-16s %2d %8.4f %8.4f %8.4f %6.1f %8.2f %9.2fx %9.2fx" % (mesh, name, len(s), med, min(s), max(s), cv,
          st.mean([b for _, b in v]), f(ge), f(cp)))
EOF
cat "$OUT/SUMMARY.txt"
