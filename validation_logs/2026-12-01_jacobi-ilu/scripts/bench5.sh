#!/usr/bin/env bash
# 5-repeat benchmark (median + variability): frozen AIR-5 Mach 3 cylinder, fixed work per iteration (CFL 5, no CFL
# adaptation, FGMRES exactly 10 its, MG0), 60 iterations, mean s/iter over iterations 10..59.
# GPU: exact (default hybrid ILU), Jacobi 1/2/3 sweeps (team 2x16). CPU: 10 MPI ranks (build-cpu-mpi). Rounds are
# interleaved (all variants per round) so clock/thermal drift does not bias one variant.
set -u
K=$HOME/software/AgenticTest/kk/refine_large
SU2=$HOME/software/AgenticTest/SU2
OUT=$SU2/validation_logs/2026-12-01_jacobi-ilu/bench5; mkdir -p "$OUT"
GPU=$SU2/build-kokkos-cuda/SU2_CFD/src/SU2_CFD
CPU=$SU2/build-cpu-mpi/SU2_CFD/src/SU2_CFD
REPS=${REPS:-5}; ITER=${ITER:-60}
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16"
variants=("gpu_exact|gpu|" "gpu_jac1|gpu|$J SU2_KOKKOS_ILU_SWEEPS=1" "gpu_jac2|gpu|$J SU2_KOKKOS_ILU_SWEEPS=2"
          "gpu_jac3|gpu|$J SU2_KOKKOS_ILU_SWEEPS=3" "cpu_np10|cpu|")
echo "mesh variant rep s_per_iter rc" > "$OUT/raw.txt"
for r in $(seq 1 "$REPS"); do
  for mesh in 0.15M 0.5M; do
    for v in "${variants[@]}"; do
      IFS='|' read -r name hw envs <<< "$v"
      d=$K/bench5/${mesh}_${name}_r$r; rm -rf "$d"; mkdir -p "$d"
      src=$K/speedup_clean/${mesh}_mg0_${hw}/run.cfg
      sed "s/^ITER=.*/ITER= $ITER/" "$src" > "$d/run.cfg"
      if [ "$hw" = gpu ]; then
        (cd "$d" && env $envs taskset -c 9 "$GPU" run.cfg > log.txt 2>&1)
      else
        (cd "$d" && OMP_NUM_THREADS=1 mpirun -np 10 --bind-to core --map-by core -x OMP_NUM_THREADS "$CPU" run.cfg > log.txt 2>&1)
      fi
      rc=$?
      spi=$(awk -F, 'NR>12 {gsub(/ /,"",$4); s+=$4; n++} END {if (n) printf "%.4f", s/n; else print "nan"}' "$d/history.csv" 2>/dev/null)
      echo "$mesh $name $r ${spi:-nan} $rc" | tee -a "$OUT/raw.txt"
    done
  done
done
python3 - "$OUT/raw.txt" > "$OUT/BENCH5.txt" << 'EOF'
import sys, statistics as st
rows = [l.split() for l in open(sys.argv[1]).read().splitlines()[1:] if l.strip()]
data = {}
for mesh, name, rep, spi, rc in rows:
    if rc == "0" and spi != "nan":
        data.setdefault((mesh, name), []).append(float(spi))
print("%-6s %-10s %3s %8s %8s %8s %7s %14s %14s" % ("mesh", "variant", "n", "median", "min", "max", "CV%", "vs gpu_exact", "vs cpu_np10"))
for (mesh, name), v in sorted(data.items()):
    med = st.median(v); cv = 100 * st.pstdev(v) / st.mean(v)
    ge = data.get((mesh, "gpu_exact")); cp = data.get((mesh, "cpu_np10"))
    print("%-6s %-10s %3d %8.4f %8.4f %8.4f %7.1f %13.2fx %13.2fx" % (mesh, name, len(v), med, min(v), max(v), cv,
          st.median(ge) / med if ge else float("nan"), st.median(cp) / med if cp else float("nan")))
EOF
cat "$OUT/BENCH5.txt"
