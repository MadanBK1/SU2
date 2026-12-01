#!/usr/bin/env bash
# Jacobi ILU apply test: same deterministic setup as speedup_clean (fixed CFL 5, FGMRES exactly 10 its, 100 iters, MG0),
# GPU only: exact hybrid ILU vs SU2_KOKKOS_ILU_APPLY=jacobi with SWEEPS in $SWEEPS, mesh tag in $MESH (0.15M|0.5M).
set -u
R=$HOME/software/AgenticTest/kk/refine_large
GPU=$HOME/software/AgenticTest/SU2/build-kokkos-cuda/SU2_CFD/src/SU2_CFD
MESH=${MESH:-0.15M}; SWEEPS=${SWEEPS:-"1 2 3 5"}
SRC=$R/speedup_clean/${MESH}_mg0_gpu/run.cfg
OUT=$R/jacobi_test; mkdir -p "$OUT"
pgrep -x SU2_CFD > /dev/null && { echo "ABORT: busy"; exit 3; }
[ -s "$SRC" ] || { echo "missing $SRC"; exit 2; }
summ() {  # mean s/iter (10..99), final rms rho0, mean / worst linear residual
  awk -F, 'NR==1 {for (k=1;k<=NF;k++) {h=$k; gsub(/[" ]/,"",h); if (h=="rms[Rho_0]") c=k; if (h=="LinSolRes") l=k}}
           NR>12 {gsub(/ /,"",$4); s+=$4; n++} NR>2 {r=$c; if (l) {lr+=$l; m++; if ($l>w || m==1) w=$l}}
           END {printf "s/iter=%.3f rho0_final=%.3f linres_mean=%.2f linres_worst=%.2f", s/n, r, (m?lr/m:0), w}' "$1"
}
for v in exact $SWEEPS; do
  d=$OUT/${MESH}_$v; rm -rf "$d"; mkdir -p "$d"; cp "$SRC" "$d/run.cfg"
  if [ "$v" = exact ]; then envs="SU2_KOKKOS_ILU_APPLY=hybrid"; else envs="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_SWEEPS=$v"; fi
  (cd "$d" && env $envs taskset -c 9 "$GPU" run.cfg > log.txt 2>&1); rc=$?
  echo "$MESH ilu=$v rc=$rc $(summ "$d/history.csv")  $(grep -m1 -o 'ILU device apply: [a-z]*[^)]*' "$d/log.txt" | cut -c1-60)" | tee -a "$OUT/summary.txt"
done
