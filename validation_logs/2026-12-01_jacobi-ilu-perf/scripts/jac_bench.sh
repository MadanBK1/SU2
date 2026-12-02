#!/usr/bin/env bash
# GPU ILU variant benchmark. Usage: jac_bench.sh <tag> <mesh 0.15M|0.5M> <iter> "<name|ENV=.. ENV=..>" ...
# Same deterministic setup as speedup_clean (fixed CFL 5, FGMRES exactly 10 its, MG0). Mean s/iter over 10..iter-1.
set -u
tag=$1; mesh=$2; iter=$3; shift 3
R=$HOME/software/AgenticTest/kk/refine_large
GPU=$HOME/software/AgenticTest/SU2/build-kokkos-cuda/SU2_CFD/src/SU2_CFD
SRC=$R/speedup_clean/${mesh}_mg0_gpu/run.cfg
OUT=$R/jac_bench/$tag; mkdir -p "$OUT"
pgrep -x SU2_CFD > /dev/null && { echo "ABORT: busy"; exit 3; }
for v in "$@"; do
  name=${v%%|*}; envs=${v#*|}
  d=$OUT/$name; rm -rf "$d"; mkdir -p "$d"
  sed "s/^ITER=.*/ITER= $iter/" "$SRC" > "$d/run.cfg"
  (cd "$d" && env $envs taskset -c 9 "$GPU" run.cfg > log.txt 2>&1); rc=$?
  res=$(awk -F, 'NR==1 {for (k=1;k<=NF;k++) {h=$k; gsub(/[" ]/,"",h); if (h=="rms[Rho_0]") c=k; if (h=="LinSolRes") l=k}}
        NR>12 {gsub(/ /,"",$4); s+=$4; n++} NR>2 {r=$c; lr+=$l; m++}
        END {printf "s/iter=%.4f rho0=%.4f linres=%.2f", s/n, r, lr/m}' "$d/history.csv" 2>/dev/null)
  echo "$mesh $name rc=$rc $res" | tee -a "$OUT/summary.txt"
done
