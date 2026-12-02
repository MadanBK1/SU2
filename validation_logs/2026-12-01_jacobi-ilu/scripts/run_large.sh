#!/usr/bin/env bash
# Larger-mesh timing of the refine variants: hypersonic cylinder 1001x501 (0.5M pts), AIR-5 reacting, V100.
# Same variants as refine_manual.sh timing. Records wall time and mean per-iteration time (history Time(sec), iters 1..N-1).
set -u
ROOT=$HOME/software/AgenticTest/SU2
R=$HOME/software/AgenticTest/kk/refine_large
M=$R/meshes/cyl_1001x501.su2
ITER=${ITER:-40}; REPEAT=${REPEAT:-3}
OUT=$ROOT/validation_logs/2026-12-01_refine-large
mkdir -p "$OUT"
SUM=$OUT/SUMMARY.txt; TT=$OUT/timings.txt
note() { echo "$(date -Is) $*" | tee -a "$SUM"; }
exec 9> "$ROOT/.refine_manual.lock"
flock -n 9 || { echo "refine_manual.sh is running; exiting"; exit 3; }
pgrep -x ollama > /dev/null && { note "ABORT: ollama running"; exit 4; }
note "=== refine-large start, HEAD $(git -C "$ROOT" rev-parse --short HEAD), mesh $(basename $M) ITER=$ITER REPEAT=$REPEAT"
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1
echo "case variant run wall_s s_per_iter rc" > "$TT"
variants=(
  "default|build-kokkos-cuda|"
  "specialize0|build-kokkos-cuda|SU2_KOKKOS_NEMO_SPECIALIZE=0"
  "lb256x2|build-kokkos-cuda-lb|"
  "spmv_row|build-kokkos-cuda|SU2_KOKKOS_SPMV=row"
  "ilu_hybrid|build-kokkos-cuda|SU2_KOKKOS_ILU_APPLY=hybrid"
  "row+hybrid|build-kokkos-cuda|SU2_KOKKOS_SPMV=row SU2_KOKKOS_ILU_APPLY=hybrid"
  "unfused|build-kokkos-cuda|SU2_KOKKOS_KRYLOV_FUSE=0 SU2_KOKKOS_MULTIDOT=loop SU2_KOKKOS_ILU_UPDMAP=0"
  "noexact|build-kokkos-cuda-noexact|"
  "hybrid_w256|build-kokkos-cuda|SU2_KOKKOS_ILU_APPLY=hybrid SU2_KOKKOS_ILU_WIDE=256"
)
c=cyl05M_chem
# Interleave variants inside each repeat so drift (thermal, clocks) does not bias one variant.
for r in $(seq 1 "$REPEAT"); do
  for v in "${variants[@]}"; do
    IFS='|' read -r name bdir envs <<< "$v"
    b=$ROOT/$bdir/SU2_CFD/src/SU2_CFD; [ -x "$b" ] || { note "SKIP $name (no $bdir)"; continue; }
    d=$R/runs/${name//+/_}_$r; rm -rf "$d"; mkdir -p "$d"
    sed -e "s/@FROZEN@/NO/;s/@ITER@/$ITER/;s/@MINVAL@/-20/;s/@KOKKOS@/YES/;s#@MESH@#$M#;s/@WRT@/1000000/" \
      "$ROOT/TestCases/kokkos_nemo/bench/cylinder_base.cfg" > "$d/run.cfg"
    t0=$(date +%s.%N)
    ( cd "$d" && env $envs "$b" run.cfg > log.txt 2>&1 ); rc=$?
    w=$(echo "$(date +%s.%N) - $t0" | bc)
    spi=$(awk -F, 'NR>2 {gsub(/ /,"",$4); s+=$4; n++} END {if (n) printf "%.4f", s/n; else print "nan"}' "$d/history.csv" 2>/dev/null)
    echo "$c $name $r $(printf '%.2f' "$w") ${spi:-nan} $rc" >> "$TT"
    grep -h 'KOKKOS_NEMO_PERF\|KOKKOS\] ILU\|kernel species capacity' "$d/log.txt" | tail -30 > "$OUT/timing-${name//+/_}-r$r.log"
    tail -1 "$d/history.csv" | cut -c1-200 >> "$OUT/timing-${name//+/_}-r$r.log"
    note "TIMING $name r$r rc=$rc wall=$(printf '%.2f' "$w")s s/iter=${spi:-nan}"
    [ "$rc" -ne 0 ] && { tail -20 "$d/log.txt" > "$OUT/FAIL-${name//+/_}-r$r.log"; }
  done
done
note "=== done refine-large -> $OUT"
