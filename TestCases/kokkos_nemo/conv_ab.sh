#!/usr/bin/env bash
# review-57 step 5: viscous Jacobian A/B — new (bf85a6e default) vs SU2_NEMO_VISC_JAC_LEGACY=1,
# serial production build, ITER=300 (cfg's ITER replaced). Tables: rms[Rho_0] at inner iters
# 50/100/200/299 (screen table is 0-based; last row = ITER-1) + wall time per run.
# NOTE: this SU2 never prints per-iteration linear-iteration counts (BCGSTAB capped at
# LINEAR_SOLVER_ITER=5, no log line) — see report in the conv log.
# Usage: conv_ab.sh <log-file> [cases...]   (default cases: super_cat axi_visccone)
set -u
T0=$(cd "$(dirname "$0")/../.." && pwd)
SU2=${SU2_ROOT:-$T0}
BIN=${BIN:-$SU2/build-kokkos-serial/SU2_CFD/src/SU2_CFD}
TC=$SU2/TestCases/nonequilibrium
M=${MESH_DIR:-$HOME/software/AgenticTest/kk/meshes}
RUN=${RUN_DIR:-$HOME/software/AgenticTest/kk/runs}
ITER=${ITER:-300}
LOGF=${1:?log file}; shift
cases=("$@"); [ ${#cases[@]} -eq 0 ] && cases=(super_cat axi_visccone)
declare -A CFG=( [super_cat]=$TC/visc_wedge/super_cat.cfg
                 [axi_visccone]=$TC/visc_wedge/axi_visccone.cfg )
{
echo "conv A/B: new vs SU2_NEMO_VISC_JAC_LEGACY=1 | BIN=$BIN | ITER=$ITER | $(date -Is)"
for c in "${cases[@]}"; do
  for v in new legacy; do
    d=$RUN/convab_${c}_${v}; rm -rf "$d"; mkdir -p "$d"; cd "$d"
    cp "${CFG[$c]}" run.cfg
    ln -sf $M/*.su2 .
    sed -i '/^ENABLE_KOKKOS/d' run.cfg; printf "\nENABLE_KOKKOS= YES\n" >> run.cfg
    sed -i '/^ITER[ =]/d' run.cfg; echo "ITER= $ITER" >> run.cfg
    legacy=""; [ "$v" = legacy ] && legacy="SU2_NEMO_VISC_JAC_LEGACY=1"
    t0=$(date +%s.%N)
    env $legacy "$BIN" run.cfg > log.txt 2>&1; rc=$?
    t1=$(date +%s.%N)
    wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}')
    echo "$c $v exit=$rc wall=${wall}s (run dir: $d)"
    [ $rc -ne 0 ] && tail -5 log.txt
    for it in 50 100 200 299; do
      row=$(awk -F'|' -v it="$it" 'NR>1 {n=$2+0} n==it {print $3; exit}' log.txt)
      [ -n "$row" ] && echo "  rms[Rho_0] @ inner $it: $row"
    done
  done
done
} > "$LOGF" 2>&1
cat "$LOGF"
