#!/usr/bin/env bash
# Third case (owner question 2026-12-02 "what about biconic"): inviscid axisymmetric sharp biconic 15/30 deg, Mach 5,
# frozen AIR-5, 1000 Pa, 220 K. Exact Taylor-Maccoll check on cone 1 (biconic_exact.py), fine-mesh reference elsewhere.
# Inviscid NEMO does not converge at CFL 5 in the ORIGINAL code either (SU2-base host + kokkos probes, biconic/diag) ->
# fixed CFL 3. Gate: 3000-iteration probe must drop rms[Rho_0] >= 2 orders below its start, else stop.
# Structured family 25k / 100k / 400k vs adapt_any at 25k (lp1 a15, lp2 a15, legacy a15, lp1 a5; 2 cycles). First order.
# Target: 5 orders below the first-iteration residual. Queued after wedge_study.sh.
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
W=$R/biconic/study; L=$V/biconic; mkdir -p $W $L; MS=$A/kk/meshes; source $S/biconic_cfg.sh
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
log() { echo "$(date -Is) $*" | tee -a $L/STATUS.txt; }
until grep -q DONE $V/wedge_adapt/STATUS2.txt 2>/dev/null && ! pgrep -f "wedge_adapt2.sh|wedge_study.sh" > /dev/null \
      && ! pgrep -x SU2_CFD > /dev/null; do sleep 60; done
log "start"; echo "- $(date '+%m-%d %H:%M') biconic_study.sh started" >> $V/PROGRESS.md
solve() {  # $1 dir $2 mesh $3 minval [$4 iter]
  mkdir -p $1; biconic_cfg $2 1 $3 fixed3 | sed "s/^ITER=.*/ITER= ${4:-20000}/" > $1/run.cfg; local t0=$(date +%s)
  (cd $1 && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1); local ts=$(( $(date +%s) - t0 ))
  local chk=$(python3 $S/check_run.py $1 --target $3); echo "$1 $ts ${chk%%:*}" >> $L/TIMES.txt
  log "solve ${1#$W/} ${ts}s $chk"
}
solve $W/probe $MS/biconic_25k.su2 -50 3000
read R0 RL <<< $(python3 -c "
import csv; h=list(csv.reader(open('$W/probe/history.csv'))); hd=[x.strip().strip('\"') for x in h[0]]; k=hd.index('rms[Rho_0]')
v=[float(q[k]) for q in h[1:]]; print(v[0], min(v[-100:]))")
log "probe: rms[Rho_0] start $R0, last-100 min $RL"
if ! python3 -c "import sys; sys.exit(0 if $RL <= $R0 - 2 else 1)"; then
  log "STOP: biconic does not converge at CFL 3 (probe) - not run"; echo DONE >> $L/STATUS.txt; exit 0; fi
TGT=$(python3 -c "import math; print(math.floor($R0) - 5)"); log "target $TGT"
rows=()
for g in 25k 100k 400k; do solve $W/struct_$g $MS/biconic_$g.su2 $TGT; rows+=("structured $g:$MS/biconic_$g.su2:$W/struct_$g"); done
grep -q "struct_25k .* ACCEPT" $L/TIMES.txt || { log "base 25k did not converge; adaptation skipped"; }
if grep -q "struct_25k .* ACCEPT" $L/TIMES.txt; then
  for v in "lp1_a5:--norm-p 1:5" "lp1_a15:--norm-p 1:15" "lp2_a5:--norm-p 2:5" "legacy_a5::5"; do
    IFS=: read tag opt an <<< "$v"; mesh=$MS/biconic_25k.su2; sol=$W/struct_25k
    for c in 1 2; do
      d=$W/${tag}_c$c; mkdir -p $d; t0=$(date +%s)
      python3 $S/su2_mmg_adapt_any.py $mesh $sol/flow.vtu $d/mesh.su2 --target-nodes 25326 --fields Mach,Pressure \
          --max-aniso $an $opt --hmin 5e-5 --hmax 0.01 --workdir $d/mmg > $d/adapt.log 2>&1; rc=$?
      echo "$d/adapt $(( $(date +%s) - t0 ))" >> $L/TIMES.txt
      [ $rc -eq 0 ] || { log "$tag c$c adapt FAILED: $(tail -1 $d/adapt.log)"; break; }
      solve $d/run $d/mesh.su2 $TGT; [ -s $d/run/flow.vtu ] || break
      rows+=("$tag c$c:$d/mesh.su2:$d/run"); mesh=$d/mesh.su2; sol=$d/run
    done
  done
fi
RM=$MS/biconic_400k.su2; RR=$W/struct_400k
{ python3 $S/biconic_exact.py --header; for r in "${rows[@]}"; do IFS=: read lab m d <<< "$r"; python3 $S/biconic_exact.py "$lab" $m $d $RM $RR 2>> $L/exact.err; done; } > $L/RESULT.md
log "report done"; echo DONE >> $L/STATUS.txt
echo "- $(date '+%m-%d %H:%M') biconic_study.sh done: biconic/RESULT.md" >> $V/PROGRESS.md
