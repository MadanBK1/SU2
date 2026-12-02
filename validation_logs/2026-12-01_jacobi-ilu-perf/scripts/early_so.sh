#!/usr/bin/env bash
# Owner request 2026-12-02: adapt EARLY (from an unconverged solution) and use SECOND ORDER from the start.
# Second order = MSW + Venkatakrishnan-Wang 0.05, limiter never frozen (cleanest setting found; on the 100k quad mesh it
# diverged after ~3000-5000 iterations when restarted from first order). Everything starts from freestream.
#  ref : base 100k mesh, second order from freestream to -8 (cap 15000)        -> does second order converge at all?
#  c0..c2: second order from freestream for EARLY_IT iterations (default 1500, inside the stable window), gate (no
#          divergence), adapt on that unconverged solution (aniso cap 5: no slivers in Phase 3) -> next mesh
#  c3  : final second-order solve on the last adapted mesh to -8 (cap 15000)
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
TAG=${TAG:-}; E=$R/early_so$TAG; L=$V/early_so$TAG; mkdir -p $E $L
CFLMAX=${CFLMAX:-25.0}   # adaptive CFL cap (case default 25)
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
EARLY_IT=${EARLY_IT:-1500}; ANISO=${ANISO:-5}
M0=$R/adapt_cyl_v1/mesh_c0.su2; CFG=$R/adapt_cyl_v3/cycle1/stage1/run.cfg
log() { echo "$(date -Is) $*" | tee -a $L/STATUS.txt; }
WAIT=${WAIT:-$V/tri_control/split.txt}
until grep -q DONE $WAIT 2>/dev/null && ! pgrep -f "tri_control.sh|phase3_study.sh|radapt_cfd.sh" > /dev/null \
      && ! pgrep -x SU2_CFD > /dev/null; do sleep 60; done
log "start (EARLY_IT $EARLY_IT, aniso $ANISO, CFL cap $CFLMAX)"; echo "- $(date '+%m-%d %H:%M') early_so.sh started (early adaptation, second order MSW+Wang)" >> $V/PROGRESS.md
cfg() {  # $1 mesh $2 iter
  sed -e "s#^MESH_FILENAME=.*#MESH_FILENAME= $1#" -e "s/^ITER=.*/ITER= $2/" -e "s/^MUSCL_FLOW=.*/MUSCL_FLOW= YES/" \
      -e "s/^CONV_NUM_METHOD_FLOW=.*/CONV_NUM_METHOD_FLOW= MSW/" -e "s/^SLOPE_LIMITER_FLOW=.*/SLOPE_LIMITER_FLOW= VENKATAKRISHNAN_WANG/" \
      -e "s/^VENKAT_LIMITER_COEFF=.*/VENKAT_LIMITER_COEFF= 0.05/" -e "s/^OUTPUT_WRT_FREQ=.*/OUTPUT_WRT_FREQ= 500/" \
      -e "s/^CFL_ADAPT_PARAM=.*/CFL_ADAPT_PARAM= ( 0.5, 1.05, 5.0, $CFLMAX )/" $CFG
  echo "LIMITER_ITER= 999999"
}
solve() {  # $1 dir $2 mesh $3 iter
  mkdir -p $1; cfg $2 $3 > $1/run.cfg; local t0=$(date +%s)
  (cd $1 && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1); local rc=$?
  echo "solve $1 $(( $(date +%s) - t0 ))" >> $L/TIMES.txt; return $rc
}
summ() { tail -1 $1/history.csv | awk -F, '{printf "it %d rho0 %.2f rhoE %.2f HF %.1f", $3, $6, $13, $31}'; }

solve $E/ref_base $M0 15000; rc=$?
log "ref base second order rc=$rc $(summ $E/ref_base) | $(python3 $S/check_run.py $E/ref_base --target -8)"
mesh=$M0; cp $M0 $E/mesh_c0.su2
for c in 0 1 2; do
  d=$E/cycle$c; solve $d $mesh $EARLY_IT; rc=$?
  chk=$(python3 $S/check_run.py $d); log "cycle $c early solve rc=$rc $(summ $d) | $chk"
  [[ $chk == ACCEPT* ]] || { log "FAILED: cycle $c rejected"; echo FAILED >> $L/STATUS.txt; break; }
  f=$(ls -t $d/flow*.vtu | head -1); t0=$(date +%s)
  python3 $S/su2_mmg_adapt_bl.py $mesh $f $E/mesh_c$((c+1)).su2 --base $M0 --ni 401 --layers 45 --target-nodes 100000 \
     --max-aniso $ANISO --workdir $d/mmg --dump-metric $d/criteria.vtk > $d/adapt.log 2>&1
  rc=$?; echo "adapt $d $(( $(date +%s) - t0 ))" >> $L/TIMES.txt
  log "cycle $c adapt rc=$rc $(grep -E '^nodes|min angle|ADAPT ERROR' $d/adapt.log | tr '\n' ' ' | cut -c1-200)"
  [ $rc -eq 0 ] || { log "FAILED: adaptation"; echo FAILED >> $L/STATUS.txt; break; }
  mesh=$E/mesh_c$((c+1)).su2
done
if ! grep -q FAILED $L/STATUS.txt; then
  solve $E/final $mesh 15000; rc=$?
  log "final second order on $(basename $mesh) rc=$rc $(summ $E/final) | $(python3 $S/check_run.py $E/final --target -8)"
fi
runs=("base 2nd order:$M0:$E/ref_base")
[ -f $E/final/history.csv ] && runs+=("adapted (early) 2nd order:$mesh:$E/final")
python3 $S/cycle_report.py --ref-mesh $R/meshes/cyl_1001x501_A3B8_b25_e20.su2 --ref-run $R/cyl_converge/stage1_first_order \
   --out $L/RESULT.md "base 1st order:$M0:$R/adapt_cyl_v1/cycle0/stage1" "${runs[@]}" > $L/report.out 2>&1
python3 $S/mesh_quality.py --header > $L/QUALITY.md
for c in 1 2 3; do [ -f $E/mesh_c$c.su2 ] && python3 $S/mesh_quality.py mesh_c$c $E/mesh_c$c.su2 $E/cycle$((c-1))/mmg \
   $([ $c -eq 3 ] && [ -d $E/final ] && echo $E/final) >> $L/QUALITY.md 2>/dev/null; done
log "report done"; echo DONE >> $L/STATUS.txt
echo "- $(date '+%m-%d %H:%M') early_so.sh$TAG done: early_so$TAG/RESULT.md, STATUS.txt" >> $V/PROGRESS.md
