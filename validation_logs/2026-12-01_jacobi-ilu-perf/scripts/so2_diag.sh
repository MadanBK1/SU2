#!/usr/bin/env bash
# Second-order divergence diagnosis (2026-12-02). Finding from early_so*/ref_base snapshots: blow-up starts at the WALL
# on the shoulder (86-110 deg from stagnation, r/R 1.0-1.07), T_ve rises first (302 -> 420 K while T_tr 616 K), then
# 80,000 K. Not the bow shock. Hypothesis: reconstruction overshoot in stretched wall cells (WLS gradients) + limiter.
# Tests on the 100k structured cylinder, second order MSW + Venkatakrishnan-Wang as early_so, CFL cap 10, 8000 it max.
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
E=$R/so2_diag; L=$V/so2_diag; mkdir -p $E $L
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
M0=$R/adapt_cyl_v1/mesh_c0.su2; BASE=$R/early_so_cfl10/ref_base/run.cfg
log() { echo "$(date -Is) $*" | tee -a $L/STATUS.txt; }
until grep -q DONE $V/biconic/STATUS.txt 2>/dev/null && ! pgrep -f "biconic_study.sh|wedge_adapt2.sh" > /dev/null \
      && ! pgrep -x SU2_CFD > /dev/null; do sleep 60; done
log "start"; echo "- $(date '+%m-%d %H:%M') so2_diag.sh started (second-order divergence tests)" >> $V/PROGRESS.md
run() {  # $1 tag, rest: extra config lines
  local t=$1; shift; local d=$E/$t; mkdir -p $d
  sed -e "s#^MESH_FILENAME=.*#MESH_FILENAME= $M0#" -e "s/^ITER=.*/ITER= 8000/" -e "s/^OUTPUT_WRT_FREQ=.*/OUTPUT_WRT_FREQ= 1000/" $BASE \
    | grep -vE "^(NUM_METHOD_GRAD_RECON|VENKAT_LIMITER_COEFF|LIMITER_ITER)=" > $d/run.cfg
  grep -q "^VENKAT_LIMITER_COEFF" $d/run.cfg || echo "VENKAT_LIMITER_COEFF= 0.05" >> $d/run.cfg
  grep -q "^LIMITER_ITER" $d/run.cfg || echo "LIMITER_ITER= 999999" >> $d/run.cfg
  for l in "$@"; do k=${l%%=*}; sed -i "/^$k=/d" $d/run.cfg; echo "$l" >> $d/run.cfg; done
  local t0=$(date +%s); (cd $d && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1); local ts=$(( $(date +%s) - t0 ))
  log "$t ${ts}s $(python3 -c "
import csv; h=list(csv.reader(open('$d/history.csv'))); hd=[x.strip().strip('\"') for x in h[0]]; v=[[float(x) for x in q] for q in h[1:]]
r=[q[hd.index('rms[Rho_0]')] for q in v]; print('it %d rho0 min %.2f last %.2f HF %.1f CD %.5f' % (len(v), min(r), r[-1], v[-1][hd.index('HF')], v[-1][hd.index('CD')]))") | $(python3 $S/check_run.py $d --target -8 | cut -c1-90)"
}
run control                                                  # reproduce: expected divergence ~4700
run recon_gg "NUM_METHOD_GRAD_RECON= GREEN_GAUSS"
run venkat05 "VENKAT_LIMITER_COEFF= 0.5"
run freeze2000 "LIMITER_ITER= 2000"
run gg_venkat05 "NUM_METHOD_GRAD_RECON= GREEN_GAUSS" "VENKAT_LIMITER_COEFF= 0.5"
log "done"; echo DONE >> $L/STATUS.txt
echo "- $(date '+%m-%d %H:%M') so2_diag.sh done: so2_diag/STATUS.txt" >> $V/PROGRESS.md
