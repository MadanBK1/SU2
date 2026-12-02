#!/usr/bin/env bash
# Iterative-convergence check (2026-12-02): at rms[Rho_0] = -8 the wall heat flux was still falling 3-9% per last 10% of
# iterations (fine meshes most). Restart each key first-order run from its restart_flow.dat and continue to -11
# (cap 8000 more iterations), same config otherwise. Queued after wedge_study.sh.
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
D=$R/deep; L=$V/deep_conv; mkdir -p $D $L
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
log() { echo "$(date -Is) $*" | tee -a $L/STATUS.txt; }
until grep -q DONE $V/wedge_adapt/STATUS.txt 2>/dev/null && ! pgrep -f "wedge_study.sh" > /dev/null \
      && ! pgrep -x SU2_CFD > /dev/null; do sleep 60; done
log "start"; echo "- $(date '+%m-%d %H:%M') deep_conv.sh started (restart key runs to -11: HF iterative convergence)" >> $V/PROGRESS.md
RUNS=("25k:$R/ref_201x126/run" "100k:$R/adapt_cyl_v1/cycle0/stage1" "0.5M:$R/cyl_converge/stage1_first_order"
      "0.8M:$R/ref_1269x635/run" "wall2_0.5:$R/radapt_eval/wall2_0.5/run" "wall2_0.25:$R/radapt_eval/wall2_0.25/run"
      "ra_relax1:$R/radapt_eval/ra_relax1/run" "mmg_lp1:$R/radapt_eval/mmg_lp1/run" "mmg_legacy_c1:$R/adapt_cyl_v3/cycle1/stage1")
rows=()
for r in "${RUNS[@]}"; do
  lab=${r%%:*}; src=${r#*:}; d=$D/$lab; mkdir -p $d
  mesh=$(awk -F= '/^MESH_FILENAME/ {gsub(/ /,"",$2); print $2}' $src/run.cfg)
  sed -e "/^RESTART_SOL=/d;/^SOLUTION_FILENAME=/d;/^ITER=/d;/^CONV_RESIDUAL_MINVAL=/d;/^CONV_STARTITER=/d;/^OUTPUT_WRT_FREQ=/d" $src/run.cfg > $d/run.cfg
  printf "RESTART_SOL= YES\nSOLUTION_FILENAME= %s/restart_flow.dat\nITER= 8000\nCONV_RESIDUAL_MINVAL= -11\nCONV_STARTITER= 10\nOUTPUT_WRT_FREQ= 100000\n" $src >> $d/run.cfg
  t0=$(date +%s); (cd $d && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1); rc=$?; ts=$(( $(date +%s) - t0 ))
  chk=$(python3 $S/check_run.py $d --target -11)
  log "$lab rc=$rc ${ts}s $(python3 -c "
import csv; h=list(csv.reader(open('$d/history.csv'))); hd=[x.strip().strip('\"') for x in h[0]]; v=[[float(x) for x in q] for q in h[1:]]
c=lambda n,i: v[i][hd.index(n)]; n=len(v); k=max(0,n-500)
print('it %d rho0 %.2f HF %.1f (500 it before %.1f) CD %.5f' % (n, c('rms[Rho_0]',-1), c('HF',-1), c('HF',k), c('CD',-1)))") | $chk"
  rows+=("$lab:$mesh:$d")
done
REF=$D/0.8M; RM=$(awk -F= '/^MESH_FILENAME/ {gsub(/ /,"",$2); print $2}' $REF/run.cfg)
python3 $S/cycle_report.py --ref-mesh $RM --ref-run $REF --out $L/RESULT.md "${rows[@]}" > $L/report.out 2>&1
log "report done"; echo DONE >> $L/STATUS.txt
echo "- $(date '+%m-%d %H:%M') deep_conv.sh done: deep_conv/RESULT.md (all vs 0.8M at -11)" >> $V/PROGRESS.md
