#!/usr/bin/env bash
# Phase 3 study (queued after overnight_adapt.sh so GPU runs never overlap the CPU timing runs).
# From the converged first-order solution on the 100k base mesh (cycle 0, not re-run), one adaptation per variant
# (anisotropy cap x hmax x hgrad, same 100k target, defaults otherwise), first-order GPU solve to -8 (cap 15000),
# gate, mesh quality (physical / metric / SU2 CV / solver), and comparison with the 0.5M solution.
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
O=$R/phase3; L=$V/phase3; mkdir -p $O $L
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
M0=$R/adapt_cyl_v1/mesh_c0.su2; F0=$R/adapt_cyl_v1/cycle0/stage1/flow_002005.vtu
CFG=$R/adapt_cyl_v3/cycle1/stage1/run.cfg
log() { echo "$(date -Is) $*" | tee -a $L/STATUS.txt; }
until grep -q "DONE\|FAILED" $V/adapt_cyl_v3/OVERNIGHT.txt 2>/dev/null && ! pgrep -f overnight_adapt.sh > /dev/null; do sleep 120; done
until ! pgrep -x SU2_CFD > /dev/null && ! pgrep -x mpirun > /dev/null; do sleep 60; done
log "start"; echo "- $(date '+%m-%d %H:%M') phase3_study.sh started (aniso x hmax x hgrad variants)" >> $V/PROGRESS.md
VARS="a15_h020_g13:15:0.02:1.3 a10_h020_g13:10:0.02:1.3 a05_h020_g13:5:0.02:1.3 a01_h020_g13:1:0.02:1.3
a15_h005_g13:15:0.005:1.3 a10_h005_g13:10:0.005:1.3 a05_h005_g13:5:0.005:1.3 a01_h005_g13:1:0.005:1.3
a10_h005_g11:10:0.005:1.1 a10_h005_g15:10:0.005:1.5"
runs=(); python3 $S/mesh_quality.py --header > $L/QUALITY.md
python3 $S/mesh_quality.py "base 100k (quads)" $M0 /nonexistent $R/adapt_cyl_v1/cycle0/stage1 >> $L/QUALITY.md 2>/dev/null
for v in $VARS; do
  IFS=: read tag an hm hg <<< "$v"; d=$O/$tag; rm -rf $d; mkdir -p $d/run
  t0=$(date +%s)
  python3 $S/su2_mmg_adapt_bl.py $M0 $F0 $d/mesh.su2 --base $M0 --ni 401 --layers 45 --target-nodes 100000 \
     --max-aniso $an --hmax $hm --hgrad $hg --workdir $d/mmg > $d/adapt.log 2>&1
  rc=$?; ta=$(( $(date +%s) - t0 ))
  if [ $rc -ne 0 ]; then log "$tag adapt FAILED rc=$rc: $(grep 'ADAPT ERROR' $d/adapt.log)"; continue; fi
  sed -e "s#^MESH_FILENAME=.*#MESH_FILENAME= $d/mesh.su2#" -e "s/^ITER=.*/ITER= 15000/" $CFG > $d/run/run.cfg
  t0=$(date +%s); (cd $d/run && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1); rs=$?; ts=$(( $(date +%s) - t0 ))
  chk=$(python3 $S/check_run.py $d/run --target -8)
  log "$tag adapt ${ta}s solve ${ts}s rc=$rs $(grep -E '^nodes' $d/adapt.log | cut -c1-60) | $chk"
  python3 $S/mesh_quality.py $tag $d/mesh.su2 $d/mmg $d/run >> $L/QUALITY.md 2>> $L/quality.err
  grep -q "^Inner_Iter\|history" /dev/null; [ -s $d/run/history.csv ] && runs+=("$tag:$d/mesh.su2:$d/run")
done
python3 $S/cycle_report.py --ref-mesh $R/meshes/cyl_1001x501_A3B8_b25_e20.su2 --ref-run $R/cyl_converge/stage1_first_order \
   --out $L/ACCURACY.md "c0 base 100k:$M0:$R/adapt_cyl_v1/cycle0/stage1" "${runs[@]}" > $L/report.out 2>&1
log "report rc=$?"; echo DONE >> $L/STATUS.txt
echo "- $(date '+%m-%d %H:%M') phase3_study.sh done: phase3/QUALITY.md, phase3/ACCURACY.md" >> $V/PROGRESS.md
