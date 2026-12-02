#!/usr/bin/env bash
# Grid-convergence family 25k / 100k / 0.5M / 0.8M (1M would exceed the V100's 32 GB: ~3.2 GB per 100k nodes), same geometry and stretching
# (make_cylinder_mesh_ext.py ... 0.05 3 8 2.5 20), same first-order config as all adaptation runs, freestream start,
# to -8 (cap 20000). Queued after radapt_cfd.sh. Then report + Richardson / GCI on CD, HF, stand-off.
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
L=$V/ref1m; d=$R/ref1m; mkdir -p $L $d/run
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
until grep -q DONE $V/early_so_cfl10/STATUS.txt 2>/dev/null && ! pgrep -f "radapt_cfd.sh|early_so.sh" > /dev/null && ! pgrep -x SU2_CFD > /dev/null; do sleep 60; done
echo "$(date -Is) start" > $L/STATUS.txt
for g in 201x126 1269x635; do
  M=$R/meshes/cyl_${g}_A3B8_b25_e20.su2; d=$R/ref_$g; mkdir -p $d/run
  [ -s $M ] || python3 $R/make_cylinder_mesh_ext.py ${g%x*} ${g#*x} $M 0.05 3 8 2.5 20 >> $L/gen.txt 2>&1
  sed -e "s#^MESH_FILENAME=.*#MESH_FILENAME= $M#" -e "s/^ITER=.*/ITER= 20000/" -e "s/^OUTPUT_WRT_FREQ=.*/OUTPUT_WRT_FREQ= 5000/" \
      $R/adapt_cyl_v3/cycle1/stage1/run.cfg > $d/run/run.cfg
  t0=$(date +%s); (cd $d/run && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1); rc=$?
  echo "$(date -Is) $g solve $(( $(date +%s) - t0 )) s rc $rc | $(python3 $S/check_run.py $d/run --target -8)" >> $L/STATUS.txt
done
F=$R/meshes/cyl_1269x635_A3B8_b25_e20.su2; FR=$R/ref_1269x635/run
if ! python3 $S/check_run.py $FR --target -8 > /dev/null; then F=$R/meshes/cyl_1001x501_A3B8_b25_e20.su2; FR=$R/cyl_converge/stage1_first_order; fi
python3 $S/cycle_report.py --ref-mesh $F --ref-run $FR --out $L/RESULT.md \
  "25k:$R/meshes/cyl_201x126_A3B8_b25_e20.su2:$R/ref_201x126/run" \
  "100k:$R/adapt_cyl_v1/mesh_c0.su2:$R/adapt_cyl_v1/cycle0/stage1" \
  "0.5M:$R/meshes/cyl_1001x501_A3B8_b25_e20.su2:$R/cyl_converge/stage1_first_order" > $L/report.out 2>&1
echo DONE >> $L/STATUS.txt
echo "- $(date '+%m-%d %H:%M') ref1m.sh done: ref1m/RESULT.md (25k/100k/0.5M/0.8M structured family)" >> $V/PROGRESS.md
