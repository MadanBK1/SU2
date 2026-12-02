#!/usr/bin/env bash
# queued after phase3_study.sh: first-order GPU solve of the triangle-split base mesh, then report vs base and 0.5M
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
d=$R/tri_control; mkdir -p $d/run $V/tri_control
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
until grep -q DONE $V/phase3/STATUS.txt 2>/dev/null && ! pgrep -f phase3_study.sh > /dev/null && ! pgrep -x SU2_CFD > /dev/null; do sleep 60; done
python3 $S/split_outer_quads.py $R/adapt_cyl_v1/mesh_c0.su2 $d/mesh_tri.su2 --ni 401 --layers 45 > $V/tri_control/split.txt 2>&1 || exit 1
sed -e "s#^MESH_FILENAME=.*#MESH_FILENAME= $d/mesh_tri.su2#" -e "s/^ITER=.*/ITER= 15000/" $R/adapt_cyl_v3/cycle1/stage1/run.cfg > $d/run/run.cfg
t0=$(date +%s); (cd $d/run && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1); echo "solve $(( $(date +%s) - t0 )) s rc $?" >> $V/tri_control/split.txt
python3 $S/check_run.py $d/run --target -8 >> $V/tri_control/split.txt
python3 $S/cycle_report.py --ref-mesh $R/meshes/cyl_1001x501_A3B8_b25_e20.su2 --ref-run $R/cyl_converge/stage1_first_order --out $V/tri_control/RESULT.md \
  "base 100k quads:$R/adapt_cyl_v1/mesh_c0.su2:$R/adapt_cyl_v1/cycle0/stage1" "base split to triangles:$d/mesh_tri.su2:$d/run" > /dev/null 2>&1
echo DONE >> $V/tri_control/split.txt
echo "- $(date '+%m-%d %H:%M') tri_control done: tri_control/RESULT.md (element-type control test)" >> $V/PROGRESS.md
