#!/usr/bin/env bash
# Controlled CFD comparison of the ChatGPT r_adapt_review prototype (commit ea319fd260) at the 100,651-node budget.
# Same first-order config / freestream start / -8 gate as every other run (adapt_cyl_v3/cycle1/stage1/run.cfg).
# Adaptation input: converged first-order solution on the structured base mesh (adapt_cyl_v1/cycle0, not re-run).
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
E=$R/radapt_eval; L=$V/r_adapt_eval; mkdir -p $E $L
export PYTHONPATH=$S/r_adapt_review:$S
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
M0=$R/adapt_cyl_v1/mesh_c0.su2; F0=$R/adapt_cyl_v1/cycle0/stage1/flow_002005.vtu; CFG=$R/adapt_cyl_v3/cycle1/stage1/run.cfg
RA="python3 $S/r_adapt_review/structured_r_adapt.py"; ST="--ni 401 --nj 251 --layers 45"
log() { echo "$(date -Is) $*" | tee -a $L/STATUS.txt; }
until grep -q DONE $V/early_so/STATUS.txt 2>/dev/null && ! pgrep -f "early_so.sh|tri_control.sh|phase3_study.sh" > /dev/null \
      && ! pgrep -x SU2_CFD > /dev/null; do sleep 60; done
log "start"; echo "- $(date '+%m-%d %H:%M') radapt_cfd.sh started (review of ea319fd r-adaptation, controlled CFD)" >> $V/PROGRESS.md
echo "tag adapt_s solve_s iters gate" > $L/TIMES.txt
runs=("base 100k quads:$M0:$R/adapt_cyl_v1/cycle0/stage1")
case_() {  # $1 tag  $2 mesh  $3 adapt seconds
  local d=$E/$1/run; mkdir -p $d
  sed -e "s#^MESH_FILENAME=.*#MESH_FILENAME= $2#" -e "s/^ITER=.*/ITER= 15000/" $CFG > $d/run.cfg
  local t0=$(date +%s); (cd $d && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1); local ts=$(( $(date +%s) - t0 ))
  local chk=$(python3 $S/check_run.py $d --target -8); local it=$(( $(wc -l < $d/history.csv) - 1 ))
  echo "$1 $3 $ts $it ${chk%%:*}" >> $L/TIMES.txt; log "$1 adapt ${3}s solve ${ts}s iters $it | $chk"
  [ -s $d/history.csv ] && runs+=("$1:$2:$d")
}
gen() {  # $1 tag, rest = command producing $E/$1/mesh.su2 ; prints adapt seconds
  local tag=$1; shift; mkdir -p $E/$tag; rm -f $E/$tag/mesh.su2; local t0=$(date +%s)
  "$@" > $E/$tag/adapt.log 2>&1; local rc=$?; local ta=$(( $(date +%s) - t0 ))
  if [ $rc -ne 0 ] || [ ! -s $E/$tag/mesh.su2 ]; then log "$tag mesh generation FAILED rc=$rc: $(tail -1 $E/$tag/adapt.log)"; return 1; fi
  python3 -c "import sys; sys.path.insert(0,'$S'); from su2_mmg_adapt_bl import read_mesh; from adapt_checks import validate_mesh as v
P,E,M=read_mesh('$E/$tag/mesh.su2'); P0,E0,M0=read_mesh('$M0'); print(v(P,E,M,ref_area=v(P0,E0,M0)['area']))" >> $E/$tag/adapt.log 2>&1 \
    || { log "$tag validate_mesh FAILED: $(tail -1 $E/$tag/adapt.log)"; return 1; }
  case_ $tag $E/$tag/mesh.su2 $ta
}
# 1 topology-only controls (their split; no node moved)
for m in forward backward alternating; do
  gen split_$m python3 $S/r_adapt_review/structured_controls.py split $M0 $E/split_$m/mesh.su2 $ST --diagonal $m
done
# 2 r-adaptation as delivered (default relaxation 0.6 -> backtracked) and with relaxation 1.0, plus two screening weights
gen ra_default $RA $M0 $F0 $E/ra_default/mesh.su2 --base $M0 $ST
gen ra_relax1 $RA $M0 $F0 $E/ra_relax1/mesh.su2 --base $M0 $ST --relaxation 1.0
gen ra_ws25 $RA $M0 $F0 $E/ra_ws25/mesh.su2 --base $M0 $ST --relaxation 1.0 --shock-fraction 0.25 --layer-fraction 0.15
gen ra_wl25 $RA $M0 $F0 $E/ra_wl25/mesh.su2 --base $M0 $ST --relaxation 1.0 --shock-fraction 0.15 --layer-fraction 0.25
# 3 second r-adaptation cycle (from the relax-1 solution, anchored at the base mesh)
f1=$(ls -t $E/ra_relax1/run/flow*.vtu 2>/dev/null | head -1)
[ -n "$f1" ] && gen ra_relax1_c2 $RA $E/ra_relax1/mesh.su2 $f1 $E/ra_relax1_c2/mesh.su2 --base $M0 $ST --relaxation 1.0
# 4 wall spacing: corrected two-sided distribution (the delivered redistribute_wall rejects both on this mesh)
for s in 0.5 0.25; do
  gen wall2_$s python3 $S/r_adapt_eval/wall_2sided.py $M0 $E/wall2_$s/mesh.su2 --ni 401 --nj 251 --layers 45 --first-scale $s
done
# 5 combined: wall 0.5 + r-adaptation (needs the solution on the wall-0.5 mesh)
fw=$(ls -t $E/wall2_0.5/run/flow*.vtu 2>/dev/null | head -1)
[ -n "$fw" ] && gen wall05_ra $RA $E/wall2_0.5/mesh.su2 $fw $E/wall05_ra/mesh.su2 --base $E/wall2_0.5/mesh.su2 $ST --relaxation 1.0
# 6 MMG with the multiscale Lp metric (their metric_lp.py, opt-in --norm-p), aniso 5 as in their README
for p in 1 2; do
  gen mmg_lp$p python3 $S/su2_mmg_adapt_bl.py $M0 $F0 $E/mmg_lp$p/mesh.su2 --base $M0 --ni 401 --layers 45 --target-nodes 100000 \
      --norm-p $p --max-aniso 5 --workdir $E/mmg_lp$p/mmg --dump-metric $E/mmg_lp$p/criteria.vtk
done
python3 $S/cycle_report.py --ref-mesh $R/meshes/cyl_1001x501_A3B8_b25_e20.su2 --ref-run $R/cyl_converge/stage1_first_order \
   --out $L/ACCURACY.md "${runs[@]}" > $L/report.out 2>&1
python3 $S/mesh_quality.py --header > $L/QUALITY.md
python3 $S/mesh_quality.py base $M0 /x $R/adapt_cyl_v1/cycle0/stage1 >> $L/QUALITY.md 2>/dev/null
for d in $E/*/; do t=$(basename $d); [ -s $d/mesh.su2 ] && python3 $S/mesh_quality.py $t $d/mesh.su2 $d/mmg $d/run >> $L/QUALITY.md 2>/dev/null; done
log "report done"; echo DONE >> $L/STATUS.txt
echo "- $(date '+%m-%d %H:%M') radapt_cfd.sh done: r_adapt_eval/ACCURACY.md, QUALITY.md, TIMES.txt" >> $V/PROGRESS.md
