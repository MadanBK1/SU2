#!/usr/bin/env bash
# Wedge adaptation, rerun with the fixed minimum size (2026-12-02): hmin 1e-5 let MMG make 15-40 um edges next to 1 mm
# ones and every adapted run diverged; hmin 2e-4 / 5e-4 converge (fix_hmin*). First order only (second order does not
# converge on the structured 25.8k wedge: -2.71 after 20000 it). 4 metrics x 2 cycles at the 25.8k budget, hmin 2e-4.
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
W=$R/wedge_adapt/o1; L=$V/wedge_adapt; MS=$A/kk/meshes
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
log() { echo "$(date -Is) $*" | tee -a $L/STATUS2.txt; }
log "start (hmin 2e-4)"
rows=("structured 25.8k:$MS/invwedge.su2:$W/struct_25.8k" "structured 102k:$MS/invwedge_r1.su2:$W/struct_102k" "structured 408k:$MS/invwedge_r2.su2:$W/struct_408k")
for v in "lp1_a5:--norm-p 1:5" "lp1_a15:--norm-p 1:15" "lp2_a5:--norm-p 2:5" "legacy_a5::5"; do
  IFS=: read tag opt an <<< "$v"; mesh=$MS/invwedge.su2; sol=$W/struct_25.8k
  for c in 1 2; do
    d=$W/h2_${tag}_c$c; mkdir -p $d/run; t0=$(date +%s)
    python3 $S/su2_mmg_adapt_any.py $mesh $sol/flow.vtu $d/mesh.su2 --target-nodes 25830 --fields Mach,Pressure \
        --max-aniso $an $opt --hmin 2e-4 --workdir $d/mmg > $d/adapt.log 2>&1; rc=$?; ta=$(( $(date +%s) - t0 ))
    [ $rc -eq 0 ] || { log "$tag c$c adapt FAILED: $(tail -1 $d/adapt.log)"; break; }
    sed "s#^MESH_FILENAME=.*#MESH_FILENAME= $d/mesh.su2#" $W/struct_25.8k/run.cfg > $d/run/run.cfg
    t0=$(date +%s); (cd $d/run && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1); ts=$(( $(date +%s) - t0 ))
    chk=$(python3 $S/check_run.py $d/run --target -6)
    log "$tag c$c adapt ${ta}s solve ${ts}s $(grep -o 'min angle [0-9.]* deg' $d/adapt.log) | $chk"
    [[ $chk == ACCEPT* ]] || break
    rows+=("$tag c$c:$d/mesh.su2:$d/run"); mesh=$d/mesh.su2; sol=$d/run
  done
done
{ python3 $S/wedge_exact.py --header; for r in "${rows[@]}"; do IFS=: read lab m d <<< "$r"; python3 $S/wedge_exact.py "$lab" $m $d 2>> $L/exact.err; done; } > $L/RESULT_o1_hmin.md
log "report done"; echo DONE >> $L/STATUS2.txt
echo "- $(date '+%m-%d %H:%M') wedge_adapt2.sh done: wedge_adapt/RESULT_o1_hmin.md" >> $V/PROGRESS.md
