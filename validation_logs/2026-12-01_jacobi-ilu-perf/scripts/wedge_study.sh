#!/usr/bin/env bash
# Second case: inviscid Mach 5, 10-degree wedge (AIR-5, 1 atm, 288 K; TestCases/nonequilibrium/invwedge), EXACT
# oblique-shock solution as the reference (wedge_exact.py). Structured family 25.8k / 102k / 408k (uniform 2x, 4x
# refinement) vs whole-domain MMG adaptation (su2_mmg_adapt_any.py) at the 25.8k budget: legacy / Lp1 / Lp2 metrics,
# stretch cap 15 and 5, two cycles each (cycle 2 adapts from the cycle-1 solution). First order and second order
# (AUSM + Venkatakrishnan 0.05, the test case's scheme). Same GPU set-up as all runs (Jacobi ILU, adaptive CFL 5..25).
# CFL fixed 3 (test-case value): at CFL >= 5 the linear system is not solved on CPU or GPU (wedge_diag.sh, DIAG.txt).
# Convergence target: 5 orders below the first-iteration rms[Rho_0] (residual scale differs from the cylinder).
# Queued after ref1m.sh.
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
W=$R/wedge_adapt; L=$V/wedge_adapt; mkdir -p $W $L; MS=$A/kk/meshes
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
SRC=$A/SU2-perf/TestCases/nonequilibrium/invwedge/invwedge_ausm.cfg
log() { echo "$(date -Is) $*" | tee -a $L/STATUS.txt; }
until grep -q DONE $V/deep_conv/STATUS.txt 2>/dev/null && ! pgrep -f "deep_conv.sh|wedge_diag.sh" > /dev/null \
      && ! pgrep -x SU2_CFD > /dev/null; do sleep 60; done
log "start"; echo "- $(date '+%m-%d %H:%M') wedge_study.sh started (inviscid wedge, exact reference)" >> $V/PROGRESS.md
cfg() {  # $1 mesh $2 order(1|2) $3 minval
  sed -e "/^ITER=/d;/^CFL_NUMBER=/d;/^LINEAR_SOLVER/d;/^CONV_RESIDUAL/d;/^CONV_STARTITER/d;/^CONV_CAUCHY/d;/^CONV_FIELD/d;/^OUTPUT_/d;/^TABULAR/d;/^MESH_FILENAME/d;/^MUSCL_FLOW/d" \
      -e "/^VOLUME_FILENAME/d;/^SOLUTION_FILENAME/d;/^RESTART_FILENAME/d;/^SURFACE_FILENAME/d;/^CONV_FILENAME/d" $SRC
  cat << CFG
MESH_FILENAME= $1
MUSCL_FLOW= $([ $2 = 2 ] && echo YES || echo NO)
ENABLE_KOKKOS= YES
ITER= 20000
CFL_NUMBER= 3.0
CFL_ADAPT= NO
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-4
LINEAR_SOLVER_ITER= 20
LINEAR_SOLVER_RESTART_FREQUENCY= 20
MGLEVEL= 0
CONV_FIELD= RMS_DENSITY_0
CONV_RESIDUAL_MINVAL= $3
CONV_STARTITER= 200
HISTORY_OUTPUT= (ITER, RMS_RES, WALL_TIME, AERO_COEFF, CFL_NUMBER, LINSOL)
OUTPUT_FILES= (RESTART, PARAVIEW, SURFACE_CSV)
VOLUME_OUTPUT= (COORDINATES, SOLUTION, PRIMITIVE)
OUTPUT_WRT_FREQ= 100000
VOLUME_FILENAME= flow
TABULAR_FORMAT= CSV
CFG
}
solve() {  # $1 dir $2 mesh $3 order $4 minval -> echoes "iters secs gate"
  mkdir -p $1; cfg $2 $3 $4 > $1/run.cfg; local t0=$(date +%s)
  (cd $1 && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1); local ts=$(( $(date +%s) - t0 ))
  local chk=$(python3 $S/check_run.py $1 --target $4); echo "$1 $ts ${chk%%:*}" >> $L/TIMES.txt
  log "solve $(basename $(dirname $1))/$(basename $1) ${ts}s $chk"
}
# residual scale: 1-iteration probe on the base mesh
mkdir -p $W/probe; cfg $MS/invwedge.su2 1 -50 | sed "s/^ITER=.*/ITER= 2/" > $W/probe/run.cfg
(cd $W/probe && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1)
R0=$(awk -F, 'NR==2 {print $6}' $W/probe/history.csv); TGT=$(python3 -c "import math; print(math.floor($R0) - 5)")
[ -n "$R0" ] && [ -n "$TGT" ] || { log "FAILED: probe run gave no residual ($(grep -m1 -A2 '^Error' $W/probe/log.txt | tr '\n' ' '))"; echo DONE >> $L/STATUS.txt; exit 1; }
log "first-iteration rms[Rho_0] $R0 -> target $TGT"
for O in 1 2; do
  declare -a rows=()
  for g in "25.8k:$MS/invwedge.su2" "102k:$MS/invwedge_r1.su2" "408k:$MS/invwedge_r2.su2"; do
    solve $W/o$O/struct_${g%%:*} ${g#*:} $O $TGT
    rows+=("structured ${g%%:*}:${g#*:}:$W/o$O/struct_${g%%:*}")
  done
  if ! grep -q "o$O/struct_25.8k .* ACCEPT" $L/TIMES.txt; then log "order $O: base did not converge; adaptation skipped"; continue; fi
  for v in "legacy_a15::15" "lp1_a15:--norm-p 1:15" "lp2_a15:--norm-p 2:15" "lp1_a5:--norm-p 1:5"; do
    IFS=: read tag opt an <<< "$v"
    mesh=$MS/invwedge.su2; sol=$W/o$O/struct_25.8k
    for c in 1 2; do
      d=$W/o$O/${tag}_c$c; mkdir -p $d; t0=$(date +%s)
      python3 $S/su2_mmg_adapt_any.py $mesh $sol/flow.vtu $d/mesh.su2 --target-nodes 25830 --fields Mach,Pressure \
          --max-aniso $an $opt --workdir $d/mmg > $d/adapt.log 2>&1; rc=$?; ta=$(( $(date +%s) - t0 ))
      echo "$d/adapt $ta" >> $L/TIMES.txt
      [ $rc -eq 0 ] || { log "$tag c$c adapt FAILED: $(tail -1 $d/adapt.log)"; break; }
      solve $d/run $d/mesh.su2 $O $TGT
      [ -s $d/run/flow.vtu ] || break
      rows+=("$tag c$c:$d/mesh.su2:$d/run"); mesh=$d/mesh.su2; sol=$d/run
    done
  done
  { python3 $S/wedge_exact.py --header; for r in "${rows[@]}"; do IFS=: read lab m d <<< "$r"; python3 $S/wedge_exact.py "$lab" $m $d 2>> $L/exact.err; done; } > $L/RESULT_o$O.md
  log "order $O report done"
done
echo DONE >> $L/STATUS.txt
echo "- $(date '+%m-%d %H:%M') wedge_study.sh done: wedge_adapt/RESULT_o1.md, RESULT_o2.md" >> $V/PROGRESS.md
