#!/usr/bin/env bash
# Mesh-adaptation test on the frozen AIR-5 Mach 3 cylinder at ~100k points (same case/setup as cyl_converge_gpu.sh).
# Cycle 0: structured quad mesh 401x251 (same family as the 0.5M cyl_1001x501_A3B8_b25_e20).
# Each cycle: stage 1 first order to -8, stage 2 second order (MUSCL + Venkatakrishnan, LIMITER_ITER 2000) to -10
# (cap S2ITER), GPU Jacobi ILU + adaptive CFL 5..25; then MMG2D anisotropic adaptation on the Mach Hessian of the
# stage-2 solution (su2_mmg_adapt_bl.py: wall quad layers kept, Mach+T sensors, stretch cap 15), same node target
set -u
# Default: adapt on the converged FIRST-ORDER solution (works: -8 on base and adapted meshes); STAGE2=1 adds the
# second-order stage (opt-in, currently unstable). Failure handling (Phase 1): a run is used only if check_run.py accepts it; any rejected run or adaptation stops
# the loop with status FAILED and keeps the last valid mesh (rollback = no new mesh is promoted).
A=~/software/AgenticTest; R=$A/kk/refine_large; D=${D:-$R/adapt_cyl}; BIN=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
L=${L:-$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/adapt_cyl}; mkdir -p $L $D
SC=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/scripts; AD=$SC/su2_mmg_adapt_bl.py; CR=$SC/check_run.py
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
NC=${NCYCLES:-3}; TARGET=${TARGET:-100000}; S2ITER=${S2ITER:-10000}
log() { echo "$(date -Is) $*" | tee -a $L/STATUS.txt; }
fail() { log "FAILED: $*"; echo FAILED >> $L/STATUS.txt; exit 1; }
base() {  # $1 = mesh
  sed -e "/^ITER=/d;/^CFL_NUMBER=/d;/^CFL_ADAPT/d;/^CONV_STARTITER/d;/^CONV_RESIDUAL_MINVAL/d;/^HISTORY_OUTPUT/d;/^SCREEN_OUTPUT/d" \
      -e "/^OUTPUT_FILES/d;/^OUTPUT_WRT_FREQ/d;/^WRT_/d;/^MUSCL_FLOW/d;/^RESTART_SOL/d;/^SOLUTION_FILENAME/d;/^LIMITER_ITER/d" \
      -e "/^VOLUME_OUTPUT/d;/^TABULAR_FORMAT/d;/^CONV_FILENAME/d;/^MESH_FILENAME/d" $R/tts/gpu_mg0/run.cfg
  cat << CFG
MESH_FILENAME= $1
CFL_NUMBER= 5.0
CFL_ADAPT= YES
CFL_ADAPT_PARAM= ( 0.5, 1.05, 5.0, 25.0 )
HISTORY_OUTPUT= (ITER, RMS_RES, WALL_TIME, HEAT, AERO_COEFF, CFL_NUMBER, LINSOL)
SCREEN_OUTPUT= (INNER_ITER, WALL_TIME, RMS_DENSITY_0, RMS_ENERGY, RMS_ENERGY_VE, TOTAL_HEATFLUX, AVG_CFL, LINSOL_ITER, LINSOL_RESIDUAL)
OUTPUT_FILES= (RESTART, PARAVIEW, SURFACE_PARAVIEW, SURFACE_CSV)
VOLUME_OUTPUT= (COORDINATES, SOLUTION, PRIMITIVE, AUXILIARY, RESIDUAL)
OUTPUT_WRT_FREQ= 1000
WRT_VOLUME_OVERWRITE= NO
WRT_SURFACE_OVERWRITE= NO
WRT_RESTART_OVERWRITE= YES
TABULAR_FORMAT= CSV
CFG
}
run() { local t0=$(date +%s); (cd $1 && env $J taskset -c 8 $BIN run.cfg > log.txt 2>&1); local rc=$?
  echo "solve $1 $(( $(date +%s) - t0 ))" >> $L/TIMES.txt; return $rc; }
last() { tail -1 $1/history.csv | cut -d, -f3,6 | tr -s ' '; }
mesh=$D/mesh_c${START:-0}.su2
[ "${START:-0}" -gt 0 ] || [ -s $mesh ] || python3 $R/make_cylinder_mesh_ext.py 401 251 $mesh 0.05 3 8 2.5 20 | tail -1
for c in $(seq ${START:-0} $((NC-1))); do
  cd_=$D/cycle$c; s1=$cd_/stage1; s2=$cd_/stage2; rm -rf $cd_; mkdir -p $s1 $s2
  log "cycle $c mesh $(grep -m1 NPOIN $mesh) elems $(grep -m1 NELEM $mesh)"
  { base $mesh; printf "MUSCL_FLOW= NO\nRESTART_SOL= NO\nITER= ${S1ITER:-8000}\nCONV_RESIDUAL_MINVAL= -8\nCONV_STARTITER= 1000\n"; } > $s1/run.cfg
  run $s1; rc=$?; log "cycle $c stage 1 rc=$rc it,rho0: $(last $s1)"
  [ $rc -eq 0 ] || fail "cycle $c stage 1 solver exit code $rc"
  chk=$(python3 $CR $s1 --target -8); log "cycle $c stage 1 $chk"
  [[ $chk == ACCEPT* ]] && [ -s $s1/restart_flow.dat ] || fail "cycle $c stage 1 rejected"
  sol=$(ls -t $s1/flow*.vtu | head -1)
  if [ "${STAGE2:-0}" = 1 ]; then   # second order is opt-in: no stable setting found yet on the 100k mesh
  cp $s1/restart_flow.dat $s2/solution_stage1.dat
  { base $mesh; printf "MUSCL_FLOW= YES\nRESTART_SOL= YES\nSOLUTION_FILENAME= solution_stage1.dat\nLIMITER_ITER= 2000\nITER= $S2ITER\nCONV_RESIDUAL_MINVAL= -10\nCONV_STARTITER= 50\n"; } > $s2/run.cfg
  run $s2; rc=$?; log "cycle $c stage 2 rc=$rc it,rho0: $(last $s2)"
  [ $rc -eq 0 ] || fail "cycle $c stage 2 solver exit code $rc"
  chk=$(python3 $CR $s2 ${S2TARGET:+--target $S2TARGET}); log "cycle $c stage 2 $chk"
  [[ $chk == ACCEPT* ]] && [ -s $s2/flow.vtu ] || fail "cycle $c stage 2 rejected"
  sol=$(ls -t $s2/flow*.vtu | head -1)
  fi
  [ $c -eq $((NC-1)) ] && break
  rm -f $D/mesh_c$((c+1)).su2; t0=$(date +%s)
  python3 $AD $mesh $sol $D/mesh_c$((c+1)).su2 --base $D/mesh_c0.su2 --ni 401 --layers ${LAYERS:-45} --target-nodes $TARGET --workdir $cd_/mmg ${SYMMETRIC:+--symmetric} > $cd_/adapt.log 2>&1
  rc=$?; echo "adapt $cd_ $(( $(date +%s) - t0 ))" >> $L/TIMES.txt; log "cycle $c adapt rc=$rc $(grep -E "^nodes|min angle|output valid|ADAPT ERROR" $cd_/adapt.log | tr '\n' ' ')"
  [ $rc -eq 0 ] && [ -s $D/mesh_c$((c+1)).su2 ] || fail "cycle $c adaptation rejected (see $cd_/adapt.log); last valid mesh: $mesh"
  mesh=$D/mesh_c$((c+1)).su2
done
echo DONE >> $L/STATUS.txt
