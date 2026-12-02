#!/usr/bin/env bash
# Jacobi ILU vs exact ILU verification on converging validated NEMO cases (GPU, V100).
# Per case and variant: run to rms[Rho_0] <= -10 (max 20000 iters), FGMRES(10, 1e-6), SU2_LINSOL_TRUE_RESIDUAL=1,
# MARKER_ANALYZE=(Inlet, Exit) for the mass balance; restart + surface CSV for field comparisons.
set -u
ROOT=$HOME/software/AgenticTest/SU2
GPU=${GPU:-$ROOT/build-kokkos-cuda/SU2_CFD/src/SU2_CFD}
MESH_DIR=$HOME/software/AgenticTest/kk/meshes
OUT=${OUT:-$HOME/software/AgenticTest/kk/refine_large/verify_jacobi}
CASES=${CASES:-"super_cat axi_visccone"}
mkdir -p "$OUT"; SUM=$OUT/summary.txt
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16"
# exact = the default exact path (hybrid ILU apply, bitwise identical to persistent)
variants=("exact|" "jac2|$J SU2_KOKKOS_ILU_SWEEPS=2" "jacauto|$J SU2_KOKKOS_ILU_SWEEPS=auto")
if [ -n "${VARIANTS:-}" ]; then read -r -a variants <<< "$VARIANTS"; variants=("${variants[@]//,/ }"); fi  # "name|ENV,ENV ..."
ONLY=${ONLY:-}  # optional "case:variant ..." filter
[ "${NOWAIT:-0}" = 1 ] || while pgrep -x SU2_CFD > /dev/null; do sleep 20; done  # wait for a run still in progress
for c in $CASES; do
  for v in "${variants[@]}"; do
    name=${v%%|*}; envs=${v#*|}
    if [ -n "$ONLY" ] && [[ " $ONLY " != *" $c:$name "* ]]; then continue; fi
    d=$OUT/$c/$name; rm -rf "$d"; mkdir -p "$d"; ln -sf "$MESH_DIR"/*.su2 "$d"/
    sed -e "/^ENABLE_KOKKOS/d;/^ITER[ =]/d;/^CONV_RESIDUAL_MINVAL/d;/^CONV_STARTITER/d;/^LINEAR_SOLVER[ =]/d" \
        -e "/^LINEAR_SOLVER_ITER/d;/^LINEAR_SOLVER_ERROR/d;/^OUTPUT_FILES/d;/^HISTORY_OUTPUT/d;/^MARKER_ANALYZE/d;/^OUTPUT_WRT_FREQ/d;/^TABULAR_FORMAT/d;/^CONV_FILENAME/d" \
        "$ROOT/TestCases/nonequilibrium/visc_wedge/$c.cfg" > "$d/run.cfg"
    cat >> "$d/run.cfg" << EOF

ENABLE_KOKKOS= YES
ITER= ${VITER:-20000}
CONV_RESIDUAL_MINVAL= ${VMINVAL:--8}
CONV_STARTITER= 10
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_ITER= 10
LINEAR_SOLVER_ERROR= 1E-6
LINEAR_SOLVER_RESTART_FREQUENCY= 10
MARKER_ANALYZE= ( Inlet, Exit )
MARKER_ANALYZE_AVERAGE= AREA
OUTPUT_FILES= (RESTART_ASCII, SURFACE_CSV)
OUTPUT_WRT_FREQ= 1000000
HISTORY_OUTPUT= (ITER, RMS_RES, WALL_TIME, LINSOL, HEAT, AERO_COEFF, FLOW_COEFF_SURF)
TABULAR_FORMAT= CSV
CONV_FILENAME= history
EOF
    t0=$(date +%s.%N)
    (cd "$d" && env $envs SU2_LINSOL_TRUE_RESIDUAL=1 taskset -c 9 "$GPU" run.cfg > log.txt 2>&1); rc=$?
    w=$(echo "$(date +%s.%N) - $t0" | bc)
    it=$(tail -1 "$d/history.csv" 2>/dev/null | cut -d, -f3 | tr -d ' ')
    echo "$c $name rc=$rc iters=${it:-?} wall=$(printf '%.1f' "$w")s $(grep -m1 -oE 'All convergence criteria satisfied|Maximum number of iterations reached' "$d/log.txt")" | tee -a "$SUM"
  done
done
echo "=== done" >> "$SUM"
