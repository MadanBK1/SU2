#!/usr/bin/env bash
# review-52 step 5 (r1): MPI NP=2 wall-force gate — strict-mpi binary, RUN_TAG=_wallfnp2.
# Expected: G1 bitwise (max|dres|=0, maxfield=0) + cmp_outputs OVERALL PASS.
# If NO/YES differ under NP=2, rerun with REF_NP=2 per review 52 note.
set -u
export SU2_ROOT=${SU2_ROOT:-/home/mpr7366/software/AgenticTest/SU2}
S=$SU2_ROOT/TestCases/kokkos_nemo
STRICTMPI=$SU2_ROOT/build-kokkos-strict-mpi/SU2_CFD/src/SU2_CFD
L=$SU2_ROOT/validation_logs/2026-11-29_2a-force/g1-wallfnp2-super_cat-r1.log
FX="HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF, HEAT);OUTPUT_PRECISION= 17;OUTPUT_FILES= (RESTART_ASCII, PARAVIEW_ASCII, SURFACE_CSV);MARKER_PLOTTING= (Wall)"
export RUN_DIR=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
export MESH_DIR=${MESH_DIR:-/home/mpr7366/software/AgenticTest/kk/meshes}
NP=2 BIN=$STRICTMPI REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_wallfnp2 EXTRA_CFG="$FX" bash $S/check.sh super_cat > "$L" 2>&1
echo "check.sh rc=$?" >> "$L"
R=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
python3 $S/cmp_outputs.py "$R/chk_super_cat_wallfnp2_NO" "$R/chk_super_cat_wallfnp2_YES" >> "$L" 2>&1
echo "cmp_outputs rc=$?" >> "$L"
tail -12 "$L"
