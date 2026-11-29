#!/usr/bin/env bash
# review-52 step 2 (r2): G1 + cmp_outputs super_cat with SURFACE_CSV actually populated.
# r1 log (g1-wallf-super_cat-r1.log) FAILED cmp_outputs only because SU2 writes
# convergence.dat (VTK-ASCII) + soln_surface.csv, not convergence.csv/surface_flow.csv
# (cmp_outputs.py filenames fixed r256), and soln_surface.csv was header-only
# (MARKER_PLOTTING=NONE in super_cat.cfg) -> a vacuous surface comparison.
# r2 = same run + MARKER_PLOTTING=(Wall) (output-only; physics unchanged).
set -u
export SU2_ROOT=${SU2_ROOT:-/home/mpr7366/software/AgenticTest/SU2}
S=$SU2_ROOT/TestCases/kokkos_nemo
STRICT=$SU2_ROOT/build-kokkos-strict/SU2_CFD/src/SU2_CFD
L=$SU2_ROOT/validation_logs/2026-11-29_2a-force/g1-wallf-super_cat-r3.log
FX="HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF, HEAT);OUTPUT_PRECISION= 17;OUTPUT_FILES= (RESTART_ASCII, PARAVIEW_ASCII, SURFACE_CSV);MARKER_PLOTTING= (Wall)"
export RUN_DIR=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
export MESH_DIR=${MESH_DIR:-/home/mpr7366/software/AgenticTest/kk/meshes}
BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_wallf EXTRA_CFG="$FX" bash $S/check.sh super_cat > "$L" 2>&1
echo "check.sh rc=$?" >> "$L"
R=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
python3 $S/cmp_outputs.py "$R/chk_super_cat_wallf_NO" "$R/chk_super_cat_wallf_YES" >> "$L" 2>&1
echo "cmp_outputs rc=$?" >> "$L"
tail -12 "$L"
