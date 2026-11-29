#!/usr/bin/env bash
# review-52 step 3 (r1): G1 + cmp_outputs axi_visccone (RUN_TAG=_wallf), mirroring r257 super_cat script.
set -u
export SU2_ROOT=${SU2_ROOT:-/home/mpr7366/software/AgenticTest/SU2}
S=$SU2_ROOT/TestCases/kokkos_nemo
STRICT=$SU2_ROOT/build-kokkos-strict/SU2_CFD/src/SU2_CFD
L=$SU2_ROOT/validation_logs/2026-11-29_2a-force/g1-wallf-axi_visccone-r1.log
FX="HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF, HEAT);OUTPUT_PRECISION= 17;OUTPUT_FILES= (RESTART_ASCII, PARAVIEW_ASCII, SURFACE_CSV);MARKER_PLOTTING= (Wall)"
export RUN_DIR=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
export MESH_DIR=${MESH_DIR:-/home/mpr7366/software/AgenticTest/kk/meshes}
BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_wallf EXTRA_CFG="$FX" bash $S/check.sh axi_visccone > "$L" 2>&1
echo "check.sh rc=$?" >> "$L"
R=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
python3 $S/cmp_outputs.py "$R/chk_axi_visccone_wallf_NO" "$R/chk_axi_visccone_wallf_YES" >> "$L" 2>&1
echo "cmp_outputs rc=$?" >> "$L"
tail -12 "$L"
