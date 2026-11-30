#!/usr/bin/env bash
# r307 probe: does NEMO surface output (MARKER_ANALYZE) contain Pressure/Pressure_Coefficient?
# Runs the _tgt case with MARKER_ANALYZE= ( Wall ) added and dumps the soln_surface.csv header.
T0=$(cd "$(dirname "$0")/../.." && pwd)
cd "$T0"
export SU2_ROOT=$T0
export MESH_DIR=/home/mpr7366/software/AgenticTest/kk/meshes
export RUN_DIR=/home/mpr7366/software/AgenticTest/kk/runs
export BIN=$T0/build-kokkos-strict/SU2_CFD/src/SU2_CFD
export REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
TC=$T0/TestCases/kokkos_nemo
RUN_TAG=_tgtmark EXTRA_CFG="OUTPUT_FILES= (RESTART, SURFACE_CSV);MARKER_ANALYZE= ( Wall )" bash $TC/check.sh invwedge_ausm
echo "check.sh rc=$?"
echo "=== files in chk_invwedge_ausm_tgtmark_NO ==="
ls /home/mpr7366/software/AgenticTest/kk/runs/chk_invwedge_ausm_tgtmark_NO 2>/dev/null | grep -iE "csv|restart|surface|dat"
echo "=== soln_surface.csv header ==="
head -2 /home/mpr7366/software/AgenticTest/kk/runs/chk_invwedge_ausm_tgtmark_NO/soln_surface.csv 2>/dev/null
echo "=== soln_surface.csv line count ==="
wc -l /home/mpr7366/software/AgenticTest/kk/runs/chk_invwedge_ausm_tgtmark_NO/soln_surface.csv 2>/dev/null
