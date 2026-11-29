#!/bin/bash
# review-57 step 4: native-CPU check — REF_MODE=NO (reference = ENABLE_KOKKOS=NO), new Jacobian on both sides
# REF_MODE=NO is NOT a bitwise gate (check.sh: Kokkos linear solver differs -> ~1e-10 fields);
# standard tolerances = check.sh defaults RES_TOL=2e-6 FIELD_TOL=1e-9. Strict 0-tol evidence kept as -strict log.
S=$(pwd)
T=$S/TestCases/kokkos_nemo
D=$S/validation_logs/2026-11-29_viscjac
export SU2_ROOT=$S MESH_DIR=$S/../kk/meshes RUN_DIR=$S/../kk/runs
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export BIN=$S/build-kokkos-strict/SU2_CFD/src/SU2_CFD REF_MODE=NO
timeout 7200 bash $T/check.sh super_cat axi_visccone supin_visc viscper_ausm smol_maxwell > $D/g1-viscjac-native-r1.log 2>&1
echo "G1-viscjac-native rc=$? $(date -Is)" >> $D/QUEUE_STATUS.txt
tail -6 $D/g1-viscjac-native-r1.log
