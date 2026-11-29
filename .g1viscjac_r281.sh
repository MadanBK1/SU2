#!/bin/bash
# review-57 step 3: G1 viscous with the NEW Jacobian (strict, bitwise vs REF_MODE=HOST)
S=$(pwd)
T=$S/TestCases/kokkos_nemo
D=$S/validation_logs/2026-11-29_viscjac
export SU2_ROOT=$S MESH_DIR=$S/../kk/meshes RUN_DIR=$S/../kk/runs
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export BIN=$S/build-kokkos-strict/SU2_CFD/src/SU2_CFD REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
timeout 7200 bash $T/check.sh super_cat axi_visccone supin_visc viscper_ausm smol_maxwell > $D/g1-viscjac-r1.log 2>&1
echo "G1-viscjac rc=$? $(date -Is)" >> $D/QUEUE_STATUS.txt
tail -6 $D/g1-viscjac-r1.log
