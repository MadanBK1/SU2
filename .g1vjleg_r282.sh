#!/bin/bash
# review-57 step 3b: G1 viscous with SU2_NEMO_VISC_JAC_LEGACY=1 (old behaviour on BOTH CPU and device)
S=$(pwd)
T=$S/TestCases/kokkos_nemo
D=$S/validation_logs/2026-11-29_viscjac
export SU2_ROOT=$S MESH_DIR=$S/../kk/meshes RUN_DIR=$S/../kk/runs
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export BIN=$S/build-kokkos-strict/SU2_CFD/src/SU2_CFD REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
export SU2_NEMO_VISC_JAC_LEGACY=1 RUN_TAG=_vjleg
timeout 7200 bash $T/check.sh super_cat axi_visccone supin_visc viscper_ausm smol_maxwell > $D/g1-viscjac-legacy-r1.log 2>&1
echo "G1-viscjac-legacy rc=$? $(date -Is)" >> $D/QUEUE_STATUS.txt
tail -6 $D/g1-viscjac-legacy-r1.log
