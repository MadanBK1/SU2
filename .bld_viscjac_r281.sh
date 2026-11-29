#!/bin/bash
# review-57 step 1: build strict + serial after CNEMONumerics.hpp change
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
D=validation_logs/2026-11-29_viscjac
: > $D/QUEUE_STATUS.txt
ninja -C build-kokkos-strict -j10 SU2_CFD/src/SU2_CFD > $D/build-viscjac-strict-r1.log 2>&1
echo "BUILD strict rc=$? $(date -Is)" >> $D/QUEUE_STATUS.txt
ninja -C build-kokkos-serial -j10 SU2_CFD/src/SU2_CFD > $D/build-viscjac-serial-r1.log 2>&1
echo "BUILD serial rc=$? $(date -Is)" >> $D/QUEUE_STATUS.txt
echo "QUEUE DONE $(date -Is)" >> $D/QUEUE_STATUS.txt
