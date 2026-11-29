#!/usr/bin/env bash
# review-52 step 5 prep: rebuild strict-mpi with dev code e67af44 (wall forces)
set -u
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
cd /home/mpr7366/software/AgenticTest/SU2
ninja -C build-kokkos-strict-mpi -j10 SU2_CFD/src/SU2_CFD
echo "build rc=$?"
