#!/usr/bin/env bash
# Base (origin tip, no Jacobi work) CUDA + strict builds for the G7 repro of invwedge_mg/dyn/lax.
cd ~/software/AgenticTest/SU2-base || exit 2
GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++; GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export PATH=/usr/local/cuda-12.9/bin:$(dirname $GXX):$PATH SU2_KOKKOS_HOST_COMPILER=$GXX SU2_KOKKOS_CUDA_ARCH=sm_70 NVCC_WRAPPER_DEFAULT_COMPILER=$GXX
C="-Denable-kokkos=true -Denable-autodiff=false -Denable-directdiff=false -Denable-tecio=false -Denable-cgns=false -Dbuildtype=release"
CXX=$PWD/meson_scripts/kokkos_compiler_dispatcher CC=$GCC nice -n 19 python3 externals/meson/meson.py setup build-kokkos-cuda $C -Dkokkos-backend=cuda -Dkokkos-arch=VOLTA70 -Denable-cuda=false -Dwith-mpi=disabled > setup-cuda.log 2>&1; echo "setup cuda $?"
CXX=$GXX CC=$GCC nice -n 19 python3 externals/meson/meson.py setup build-kokkos-strict $C -Dkokkos-backend=serial -Dkokkos-arch=none -Dwith-mpi=disabled -Denable-fast-math=false -Dcpp_args=-ffp-contract=off > setup-strict.log 2>&1; echo "setup strict $?"
t0=$(date +%s); nice -n 19 ninja -C build-kokkos-cuda -j18 SU2_CFD/src/SU2_CFD > build-cuda.log 2>&1; echo "build cuda $? $(( $(date +%s)-t0 ))s"
t0=$(date +%s); nice -n 19 ninja -C build-kokkos-strict -j18 SU2_CFD/src/SU2_CFD > build-strict.log 2>&1; echo "build strict $? $(( $(date +%s)-t0 ))s"
echo BASE_BUILD_DONE
