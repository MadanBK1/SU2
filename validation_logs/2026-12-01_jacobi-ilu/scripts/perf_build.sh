#!/usr/bin/env bash
# Build the perf CUDA tree (separate repo copy) without disturbing GPU runs: cores 0-7,10-17, nice 19.
cd ~/software/AgenticTest/SU2-perf || exit 2
GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++; GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export PATH=/usr/local/cuda-12.9/bin:$(dirname $GXX):$PATH SU2_KOKKOS_HOST_COMPILER=$GXX SU2_KOKKOS_CUDA_ARCH=sm_70 NVCC_WRAPPER_DEFAULT_COMPILER=$GXX
if [ ! -f build-perf-cuda/build.ninja ]; then
  CXX=$PWD/meson_scripts/kokkos_compiler_dispatcher CC=$GCC taskset -c 0-7,10-17 nice -n 19 python3 externals/meson/meson.py setup build-perf-cuda \
    -Denable-kokkos=true -Denable-autodiff=false -Denable-directdiff=false -Denable-tecio=false -Denable-cgns=false \
    -Dbuildtype=release -Dkokkos-backend=cuda -Dkokkos-arch=VOLTA70 -Denable-cuda=false -Dwith-mpi=disabled > ~/perf_setup.log 2>&1
  echo "setup rc=$?"
fi
t0=$(date +%s)
taskset -c 0-7,10-17 nice -n 19 ninja -C build-perf-cuda -j 12 SU2_CFD/src/SU2_CFD > ~/perf_build.log 2>&1
echo "build rc=$? $(( $(date +%s)-t0 ))s"
