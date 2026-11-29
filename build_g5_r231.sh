#!/usr/bin/env bash
# Round 231 G5 build: rebuild build-kokkos-cuda + build-kokkos-strict at HEAD.
# No GPU needed for the build. Sets the required nvcc host-compiler env (see LOCAL_AGENT_TASK.md sec 2).
set -u
cd "$(dirname "$0")" || exit 2
ROOT="$PWD"
GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export GXX GCC
export PATH=/usr/local/cuda-12.9/bin:/opt/rh/gcc-toolset-12/root/usr/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export SU2_KOKKOS_HOST_COMPILER=$GXX SU2_KOKKOS_CUDA_ARCH=sm_70 NVCC_WRAPPER_DEFAULT_COMPILER=$GXX
ST="$ROOT/g5_r231_STATUS.txt"; : > "$ST"
echo "$(date -Is) START cuda build (HEAD $(git rev-parse --short HEAD))" >> "$ST"
ninja -C build-kokkos-cuda -j10 SU2_CFD/src/SU2_CFD >> "$ROOT/g5_r231.log" 2>&1
echo "cuda rc=$? $(date -Is)" >> "$ST"
ninja -C build-kokkos-strict -j10 SU2_CFD/src/SU2_CFD >> "$ROOT/g5_r231.log" 2>&1
echo "strict rc=$? $(date -Is)" >> "$ST"
echo "$(date -Is) DONE" >> "$ST"
