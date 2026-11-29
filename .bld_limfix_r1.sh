#!/usr/bin/env bash
# Round-199: build strict + serial at review-41/42 head (review-41 queue step 1)
set -u
cd "$(dirname "$0")" || exit 2
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
OUT=validation_logs/2026-11-28_4.6-PeriodicLim-fix
mkdir -p "$OUT"
echo "code $(git rev-parse --short HEAD) $(date -Is)"
ninja -C build-kokkos-strict -j10 SU2_CFD/src/SU2_CFD
echo "strict rc=$?"
ninja -C build-kokkos-serial -j10 SU2_CFD/src/SU2_CFD
echo "serial rc=$?"
