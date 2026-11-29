#!/bin/bash
# review-56 4.6-AnalyzeInv step 1: build strict + serial (+ strict-mpi if BUILD_MPI=1)
# logs: validation_logs/2026-11-29_anlz/build-anlz-<name>-r1.log
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
OUT=$(git rev-parse --show-toplevel)/validation_logs/2026-11-29_anlz
mkdir -p "$OUT"
b() { # $1=build dir $2=name
  local B=$1 N=$2
  if ninja -C "$B" -j10 > "$OUT/build-anlz-$N-r1.log" 2>&1; then
    echo "BUILD $N rc=0" >> "$OUT/build-anlz-$N-r1.log"
  else
    echo "BUILD $N rc=1" >> "$OUT/build-anlz-$N-r1.log"
  fi
}
b build-kokkos-strict strict
b build-kokkos-serial serial
if [ "${BUILD_MPI:-0}" = "1" ]; then
  b build-kokkos-strict-mpi strict-mpi
fi
echo "BLD-ANLZ DONE $(date -Is)" >> "$OUT/build-anlz-strict-r1.log"
