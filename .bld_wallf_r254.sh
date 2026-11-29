#!/usr/bin/env bash
# Round-254 (review 52 dev code e67af44): build strict + serial for 2(a)-force
set -u
cd "$(dirname "$0")" || exit 2
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
OUT=validation_logs/2026-11-29_2a-force
mkdir -p "$OUT"
echo "code $(git rev-parse --short HEAD) $(date -Is)" > "$OUT/build-wallf-strict-r1.log"
ninja -C build-kokkos-strict -j10 SU2_CFD/src/SU2_CFD >> "$OUT/build-wallf-strict-r1.log" 2>&1
echo "strict rc=$?" >> "$OUT/build-wallf-strict-r1.log"
tail -4 "$OUT/build-wallf-strict-r1.log"
echo "code $(git rev-parse --short HEAD) $(date -Is)" > "$OUT/build-wallf-serial-r1.log"
ninja -C build-kokkos-serial -j10 SU2_CFD/src/SU2_CFD >> "$OUT/build-wallf-serial-r1.log" 2>&1
echo "serial rc=$?" >> "$OUT/build-wallf-serial-r1.log"
tail -4 "$OUT/build-wallf-serial-r1.log"
