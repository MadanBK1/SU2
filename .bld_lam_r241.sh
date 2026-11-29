#!/bin/bash
# round 241: review 49 item 2 (LAX device-only Lambda) — build strict + serial, -j10
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
cd /home/mpr7366/software/AgenticTest/SU2
ninja -C build-kokkos-strict -j10 > validation_logs/2026-11-29_item2-lambda/build-lam-strict-r1.log 2>&1
echo "strict rc=$?"
ninja -C build-kokkos-serial -j10 > validation_logs/2026-11-29_item2-lambda/build-lam-serial-r1.log 2>&1
echo "serial rc=$?"
