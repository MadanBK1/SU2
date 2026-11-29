#!/usr/bin/env bash
# review 51 step 1: baseline ledger for 2(a)-force (super_cat, strict, SU2_KOKKOS_LEDGER=1)
set -u
cd "$(dirname "$0")/../.." || exit 2
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export SU2_ROOT="$PWD"
export MESH_DIR="$HOME/software/AgenticTest/kk/meshes"
export RUN_DIR="$HOME/software/AgenticTest/kk/runs"
OUT="$PWD/validation_logs/2026-11-29_2a-force"
mkdir -p "$OUT"
env BIN="$PWD/build-kokkos-strict/SU2_CFD/src/SU2_CFD" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 \
  RUN_TAG=_forceledger SU2_KOKKOS_LEDGER=1 \
  timeout 3600 bash TestCases/kokkos_nemo/check.sh super_cat > "$OUT/ledger-force-base-super_cat-r1.log" 2>&1
rc=$?
echo "ledger-force-base rc=$rc"
tail -25 "$OUT/ledger-force-base-super_cat-r1.log"
exit $rc
