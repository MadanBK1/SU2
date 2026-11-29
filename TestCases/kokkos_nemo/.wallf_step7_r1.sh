#!/usr/bin/env bash
# review-52 step 7: wallf regression (19-case strict G1) + noise floor (super_cat, production)
set -u
cd "$(dirname "$0")/../.." || exit 2
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export SU2_ROOT="$PWD"
export MESH_DIR="$HOME/software/AgenticTest/kk/meshes"
export RUN_DIR="$HOME/software/AgenticTest/kk/runs"
STRICT="$PWD/build-kokkos-strict/SU2_CFD/src/SU2_CFD"
SERIAL="$PWD/build-kokkos-serial/SU2_CFD/src/SU2_CFD"
OUT="$PWD/validation_logs/2026-11-29_2a-force"
mkdir -p "$OUT"

echo "== $(date -Is) step 7a: regress (19 cases, strict G1)"
env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 \
  timeout 7200 bash TestCases/kokkos_nemo/check.sh \
    invwedge_ausm thermalbath super_cat axi_visccone invwedge_lusgs invwedge_mg invwedge_dyn supin_visc \
    invper_ausm viscper_ausm invper_dt invper_ausmm invper_lim invwedge_lax invwedge_roe invwedge_msw \
    invwedge_ausmplusup2 smol_maxwell partial_cat \
  > "$OUT/g1-wallf-regress-r1.log" 2>&1
rc1=$?
echo "regress rc=$rc1"
tail -15 "$OUT/g1-wallf-regress-r1.log"

echo "== $(date -Is) step 7b: noisefloor super_cat (production, K=10, ITERS 11 100)"
env BIN="$SERIAL" BIN_STRICT="$STRICT" CASE=super_cat \
  timeout 3600 bash TestCases/kokkos_nemo/check_noisefloor.sh \
  > "$OUT/nf-wallf-super_cat-r1.log" 2>&1
rc2=$?
echo "nf rc=$rc2"
tail -10 "$OUT/nf-wallf-super_cat-r1.log"

echo "STEP7 rc_regress=$rc1 rc_nf=$rc2"
exit $(( rc1 != 0 || rc2 != 0 ))
