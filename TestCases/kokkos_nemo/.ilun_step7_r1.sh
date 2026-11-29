#!/usr/bin/env bash
# review-54 queue step 7 (4.6-ILUn): regress 19-case strict + NF super_cat with F1.
set -u
export SU2_ROOT=${SU2_ROOT:-/home/mpr7366/software/AgenticTest/SU2}
S=$SU2_ROOT/TestCases/kokkos_nemo
BIN=$SU2_ROOT/build-kokkos-strict/SU2_CFD/src/SU2_CFD
D=$SU2_ROOT/validation_logs/2026-11-29_ilun
F1="LINEAR_SOLVER_ILU_FILL_IN= 1"
export RUN_DIR=${RUN_DIR:-/home/mpr7366/software/AgenticTest/kk/runs}
export MESH_DIR=${MESH_DIR:-/home/mpr7366/software/AgenticTest/kk/meshes}
REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 BIN=$BIN bash $S/check.sh \
  invwedge_ausm thermalbath super_cat axi_visccone invwedge_lusgs invwedge_mg invwedge_dyn \
  supin_visc invper_ausm viscper_ausm invper_dt invper_ausmm invper_lim invwedge_lax \
  invwedge_roe invwedge_msw invwedge_ausmplusup2 smol_maxwell partial_cat > "$D/g1-ilun-regress-r1.log" 2>&1
echo "check.sh rc=$?" >> "$D/g1-ilun-regress-r1.log"
tail -15 "$D/g1-ilun-regress-r1.log"
CASE=super_cat K=10 ITERS="11 100" EXTRA_CFG="$F1" bash $S/check_noisefloor.sh > "$D/nf-ilun1-r1.log" 2>&1
echo "nf rc=$?" >> "$D/nf-ilun1-r1.log"
tail -15 "$D/nf-ilun1-r1.log"
