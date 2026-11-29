#!/usr/bin/env bash
# review-55 queue (4.6-MGMPI): device-resident multigrid under MPI (dev c95ffb5).
# DETACHED + RESUMABLE (sym_queue.sh pattern). Logs -> validation_logs/2026-11-29_mgmpi/,
# one line per finished step in QUEUE_STATUS.txt. A step whose .done marker exists is skipped.
# Launch: setsid nohup bash TestCases/kokkos_nemo/.mgmpi_queue_r1.sh > /dev/null 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.." || exit 2
SU2="$PWD"
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export SU2_ROOT="$SU2"
export MESH_DIR="$HOME/software/AgenticTest/kk/meshes"
export RUN_DIR="$HOME/software/AgenticTest/kk/runs"
OUT="$SU2/validation_logs/2026-11-29_mgmpi"
ST="$OUT/QUEUE_STATUS.txt"
STRICT="$SU2/build-kokkos-strict/SU2_CFD/src/SU2_CFD"
SERIAL="$SU2/build-kokkos-serial/SU2_CFD/src/SU2_CFD"
MPIS="$SU2/build-kokkos-strict-mpi/SU2_CFD/src/SU2_CFD"
mkdir -p "$OUT" "$RUN_DIR"
exec 9> "$OUT/.queue.lock"; flock -n 9 || { echo "mgmpi queue already running"; exit 0; }
sha=$(git rev-parse --short HEAD)

step() {
  local name=$1 to=$2; shift 2
  [ -e "$OUT/.$name.done" ] && return 0
  echo "$(date -Is) START $name (code $sha)" >> "$ST"
  local t0=$(date +%s)
  # 'bld'/'rung1'/'rung1s' are shell functions (not on PATH); timeout can only exec
  # real binaries. Run the command in a child bash (functions inherited via export -f).
  timeout "$to" bash -c 'eval "$@"' bash "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  local summ
  summ=$(grep -E "OVERALL|expected stage line missing|BUILD rc|NOISEFLOOR" "$OUT/$name.log" | tail -3 | tr '\n' ' ')
  echo "$(date -Is) END   $name rc=$rc wall=$(( $(date +%s) - t0 ))s :: ${summ:-<no summary line; see log>}" >> "$ST"
  touch "$OUT/.$name.done"
}
bld() { ninja -C "$1" -j10 SU2_CFD/src/SU2_CFD; echo "BUILD rc=$? ($1, code $sha)"; }
rung1() {  # rung1 <name> <case> <runtag> [ENV=VAL ...]  — strict-MPI NP=2 gate + chk log copy
  local name=$1 case_=$2 rt=$3; shift 3
  env BIN="$MPIS" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 NP=2 RUN_TAG="$rt" "$@" \
    bash TestCases/kokkos_nemo/check.sh "$case_"
  local rc=$?
  echo "check.sh rc=$rc"
  local m
  for m in NO YES; do
    if [ -f "$RUN_DIR/chk_${case_}${rt}_${m}/log.txt" ]; then
      cp "$RUN_DIR/chk_${case_}${rt}_${m}/log.txt" "$OUT/${name}__${case_}_${m}.log"
    fi
  done
  return $rc
}
rung1s() {  # rung1s <name> <case>  — strict serial (NP=1) gate + chk log copy
  local name=$1 case_=$2
  env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 \
    bash TestCases/kokkos_nemo/check.sh "$case_"
  local rc=$?
  echo "check.sh rc=$rc"
  local m
  for m in NO YES; do
    if [ -f "$RUN_DIR/chk_${case_}_$m/log.txt" ]; then
      cp "$RUN_DIR/chk_${case_}_$m/log.txt" "$OUT/${name}__${case_}_${m}.log"
    fi
  done
  return $rc
}
export sha SU2 OUT ST STRICT SERIAL MPIS
export -f bld rung1 rung1s

step build-mgmpi-strict-r1      3600 bld build-kokkos-strict
step build-mgmpi-serial-r1      3600 bld build-kokkos-serial
step build-mgmpi-strict-mpi-r1  3600 bld build-kokkos-strict-mpi
if grep -q "BUILD rc=0" "$OUT/build-mgmpi-strict-r1.log" \
   && grep -q "BUILD rc=0" "$OUT/build-mgmpi-serial-r1.log" \
   && grep -q "BUILD rc=0" "$OUT/build-mgmpi-strict-mpi-r1.log"; then
  step g1-mgnp2-r1          1800 rung1 g1-mgnp2-r1 invwedge_mg _mgnp2
  step g1-mgnp2ctl-r1       1800 rung1 g1-mgnp2ctl-r1 invwedge_mg _mgnp2ctl SU2_KOKKOS_NEMO_MG_MPI=0
  step g1-mgnp2-halohost-r1 1800 rung1 g1-mgnp2-halohost-r1 invwedge_mg _mgnp2 SU2_KOKKOS_NEMO_HALO=host
  step neg-mgnp2-halonone-r1 1800 rung1 neg-mgnp2-halonone-r1 invwedge_mg _mgnp2 SU2_KOKKOS_NEMO_HALO=none
  step g1-mgnp2-poison-r1   1800 rung1 g1-mgnp2-poison-r1 invwedge_mg _mgnp2 SU2_KOKKOS_NEMO_POISON=1
  step g1-mg-serial-r1      1800 rung1s g1-mg-serial-r1 invwedge_mg
  step g1-mgmpi-regress-r1  5400 env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 \
    bash TestCases/kokkos_nemo/check.sh invwedge_ausm thermalbath super_cat axi_visccone invwedge_lusgs \
      invwedge_mg invwedge_dyn supin_visc invper_ausm viscper_ausm invper_dt invper_ausmm invper_lim \
      invwedge_lax invwedge_roe invwedge_msw invwedge_ausmplusup2 smol_maxwell partial_cat
  step ledger-mgnp2-r1      1800 rung1 ledger-mgnp2-r1 invwedge_mg _mgnp2 SU2_KOKKOS_LEDGER=1
  step ledger-mgnp2ctl-r1   1800 rung1 ledger-mgnp2ctl-r1 invwedge_mg _mgnp2ctl SU2_KOKKOS_NEMO_MG_MPI=0 SU2_KOKKOS_LEDGER=1
  step nf-mg-r1             3600 env BIN="$SERIAL" BIN_STRICT="$STRICT" CASE=invwedge_mg K=10 ITERS="11 100" \
    bash TestCases/kokkos_nemo/check_noisefloor.sh
  echo "$(date -Is) QUEUE FINISHED" >> "$ST"
else
  echo "$(date -Is) BUILD FAILED - queue stopped (see build-mgmpi-*.log); fix, then delete .build-mgmpi-*.done and relaunch" >> "$ST"
fi
