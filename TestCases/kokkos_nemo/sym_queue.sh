#!/usr/bin/env bash
# zc2b-devsym validation queue (review 46: device symmetry gradient correction by default, zero-copy 2(b)),
# DETACHED and RESUMABLE, same pattern as bnd_queue.sh. Logs -> validation_logs/2026-11-28_zc2b-devsym/,
# one line per finished step in QUEUE_STATUS.txt. A step whose .done marker exists is skipped.
# Launch: setsid nohup bash TestCases/kokkos_nemo/sym_queue.sh > /dev/null 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.." || exit 2
SU2="$PWD"
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export SU2_ROOT="$SU2"
export MESH_DIR="$HOME/software/AgenticTest/kk/meshes"
export RUN_DIR="$HOME/software/AgenticTest/kk/runs"
OUT="$SU2/validation_logs/2026-11-28_zc2b-devsym"
ST="$OUT/QUEUE_STATUS.txt"
STRICT="$SU2/build-kokkos-strict/SU2_CFD/src/SU2_CFD"
SERIAL="$SU2/build-kokkos-serial/SU2_CFD/src/SU2_CFD"
mkdir -p "$OUT" "$RUN_DIR"
exec 9> "$OUT/.queue.lock"; flock -n 9 || { echo "sym_queue already running"; exit 0; }
sha=$(git rev-parse --short HEAD)

step() {
  local name=$1 to=$2; shift 2
  [ -e "$OUT/.$name.done" ] && return 0
  echo "$(date -Is) START $name (code $sha)" >> "$ST"
  local t0=$(date +%s)
  # 'bld'/'hist'/'ledger' are shell functions (not on PATH); timeout can only exec
  # real binaries. Run the command in a child bash (functions inherited via export -f).
  timeout "$to" bash -c 'eval "$@"' bash "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  local summ
  summ=$(grep -E "OVERALL|expected stage line missing|BUILD rc|HIST" "$OUT/$name.log" | tail -3 | tr '\n' ' ')
  echo "$(date -Is) END   $name rc=$rc wall=$(( $(date +%s) - t0 ))s :: ${summ:-<no summary line; see log>}" >> "$ST"
  touch "$OUT/.$name.done"
}
g1() {  # g1 <name> [ENV=VAL ...] -- <cases...>
  local name=$1; shift
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  step "$name" 1800 env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 "${envs[@]}" \
    bash TestCases/kokkos_nemo/check.sh "$@"
}
bld() { ninja -C "$1" -j10 SU2_CFD/src/SU2_CFD; echo "BUILD rc=$? ($1, code $sha)"; }
ledger() {  # steady-iteration ledger: device symmetry (_sym) vs host symmetry staging (_symoff)
  for t in _sym _symoff; do
    echo "== invwedge_ausm$t"; grep -E "KOKKOS_NEMO_LEDGER|symmetry gradient correction" "$RUN_DIR/chk_invwedge_ausm${t}_YES/log.txt" | head -12
  done
}
export sha SU2 OUT ST STRICT SERIAL
export -f bld ledger

step build-sym-r1        3600 bld build-kokkos-strict
step build-sym-serial-r1 3600 bld build-kokkos-serial
if grep -q "BUILD rc=0" "$OUT/build-sym-r1.log" && grep -q "BUILD rc=0" "$OUT/build-sym-serial-r1.log"; then
  g1 g1-sym-r1    RUN_TAG=_sym -- invwedge_ausm axi_visccone super_cat supin_visc
  g1 g1-symgg-r1  RUN_TAG=_symgg EXTRA_CFG=NUM_METHOD_GRAD=GREEN_GAUSS -- invwedge_ausm
  g1 ab-sym-r1    RUN_TAG=_symab SU2_KOKKOS_STAGE_VERIFY=1 -- invwedge_ausm axi_visccone
  g1 g1-symoff-r1 RUN_TAG=_symoff SU2_KOKKOS_NEMO_DEVICE_SYM=0 -- invwedge_ausm
  step ledger-sym-r1 300 ledger
  step g1-sym-regress-r1 5400 env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 \
    bash TestCases/kokkos_nemo/check.sh invwedge_ausm thermalbath super_cat axi_visccone invwedge_lusgs \
      invwedge_mg invwedge_dyn supin_visc invper_ausm viscper_ausm invper_dt invper_ausmm invper_lim \
      invwedge_lax invwedge_roe invwedge_msw invwedge_ausmplusup2 smol_maxwell partial_cat
  for c in invwedge_ausm super_cat invwedge_mg; do
    step nf-sym-$c-r1 3600 env BIN="$SERIAL" BIN_STRICT="$STRICT" CASE=$c K=10 bash TestCases/kokkos_nemo/check_noisefloor.sh
  done
  echo "$(date -Is) QUEUE FINISHED" >> "$ST"
else
  echo "$(date -Is) BUILD FAILED - queue stopped (see build-sym*.log); fix, then delete .build-sym*.done and relaunch" >> "$ST"
fi
