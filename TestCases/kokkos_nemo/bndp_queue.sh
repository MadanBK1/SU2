#!/usr/bin/env bash
# zc2a-bndp validation queue (review 48, agent steps 1-6). DETACHED and RESUMABLE,
# same pattern as bnd_queue.sh. Logs -> validation_logs/2026-11-28_zc2a-bndp/,
# one line per finished step in QUEUE_STATUS.txt. A step whose .done marker exists is skipped.
# Launch: bash TestCases/kokkos_nemo/bndp_queue.sh [maxstep]   (maxstep: run steps 1..N, stop after)
set -u
cd "$(dirname "$0")/../.." || exit 2
SU2="$PWD"
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export SU2_ROOT="$SU2"
export MESH_DIR="$HOME/software/AgenticTest/kk/meshes"
export RUN_DIR="$HOME/software/AgenticTest/kk/runs"
OUT="$SU2/validation_logs/2026-11-28_zc2a-bndp"
ST="$OUT/QUEUE_STATUS.txt"
STRICT="$SU2/build-kokkos-strict/SU2_CFD/src/SU2_CFD"
MAXSTEP="${1:-99}"
mkdir -p "$OUT" "$RUN_DIR"
exec 9> "$OUT/.queue.lock"; flock -n 9 || { echo "bndp_queue already running"; exit 0; }
sha=$(git rev-parse --short HEAD)

step() {  # step <num> <name> <timeout_s> <cmd...>
  local num=$1 name=$2 to=$3; shift 3
  [ -e "$OUT/.$name.done" ] && { echo "SKIP $name (done)"; return 0; }
  [ "$num" -gt "$MAXSTEP" ] && { echo "STOP before $name (maxstep $MAXSTEP)"; exit 0; }
  echo "$(date -Is) START $name (code $sha)" >> "$ST"
  local t0=$(date +%s)
  timeout "$to" bash -c 'eval "$@"' bash "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  local summ
  summ=$(grep -E "OVERALL|expected stage line missing|BUILD rc|HIST|PASS|FAIL" "$OUT/$name.log" | tail -3 | tr '\n' ' ')
  echo "$(date -Is) END   $name rc=$rc wall=$(( $(date +%s) - t0 ))s :: ${summ:-<no summary line; see log>}" >> "$ST"
  touch "$OUT/.$name.done"
}
g1() {  # g1 <num> <name> [ENV=VAL ...] -- <cases...>
  local num=$1 name=$2; shift 2
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  step "$num" "$name" 1800 env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 "${envs[@]}" \
    bash TestCases/kokkos_nemo/check.sh "$@"
}

# step 2 (review): G1 _bndp (inviscid Euler walls, pressure-only rows expected)
g1 2 g1-bndp-r1 RUN_TAG=_bndp -- invwedge_ausm invwedge_lax
# step 2 (review): G1 _bndp viscous case (full rows expected; pressure-only list must be empty)
g1 2 g1-bndp-visc-r1 RUN_TAG=_bndp -- axi_visccone
# step 2 (review): G1 _bndfull (SU2_KOKKOS_NEMO_BND_FULLROW=1 control, full rows)
g1 2 g1-bndfull-r1 RUN_TAG=_bndfull SU2_KOKKOS_NEMO_BND_FULLROW=1 -- invwedge_ausm
# step 3 (review): ledger runs (separate RUN_TAGs so the G1 chk dirs stay intact)
step 3 ledger-bndp-r1 1800 env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_bndpledger SU2_KOKKOS_LEDGER=1 \
  bash TestCases/kokkos_nemo/check.sh invwedge_ausm
step 3 ledger-bndfull-r1 1800 env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_bndfullledger SU2_KOKKOS_LEDGER=1 SU2_KOKKOS_NEMO_BND_FULLROW=1 \
  bash TestCases/kokkos_nemo/check.sh invwedge_ausm
# step 4 (review): regression, 19-case default list (strict G1)
step 4 g1-bndp-regress-r1 7200 env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_bndp \
  bash TestCases/kokkos_nemo/check.sh invwedge_ausm thermalbath super_cat axi_visccone invwedge_lusgs invwedge_mg invwedge_dyn supin_visc \
  invper_ausm viscper_ausm invper_dt invper_ausmm invper_lim invwedge_lax invwedge_roe invwedge_msw invwedge_ausmplusup2 \
  smol_maxwell partial_cat
# step 5 (review): noise floor
step 5 nf-bndp-invwedge_ausm-r1 3600 env CASE=invwedge_ausm \
  bash TestCases/kokkos_nemo/check_noisefloor.sh

echo "$(date -Is) bndp_queue finished" >> "$ST"
