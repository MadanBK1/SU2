#!/usr/bin/env bash
# item2-lambda (review 49/50) validation queue: device-only Lambda + device MAX_EIGENVALUE halo.
# DETACHED and RESUMABLE, same pattern as bndp_queue.sh. Logs -> validation_logs/2026-11-29_item2-lambda/,
# one line per finished step in QUEUE_STATUS.txt. A step whose .done marker exists is skipped.
# Launch: bash TestCases/kokkos_nemo/lam_queue.sh [maxstep]   (maxstep: run steps 1..N, stop after)
set -u
cd "$(dirname "$0")/../.." || exit 2
SU2="$PWD"
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export SU2_ROOT="$SU2"
export MESH_DIR="$HOME/software/AgenticTest/kk/meshes"
export RUN_DIR="$HOME/software/AgenticTest/kk/runs"
OUT="$SU2/validation_logs/2026-11-29_item2-lambda"
ST="$OUT/QUEUE_STATUS.txt"
STRICT="$SU2/build-kokkos-strict/SU2_CFD/src/SU2_CFD"
STRICT_MPI="$SU2/build-kokkos-strict-mpi/SU2_CFD/src/SU2_CFD"
MAXSTEP="${1:-99}"
mkdir -p "$OUT" "$RUN_DIR"
exec 9> "$OUT/.queue.lock"; flock -n 9 || { echo "lam_queue already running"; exit 0; }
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
g1mpi() {  # like g1 but with the strict-mpi binary (NP>=2 runs; a non-MPI binary under mpirun is two
           # independent single-rank runs -> interleaved stdout, guaranteed FAIL)
  local num=$1 name=$2; shift 2
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  step "$num" "$name" 1800 env BIN="$STRICT_MPI" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 "${envs[@]}" \
    bash TestCases/kokkos_nemo/check.sh "$@"
}

# step 2 (review): G1 single rank — device-only Lambda (default) vs host Lambda control
g1 1 g1-lamdev-r1 RUN_TAG=_lamdev -- invwedge_lax
g1 1 g1-lamhost-r1 RUN_TAG=_lamhost SU2_KOKKOS_NEMO_LAMBDA_HOST=1 -- invwedge_lax
# step 3 (review): G1 MPI NP=2 (new capability: device MAX_EIGENVALUE halo via HaloExchange)
# r245: NP=2 MUST use the MPI-built binary (r1 FAILs were a tooling artifact: non-MPI strict binary under
# mpirun -> two independent single-rank runs, interleaved stdout "12 columns instead of 5")
g1mpi 2 g1-lamnp2-r2 NP=2 RUN_TAG=_lamnp2 -- invwedge_lax
g1mpi 2 g1-lamnp2host-r2 NP=2 RUN_TAG=_lamnp2host SU2_KOKKOS_NEMO_LAMBDA_HOST=1 -- invwedge_lax
g1mpi 2 g1-lamnp2-halohost-r2 NP=2 RUN_TAG=_lamnp2 SU2_KOKKOS_NEMO_HALO=host -- invwedge_lax
# step 3 (review) NEGATIVE control: HALO=none MUST FAIL (proves halo Lambda rows matter) — a FAIL here is the PASS of the control
g1mpi 2 neg-lamnp2-halonone-r2 NP=2 RUN_TAG=_lamnp2 SU2_KOKKOS_NEMO_HALO=none -- invwedge_lax
# step 4 (review): ledger (separate RUN_TAGs so the G1 chk dirs stay intact)
step 3 ledger-lamdev-r1 1800 env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_lamdevledger SU2_KOKKOS_LEDGER=1 \
  bash TestCases/kokkos_nemo/check.sh invwedge_lax
step 3 ledger-lamhost-r1 1800 env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_lamhostledger SU2_KOKKOS_NEMO_LAMBDA_HOST=1 SU2_KOKKOS_LEDGER=1 \
  bash TestCases/kokkos_nemo/check.sh invwedge_lax
# step 5 (review): regression, 19-case default list (strict G1; invwedge_lax is the only LAX case, no invper_lax*/*_mg-LAX cfgs exist)
step 4 g1-lam-regress-r1 7200 env BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 \
  bash TestCases/kokkos_nemo/check.sh invwedge_ausm thermalbath super_cat axi_visccone invwedge_lusgs invwedge_mg invwedge_dyn supin_visc \
  invper_ausm viscper_ausm invper_dt invper_ausmm invper_lim invwedge_lax invwedge_roe invwedge_msw invwedge_ausmplusup2 \
  smol_maxwell partial_cat
# step 5 (review): noise floor
step 4 nf-lam-invwedge_lax-r1 3600 env CASE=invwedge_lax \
  bash TestCases/kokkos_nemo/check_noisefloor.sh

echo "$(date -Is) lam_queue finished" >> "$ST"
