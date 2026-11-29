#!/usr/bin/env bash
# r277: finish all remaining review-55 mgmpi steps IN-SESSION (detached queues die at teardown).
# Mirrors .mgmpi_queue_r1.sh step() semantics: same OUT dir, log names, QUEUE_STATUS lines,
# .done markers (skips steps already marked done).
set -u
cd "$(dirname "$0")/../.." || exit 2
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export SU2_ROOT="$PWD"
export MESH_DIR="$HOME/software/AgenticTest/kk/meshes"
export RUN_DIR="$HOME/software/AgenticTest/kk/runs"
OUT="$PWD/validation_logs/2026-11-29_mgmpi"
ST="$OUT/QUEUE_STATUS.txt"
STRICT="$PWD/build-kokkos-strict/SU2_CFD/src/SU2_CFD"
SERIAL="$PWD/build-kokkos-serial/SU2_CFD/src/SU2_CFD"
MPIS="$PWD/build-kokkos-strict-mpi/SU2_CFD/src/SU2_CFD"
mkdir -p "$RUN_DIR"

# runstep <name> <timeout> <chkcopy|-> <cmd...>
# chkcopy = "case runtag" (MPI gate) | "case -" (serial gate) | "-" (no copy)
runstep() {
  local name=$1 to=$2 chk=$3; shift 3
  if [ -e "$OUT/.$name.done" ]; then echo "== SKIP $name (.done present)"; return 0; fi
  echo "$(date -Is) START $name (code $(git rev-parse --short HEAD), in-session r277)" >> "$ST"
  local t0=$(date +%s)
  timeout "$to" env "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "step rc=$rc" >> "$OUT/$name.log"
  if [ "$chk" != "-" ]; then
    local case_=${chk%% *}; local rt=${chk##* }
    local suf=""; [ "$rt" != "-" ] && suf="$rt"
    local m
    for m in NO YES; do
      if [ -f "$RUN_DIR/chk_${case_}${suf}_${m}/log.txt" ]; then
        cp "$RUN_DIR/chk_${case_}${suf}_${m}/log.txt" "$OUT/${name}__${case_}_${m}.log"
      fi
    done
  fi
  local summ
  summ=$(grep -E "OVERALL|expected stage line missing|NOISEFLOOR" "$OUT/$name.log" | tail -3 | tr '\n' ' ')
  echo "$(date -Is) END   $name rc=$rc wall=$(( $(date +%s) - t0 ))s :: ${summ:-<no summary line; see log>}" >> "$ST"
  touch "$OUT/.$name.done"
  return $rc
}

runstep g1-mgnp2ctl-r1      1800 "invwedge_mg _mgnp2ctl" BIN="$MPIS" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 NP=2 RUN_TAG=_mgnp2ctl SU2_KOKKOS_NEMO_MG_MPI=0 bash TestCases/kokkos_nemo/check.sh invwedge_mg
runstep g1-mgnp2-halohost-r1 1800 "invwedge_mg _mgnp2"   BIN="$MPIS" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 NP=2 RUN_TAG=_mgnp2   SU2_KOKKOS_NEMO_HALO=host bash TestCases/kokkos_nemo/check.sh invwedge_mg
runstep neg-mgnp2-halonone-r1 1800 "invwedge_mg _mgnp2"  BIN="$MPIS" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 NP=2 RUN_TAG=_mgnp2   SU2_KOKKOS_NEMO_HALO=none bash TestCases/kokkos_nemo/check.sh invwedge_mg
runstep g1-mgnp2-poison-r1   1800 "invwedge_mg _mgnp2"   BIN="$MPIS" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 NP=2 RUN_TAG=_mgnp2   SU2_KOKKOS_NEMO_POISON=1 bash TestCases/kokkos_nemo/check.sh invwedge_mg
runstep g1-mg-serial-r1      1800 "invwedge_mg -"        BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 bash TestCases/kokkos_nemo/check.sh invwedge_mg
runstep g1-mgmpi-regress-r1  5400 "-"                     BIN="$STRICT" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 bash TestCases/kokkos_nemo/check.sh invwedge_ausm thermalbath super_cat axi_visccone invwedge_lusgs invwedge_mg invwedge_dyn supin_visc invper_ausm viscper_ausm invper_dt invper_ausmm invper_lim invwedge_lax invwedge_roe invwedge_msw invwedge_ausmplusup2 smol_maxwell partial_cat
runstep ledger-mgnp2-r1      1800 "invwedge_mg _mgnp2"   BIN="$MPIS" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 NP=2 RUN_TAG=_mgnp2   SU2_KOKKOS_LEDGER=1 bash TestCases/kokkos_nemo/check.sh invwedge_mg
runstep ledger-mgnp2ctl-r1   1800 "invwedge_mg _mgnp2ctl" BIN="$MPIS" REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 NP=2 RUN_TAG=_mgnp2ctl SU2_KOKKOS_NEMO_MG_MPI=0 SU2_KOKKOS_LEDGER=1 bash TestCases/kokkos_nemo/check.sh invwedge_mg
runstep nf-mg-r1             3600 "-"                     BIN="$SERIAL" BIN_STRICT="$STRICT" CASE=invwedge_mg K=10 ITERS="11 100" bash TestCases/kokkos_nemo/check_noisefloor.sh

echo "ALL RUNSTEPS ATTEMPTED"
tail -20 "$ST"
