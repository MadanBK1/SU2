#!/usr/bin/env bash
# G7 GPU validation runner for ALL merged NEMO device features (Madan's priority item 3, review 47).
# For Madan on the V100 / GH200: DETACHED and RESUMABLE (a step whose .done marker exists is skipped),
# same pattern as sym_queue.sh. One line per finished step in $OUT/QUEUE_STATUS.txt, summary in $OUT/G7_SUMMARY.txt.
#
# Per case:
#   cmp-<case>  : check.sh REF_MODE=NO with the CUDA binary (CPU ENABLE_KOKKOS=NO vs GPU YES, same binary):
#                 EXPECT device-stage lines, exit codes, wall NO / YES (speedup), PHYS_SCALE field diff,
#                 residual diff (RES_TOL/FIELD_TOL below; GPU is NOT bitwise, informational where NF exists).
#   nf-<case>   : check_noisefloor.sh BIN=<cuda> BIN_STRICT=<strict CPU>: the accuracy gate (ratio <= K=10),
#                 for every case check_noisefloor.sh knows.
# Extra: edge-assembly variants SU2_KOKKOS_NEMO_EDGE=atomic|color on invwedge_ausm + super_cat (timing + NF),
#        ledger lines ([KOKKOS_NEMO_LEDGER], always printed) of invwedge_ausm / super_cat / axi_visccone.
#
# Launch (from the repo root on the GPU machine, after the CUDA build):
#   setsid nohup bash TestCases/kokkos_nemo/g7_all.sh > /dev/null 2>&1 < /dev/null &
# Env overrides: CUDA_BIN, STRICT, OUT, CASES="a b c", RES_TOL, FIELD_TOL, K, MESH_DIR, RUN_DIR.
set -u
cd "$(dirname "$0")/../.." || exit 2
SU2="$PWD"
export SU2_ROOT="$SU2"
export MESH_DIR="${MESH_DIR:-$HOME/software/AgenticTest/kk/meshes}"
export RUN_DIR="${RUN_DIR:-$HOME/software/AgenticTest/kk/runs_g7}"
CUDA_BIN="${CUDA_BIN:-$SU2/build-kokkos-cuda/SU2_CFD/src/SU2_CFD}"
STRICT="${STRICT:-$SU2/build-kokkos-strict/SU2_CFD/src/SU2_CFD}"
OUT="${OUT:-$SU2/validation_logs/$(date +%F)_G7-all}"
ST="$OUT/QUEUE_STATUS.txt"; SUM="$OUT/G7_SUMMARY.txt"
RES_TOL="${RES_TOL:-1e-3}"; FIELD_TOL="${FIELD_TOL:-1e-6}"; K="${K:-10}"
CASES="${CASES:-invwedge_ausm thermalbath super_cat axi_visccone invwedge_lusgs invwedge_mg invwedge_dyn supin_visc \
invper_ausm viscper_ausm invper_dt invper_ausmm invper_lim invwedge_lax invwedge_roe invwedge_msw invwedge_ausmplusup2 \
smol_maxwell partial_cat}"
NF_CASES=" invwedge_ausm invwedge_roe invwedge_lax invwedge_msw invwedge_ausmplusup2 super_cat smol_maxwell supin_visc \
invwedge_lusgs invwedge_mg invwedge_dyn invper_ausm viscper_ausm invper_dt invper_ausmm invper_lim "
mkdir -p "$OUT" "$RUN_DIR"
exec 9> "$OUT/.queue.lock"; flock -n 9 || { echo "g7_all already running"; exit 0; }
# Build step (BUILD=0 skips): CUDA build (env of .buildcuda.sh) + strict CPU reference, at the current HEAD.
if [ "${BUILD:-1}" != 0 ] && [ ! -e "$OUT/.build-g7.done" ]; then
  ( export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
    export PATH=/usr/local/cuda-12.9/bin:$PATH SU2_KOKKOS_HOST_COMPILER=$GXX SU2_KOKKOS_CUDA_ARCH=${SU2_KOKKOS_CUDA_ARCH:-sm_70}
    export NVCC_WRAPPER_DEFAULT_COMPILER=$GXX
    ninja -C build-kokkos-cuda -j10 SU2_CFD/src/SU2_CFD; echo "BUILD rc=$? (build-kokkos-cuda)"
    ninja -C build-kokkos-strict -j10 SU2_CFD/src/SU2_CFD; echo "BUILD rc=$? (build-kokkos-strict)" ) > "$OUT/build-g7-r1.log" 2>&1
  if [ "$(grep -c 'BUILD rc=0' "$OUT/build-g7-r1.log")" != 2 ]; then
    echo "$(date -Is) BUILD FAILED - see build-g7-r1.log; fix, then relaunch" >> "$ST"; exit 1; fi
  echo "$(date -Is) END   build-g7-r1 rc=0 :: BUILD rc=0 x2" >> "$ST"; touch "$OUT/.build-g7.done"
fi
[ -x "$CUDA_BIN" ] || { echo "$(date -Is) NO CUDA BINARY: $CUDA_BIN (build build-kokkos-cuda first)" >> "$ST"; exit 2; }
[ -x "$STRICT" ]   || { echo "$(date -Is) NO STRICT BINARY: $STRICT" >> "$ST"; exit 2; }
# The local LLM agent may hold the GPU: need >= G7_MIN_FREE_MB free (default 4000), else stop without markers (retry later).
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
if [ -n "$free" ] && [ "$free" -lt "${G7_MIN_FREE_MB:-4000}" ]; then
  echo "$(date -Is) GPU BUSY (free ${free} MiB < ${G7_MIN_FREE_MB:-4000}); not started" >> "$ST"; exit 3; fi
sha=$(git rev-parse --short HEAD)
{ echo "== G7 all, code $sha, $(date -Is)"; echo "CUDA_BIN=$CUDA_BIN ($(stat -c %y "$CUDA_BIN" | cut -c1-19))";
  echo "STRICT=$STRICT"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null; } > "$OUT/G7_HEAD.txt"

step() {  # step <name> <timeout s> <cmd...>
  local name=$1 to=$2; shift 2
  [ -e "$OUT/.$name.done" ] && return 0
  echo "$(date -Is) START $name (code $sha)" >> "$ST"
  local t0=$(date +%s)
  timeout "$to" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  local summ
  summ=$(grep -E "OVERALL|expected stage line missing|ratio" "$OUT/$name.log" | tail -3 | tr '\n' ' ')
  echo "$(date -Is) END   $name rc=$rc wall=$(( $(date +%s) - t0 ))s :: ${summ:-<no summary line; see log>}" >> "$ST"
  touch "$OUT/.$name.done"
}
cmp_case() {  # cmp_case <name> <case> [ENV=VAL ...]
  local name=$1 c=$2; shift 2
  step "$name" 3600 env BIN="$CUDA_BIN" REF_MODE=NO PHYS_SCALE=1 RES_NOISE_ORDERS=10 RES_TOL="$RES_TOL" \
    FIELD_TOL="$FIELD_TOL" "$@" bash TestCases/kokkos_nemo/check.sh "$c"
}
nf_case() {  # nf_case <name> <case> [ENV=VAL ...]
  local name=$1 c=$2; shift 2
  step "$name" 3600 env BIN="$CUDA_BIN" BIN_STRICT="$STRICT" CASE="$c" K="$K" "$@" \
    bash TestCases/kokkos_nemo/check_noisefloor.sh
}

for c in $CASES; do
  cmp_case "cmp-$c-r1" "$c"
  case "$NF_CASES" in *" $c "*) nf_case "nf-$c-r1" "$c" ;; esac
done
for e in atomic color; do
  for c in invwedge_ausm super_cat; do
    cmp_case "cmp-$c-edge$e-r1" "$c" RUN_TAG="_edge$e" SU2_KOKKOS_NEMO_EDGE=$e
    nf_case  "nf-$c-edge$e-r1"  "$c" SU2_KOKKOS_NEMO_EDGE=$e
  done
done

# Summary: one row per cmp step (exit codes, walls, speedup, stage lines) + NF verdicts + ledger/perf lines.
{
  echo "== G7 summary, code $sha, $(date -Is)  (GPU not bitwise: the NF ratio <= $K is the accuracy gate)"
  printf "%-34s %-8s %-9s %-9s %-8s %-6s %s\n" step overall wallNO wallYES speedup expect nf
  for f in "$OUT"/cmp-*.log; do
    [ -e "$f" ] || continue
    n=$(basename "$f" .log); c=${n#cmp-}; c=${c%-r1}
    ov=$(grep -o "OVERALL: [A-Z]*" "$f" | tail -1 | cut -d' ' -f2)
    wn=$(grep -E " NO .*exit=" "$f" | grep -o "wall=[0-9.]*" | head -1 | cut -d= -f2)
    wy=$(grep -E " YES .*exit=" "$f" | grep -o "wall=[0-9.]*" | head -1 | cut -d= -f2)
    sp=$( [ -n "$wn" ] && [ -n "$wy" ] && echo "scale=2; $wn / $wy" | bc 2>/dev/null )
    ex=$(grep -q "expected stage line missing" "$f" && echo MISSING || echo ok)
    nff="$OUT/nf-$c-r1.log"; nf=$( [ -e "$nff" ] && grep -o "NOISEFLOOR OVERALL: [A-Z]*" "$nff" | tail -1 || echo "-")
    printf "%-34s %-8s %-9s %-9s %-8s %-6s %s\n" "$c" "${ov:-?}" "${wn:-?}" "${wy:-?}" "${sp:-?}" "$ex" "$nf"
  done
  echo; echo "== ledger + perf (YES runs)"
  for c in invwedge_ausm super_cat axi_visccone; do
    echo "-- $c"; grep -E "KOKKOS_NEMO_LEDGER|device-resident state" "$RUN_DIR/chk_${c}_YES/log.txt" 2>/dev/null | tail -6
    grep -E "KOKKOS_NEMO_PERF" "$RUN_DIR/chk_${c}_YES/log.txt" 2>/dev/null | tail -12
  done
} > "$SUM"
echo "$(date -Is) QUEUE FINISHED (summary: $SUM)" >> "$ST"
