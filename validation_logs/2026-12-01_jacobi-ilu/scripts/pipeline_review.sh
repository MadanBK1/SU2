#!/usr/bin/env bash
# Review pipeline for wip/jacobi-ilu (after the external review): rebuild -> converged verification + comparison ->
# 5-repeat benchmarks -> strict CPU gates -> exact-ILU GPU gates. Detached; one line per step in $LOG.
# Resumable: a step whose marker exists in $MARK is skipped.
set -u
SU2=$HOME/software/AgenticTest/SU2
K=$HOME/software/AgenticTest/kk/refine_large
OUTD=$SU2/validation_logs/2026-12-01_jacobi-ilu
LOG=$OUTD/PIPELINE.txt; MARK=$OUTD/.pipeline_done; mkdir -p "$MARK"
note() { echo "$(date -Is) $*" | tee -a "$LOG"; }
step() { [ -e "$MARK/$1" ] && { note "skip $1 (done)"; return 1; }; note "=== $1 start"; return 0; }
done_() { touch "$MARK/$1"; note "=== $1 done rc=$2"; }
[ -e "$HOME/software/AgenticTest/STOP_AGENT" ] || { note "ABORT: STOP_AGENT missing"; exit 4; }
pgrep -x ollama > /dev/null && { note "ABORT: ollama running"; exit 4; }
cd "$SU2" || exit 2
note "pipeline start, HEAD $(git rev-parse --short HEAD) ($(git branch --show-current)), dirty: $(git status --short | grep -vc '^??')"

if step build; then
  OUT=$OUTD bash TestCases/kokkos_nemo/refine_manual.sh build > "$OUTD/pipeline-build.out" 2>&1
  bad=$(sed -n '/=== stage build/,$p' "$OUTD/SUMMARY.txt" | tail -n 12 | grep -E "BUILD|SETUP" | grep -vc " rc=0 ")
  done_ build "$bad"; [ "$bad" -eq 0 ] || { note "ABORT: build failures"; exit 1; }
fi

if step verify; then
  rm -rf "$K/verify_jacobi"
  (cd "$K" && bash verify_jacobi.sh > "$OUTD/pipeline-verify.out" 2>&1)
  (cd "$K" && python3 compare_jacobi.py verify_jacobi > "$OUTD/VERIFY_JACOBI.txt" 2>&1); rc=$?
  cp -r "$K/verify_jacobi/summary.txt" "$OUTD/verify_runs_summary.txt" 2>/dev/null
  done_ verify "$rc"
fi

if step bench5; then
  bash "$K/bench5.sh" > "$OUTD/pipeline-bench5.out" 2>&1; done_ bench5 "$?"
fi

if step gates_cpu; then
  OUT=$OUTD bash TestCases/kokkos_nemo/refine_manual.sh gate > "$OUTD/pipeline-gate.out" 2>&1
  nf=$(grep " GATE " "$OUTD/SUMMARY.txt" | grep -vc " 0 FAIL")
  done_ gates_cpu "$nf"
fi

if step gates_gpu; then
  OUT=$OUTD/G7 bash TestCases/kokkos_nemo/g7_all.sh > "$OUTD/pipeline-g7.out" 2>&1; done_ gates_gpu "$?"
fi
note "=== pipeline finished"
