#!/usr/bin/env bash
# Review 45: deterministic pre-round step, run by local_agent_loop.sh before every agent session
# (no LLM needed). 1) If a queue dir says "QUEUE FINISHED", force-add its logs (adds only, never
# deletes) and commit. 2) If the validation queue is neither running nor finished, launch it detached.
# Idempotent; safe to run by hand: bash TestCases/kokkos_nemo/loop_pre_round.sh
set -u
cd "$(dirname "$0")/../.." || exit 0
L=validation_logs/2026-11-28_4.6-PeriodicLim-fix; Bd=validation_logs/2026-11-28_zc2a-bndsync
Sy=validation_logs/2026-11-28_zc2b-devsym   # review 46 (finished, merged)
G7=validation_logs/2026-11-28_G7-all       # review 47: current queue (g7_all.sh, GPU)
fin() { grep -q "QUEUE FINISHED" "$1/QUEUE_STATUS.txt" 2>/dev/null; }
for d in "$L" "$Bd" "$Sy" "$G7"; do
  if fin "$d" && [ -n "$(git status --porcelain --ignored -- "$d" 2>/dev/null)" ]; then
    git add -f -- "$d"/*.log "$d"/*.txt 2>/dev/null
    git commit -q -m "Archive queue logs $d (loop_pre_round.sh; INDEX rows by agent)" -- "$d" && echo "pre_round: archived $d"
  fi
done
# review 55 (4.6-MGMPI): active CPU queue. LAUNCHED FIRST, before the pgrep guard below
# (r275 race: a queue dying at session teardown still matched pgrep, so the relaunch was
# skipped and the queue stayed dead). flock in the queue script dedupes a live instance.
MG=validation_logs/2026-11-29_mgmpi
if grep -q "BUILD FAILED" "$MG/QUEUE_STATUS.txt" 2>/dev/null; then
  echo "pre_round: mgmpi queue BUILD FAILED - agent must fix, delete that line + .done marker, relaunch"; exit 0
fi
if ! fin "$MG"; then
  setsid nohup bash TestCases/kokkos_nemo/.mgmpi_queue_r1.sh > /dev/null 2>&1 < /dev/null &
  echo "pre_round: launched mgmpi queue (pid $!)"
fi
if pgrep -f 'limfix_build_and_run.sh|limfix_queue.sh|bnd_queue.sh|sym_queue.sh|g7_all.sh' >/dev/null; then
  echo "pre_round: queue running"; exit 0
fi
if grep -q "BUILD FAILED" "$G7/QUEUE_STATUS.txt" 2>/dev/null; then
  echo "pre_round: BUILD FAILED marker present in $G7 - agent must fix the compile error, delete that line, relaunch"; exit 0
fi
if fin "$G7"; then echo "pre_round: G7 queue finished"; exit 0; fi
OUT="$PWD/$G7" setsid nohup bash TestCases/kokkos_nemo/g7_all.sh > /dev/null 2>&1 < /dev/null &
echo "pre_round: launched g7_all.sh (pid $!)"
exit 0
# (review 44/45 queues below are finished and kept for the record; not reached)
if grep -q "BUILD FAILED" "$L/BUILD_HEAD.txt" "$Bd/QUEUE_STATUS.txt" 2>/dev/null; then
  echo "pre_round: BUILD FAILED marker present - agent must fix the compile error"; exit 0
fi
if fin "$L" && fin "$Bd"; then echo "pre_round: both queues finished"; exit 0; fi
setsid nohup bash TestCases/kokkos_nemo/limfix_build_and_run.sh > /dev/null 2>&1 < /dev/null &
echo "pre_round: launched limfix_build_and_run.sh (pid $!)"
