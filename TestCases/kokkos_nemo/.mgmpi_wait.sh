#!/usr/bin/env bash
# wait (bounded) for an mgmpi queue step's .done marker; print status tails.
# usage: .mgmpi_wait.sh <seconds> <stepname>
set -u
cd "$(dirname "$0")/../.." || exit 2
secs=${1:-540}; step=${2:-build-mgmpi-strict-r1}
OUT=validation_logs/2026-11-29_mgmpi
end=$(( $(date +%s) + secs ))
while [ "$(date +%s)" -lt "$end" ]; do
  [ -e "$OUT/.$step.done" ] && break
  sleep 5
done
echo "=== QUEUE_STATUS (tail 5) ==="; tail -5 "$OUT/QUEUE_STATUS.txt" 2>/dev/null
echo "=== $step.log (tail 3) ==="; tail -3 "$OUT/$step.log" 2>/dev/null
ls "$OUT" | head -30
