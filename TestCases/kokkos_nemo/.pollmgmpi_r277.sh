#!/usr/bin/env bash
# r277: poll mgmpi queue for g1-mgnp2-r1 completion or queue death (bounded, <= 8 min)
D=validation_logs/2026-11-29_mgmpi
for i in $(seq 1 24); do
  if grep -q "END   g1-mgnp2-r1" "$D/QUEUE_STATUS.txt" 2>/dev/null; then
    echo "GATE FINISHED"; break
  fi
  if ! pgrep -f 'mgmpi_queue_r1' >/dev/null; then
    echo "QUEUE DEAD after poll $i"; break
  fi
  sleep 20
done
echo '=== status tail ==='
tail -5 "$D/QUEUE_STATUS.txt"
echo '=== g1 log tail ==='
tail -15 "$D/g1-mgnp2-r1.log" 2>/dev/null
echo '=== proc ==='
pgrep -af 'mgmpi_queue_r1|SU2_CFD' | head -5
echo '=== done markers ==='
ls -a "$D" | grep done
