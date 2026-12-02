#!/usr/bin/env bash
# exits 0 when the queued chain finished (wedge DONE), 3 when no queue script is alive, 4 when stalled (no SU2_CFD and
# no status-file change for 40 min)
V=~/software/AgenticTest/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf
grep -q DONE $V/wedge_adapt/STATUS.txt 2>/dev/null && exit 0
alive=$(ps -eo args | awk '/bash .*(early_so|ref1m|radapt_cfd|wedge_study).sh/ && !/awk/' | wc -l)
[ "$alive" -eq 0 ] && exit 3
newest=$(ls -t $V/r_adapt_eval/STATUS.txt $V/early_so_cfl10/STATUS.txt $V/ref1m/STATUS.txt $V/wedge_adapt/STATUS.txt ~/software/AgenticTest/kk/refine_large/*/*/history.csv ~/software/AgenticTest/kk/refine_large/*/*/*/history.csv 2>/dev/null | head -1)
age=$(( $(date +%s) - $(stat -c %Y "$newest") ))
if ! pgrep -x SU2_CFD > /dev/null && [ $age -gt 2400 ]; then exit 4; fi
exit 1
