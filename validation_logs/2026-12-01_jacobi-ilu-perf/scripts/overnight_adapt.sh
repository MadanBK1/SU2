#!/usr/bin/env bash
# Overnight (2026-12-02/03): new adaptation (Phase 1+2 tool, defaults: quad Hessian, sum, Mach+T_tr, whole domain)
# on the frozen AIR-5 Mach 3 cylinder, first order, then validation report and GPU vs CPU speed-up.
#  A  cycle 0 = existing converged first-order solution on the 100k base mesh (adapt_cyl_v1, not re-run);
#     mesh_c1 from it, then cycles 1..4 solved on the GPU to rms[Rho_0] -8 (gated by check_run.py), adapting between
#  B  validation report: cycle_report.py (gates, HF, CD, stand-off, differences to 0.5M and between cycles)
#  C  speed-up: identical first-order config to -8 on base 100k and final adapted mesh, GPU (V100, Jacobi ILU) vs
#     CPU (10 MPI ranks x 1 thread, exact ILU), sequential, CPU capped at 4 h per run
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
D=$R/adapt_cyl_v3; L=$V/adapt_cyl_v3; mkdir -p $D $L
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD; CPU=$A/SU2/build-cpu-mpi/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
REFM=$R/meshes/cyl_1001x501_A3B8_b25_e20.su2; REFR=$R/cyl_converge/stage1_first_order
log() { echo "$(date -Is) $*" | tee -a $L/OVERNIGHT.txt; }
prog() { echo "- $(date '+%m-%d %H:%M') overnight: $*" >> $V/PROGRESS.md; }
log "start"; prog "started overnight_adapt.sh (A adapt cycles, B report, C GPU vs CPU)"
if pgrep -x SU2_CFD > /dev/null || pgrep -x mpirun > /dev/null || pgrep -x ollama > /dev/null; then
  log "ABORT: machine not idle"; echo FAILED >> $L/OVERNIGHT.txt; exit 3; fi

# ---- tests first (tools must pass their regression suites)
(cd $S/tests && python3 test_adapt_phase1.py > $L/test_phase1.txt 2>&1 && python3 test_adapt_phase2.py > $L/test_phase2.txt 2>&1)
log "tests: $(tail -1 $L/test_phase1.txt) / $(tail -1 $L/test_phase2.txt)"
grep -q " 0 failed" $L/test_phase1.txt && grep -q " 0 failed" $L/test_phase2.txt || { log "tests failed"; echo FAILED >> $L/OVERNIGHT.txt; exit 1; }

# ---- A
if [ ! -s $D/mesh_c1.su2 ]; then
  cp $R/adapt_cyl_v1/mesh_c0.su2 $D/mesh_c0.su2; mkdir -p $D/cycle0
  ln -sfn $R/adapt_cyl_v1/cycle0/stage1 $D/cycle0/stage1
  t0=$(date +%s)
  python3 $S/su2_mmg_adapt_bl.py $D/mesh_c0.su2 $R/adapt_cyl_v1/cycle0/stage1/flow_002005.vtu $D/mesh_c1.su2 \
    --base $D/mesh_c0.su2 --ni 401 --layers 45 --target-nodes 100000 --workdir $D/cycle0/mmg > $D/cycle0/adapt.log 2>&1
  rc=$?; echo "adapt $D/cycle0 $(( $(date +%s) - t0 ))" >> $L/TIMES.txt
  log "cycle 0 adapt rc=$rc $(grep -E '^nodes|min angle|output valid|ADAPT ERROR' $D/cycle0/adapt.log | tr '\n' ' ')"
  [ $rc -eq 0 ] || { echo FAILED >> $L/OVERNIGHT.txt; exit 1; }
fi
D=$D L=$L START=1 NCYCLES=5 S1ITER=15000 TARGET=100000 bash $S/adapt_cyl.sh > $L/driver.out 2>&1
log "A finished: $(tail -2 $L/STATUS.txt | tr '\n' ' ')"
prog "A: $(grep -E 'stage 1 ACCEPT|REJECT|FAILED|adapt rc' $L/STATUS.txt | sed 's/^[^ ]* //' | cut -c1-110 | tr '\n' ';')"

# ---- B
runs=("c0 base 100k:$D/mesh_c0.su2:$D/cycle0/stage1")
for c in 1 2 3 4; do
  [ -f $D/cycle$c/stage1/history.csv ] && runs+=("c$c adapted:$D/mesh_c$c.su2:$D/cycle$c/stage1")
done
python3 $S/cycle_report.py --ref-mesh $REFM --ref-run $REFR --out $L/CYCLES.md "${runs[@]}" > $L/report.out 2>&1
log "B report rc=$?"

# ---- C (last cycle whose run was accepted)
last=0; for c in 1 2 3 4; do grep -q "cycle $c stage 1 ACCEPT" $L/STATUS.txt && last=$c; done
log "C: speed-up on base (c0) and c$last"
echo "case hw iters wall_s rc final_rho0" > $L/speedup_raw.txt
for m in 0 $last; do
  for hw in gpu cpu; do
    d=$R/speedup_adapt/c${m}_$hw; rm -rf $d; mkdir -p $d
    sed -e "s#^MESH_FILENAME=.*#MESH_FILENAME= $D/mesh_c$m.su2#" -e "/^OUTPUT_FILES/d" -e "/^OUTPUT_WRT_FREQ/d" \
        -e "s/^ITER=.*/ITER= 15000/" $D/cycle1/stage1/run.cfg > $d/run.cfg
    printf "OUTPUT_FILES= (RESTART, SURFACE_CSV)\nOUTPUT_WRT_FREQ= 100000\n" >> $d/run.cfg
    [ $hw = cpu ] && sed -i "s/^ENABLE_KOKKOS=.*/ENABLE_KOKKOS= NO/" $d/run.cfg
    t0=$(date +%s.%N)
    if [ $hw = gpu ]; then (cd $d && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1)
    else (cd $d && OMP_NUM_THREADS=1 timeout 4h mpirun -np 10 --bind-to core --map-by core -x OMP_NUM_THREADS $CPU run.cfg > log.txt 2>&1); fi
    rc=$?; w=$(echo "$(date +%s.%N) - $t0" | bc)
    n=$(( $(wc -l < $d/history.csv) - 1 )); rho=$(tail -1 $d/history.csv | cut -d, -f6 | tr -d ' ')
    echo "c$m $hw $n $w $rc $rho" >> $L/speedup_raw.txt; log "C c$m $hw iters $n wall $w rc $rc rho0 $rho"
  done
done
python3 - "$L" "$R/speedup_adapt" << 'PY' > $L/SPEEDUP.md
import sys, csv, os, numpy as np
L, R = sys.argv[1], sys.argv[2]
rows = [l.split() for l in open(os.path.join(L, "speedup_raw.txt")).read().splitlines()[1:]]
def hist(d):
    r = list(csv.reader(open(os.path.join(d, "history.csv")))); h = [c.strip().strip('"') for c in r[0]]
    v = np.array([[float(x) for x in q] for q in r[1:]]); return h, v
print("| mesh | hw | iterations | process wall s | solver s (sum per-iter) | median s/iter | rms Rho0 | to -8 |")
print("|---|---|---|---|---|---|---|---|")
res = {}
for case, hw, n, w, rc, rho in rows:
    h, v = hist(os.path.join(R, case + "_" + hw))
    t = v[:, 3]; res[(case, hw)] = (float(w), t.sum(), np.median(t[10:]), float(rho) <= -8 + 1e-9, int(n))
    print("| %s | %s | %s | %.0f | %.0f | %.4f | %s | %s |" % (case, hw, n, float(w), t.sum(), np.median(t[10:]), rho,
          "yes" if float(rho) <= -8 + 1e-9 else "NO (rc %s)" % rc))
print()
print("| mesh | time-to-solution speed-up (CPU wall / GPU wall) | per-iteration speed-up (median) | iterations GPU / CPU |")
print("|---|---|---|---|")
for case in sorted({c for c, _ in res}):
    g, c = res.get((case, "gpu")), res.get((case, "cpu"))
    if g and c:
        tts = ("%.1fx" % (c[0] / g[0])) if (g[3] and c[3]) else "n/a (CPU not converged: >= %.1fx)" % (c[0] / g[0])
        print("| %s | %s | %.1fx | %d / %d |" % (case, tts, c[2] / g[2], g[4], c[4]))
PY
log "C done"; prog "C: $(tail -3 $L/SPEEDUP.md | tr '\n' ' ' | cut -c1-300)"
echo DONE >> $L/OVERNIGHT.txt
