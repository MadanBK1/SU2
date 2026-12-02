#!/usr/bin/env bash
# GPU multigrid cost per iteration (0.5M cylinder, best Jacobi stack), MGLEVEL 0/1/2, cool start, 60 iterations.
A=~/software/AgenticTest; K=$A/kk/refine_large; O=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/mg_cost_visc; mkdir -p $O
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
for mg in 0 1 2; do
  d=$K/mg_cost/mg$mg; rm -rf $d; mkdir -p $d; cd $d
  sed -e "s/^ITER=.*/ITER= 60/" -e "s/^MGLEVEL=.*/MGLEVEL= $mg/" $K/speedup_clean/0.5M_mg0_gpu/run.cfg > run.cfg
  while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 60 ]; do sleep 5; done
  env $J taskset -c 9 $GPU run.cfg > log.txt 2>&1
  python3 - "$d" "$mg" >> $O/RESULT.txt << "PY"
import sys, csv
d, mg = sys.argv[1], sys.argv[2]
rows = list(csv.reader(open(d + "/history.csv")))
h = [c.strip().strip("\"") for c in rows[0]]; data = [[float(x) for x in r] for r in rows[1:]]
t = h.index("Time(sec)"); r0 = h.index("rms[Rho_0]")
ts = [r[t] for r in data[10:]]
print(f"MGLEVEL={mg}: {sum(ts)/len(ts):.4f} s/it (iters 10..{len(data)-1}), rms[Rho_0] it10 {data[10][r0]:.3f} -> it{len(data)-1} {data[-1][r0]:.3f}")
PY
  grep -h "host transfers\|MG_Device\|device-resident" log.txt | head -3 >> $O/RESULT.txt
done
echo DONE >> $O/RESULT.txt
