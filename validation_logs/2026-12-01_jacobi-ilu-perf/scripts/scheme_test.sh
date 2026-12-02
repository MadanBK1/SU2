#!/usr/bin/env bash
# Second-order scheme settings vs post-shock streaks: frozen AIR-5 Mach 3 cylinder, original 100k quad mesh,
# restart from the converged first-order solution, 4000 it, GPU Jacobi ILU + adaptive CFL 5..25, LIMITER_ITER 2000.
# Variant: "tag|UPWIND|LIMITER|K"
A=~/software/AgenticTest; R=$A/kk/refine_large; D=$R/scheme_test; BIN=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
L=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/scheme_test; mkdir -p $L $D
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
SRC=$R/adapt_cyl_v1/cycle0/stage1
DEF="ausm_venkat005|AUSM|VENKATAKRISHNAN|0.05 ausm_wang005|AUSM|VENKATAKRISHNAN_WANG|0.05 ausmm_wang005|AUSMPLUSM|VENKATAKRISHNAN_WANG|0.05 msw_wang005|MSW|VENKATAKRISHNAN_WANG|0.05 ausm_venkat1|AUSM|VENKATAKRISHNAN|1.0"
for v in ${VARIANTS:-$DEF}; do
  IFS="|" read -r tag up lim k <<< "$v"
  d=$D/$tag; rm -rf $d; mkdir -p $d; cp $SRC/restart_flow.dat $d/solution_stage1.dat
  sed -e "s/^MUSCL_FLOW=.*/MUSCL_FLOW= YES/" -e "s/^RESTART_SOL=.*/RESTART_SOL= YES/" -e "s/^ITER=.*/ITER= ${ITER:-4000}/" \
      -e "s/^CONV_RESIDUAL_MINVAL=.*/CONV_RESIDUAL_MINVAL= -10/" -e "s/^CONV_STARTITER=.*/CONV_STARTITER= 50/" \
      -e "s/^CONV_NUM_METHOD_FLOW=.*/CONV_NUM_METHOD_FLOW= $up/" -e "s/^SLOPE_LIMITER_FLOW=.*/SLOPE_LIMITER_FLOW= $lim/" \
      -e "s/^VENKAT_LIMITER_COEFF=.*/VENKAT_LIMITER_COEFF= $k/" -e "s/^OUTPUT_WRT_FREQ=.*/OUTPUT_WRT_FREQ= 1000/" $SRC/run.cfg > $d/run.cfg
  printf "SOLUTION_FILENAME= solution_stage1.dat\nLIMITER_ITER= ${LIMITER_ITER:-2000}\n" >> $d/run.cfg
  (cd $d && env $J taskset -c 9 $BIN run.cfg > log.txt 2>&1)
  python3 $R/scheme_summary.py $D | grep "^$tag " >> $L/RESULT.txt; continue
  python3 - "$d" "$tag" >> $L/RESULT.txt << 'PY'
import sys, csv, numpy as np
d, tag = sys.argv[1], sys.argv[2]
r = list(csv.reader(open(d + "/history.csv"))); h = [c.strip().strip('"') for c in r[0]]
D = np.array([[float(x) for x in row] for row in r[1:]]); c = lambda n: D[:, h.index(n)]
hf = c("TotalHeatFlux"); n = len(D); tail = hf[max(0, n - 1000):]
print(f"{tag:16s} it {n:5d} | rms Rho0 end {c('rms[Rho_0]')[-1]:6.2f} min {c('rms[Rho_0]').min():6.2f} | HF last-1000 mean {tail.mean():8.1f}"
      f" swing {100*(tail.max()-tail.min())/abs(tail.mean()):6.1f}% | CFL end {c('Avg CFL')[-1]:5.1f} | s/it {c('Time(sec)')[10:].mean():.3f}")
PY
done
echo DONE >> $L/RESULT.txt
