#!/usr/bin/env bash
# Time to solution, 0.5M AIR-5 Mach 3 cylinder, production-like settings (adaptive CFL, FGMRES tol 1e-4 max 20),
# GPU best Jacobi stack, MGLEVEL 0/1/2, 1500 iterations from freestream.
A=~/software/AgenticTest; K=$A/kk/refine_large; O=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/tts; mkdir -p $O
GPU=${GPU:-$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD}
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
for mg in ${MGS:-0 1 2}; do
  d=$K/tts/gpu_mg$mg; rm -rf $d; mkdir -p $d; cd $d
  sed -e "s/^ITER=.*/ITER= ${ITER:-1500}/" -e "s/^MGLEVEL=.*/MGLEVEL= $mg/" -e "s/^CFL_ADAPT=.*/CFL_ADAPT= YES/" \
      -e "s/^LINEAR_SOLVER_ERROR=.*/LINEAR_SOLVER_ERROR= 1E-4/" -e "s/^LINEAR_SOLVER_ITER=.*/LINEAR_SOLVER_ITER= 20/" \
      -e "s/^LINEAR_SOLVER_RESTART_FREQUENCY=.*/LINEAR_SOLVER_RESTART_FREQUENCY= 20/" $K/speedup_clean/0.5M_mg0_gpu/run.cfg > run.cfg
  grep -q "^CFL_ADAPT_PARAM" run.cfg && sed -i "s/^CFL_ADAPT_PARAM=.*/CFL_ADAPT_PARAM= ( 0.5, 1.05, 5.0, 50.0 )/" run.cfg || echo "CFL_ADAPT_PARAM= ( 0.5, 1.05, 5.0, 50.0 )" >> run.cfg
  while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 60 ]; do sleep 5; done
  env $J taskset -c 9 $GPU run.cfg > log.txt 2>&1
  echo "gpu_mg$mg rc=$? $(tail -1 history.csv | cut -c1-200)" >> $O/STATUS.txt
done
echo DONE >> $O/STATUS.txt
