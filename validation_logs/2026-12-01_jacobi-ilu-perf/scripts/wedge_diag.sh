#!/usr/bin/env bash
# Why does the first-order wedge (invwedge_ausm.cfg, our GPU set-up) not converge? 300-iteration probes, 25.8k mesh.
A=~/software/AgenticTest; R=$A/kk/refine_large/wedge_adapt; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf
B=$R/o1/struct_25.8k/run.cfg; D=$R/diag; mkdir -p $D; O=$V/wedge_adapt/DIAG.txt
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
run() {  # $1 tag $2 env $3.. sed expressions
  local t=$1 e=$2; shift 2; mkdir -p $D/$t; sed -e "s/^ITER=.*/ITER= 300/" "$@" $B > $D/$t/run.cfg
  (cd $D/$t && env $e taskset -c ${CORE:-8} $GPU run.cfg > log.txt 2>&1)
  python3 - $D/$t $t >> $O << "PY"
import csv, sys, numpy as np
h=list(csv.reader(open(sys.argv[1]+"/history.csv"))); hd=[x.strip().strip('"') for x in h[0]]; v=np.array([[float(x) for x in q] for q in h[1:]])
c=lambda n: v[:,hd.index(n)]
print("%-22s it %4d rho0 first %.2f min %.2f last %.2f | mean lin res %.2f | lin it %.1f | CFL last %.1f" % (sys.argv[2], len(v),
      c("rms[Rho_0]")[0], c("rms[Rho_0]").min(), c("rms[Rho_0]")[-1], c("LinSolRes").mean(), c("Linear_Solver_Iterations").mean(), c("Avg CFL")[-1]))
PY
}
echo "== $(date -Is)" >> $O
run gpu_jacobi "$J"
run gpu_exactilu "X=1"
run cpu_ilu "X=1" -e "s/^ENABLE_KOKKOS=.*/ENABLE_KOKKOS= NO/"
run gpu_jacobi_cfl1 "$J" -e "s/^CFL_NUMBER=.*/CFL_NUMBER= 1.0/" -e "s/^CFL_ADAPT=.*/CFL_ADAPT= NO/"
run cpu_orig_settings "X=1" -e "s/^ENABLE_KOKKOS=.*/ENABLE_KOKKOS= NO/" -e "s/^CFL_NUMBER=.*/CFL_NUMBER= 3.0/" -e "s/^CFL_ADAPT=.*/CFL_ADAPT= NO/" \
    -e "s/^LINEAR_SOLVER=.*/LINEAR_SOLVER= BCGSTAB/" -e "s/^LINEAR_SOLVER_ITER=.*/LINEAR_SOLVER_ITER= 5/" -e "s/^LINEAR_SOLVER_ERROR=.*/LINEAR_SOLVER_ERROR= 1E-6/"
echo DIAG_DONE >> $O
