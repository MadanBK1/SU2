#!/usr/bin/env bash
# What limits CFL / convergence on the 0.41M wedge: preconditioner strength vs MG, ITER (1000) iterations each.
# Variant: "tag|MGLEVEL|CFL_ADAPT|CFL|ENV(comma list)"
A=~/software/AgenticTest; K=$A/kk/refine_large; O=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/diag_bjac; mkdir -p $O
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi,SU2_KOKKOS_ILU_JAC_KERNEL=team,SU2_KOKKOS_ILU_JAC_ROWS=2,SU2_KOKKOS_ILU_JAC_VEC=16,SU2_KOKKOS_ILU_REUSE=5,SU2_KOKKOS_SPMV=warp"
DEF="mg0_exact|0|YES|3|SU2_KOKKOS_SPMV=warp mg0_jac3|0|YES|3|$J,SU2_KOKKOS_ILU_SWEEPS=3 mg2_cfl30_jac1|2|NO|30|$J,SU2_KOKKOS_ILU_SWEEPS=1 mg2_cfl30_exact|2|NO|30|SU2_KOKKOS_SPMV=warp mg0_cfl30_jac1|0|NO|30|$J,SU2_KOKKOS_ILU_SWEEPS=1"
for v in ${VARIANTS:-$DEF}; do
  IFS="|" read -r tag mg adapt cfl envs <<< "$v"; envs=${envs//,/ }
  d=$K/diag_bjac/$tag; rm -rf $d; mkdir -p $d; cd $d; ln -sf $A/kk/meshes/viscwedge_r2.su2 .
  sed -e "s/^ITER=.*/ITER= ${ITER:-1000}/" -e "s/^MGLEVEL=.*/MGLEVEL= $mg/" -e "s/^CFL_ADAPT=.*/CFL_ADAPT= $adapt/" \
      -e "s/^CFL_NUMBER=.*/CFL_NUMBER= $cfl/" -e "s/^LINEAR_SOLVER_PREC=.*/LINEAR_SOLVER_PREC= ${PREC:-ILU}/" $K/wedge_tts/viscwedge_r2_gpu_mg0/run.cfg > run.cfg
  while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 60 ]; do sleep 5; done
  env $envs taskset -c 9 $GPU run.cfg > log.txt 2>&1
  python3 - "$d" "$tag" >> $O/RESULT.txt << 'PY'
import sys, csv
d, tag = sys.argv[1], sys.argv[2]
r = list(csv.reader(open(d + "/history.csv")))
h = [c.strip().strip('"') for c in r[0]]
D = [[float(x) for x in row] for row in r[1:]]
g = lambda c, k: D[min(k, len(D) - 1)][h.index(c)]
s = sum(x[h.index("Time(sec)")] for x in D[10:]) / max(1, len(D) - 10)
n = len(D) - 1
print(f"{tag:18s} s/it {s:.3f} | Rho0 it200 {g('rms[Rho_0]',199):.2f} it500 {g('rms[Rho_0]',499):.2f} it{n+1} {g('rms[Rho_0]',n):.2f}"
      f" | RhoE {g('rms[RhoE]',n):.2f} | CFL it500 {g('Avg CFL',499):.1f} end {g('Avg CFL',n):.1f}"
      f" | linits {g('Linear_Solver_Iterations',n):.0f} linres {g('LinSolRes',n):.2f}")
PY
done
echo DONE >> $O/RESULT.txt
