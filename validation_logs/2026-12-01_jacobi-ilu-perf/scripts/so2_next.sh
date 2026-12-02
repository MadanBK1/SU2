#!/usr/bin/env bash
# Follow-up to so2_diag (2026-12-02): limiter frozen at it 2000 makes second order converge (2810 it, 227 s; CD 0.12374,
# stand-off 35.79 mm vs 0.8M 35.77, Mach L1 1.40e-3 vs first order 3.16e-3). HF still falling at -8.
#  1 deep: restart freeze2000 to -11 (limiter computed at the first restart iteration then frozen: LIMITER_ITER= 1)
#  2 sensitivity: freeze at 1000 / 3000 from freestream
#  3 freeze2000 on the wall-0.5x mesh (best first-order HF mesh), then deep restart
#  4 CPU (10 MPI ranks) freeze2000 on the base mesh -> second-order GPU speed-up
set -u
A=~/software/AgenticTest; R=$A/kk/refine_large; V=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf; S=$V/scripts
E=$R/so2_diag; L=$V/so2_diag
GPU=$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD; CPU=$A/SU2/build-cpu-mpi/SU2_CFD/src/SU2_CFD
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
log() { echo "$(date -Is) $*" | tee -a $L/STATUS2.txt; }
if pgrep -x SU2_CFD > /dev/null || pgrep -x mpirun > /dev/null || pgrep -x ollama > /dev/null; then log "busy - abort"; exit 1; fi
echo "- $(date '+%m-%d %H:%M') so2_next.sh started (frozen-limiter second order: deep, sensitivity, wall 0.5x, CPU)" >> $V/PROGRESS.md
summ() { python3 -c "
import csv; h=list(csv.reader(open('$1/history.csv'))); hd=[x.strip().strip('\"') for x in h[0]]; v=[[float(x) for x in q] for q in h[1:]]
r=[q[hd.index('rms[Rho_0]')] for q in v]; k=max(0,len(v)-500)
print('it %d rho0 %.2f HF %.1f (500 before %.1f) CD %.5f' % (len(v), r[-1], v[-1][hd.index('HF')], v[k][hd.index('HF')], v[-1][hd.index('CD')]))"; }
fresh() {  # $1 tag $2 mesh $3 freeze-iter
  local d=$E/$1; mkdir -p $d
  sed -e "s#^MESH_FILENAME=.*#MESH_FILENAME= $2#" -e "s/^LIMITER_ITER=.*/LIMITER_ITER= $3/" $E/freeze2000/run.cfg > $d/run.cfg
  local t0=$(date +%s); (cd $d && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1)
  log "$1 $(( $(date +%s) - t0 ))s $(summ $d) | $(python3 $S/check_run.py $d --target -8 | cut -c1-80)"
}
deep() {  # $1 tag $2 source run dir
  local d=$E/$1; mkdir -p $d
  sed -e "/^RESTART_SOL=/d;/^SOLUTION_FILENAME=/d;/^ITER=/d;/^CONV_RESIDUAL_MINVAL=/d;/^CONV_STARTITER=/d;/^OUTPUT_WRT_FREQ=/d;/^LIMITER_ITER=/d" $2/run.cfg > $d/run.cfg
  printf "RESTART_SOL= YES\nSOLUTION_FILENAME= %s/restart_flow.dat\nITER= 8000\nCONV_RESIDUAL_MINVAL= -11\nCONV_STARTITER= 10\nOUTPUT_WRT_FREQ= 100000\nLIMITER_ITER= 1\n" $2 >> $d/run.cfg
  local t0=$(date +%s); (cd $d && env $J taskset -c 8 $GPU run.cfg > log.txt 2>&1)
  log "$1 $(( $(date +%s) - t0 ))s $(summ $d) | $(python3 $S/check_run.py $d --target -11 | cut -c1-80)"
}
M0=$R/adapt_cyl_v1/mesh_c0.su2; MW=$R/radapt_eval/wall2_0.5/mesh.su2
deep freeze2000_deep $E/freeze2000
fresh freeze1000 $M0 1000
fresh freeze3000 $M0 3000
fresh wall05_freeze2000 $MW 2000
[ -s $E/wall05_freeze2000/restart_flow.dat ] && deep wall05_freeze2000_deep $E/wall05_freeze2000
d=$E/freeze2000_cpu; mkdir -p $d; sed -e "s/^ENABLE_KOKKOS=.*/ENABLE_KOKKOS= NO/" $E/freeze2000/run.cfg > $d/run.cfg
t0=$(date +%s); (cd $d && OMP_NUM_THREADS=1 timeout 4h mpirun -np 10 --bind-to core --map-by core -x OMP_NUM_THREADS $CPU run.cfg > log.txt 2>&1)
log "freeze2000_cpu (10 MPI) $(( $(date +%s) - t0 ))s $(summ $d) | $(python3 $S/check_run.py $d --target -8 | cut -c1-80)"
runs=("first order 100k deep:$M0:$R/deep/100k" "first order wall0.5 deep:$MW:$R/deep/wall2_0.5")
for t in freeze2000 freeze2000_deep freeze1000 freeze3000 wall05_freeze2000 wall05_freeze2000_deep freeze2000_cpu; do
  m=$M0; case $t in wall05*) m=$MW;; esac; [ -s $E/$t/history.csv ] && runs+=("SO $t:$m:$E/$t"); done
python3 $S/cycle_report.py --ref-mesh $R/meshes/cyl_1269x635_A3B8_b25_e20.su2 --ref-run $R/deep/0.8M --out $L/RESULT.md "${runs[@]}" > $L/report.out 2>&1
log "report done"; echo DONE >> $L/STATUS2.txt
echo "- $(date '+%m-%d %H:%M') so2_next.sh done: so2_diag/RESULT.md" >> $V/PROGRESS.md
