#!/usr/bin/env bash
# Time to solution on super_cat (AIR-5 Mach 5 viscous wedge, first order) refined 4x per direction (viscwedge_r2, 0.41M
# points). Production-like: adaptive CFL, FGMRES(20) tol 1e-4. GPU best stack; variants given as "tag|MGLEVEL|MGCYCLE|hw".
A=~/software/AgenticTest; K=$A/kk/refine_large; O=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/wedge_tts; mkdir -p $O
GPU=${GPU:-$A/SU2-perf/build-perf-cuda/SU2_CFD/src/SU2_CFD}; CPU=$A/SU2/build-cpu-mpi/SU2_CFD/src/SU2_CFD
MPIRUN=~/software/openmpi-4.1.5/bin/mpirun
J="SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp"
MESH=${MESH:-viscwedge_r2}
DEF="gpu_mg0|0|V_CYCLE|gpu gpu_mg2|2|V_CYCLE|gpu"; for v in ${VARIANTS:-$DEF}; do
  IFS="|" read -r tag mg cyc hw <<< "$v"
  d=$K/wedge_tts/${MESH}_$tag; rm -rf $d; mkdir -p $d; cd $d; ln -sf $A/kk/meshes/$MESH.su2 .
  sed -e "/^ITER=/d;/^CFL_NUMBER=/d;/^LINEAR_SOLVER/d;/^CONV_RESIDUAL_MINVAL/d;/^CONV_STARTITER/d;/^OUTPUT_FILES/d;/^SCREEN_OUTPUT/d;/^MESH_FILENAME/d;/^ENABLE_KOKKOS/d;/^MGLEVEL/d;/^MGCYCLE/d;/^CFL_ADAPT/d;/^OUTPUT_WRT_FREQ/d;/^TABULAR_FORMAT/d;/^CONV_FILENAME/d;/^HISTORY_OUTPUT/d" \
      $A/SU2-perf/TestCases/nonequilibrium/visc_wedge/super_cat.cfg > run.cfg
  cat >> run.cfg << CFG
MESH_FILENAME= $MESH.su2
ITER= ${ITER:-6000}
CFL_NUMBER= 3.0
CFL_ADAPT= YES
CFL_ADAPT_PARAM= ( 0.5, 1.1, 3.0, 200.0 )
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-4
LINEAR_SOLVER_ITER= 20
LINEAR_SOLVER_RESTART_FREQUENCY= 20
CONV_RESIDUAL_MINVAL= -11
CONV_STARTITER= 10
MGLEVEL= $mg
MGCYCLE= $cyc
OUTPUT_FILES= (RESTART_ASCII, SURFACE_CSV)
OUTPUT_WRT_FREQ= 1000000
TABULAR_FORMAT= CSV
CONV_FILENAME= history
HISTORY_OUTPUT= (ITER, RMS_RES, WALL_TIME, AERO_COEFF, HEAT, CFL_NUMBER, LINSOL)
SCREEN_OUTPUT= (INNER_ITER, WALL_TIME, RMS_DENSITY_0, RMS_ENERGY, RMS_ENERGY_VE, TOTAL_HEATFLUX, AVG_CFL, LINSOL_ITER)
ENABLE_KOKKOS= $([ $hw = gpu ] && echo YES || echo NO)
CFG
  t0=$(date +%s)
  if [ $hw = gpu ]; then
    while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 60 ]; do sleep 5; done
    env $J taskset -c 9 $GPU run.cfg > log.txt 2>&1
  else
    OMP_NUM_THREADS=1 $MPIRUN -np 10 --bind-to core --map-by core -x OMP_NUM_THREADS $CPU run.cfg > log.txt 2>&1
  fi
  echo "$tag rc=$? wall=$(( $(date +%s)-t0 ))s last: $(tail -1 history.csv | tr -s " " | cut -c1-160)" >> $O/STATUS.txt
done
echo DONE >> $O/STATUS.txt
