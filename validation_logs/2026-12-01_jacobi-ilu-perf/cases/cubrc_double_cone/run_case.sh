#!/usr/bin/env bash
# CUBRC LENS-I Run 35, 25/55 deg double cone: mesh -> first order -> second order -> MMG adaptation (wall layers kept)
# -> first + second order on the adapted mesh. Each step writes its own folder; re-running skips finished steps.
#
# usage: run_case.sh WORKDIR [pg|nemo]
#   pg   (default) perfect-gas N2, SU2 compressible solver, CPU MPI      (the model the literature uses for Run 35)
#   nemo NEMO two-temperature N2, frozen chemistry, GPU (ENABLE_KOKKOS)  (see README: NEMO axisymmetric issue)
# environment (defaults in brackets):
#   SU2_CFD   path to SU2_CFD                    [SU2_CFD on PATH]
#   NP        MPI ranks for pg                   [10]
#   MPIRUN    MPI launcher                       [mpirun --bind-to core --map-by core]
#   NI NJ DS1 mesh size / first wall spacing     [601 201 2.5e-6]
#   LAYERS    wall rows kept by the adaptation   [40]
#   FREEZE    second-order LIMITER_ITER          [4000]
#   TARGET    adapted mesh node count            [same as the base mesh]
#   MMG       mmg2d binary                       [~/software/mmg/bin/mmg2d_O3]
set -euo pipefail
W=${1:?usage: run_case.sh WORKDIR [pg|nemo]}; MODEL=${2:-pg}
HERE=$(cd "$(dirname "$0")" && pwd); S=$(cd "$HERE/../../scripts" && pwd)
SU2=${SU2_CFD:-SU2_CFD}; NP=${NP:-10}; MPIRUN=${MPIRUN:-mpirun --bind-to core --map-by core}
NI=${NI:-601}; NJ=${NJ:-201}; DS1=${DS1:-2.5e-6}; LAYERS=${LAYERS:-40}; FREEZE=${FREEZE:-4000}
MMG=${MMG:-$HOME/software/mmg/bin/mmg2d_O3}
case $MODEL in pg) COMMON=common_pg.cfg.in; SCHEME2=AUSM ;; nemo) COMMON=common_nemo.cfg.in; SCHEME2=MSW ;;
  *) echo "model must be pg or nemo"; exit 1 ;; esac
mkdir -p "$W"; W=$(cd "$W" && pwd); cd "$W"
log() { echo "$(date '+%F %T') $*" | tee -a "$W/RUN.log"; }

cfg() { # out_dir mesh order restart
  mkdir -p "$1"
  { sed "s#@MESH@#$2#" "$HERE/$COMMON"
    if [ "$3" = 1 ]; then cat "$HERE/order1.cfg.in"
    else sed -e "s#@SCHEME2@#$SCHEME2#" -e "s#@FREEZE@#$FREEZE#" -e "s#@RESTART@#$4#" "$HERE/order2.cfg.in"; fi
  } > "$1/run.cfg"
}
solve() { # dir
  [ -f "$1/DONE" ] && { log "skip $1 (done)"; return; }
  log "run $1"
  if [ "$MODEL" = nemo ]; then
    # GPU: one host core; Jacobi-ILU device preconditioner settings used in all our GPU runs
    (cd "$1" && env SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_JAC_KERNEL=team SU2_KOKKOS_ILU_JAC_ROWS=2 \
        SU2_KOKKOS_ILU_JAC_VEC=16 SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 SU2_KOKKOS_SPMV=warp \
        "$SU2" run.cfg > log.txt 2>&1) || true
  else
    (cd "$1" && OMP_NUM_THREADS=1 $MPIRUN -np "$NP" -x OMP_NUM_THREADS "$SU2" run.cfg > log.txt 2>&1) || true
  fi
  if grep -q "Error Exit" "$1/log.txt"; then log "FAILED $1 (see $1/log.txt)"; exit 1; fi
  python3 - "$1" << 'P' | tee -a "$W/RUN.log"
import csv, sys
h = list(csv.reader(open(sys.argv[1] + "/history.csv"))); hd = [x.strip().strip('"') for x in h[0]]
v = [[float(x) for x in q] for q in h[1:]]; c = [x for x in hd if x.startswith("rms[Rho")][0]
r = [q[hd.index(c)] for q in v]
print("  %s: %d it, %s %.2f -> %.2f (min %.2f), CD %.5f, HF %.1f" % (sys.argv[1], len(v), c, r[0], r[-1], min(r),
      v[-1][hd.index("CD")], v[-1][hd.index("HF")]))
P
  touch "$1/DONE"
}

# 1 mesh
[ -f mesh_0.su2 ] || { log "mesh"; python3 "$S/make_double_cone_mesh.py" mesh_0.su2 --ni "$NI" --nj "$NJ" --ds1 "$DS1" | tee -a RUN.log; }
TARGET=${TARGET:-$(grep -m1 NPOIN mesh_0.su2 | awk '{print $2}')}
# 2-3 base mesh: first order, second order
cfg o1 ../mesh_0.su2 1;                     solve o1
cfg o2 ../mesh_0.su2 2 ../o1/restart_flow.dat; solve o2
# 4 adaptation from the second-order solution (wall rows 0..LAYERS kept, MMG Lp1 metric outside)
if [ ! -f mesh_1.su2 ]; then
  log "adapt (layers $LAYERS, target $TARGET nodes)"
  python3 "$S/su2_mmg_adapt_layers.py" mesh_0.su2 o2/flow.vtu mesh_1.su2 --ni "$NI" --layers "$LAYERS" \
    --target-nodes "$TARGET" --fields Mach,Pressure --norm-p 1 --max-aniso 5 --hmin 5e-5 --hmax 0.01 \
    --mmg "$MMG" --workdir mmg_1 | tee -a RUN.log
fi
# 5 adapted mesh: first order from the freestream (no solution transfer yet), then second order
cfg a1_o1 ../mesh_1.su2 1;                        solve a1_o1
cfg a1_o2 ../mesh_1.su2 2 ../a1_o1/restart_flow.dat; solve a1_o2
log "done: compare o2 (base) and a1_o2 (adapted): surface_*.csv (wall p, heat flux), flow_*.vtu"
