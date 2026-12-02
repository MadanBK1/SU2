#!/usr/bin/env bash
# GPU run-to-run determinism of invwedge_dyn (16 dual-time rows): N identical runs per variant, compare restarts.
set -u
A=~/software/AgenticTest; SRC=$A/kk/runs_nfwide_SU2_w1/nf_invwedge_dyn_16_prodYES
BIN=$A/SU2/build-kokkos-cuda/SU2_CFD/src/SU2_CFD
L=$A/SU2-perf/validation_logs/2026-12-01_jacobi-ilu-perf/g7_repro/determinism; mkdir -p $L
N=${N:-5}
for v in default "SU2_KOKKOS_NEMO_EDGE=color" "SU2_KOKKOS_ILU_APPLY=persistent" "SU2_KOKKOS_NEMO_EDGE=color SU2_KOKKOS_ILU_APPLY=persistent"; do
  tag=$(echo "$v" | tr " =" "_-")
  for i in $(seq 1 $N); do
    d=$A/kk/runs_det/${tag}_$i; rm -rf $d; mkdir -p $d; cd $d
    cp $SRC/run.cfg .; for f in $SRC/*.su2; do ln -sf $(readlink -f $f) .; done
    if [ "$v" = default ]; then taskset -c 9 $BIN run.cfg > log.txt 2>&1; else env $v taskset -c 9 $BIN run.cfg > log.txt 2>&1; fi
  done
done
python3 - << "PY" > $L/RESULT.txt
import glob, os, numpy as np
R = os.path.expanduser("~/software/AgenticTest/kk/runs_det")
def fld(d):
    c = sorted(glob.glob(d + "/restart_flow*.csv"))[-1]
    return np.genfromtxt(c, delimiter=",", skip_header=1)[:, 3:]
tags = sorted({os.path.basename(p).rsplit("_", 1)[0] for p in glob.glob(R + "/*_[0-9]")})
for t in tags:
    runs = sorted(glob.glob(f"{R}/{t}_[0-9]"))
    F = [fld(r) for r in runs]; sc = np.abs(F[0]).max(0); sc[sc == 0] = 1
    d = [(np.abs(f - F[0]).max(0) / sc).max() for f in F[1:]]
    print(f"{t:60s} max rel diff vs run1: " + " ".join(f"{x:.2e}" for x in d))
PY
cat $L/RESULT.txt
