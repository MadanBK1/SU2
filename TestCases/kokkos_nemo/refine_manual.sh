#!/usr/bin/env bash
# Manual run of refinement rounds R1 + R2 (A..H) for Madan, on the V100 workstation.
# Builds with -j20, runs the strict CPU gates, then the GPU resource / occupancy / timing measurements.
# Every log goes to validation_logs/<date>_manual-refine/ with one line per step in SUMMARY.txt.
#
# Usage (from anywhere; the script cd's to the repo root):
#   bash TestCases/kokkos_nemo/refine_manual.sh build    # strict, serial, strict-mpi, cuda + 2 cuda variants
#   bash TestCases/kokkos_nemo/refine_manual.sh gate     # strict bitwise gates (CPU, no GPU needed)
#   bash TestCases/kokkos_nemo/refine_manual.sh gpu      # resources, occupancy (ncu), timings (unload ollama first)
#   bash TestCases/kokkos_nemo/refine_manual.sh all      # build + gate + gpu
# Long run: setsid nohup bash TestCases/kokkos_nemo/refine_manual.sh all > /dev/null 2>&1 < /dev/null &
#           then watch validation_logs/<date>_manual-refine/SUMMARY.txt
# Env overrides: JOBS (20), MESH_DIR, RUN_DIR, OUT, REPEAT (3 timing runs), TIME_ITER (timing iterations, default
#                from the cfg), GXX, GCC, CUDA_HOME.
set -u
stage=${1:-all}
cd "$(dirname "$0")/../.." || exit 2
ROOT=$PWD
JOBS=${JOBS:-20}
GXX=${GXX:-/opt/rh/gcc-toolset-12/root/usr/bin/g++}
GCC=${GCC:-/opt/rh/gcc-toolset-12/root/usr/bin/gcc}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9}
export PATH=$CUDA_HOME/bin:$(dirname "$GXX"):$PATH
export SU2_KOKKOS_HOST_COMPILER=$GXX SU2_KOKKOS_CUDA_ARCH=sm_70 NVCC_WRAPPER_DEFAULT_COMPILER=$GXX
export MESH_DIR=${MESH_DIR:-$HOME/software/AgenticTest/kk/meshes}
export RUN_DIR=${RUN_DIR:-$HOME/software/AgenticTest/kk/runs_refine}
export SU2_ROOT=$ROOT
OUT=${OUT:-$ROOT/validation_logs/$(date +%F)_manual-refine}
mkdir -p "$OUT" "$RUN_DIR"
SUM=$OUT/SUMMARY.txt
T=$ROOT/TestCases/kokkos_nemo
STRICT=$ROOT/build-kokkos-strict/SU2_CFD/src/SU2_CFD
STRICT_MPI=$ROOT/build-kokkos-strict-mpi/SU2_CFD/src/SU2_CFD
note() { echo "$(date -Is) $*" | tee -a "$SUM"; }
note "=== stage $stage, HEAD $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD)), JOBS=$JOBS"

# meson: PATH, else SU2's bundled externals/meson, else ./meson.py (MESON=... overrides)
if [ -z "${MESON:-}" ]; then
  if command -v meson > /dev/null; then MESON=meson
  elif [ -f "$ROOT/externals/meson/meson.py" ]; then MESON="python3 $ROOT/externals/meson/meson.py"
  else MESON="python3 $ROOT/meson.py"; fi
fi
# one run at a time (two runs in the same build folders corrupt each other)
exec 9> "$ROOT/.refine_manual.lock"
flock -n 9 || { echo "another refine_manual.sh is running; exiting"; exit 3; }

COMMON="-Denable-kokkos=true -Denable-autodiff=false -Denable-directdiff=false -Denable-tecio=false -Denable-cgns=false -Dbuildtype=release"
CUDA_OPTS="-Dkokkos-backend=cuda -Dkokkos-arch=VOLTA70 -Denable-cuda=false -Dwith-mpi=disabled"

# build <dir> : ninja -j$JOBS, logs build-<dir>.log, records wall time
build() {
  local d=$1 t0=$(date +%s)
  ninja -C "$d" -j"$JOBS" SU2_CFD/src/SU2_CFD > "$OUT/build-$d.log" 2>&1
  local rc=$?
  note "BUILD $d rc=$rc wall=$(( $(date +%s) - t0 ))s  (log build-$d.log)"
  return $rc
}
# setup_cuda_variant <dir> <extra cpp_args> : configure a CUDA variant build once
setup_cuda_variant() {
  local d=$1 args=$2
  [ -f "$d/build.ninja" ] && return 0
  CXX=$ROOT/meson_scripts/kokkos_compiler_dispatcher CC=$GCC $MESON setup "$d" $COMMON $CUDA_OPTS "-Dcpp_args=$args" \
    > "$OUT/setup-$d.log" 2>&1
  note "SETUP $d rc=$? ($args; meson = $MESON; log setup-$d.log)"
}

if [ "$stage" = build ] || [ "$stage" = all ]; then
  git log --oneline -12 > "$OUT/git-head.txt"
  build build-kokkos-strict
  build build-kokkos-serial
  build build-kokkos-strict-mpi
  build build-kokkos-cuda
  # G before/after with nvcc: generic-only kernels (pre-specialization array sizes)
  setup_cuda_variant build-kokkos-cuda-generic "-DSU2_KOKKOS_NEMO_GENERIC_ONLY"
  build build-kokkos-cuda-generic
  # G option: 128-register cap on the heavy kernels (Kokkos::LaunchBounds<256,2>)
  setup_cuda_variant build-kokkos-cuda-lb "-DSU2_KOKKOS_NEMO_LB_THREADS=256 -DSU2_KOKKOS_NEMO_LB_BLOCKS=2"
  build build-kokkos-cuda-lb
  # R3-4 option: capacity-only arrays without exact compile-time species counts (R2 behaviour), for nvcc comparison
  setup_cuda_variant build-kokkos-cuda-noexact "-DSU2_KOKKOS_NEMO_NO_EXACT_COUNTS"
  build build-kokkos-cuda-noexact
  # R3 layout microbenchmark (standalone, in-tree Kokkos)
  if [ ! -x build-layout-bench/layout_bench ]; then
    cmake -S "$T/layout_bench" -B build-layout-bench -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_VOLTA70=ON \
      -DCMAKE_CXX_COMPILER="$ROOT/subprojects/Kokkos/bin/nvcc_wrapper" > "$OUT/setup-layout-bench.log" 2>&1
    cmake --build build-layout-bench -j"$JOBS" > "$OUT/build-layout-bench.log" 2>&1
    note "BUILD layout-bench rc=$?"
  fi
fi

if [ "$stage" = gate ] || [ "$stage" = all ]; then
  LIST="invwedge_ausm thermalbath super_cat axi_visccone invwedge_lusgs invwedge_mg invwedge_dyn supin_visc invper_ausm viscper_ausm invper_dt invper_ausmm invper_lim invwedge_lax invwedge_roe invwedge_msw invwedge_ausmplusup2 smol_maxwell partial_cat"
  SHORT="invwedge_ausm super_cat axi_visccone invper_ausm thermalbath"
  # gate <log> <env assignments...> -- <cases...> : strict bitwise check.sh (REF_MODE=HOST RES_TOL=0 FIELD_TOL=0)
  gate() {
    local log=$1; shift; local envs=()
    while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
    env "${envs[@]}" BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 bash "$T/check.sh" "$@" > "$OUT/$log.log" 2>&1
    local rc=$?
    note "GATE $log rc=$rc $(grep -c ': PASS' "$OUT/$log.log") PASS / $(grep -c ': FAIL' "$OUT/$log.log") FAIL  [${envs[*]}]"
  }
  # Defaults of R1+R2: A (pinned staging), B/F (fused Krylov), E (ILU update map), G (species capacity) are ON.
  gate g1-default-19            RUN_TAG=      -- $LIST
  # Controls: each refinement switched off must give the same (bitwise) PASS.
  gate g1-specialize-off        RUN_TAG=_spec0  SU2_KOKKOS_NEMO_SPECIALIZE=0 -- $LIST
  gate g1-krylovfuse-off        RUN_TAG=_fuse0  SU2_KOKKOS_KRYLOV_FUSE=0 SU2_KOKKOS_MULTIDOT=loop -- $SHORT
  gate g1-iluupdmap-off         RUN_TAG=_upd0   SU2_KOKKOS_ILU_UPDMAP=0 -- $SHORT
  # Opt-in kernels (R1 C/D + R2 H).
  gate g1-spmv-row              RUN_TAG=_spmv   SU2_KOKKOS_SPMV=row -- $LIST
  gate g1-ilu-hybrid            RUN_TAG=_iluh   SU2_KOKKOS_ILU_APPLY=hybrid -- $LIST
  gate g1-ilu-hybrid-allwide    RUN_TAG=_iluw1  SU2_KOKKOS_ILU_APPLY=hybrid SU2_KOKKOS_ILU_WIDE=1 -- $SHORT
  gate g1-ilu-hybrid-allnarrow  RUN_TAG=_iluwN  SU2_KOKKOS_ILU_APPLY=hybrid SU2_KOKKOS_ILU_WIDE=100000000 -- $SHORT
  gate g1-row-hybrid-idx64      RUN_TAG=_idx64  SU2_KOKKOS_SPMV=row SU2_KOKKOS_ILU_APPLY=hybrid SU2_KOKKOS_INDEX32=0 -- $SHORT
  gate g1-ilu-build-row         RUN_TAG=_ilurow SU2_KOKKOS_ILU_BUILD=row -- $SHORT
  gate g1-precond-verify        RUN_TAG=_pv     SU2_KOKKOS_PRECOND_VERIFY=1 -- invwedge_ausm super_cat
  gate g1-ilu-fill1             RUN_TAG=_ilun1  "EXTRA_CFG=LINEAR_SOLVER_ILU_FILL_IN= 1" SU2_KOKKOS_ILU_APPLY=hybrid -- invwedge_ausm super_cat
  gate g1-fgmres                RUN_TAG=_gmres  "EXTRA_CFG=LINEAR_SOLVER= FGMRES" -- invwedge_ausm super_cat thermalbath
  gate g1-fgmres-loop           RUN_TAG=_gmresl "EXTRA_CFG=LINEAR_SOLVER= FGMRES" SU2_KOKKOS_MULTIDOT=loop -- invwedge_ausm super_cat
  # R3: auto-tuned hybrid threshold (default of the hybrid apply) on the full list; generic kernels for all species
  gate g1-ilu-hybrid-auto       RUN_TAG=_iluauto SU2_KOKKOS_ILU_APPLY=hybrid SU2_KOKKOS_ILU_WIDE=auto -- $LIST
  # 2 ranks (pinned halo buffers, fused Allreduce).
  if [ -x "$STRICT_MPI" ]; then
    env BIN=$STRICT_MPI NP=2 RUN_TAG=_np2 REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 bash "$T/check.sh" invper_ausm invwedge_mg super_cat \
      > "$OUT/g1-np2.log" 2>&1
    note "GATE g1-np2 rc=$? $(grep -c ': PASS' "$OUT/g1-np2.log") PASS / $(grep -c ': FAIL' "$OUT/g1-np2.log") FAIL"
    # R3: overlapped SpMV (row kernel + halo Begin/End) on 2 ranks, BiCGSTAB and FGMRES
    env BIN=$STRICT_MPI NP=2 RUN_TAG=_np2ovl SU2_KOKKOS_SPMV=row SU2_KOKKOS_SPMV_OVERLAP=1 REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 \
      bash "$T/check.sh" invper_ausm invwedge_mg super_cat > "$OUT/g1-np2-overlap.log" 2>&1
    note "GATE g1-np2-overlap rc=$? $(grep -c ': PASS' "$OUT/g1-np2-overlap.log") PASS / $(grep -c ': FAIL' "$OUT/g1-np2-overlap.log") FAIL"
    env BIN=$STRICT_MPI NP=2 RUN_TAG=_np2ovlg SU2_KOKKOS_SPMV=row SU2_KOKKOS_SPMV_OVERLAP=1 "EXTRA_CFG=LINEAR_SOLVER= FGMRES" \
      REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 bash "$T/check.sh" super_cat > "$OUT/g1-np2-overlap-gmres.log" 2>&1
    note "GATE g1-np2-overlap-gmres rc=$? $(grep -c ': PASS' "$OUT/g1-np2-overlap-gmres.log") PASS / $(grep -c ': FAIL' "$OUT/g1-np2-overlap-gmres.log") FAIL"
  fi
  grep -h 'kernel species capacity\|ILU update map\|ILU device apply' "$RUN_DIR"/chk_*_YES/log.txt 2>/dev/null | sort | uniq -c \
    > "$OUT/startup-lines.txt"
fi

if [ "$stage" = gpu ] || [ "$stage" = all ]; then
  if command -v ollama > /dev/null && ollama ps 2>/dev/null | tail -n +2 | grep -q .; then
    note "WARNING: ollama has a model loaded (unload with 'ollama stop <model>' for clean timings)"
  fi
  nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1
  # Static resources (registers / stack / local memory) of the three CUDA builds.
  for d in build-kokkos-cuda build-kokkos-cuda-generic build-kokkos-cuda-lb build-kokkos-cuda-noexact; do
    b=$ROOT/$d/SU2_CFD/src/SU2_CFD
    [ -x "$b" ] || { note "SKIP resources $d (no binary)"; continue; }
    bash "$T/gpu_resource_report.sh" static "$b" "$OUT/resources-$d.txt" > "$OUT/resources-$d.log" 2>&1
    note "RESOURCES $d rc=$? -> resources-$d.txt (log resources-$d.log)"
  done
  # prep <case> <dir> : run directory with the case cfg on the device
  declare -A CFG=([super_cat]=$ROOT/TestCases/nonequilibrium/visc_wedge/super_cat.cfg
                  [axi_visccone]=$ROOT/TestCases/nonequilibrium/visc_wedge/axi_visccone.cfg
                  [invwedge_ausm]=$ROOT/TestCases/nonequilibrium/invwedge/invwedge_ausm.cfg)
  prep() {
    local c=$1 d=$2
    rm -rf "$d"; mkdir -p "$d"; cp "${CFG[$c]}" "$d/run.cfg"
    ln -sf "$MESH_DIR"/*.su2 "$d"/; ln -sf "$ROOT"/TestCases/kokkos_nemo/meshes/*.su2 "$d"/ 2>/dev/null
    sed -i '/^ENABLE_KOKKOS/d' "$d/run.cfg"; printf "\nENABLE_KOKKOS= YES\n" >> "$d/run.cfg"
    [ -n "${TIME_ITER:-}" ] && { sed -i '/^ITER[ =]/d' "$d/run.cfg"; echo "ITER= $TIME_ITER" >> "$d/run.cfg"; }
  }
  # Occupancy (ncu) on a short super_cat run, default CUDA build.
  if command -v ncu > /dev/null; then
    d=$RUN_DIR/ncu_super_cat; prep super_cat "$d"; sed -i '/^ITER[ =]/d' "$d/run.cfg"; echo "ITER= 3" >> "$d/run.cfg"
    bash "$T/gpu_resource_report.sh" occupancy "$d" "$ROOT/build-kokkos-cuda/SU2_CFD/src/SU2_CFD" "$OUT/occupancy-super_cat.csv" \
      > "$OUT/occupancy-super_cat.log" 2>&1
    note "OCCUPANCY super_cat rc=$? -> occupancy-super_cat.csv"
  else
    note "SKIP occupancy (ncu not in PATH)"
  fi
  # Timings: REPEAT runs per (case, variant); wall time + [KOKKOS_NEMO_PERF] / linear-solver lines kept per run.
  REPEAT=${REPEAT:-3}
  TT=$OUT/timings.txt; echo "case variant run wall_s rc" > "$TT"
  variants=(
    "default|build-kokkos-cuda|"
    "specialize0|build-kokkos-cuda|SU2_KOKKOS_NEMO_SPECIALIZE=0"
    "lb256x2|build-kokkos-cuda-lb|"
    "spmv_row|build-kokkos-cuda|SU2_KOKKOS_SPMV=row"
    "ilu_hybrid|build-kokkos-cuda|SU2_KOKKOS_ILU_APPLY=hybrid"
    "row+hybrid|build-kokkos-cuda|SU2_KOKKOS_SPMV=row SU2_KOKKOS_ILU_APPLY=hybrid"
    "unfused|build-kokkos-cuda|SU2_KOKKOS_KRYLOV_FUSE=0 SU2_KOKKOS_MULTIDOT=loop SU2_KOKKOS_ILU_UPDMAP=0"
    "noexact|build-kokkos-cuda-noexact|"
    "hybrid_w256|build-kokkos-cuda|SU2_KOKKOS_ILU_APPLY=hybrid SU2_KOKKOS_ILU_WIDE=256"
  )
  for c in super_cat axi_visccone; do
    for v in "${variants[@]}"; do
      IFS='|' read -r name bdir envs <<< "$v"
      b=$ROOT/$bdir/SU2_CFD/src/SU2_CFD; [ -x "$b" ] || { note "SKIP timing $c $name (no $bdir)"; continue; }
      for r in $(seq 1 "$REPEAT"); do
        d=$RUN_DIR/time_${c}_${name//+/_}_$r; prep "$c" "$d"
        t0=$(date +%s.%N)
        ( cd "$d" && env $envs "$b" run.cfg > log.txt 2>&1 ); rc=$?
        w=$(echo "$(date +%s.%N) - $t0" | bc)
        echo "$c $name $r $(printf '%.2f' "$w") $rc" >> "$TT"
        grep -h 'KOKKOS_NEMO_PERF\|KOKKOS\] ILU\|kernel species capacity\|LinSol\|rms\[' "$d/log.txt" | tail -40 \
          > "$OUT/timing-${c}-${name//+/_}-r$r.log"
      done
      note "TIMING $c $name: $(awk -v c=$c -v n=$name '$1==c && $2==n {printf "%s ", $4}' "$TT")s"
    done
  done
fi
if [ "$stage" = gpu ] || [ "$stage" = all ]; then
  if [ -x build-layout-bench/layout_bench ]; then
    for ns in 5 2; do
      ./build-layout-bench/layout_bench 2000000 $ns 3 20 > "$OUT/layout-bench-ns$ns.txt" 2>&1
      note "LAYOUT ns=$ns: $(tail -3 "$OUT/layout-bench-ns$ns.txt" | awk '{printf "%s %s %s=%s; ", $1, $2, "SoA/AoS", $NF}')"
    done
  fi
fi
note "=== done stage $stage -> $OUT"
echo "Archive: git add $OUT && git commit -m 'validation logs: manual refine R1+R2' (agent branch)"
