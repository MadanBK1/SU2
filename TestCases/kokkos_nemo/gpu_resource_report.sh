#!/usr/bin/env bash
# Refinement G (2026-12-01): per-kernel GPU resource report — registers, stack (local memory) frame, spill stores/loads
# (static, from the CUDA binary) and achieved occupancy (dynamic, Nsight Compute). For Madan on the V100 / GH200.
#
#   bash TestCases/kokkos_nemo/gpu_resource_report.sh static  <SU2_CFD binary> [out.txt]
#       cuobjdump --dump-resource-usage, demangled, filtered to the NEMO / linear-algebra kernels, sorted by stack.
#   bash TestCases/kokkos_nemo/gpu_resource_report.sh occupancy <run dir with run.cfg> <SU2_CFD binary> [out.txt]
#       ncu on ONE iteration-limited run: launch__registers_per_thread, launch__occupancy_limit_registers,
#       sm__warps_active.avg.pct_of_peak_sustained_active (achieved occupancy), local-memory traffic, duration.
# Compare builds: default, -DSU2_KOKKOS_NEMO_GENERIC_ONLY (pre-specialization sizes), and
# -DSU2_KOKKOS_NEMO_LB_THREADS=256 -DSU2_KOKKOS_NEMO_LB_BLOCKS=2 (128-register cap). Archive the outputs under
# validation_logs/<date>_g7-resources/.
set -u
mode=${1:?static|occupancy}
case $mode in
static)
  bin=${2:?binary}; out=${3:-resources_static.txt}
  cuobjdump --dump-resource-usage "$bin" 2>/dev/null | python3 -c '
import re,sys,subprocess
cur=None; rows=[]
for l in sys.stdin:
    m=re.search(r"Function (\S+):",l)
    if m: cur=m.group(1); continue
    m=re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",l)
    if m and cur: rows.append((cur,)+tuple(map(int,m.groups()))); cur=None
names=subprocess.run(["c++filt"],input="\n".join(r[0] for r in rows),capture_output=True,text=True).stdout.splitlines()
def short(n):
    m=re.search(r"(Kernel\w+<[^>]*>|SU2::\w+|NEMO::\w+)",n); return m.group(1) if m else n[:100]
print("%4s %6s %6s  kernel" % ("REG", "STACK", "LOCAL"))
for r,n in sorted(zip(rows,names),key=lambda t:-t[0][2]):
    if r[1]>=64 or r[2]>0: print(f"{r[1]:4d} {r[2]:6d} {r[4]:6d}  {short(n)}")
' | tee "$out"
  rc=${PIPESTATUS[1]}
  [ -s "$out" ] || { echo "ERROR: empty resource report (python rc=$rc)" >&2; [ "$rc" -eq 0 ] && rc=1; }
  echo "(spill counts: rebuild with CUDA flag -Xptxas -v and grep the build log for 'spill')"
  exit "$rc" ;;
occupancy)
  dir=${2:?run dir}; bin=${3:?binary}; out=${4:-resources_occupancy.csv}
  cd "$dir" || exit 2
  ncu --csv --kernel-name-base demangled --kernel-name regex:'Kernel|NEMO|SU2::' --launch-count 200 \
      --metrics launch__registers_per_thread,launch__occupancy_limit_registers,launch__block_size,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,gpu__time_duration.sum \
      "$bin" run.cfg > "$out" 2> ncu.err; rc=$?
  if grep -qi 'ERR_NVGPUCTRPERM' "$out" ncu.err 2>/dev/null; then
    echo "ncu: no permission for GPU performance counters (ERR_NVGPUCTRPERM). Run with sudo, or once as root:"
    echo "  echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' > /etc/modprobe.d/nvidia-prof.conf  (then reboot)"
    exit 4
  fi
  # any other ncu error is also written into the csv itself: never report success then
  if grep -q '==ERROR==' "$out" ncu.err 2>/dev/null; then
    grep -h '==ERROR==' "$out" ncu.err | cut -c1-200 >&2; [ "$rc" -eq 0 ] && rc=1
  fi
  echo "ncu rc=$rc -> $out"; exit $rc ;;
*) echo "unknown mode"; exit 2 ;;
esac
