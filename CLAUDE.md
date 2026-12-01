# CLAUDE.md — SU2 Kokkos (NEMO) runbook for Claude sessions

Branch `su2kokkos_qwenlocal_agent` of SU2 with a Kokkos device path for NEMO (two-temperature, AIR-5 / N2) and the
linear algebra. This file is the operating manual: how to build, change, run, set up cases, analyse, and fix errors.
Read it first, then the topic docs it links. Keep it current: when you learn something reusable, add it here.

## 0. Conventions
- Site-specific settings (machine, paths, compilers, accounts, personal workflow rules) live in **`CLAUDE.local.md`**
  (git-ignored; Claude Code loads it automatically). Copy `CLAUDE.local.md.example` and fill it in. Commands below use
  `$SU2_ROOT` (repo root), `$CUDA_HOME`, `$GXX` (host C++ compiler), `$MESH_DIR`, `$NP` (MPI ranks = physical cores),
  `$GPU_ARCH` (e.g. sm_70 V100, sm_90 H100) as defined there.
- Work logs go in `validation_logs/<YYYY-MM-DD>_<topic>/` with a `PROGRESS.md` (status checklist, numbers, run dirs,
  resume commands), a `.patch` of uncommitted code and copies of helper scripts; update it at every milestone so
  another session or machine can resume.
- New features are **opt-in** (env switch); the default path must stay bitwise identical to the CPU reference and
  pass the strict gates. Do not change governing equations, models or discretisation for performance work.
- Long jobs run detached; monitor with background until-loops instead of repeated polling.

## 1. Environment notes (general)
- Kokkos CUDA build: NVIDIA GPU with FP64 (V100/A100/H100 class); `$GPU_ARCH` must match the device.
- `ncu` hardware counters need admin (`ERR_NVGPUCTRPERM` otherwise; driver option
  `NVreg_RestrictProfilingToAdminUsers=0`). Without them: time from history `Time(sec)` + size/sweep slopes, and
  `cuobjdump --dump-resource-usage <SU2_CFD>` for registers/stack/spills.
- VTK's python reader may fail on SU2's raw-appended `.vtu`; use the numpy parsers in the tools listed in §9.
- Example reference machine (used for the numbers in §7): 10-core i9-9900X + Tesla V100S 32 GB, CUDA 12.9,
  gcc-toolset-12, Open MPI 4.1.5.

## 2. Builds
Standard set (all via `bash TestCases/kokkos_nemo/refine_manual.sh build`, set `OUT=` to keep logs separate; it
reads `GXX`, `GCC`, `CUDA_HOME`, `MESH_DIR`, `RUN_DIR`, `JOBS` from the environment):
`build-kokkos-strict` (CPU bitwise reference), `build-kokkos-serial`, `build-kokkos-strict-mpi`, `build-kokkos-cuda`
(+ `-generic`, `-lb`, `-noexact` variants). Production CPU MPI for speed comparisons: `build-cpu-mpi`
(`TestCases/kokkos_nemo/bench/nemo_benchmark.sh setup`; run with `ENABLE_KOKKOS= NO`).
- **Manual ninja on a CUDA build needs the env** (else `nvcc fatal: Failed to preprocess host compiler properties`):
  `export PATH=$CUDA_HOME/bin:$(dirname $GXX):$PATH SU2_KOKKOS_HOST_COMPILER=$GXX SU2_KOKKOS_CUDA_ARCH=$GPU_ARCH
  NVCC_WRAPPER_DEFAULT_COMPILER=$GXX; ninja -C build-kokkos-cuda -j $(nproc)`
  (~3 min after a header change, ~30 s for one .cpp). A header change requires rebuilding every build before gates.
- Meson refuses Kokkos + SU2 OpenMP together (`-Dwith-omp=true` needs `-Denable-kokkos=false`).
- Do not rebuild while a benchmark is running (relinking SU2_CFD mid-scan mixes binaries).

## 3. Making code changes
- Code map: `Common/src/linear_algebra/CSysMatrixKokkos.cpp` (device ILU / LU-SGS / Jacobi / Linelet / SpMV, env
  switches near each feature), `Common/src/linear_algebra/CSysSolve.cpp` (device-resident FGMRES/BCGSTAB),
  NEMO device stages: see `KOKKOS_REFINEMENT_AUDIT.md`, `KOKKOS_PROGRESS.md`, `REVIEW_NOTES.md`.
- **nvcc: no `KOKKOS_LAMBDA` inside private member functions** — put kernels in free (anonymous-namespace) template
  functions and call them from the member (pattern: `ILUHybridSweeps`, `ILUJacobiKernels`).
- Block sizes: dispatch NB 5..13 at compile time (local arrays in registers); runtime-size arrays go to local memory.
- Free every new device buffer in `CSysMatrix.cpp` destructor (`GPUMemoryAllocation::gpu_free`).
- Edit remote files with python exact-replace (assert count == 1); shell quoting through `ssh '...'` breaks easily —
  write patch scripts to a file, `scp`, run.

## 4. Verification gates (must pass before any commit)
- Strict CPU (bitwise): `OUT=<logs> bash TestCases/kokkos_nemo/refine_manual.sh gate` → every GATE line `0 FAIL`,
  PASS = cases + 1 (OVERALL). 18 gates, ~50 min.
- GPU exact path vs CPU + noise floor: `TestCases/kokkos_nemo/g7_all.sh` (see its header for env).
- Script catalogue and debug env vars: `TestCases/kokkos_nemo/README.md`.
- Approximate (opt-in) GPU features: compare to the exact path on converged runs — full restart fields, surface
  heat flux/pressure, convergence history, true linear residual (`SU2_LINSOL_TRUE_RESIDUAL=1`), mass balance
  (`MARKER_ANALYZE`), time to convergence. Driver + comparer: `scripts/verify_jacobi.sh`, `scripts/compare_jacobi.py`.

## 5. Running
- **CPU NEMO = pure MPI**: `OMP_NUM_THREADS=1 mpirun -np $NP --bind-to core --map-by core SU2_CFD run.cfg` with
  `$NP` = physical cores (Open MPI refuses more ranks than cores without `--use-hwthread-cpus`). **NEMO hangs with OpenMP threads** (shared gas model not
  thread-safe) — do not use hybrid MPI+OpenMP for NEMO. Open MPI 4.1 `--map-by ppr:N:socket` (not `package`).
- **GPU**: `ENABLE_KOKKOS= YES`, pin the host process to a free core (`taskset -c <core>`), nothing else on the machine
  for timings. Startup lines `[KOKKOS_NEMO] stage ...: device` confirm device stages (no host fallback).
- Launch long jobs detached: `setsid nohup bash script.sh > ~/x.out 2>&1 < /dev/null &`; monitor with a background
  until-loop, not repeated polling.
- **Killing jobs**: never `pkill -f "<pattern>"` with a pattern that appears in your own ssh command line (it kills
  the ssh session, exit 255). Use `pgrep -x SU2_CFD`, `pgrep -x mpirun`, or the script's exact name.

## 6. Case setup recipes (what worked)
- **Speed-up tests**: fixed work per iteration — `CFL_ADAPT= NO`, fixed `CFL_NUMBER`, `LINEAR_SOLVER_ITER= 10`,
  `LINEAR_SOLVER_ERROR= 1E-14` (always 10 its), `MGLEVEL= 0`; report mean s/iter over iterations 10..N-1. Start with
  an easily converging/validated case; hard cases later. Expect ~20-30 % run-to-run noise on the V100: repeat.
- **Outputs**: `TABULAR_FORMAT= CSV`, `CONV_FILENAME= history`; screen/history add `AVG_CFL, MIN_CFL, LINSOL_ITER,
  LINSOL_RESIDUAL` (the two `Time(sec)` columns of WALL_TIME are NOT the CFL); numbered VTK per write:
  `WRT_VOLUME_OVERWRITE= NO`, `WRT_SURFACE_OVERWRITE= NO`; residual fields: `VOLUME_OUTPUT += RESIDUAL`.
- **Full multigrid start** (`MGCYCLE= FULLMG_CYCLE`): fine-grid rms is `-inf` during the coarse phase → set
  `CONV_STARTITER` beyond it (e.g. 1000-2000) or the run "converges" at iteration 10.
- **Blunt body / bow shock** (cylinder, `TestCases/kokkos_nemo/bench/`): outlet must sit in supersonic flow —
  extend the arc ±20° past the shoulders (`scripts/make_cylinder_mesh_ext.py ... ext_deg=20`); first wall cell not
  thinner than needed (beta 2.5 → 27 µm at R=0.05 m); lateral domain ≥ 8R at Mach 3; Mach 3 standoff ≈ 0.65R.
- **Impulsive start**: first order (`MUSCL_FLOW= NO`), FGMRES (`LINEAR_SOLVER_ITER= 40`,
  `LINEAR_SOLVER_RESTART_FREQUENCY= 40`), CFL cap ~25 (`CFL_ADAPT_PARAM= ( 0.5, 1.05, 1.0, 25.0 )`); BCGSTAB+ILU(0)
  fails above CFL ~25 (CFL collapses to 1). Then restart second order with `SLOPE_LIMITER_FLOW= VENKATAKRISHNAN_WANG`
  (classic Venkat eps = (K·L)^3 is negligible against dimensional NEMO variables) and `LIMITER_ITER` to freeze it.
- A stall at rms ≈ -5 with CFL halving: locate the residual (`VOLUME_OUTPUT` RESIDUAL + `scripts/resid_locate.py`).
  Mach 3 cylinder: 94-99 % at the moving bow shock (not outlet/wall) → shock still travelling; use gentler CFL
  decrease (factor 0.9) and AUSM (less carbuncle-prone than Roe).

## 7. GPU performance knowledge
- Exact ILU(0) on GPU is launch/level-bound (851-1501 levels on structured cylinder meshes, ~89 % of iteration time):
  GPU exact ILU was 0.75x (0.15M) / 1.2x (0.5M) vs 10-core CPU.
- `SU2_KOKKOS_ILU_APPLY=jacobi` (opt-in, approximate, same ILU factors): `SU2_KOKKOS_ILU_SWEEPS=n|auto`,
  `SU2_KOKKOS_ILU_JAC_KERNEL=team` (default), `_ROWS=2`, `_VEC=16`. 1 sweep: 3.3x (0.15M) / 4.5x (0.5M) vs CPU.
  Other ILU switches: `SU2_KOKKOS_ILU_APPLY=persistent|hybrid`, `SU2_KOKKOS_ILU_WIDE=auto|<rows>`.
- Multigrid on GPU costs 2-3x (host transfers every iteration: `[KOKKOS_NEMO_PERF] MG fine-level host transfers`).
- Meshes < ~0.2M points are launch-bound on the V100; use ≥ 0.5M for GPU speed claims.
- More switches (SpMV row/overlap, Krylov fusion, 32-bit indices, specialisation): `KOKKOS_REFINEMENT_AUDIT.md`.
- **Thermal throttling (check before trusting GPU timings).** A passively cooled V100S in a workstation can reach
  80+ C within ~100 iterations and clock down (throttle reason 0x20 = SW thermal slowdown): Jacobi-ILU runs got 40 %
  slower (0.47 -> 0.65 s/it at 0.5M). Log `nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,
  clocks_throttle_reasons.active --format=csv -lms 1000` during benchmarks; report cool ("burst", start < 60 C) and
  hot ("sustained") numbers; never mix rounds taken after a hot large-mesh run with cool ones.
- Perf options (wip/jacobi-ilu-perf branch, opt-in): `SU2_KOKKOS_ILU_REUSE=N` refactorize every N-th build (N=5 best:
  -20 % s/it, converged results unchanged), `SU2_KOKKOS_ILU_JAC_FP32=1` (no gain on V100, keep off); 32-bit columns
  in the Jacobi kernels are automatic (`SU2_KOKKOS_INDEX32=0` disables).

## 8. Error catalogue (symptom → cause → fix)
| Symptom | Cause | Fix |
|---|---|---|
| `nvcc fatal: Failed to preprocess host compiler properties` | build env missing | export the env in §2 |
| meson `Assert failed: ... Kokkos backend owns node-level parallelism` | Kokkos + `with-omp` | `-Denable-kokkos=false` for an OpenMP build |
| mpirun `not enough slots` | more ranks than physical cores | `-np <physical cores>` (or `--use-hwthread-cpus`) |
| mpirun `unrecognized ... ppr ... package` | Open MPI 4.1 keyword | use `socket` |
| NEMO run with OpenMP threads never finishes iteration 1 | NEMO gas model not thread-safe | pure MPI |
| run ends at iteration 10 "All convergence criteria satisfied" with FMG | `-inf` coarse-phase residual | raise `CONV_STARTITER` |
| `Warning ... points that are not physical` (T at 50 K / 8e4 K clip) | outlet at shoulder / tiny wall cells / impulsive start | §6 blunt-body + impulsive-start recipes |
| residual flat, CFL 25→1 sawtooth, LinSol iters at cap | linear solver can't keep up | FGMRES 40/40, CFL cap 25 |
| ssh exits 255 after pkill | pattern matched own ssh command | §5 killing jobs |
| `gpu_resource_report.sh` writes empty files | f-string backslash on python < 3.12 | fixed (script-fixes.patch); errors now in resources-*.log |
| `ncu rc=1` but SUMMARY says rc=0 | rc not propagated | fixed; ncu needs admin counters anyway |
| no `history.csv` | case uses `TABULAR_FORMAT= TECPLOT`, `CONV_FILENAME= convergence` | override both |
| VTK python reader "not well-formed" on SU2 .vtu | raw appended data | `scripts/vtu_diag.py` parser |

## 9. Analysis tools (currently `validation_logs/2026-12-01_jacobi-ilu/scripts/`; paths inside default to the
reference machine — override via the variables at the top of each script)
`vtu_diag.py` (field extremes + locations), `resid_locate.py` (residual share by region), `compare_jacobi.py`
(variant vs reference: fields, surface, history, true linres, mass balance, time), `jac_bench.sh` /
`speedup_clean.sh` (timing), `verify_jacobi.sh` (converged verification), `su2_mmg_adapt.py` (Hessian-metric MMG
adaptation, numpy only), `make_cylinder_mesh_ext.py` (cylinder mesh with arc extension).

## 10. Current work
See the newest `validation_logs/*/PROGRESS.md`; site-specific status and rules may also be in `CLAUDE.local.md`.
