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
- **Several source trees side by side** (git worktrees of one repo): feature branch, perf branch, and an *unchanged
  base* tree at the origin commit for "is this failure pre-existing?" checks. Setting up a new worktree:
  submodules come up empty → `rsync -a <main tree>/externals/ <new>/externals/` (and `subprojects/` if present);
  `./meson.py` then tries `git submodule update` and fails → `touch su2preconfig.timestamp` and call
  `python3 externals/meson/meson.py setup ...` directly. Copy the exact `Build Options:` line from an existing
  build's `meson-logs/meson-log.txt` so both trees build identically. Script: `scripts/base_build.sh`.
- Build at low priority if other work runs: `nice -n 19 taskset -c 0-7,10-17 ninja -j12` (keeps one core pair
  free for the GPU host process). Script: `scripts/perf_build.sh`.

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
- **A GPU gate (G7 / noise floor) fails — classify it before touching code:**
  1. Read *which part* failed: `check_noisefloor.sh` prints `field ... (ratio r, K 10); history a vs b`. Field
     ratio ≤ 10 but history FAIL → look at the worst history entry (row, column). Log10 residuals at round-off
     level (< 1e-12, e.g. rms[RhoV] at iteration 0 of a flow aligned with x) wobble by 0.01-0.1 between summation
     orders; the history is clamped at `HIST_FLOOR` (default -12) for this reason (2026-12-01, invwedge_lax).
  2. Re-run the same gate on the unchanged base tree (§2) with identical build options, twice
     (`scripts/g7_repro.sh`). Fails on base too → pre-existing, not your change.
  3. Passes on base, fails on yours → first check run-to-run determinism: 5 identical GPU runs, compare restarts
     (`scripts/det_dyn.sh`). **The default GPU edge loop (`SU2_KOKKOS_NEMO_EDGE=atomic`) is not deterministic**:
     atomic adds sum fluxes in a varying order, so identical invwedge_dyn runs differ by up to 1e-7 of range and the
     noise-floor ratio jumps between ~1-5 (PASS) and ~40 (FAIL) at random, on any tree (found 2026-12-01; it was
     first misattributed to the hybrid-ILU `wide` auto-tune — pinning `SU2_KOKKOS_ILU_WIDE` changed nothing).
     `SU2_KOKKOS_NEMO_EDGE=color` is bitwise reproducible (0.0 between runs) but its upwind kernel is ~2.2x slower,
     so keep atomic for speed and run accuracy gates with `color` (or repeat atomic gates and judge the spread).
  - invwedge_mg is a smoke test only: even CPU strict-vs-prod differs by 1.0 of range at ITER 11/100.
  4. Only then diff the `[KOKKOS]` startup lines of the two trees for other differences (timings stripped).
- **Methods that change the iteration path** (adaptive linear tolerance, ILU reuse, approximate factorisation)
  cannot be verified with identical-iterate comparisons; they need a case that converges *deeply in every
  equation* (all rms residuals ≥ 6 orders down, forces flat). super_cat at rms[Rho_0] = -8 is NOT such a case:
  energy residuals stay at -1.8/-6 and the exact run's own fields still drift 6.6e-2 of range between iteration
  4171 and 8000 — larger than the variant-vs-exact difference. Always measure the reference's own drift
  (window means, peak-to-peak) before judging a variant.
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
  in the Jacobi kernels are automatic (`SU2_KOKKOS_INDEX32=0` disables). `SU2_KOKKOS_SPMV=warp` (one 32-lane group
  per 9x9 block row, `SU2_KOKKOS_SPMV_ROWS=4` rows per team; -30 % s/it; not bitwise vs team/row, deterministic).
  Gradient/limiter kernels accumulate in registers (default path, bitwise identical under strict IEEE).
  `SU2_KOKKOS_KRYLOV_PROFILE=1` prints per-Krylov-iteration precond/SpMV/ortho ms (adds fences; diagnosis only).
  `SU2_LINSOL_TOL=ew` (Eisenstat-Walker): experimental — under pseudo-transient continuation the residual ratio
  stays ~1, so the tolerance pins at its 0.1 cap; not verified (see §4 deep-convergence rule).
- Speed-up ladder, 0.5M AIR-5 cylinder, cool GPU, vs 10-core CPU MPI 2.21 s/it: exact GPU 1.76 (1.3x) → Jacobi 1
  sweep 0.46 (4.8x) → + reuse 5 0.371 (6.0x) → + warp SpMV 0.255 (8.7x) → + register gradient/limiter 0.211
  (10.5x). Sustained (hot) numbers are 30-40 % worse. Breakdown at 0.211 s: upwind+viscous 75 ms, linear solve
  67 ms (per Krylov it: SpMV 2.1, precond 3.0, ortho 1.4 ms — near bandwidth), ILU build 23 ms (amortised),
  SetPrimVar+gradient 27 ms (computed twice per iteration: CMultiGridIntegration re-runs Preprocessing for
  output), other 19 ms. Upwind kernels use 161-255 registers + 4-8 KB stack (`cuobjdump --dump-resource-usage`):
  assembly is the next big target.
- Timing method: `scripts/slope.sh` (s/it at LINEAR_SOLVER_ITER = 2/10/20 separates linear from nonlinear cost),
  `scripts/perf_bench.sh` (`TMAX=55` waits for a cool GPU before each run). Never time while CPU gates or builds
  run on the same machine (they share cores 0-19 with the GPU host process; a whole screen was contaminated once).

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
| new worktree: meson `git submodule update` fails / empty externals | worktree has no submodule checkout | §2 base-tree recipe |
| python patch anchor found twice in `CSysSolve.cpp` | `Solve()` and `Solve_b()` share code | anchor on a unique comment nearby, or replace only the first occurrence on purpose |
| GPU G7 history FAIL with field ratio < 1 | round-off-level log10 residual entry | `HIST_FLOOR` (§4) |
| GPU G7 field ratio FAILs at random (~40 vs ~1-5), history identical | atomic edge scatter order | gate with `SU2_KOKKOS_NEMO_EDGE=color` (§4) |
| GPU benchmark 30-40 % slower than yesterday | thermal throttling (0x20) | §7 cool/hot rule, `TMAX` |
| benchmark numbers noisy / jump mid-scan | binary relinked or CPU jobs on same cores | §2 / §7 |
| `compare_jacobi.py` KeyError 'Pressure' / empty surface CSV | NEMO restart has no Pressure; axi surface empty | fixed (density-sum shock detector, skip empty surface) |

- Wall HF still drifting at rms[Rho_0] = -8 (3-22% on fine meshes) -> iterative, not mesh, error. Converge to ~-10/-11
  (restart from restart_flow.dat) before comparing HF; CD / stand-off are fine at -8. (2026-12-02, deep_conv/)
- Inviscid NEMO (MARKER_EULER walls: invwedge, biconic) linear solve fails at CFL >= 5 (lin res ~1) -> residual flat or
  diverging; SU2-base host AND kokkos same -> pre-existing. Use fixed CFL 3 (wedge OK; biconic still diverges).
- invwedge_*.cfg strips: never sed-delete /^CONV_/ (kills CONV_NUM_METHOD_FLOW -> "missing CONV_NUM_METHOD_FLOW").
- MMG whole-domain adaptation (su2_mmg_adapt_any.py) diverges if --hmin is far below the input spacing (1e-5 -> 15-40 um
  edges, min angle 0.2-0.6 deg). Use hmin ~ input spacing / 20 (wedge 2e-4), aniso cap 5, --norm-p 1. Reject < ~2 deg.
- Second order (MSW + Venkat-Wang 0.05) on the cylinder diverges at it 2000-5000 from a wall hot spot on the shoulder
  (86-110 deg, T_ve first). Not WLS (Green-Gauss worse), not limiter strength (0.5 worse). LIMITER_ITER= 2000 converges
  (2810 it, 227 s) but 1000 / 3000 diverge and the converged answer depends on the freeze point -> workaround only.

## 9. Analysis tools (currently `validation_logs/2026-12-01_jacobi-ilu/scripts/`; paths inside default to the
reference machine — override via the variables at the top of each script)
`vtu_diag.py` (field extremes + locations), `resid_locate.py` (residual share by region), `compare_jacobi.py`
(variant vs reference: fields, surface, history, true linres, mass balance, time), `jac_bench.sh` /
`speedup_clean.sh` (timing), `verify_jacobi.sh` (converged verification), `su2_mmg_adapt.py` (Hessian-metric MMG
adaptation, numpy only), `make_cylinder_mesh_ext.py` (cylinder mesh with arc extension).
Perf branch adds (`validation_logs/2026-12-01_jacobi-ilu-perf/scripts/`): `slope.sh`, `perf_bench.sh` (TMAX cool
start), `perf_build.sh`, `base_build.sh` (unchanged base tree), `g7_repro.sh` (G7 cases on base vs branch, N rounds),
`nf_wide.sh` (noise floor with the hybrid threshold pinned). `verify_jacobi.sh` env: `GPU`, `VARIANTS="name|ENV,ENV
..."`, `ONLY`, `NOWAIT=1`, `VITER`, `VMINVAL`. `compare_jacobi.py --ref <variant> --window 2000`: species are
normalised by the mixture-density range, forces compared as window means with the reference's peak-to-peak shown,
non-converged references are judged on final rms (±0.25 decades) and snapshots become info-only.

## 10. Quick start for a new session (no prior context)
1. `cat CLAUDE.local.md` (machine, paths, owner rules) and the newest `validation_logs/*/PROGRESS.md` (§11).
2. Check the machine is free: `pgrep -x SU2_CFD; pgrep -f refine_manual.sh; nvidia-smi` (temperature, processes);
   site rules (agent loop / ollama stopped) are in `CLAUDE.local.md`.
3. `git -C <tree> status; git log --oneline -5` for each tree listed in PROGRESS.md; rebuild a tree only if its
   sources are newer than its `SU2_CFD` (§2 env for manual ninja).
4. Resume the first unchecked item of PROGRESS.md; launch detached (§5), watch with one background until-loop,
   write results + the command used into PROGRESS.md before reporting.
5. Before any commit: strict gates (§4) for default-path changes; converged comparison for opt-in approximations.

## 11. Current work
See the newest `validation_logs/*/PROGRESS.md`; site-specific status and rules may also be in `CLAUDE.local.md`.
