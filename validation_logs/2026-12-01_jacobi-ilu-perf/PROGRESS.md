# Jacobi-ILU performance work — progress log (resume point)

Workspace: `~/software/AgenticTest/SU2-perf` (separate copy of the repo so the review pipeline in
`~/software/AgenticTest/SU2` keeps its reviewed code/binaries; g7_all.sh rebuilds from the main tree).
Branch `wip/jacobi-ilu-perf` (from wip/jacobi-ilu e707180cf1). Build: `build-perf-cuda` via `~/perf_build.sh`
(cores 0-7,10-17, nice 19). Owner goal (overnight 2026-12-01): up to 5x vs 10-core CPU, verified.

## Opt-in additions (defaults unchanged)
- `SU2_KOKKOS_ILU_REUSE=N` — refactorize the ILU only every N-th build (older-Jacobian preconditioner).
- `SU2_KOKKOS_ILU_JAC_FP32=1` — Jacobi apply reads an FP32 copy of the factors (FP64 arithmetic).
- Jacobi kernels use 32-bit column indices when `SU2_KOKKOS_INDEX32` allows (default on; bitwise identical).

## Findings
- Smoke (0.15M, GPU shared): idx32 == idx64 bitwise; FP32 linres == FP64 (1e-8.66); reuse 3 -> linres 1e-8.22.
- Time split, 0.5M jac1 (0.473 s/it): ILU device build ~0.116 s (25 %), Jacobi apply ~0.05-0.1 s, rest ~0.25 s.

## Next
1. Clean GPU window (after review pipeline bench5): screening, 0.5M, 1 rep: exact, j1, j2, j1/j2 + fp32, + reuse 2/3/5.
2. Final: 5 interleaved reps, 0.5M / 1M / 2M (meshes in kk/refine_large/meshes), incl. CPU np10 (`perf_bench.sh`).
3. Converged verification of the best combo (verify_jacobi.sh variant) — speed-up only counts if PASS.

## Converged verification of the perf options (super_cat, Mach 5 AIR-5, to rms -8) -- VERIFY_PERF_super_cat.txt: PASS
Reference = exact ILU run of the main pipeline (979 s). Runs overlapped the CPU gate stage -> wall times are upper bounds.
| variant | iters | wall | vs exact GPU | fields | forces |
|---|---|---|---|---|---|
| jac1 (idx32) | 4171 | 216 s | 4.54x | 1.4e-8 | <=1.4e-9 |
| jac1 + REUSE=3 | 4171 | 159 s | 6.18x | 7.6e-9 | <=2e-9 |
| jac1 + FP32 + REUSE=3 | 4171 | 158 s | 6.21x | 7.6e-9 | <=2e-9 |
| jac1 + REUSE=5 | 4171 | 147 s | 6.68x | 8.3e-9 | <=2e-9 |
Same nonlinear iteration count in every case; true linear residual <= 1e-6 after every solve.
Screen at 0.5M (screen_contaminated_by_cpu_gates/): only g_exact 1.761, g_exact_r3 1.684 (skipped builds 1.646 vs 1.760:
build = 0.114 s/it) and g_j1 0.467 s/it are clean. Expected jac1+REUSE=5: ~0.467 - 0.8*0.114 = 0.376 s/it -> ~5.9x vs CPU np10 (2.21).

## Clean screen 0.5M (screen/SUMMARY.txt, 2026-12-01 ~14:10, GPU+CPU otherwise idle), s/iter, CPU np10 = 2.2125 (bench5)
g_j1 0.462 (4.79x vs CPU) | g_j1_r3 0.388 (5.70x) | g_j1_r5 0.374 (5.92x) | g_j1_f32_r5 0.374 (5.92x) | g_j1_r10 0.441
Per-iteration: refactorize iterations 0.46 s, reuse iterations 0.352 s -> ILU build 0.11 s; the rest (0.35 s) is
residual/Jacobian assembly + Krylov SpMV/dots, i.e. the next target. FP32 factor copy: no gain (apply is not the limit
after 1 sweep) -> keep off. REUSE=10 slower than 5 (to check; linres -8.64 vs -9.67).
Recommended opt-in setting: SU2_KOKKOS_ILU_APPLY=jacobi SU2_KOKKOS_ILU_SWEEPS=1 SU2_KOKKOS_ILU_REUSE=5 (verified PASS on super_cat).

## IMPORTANT: Rocky V100S thermal throttling (found 2026-12-01 17:30) -- explains the noisy benchmark rounds
- Under sustained load the GPU reaches 80-81 C (max operating 83 C) within ~100 iterations and reports SW Thermal
  Slowdown (clocks_throttle_reasons 0x20); SM clock drops from 1597 MHz to 700-1250 MHz (thermal/tel_*.txt).
- Effect, 0.5M jac1 (400 its): 0.468 s/it for its 0-49 (cool) -> ~0.65 s/it from it 150 on (+40%). jac1+REUSE=5: ~0.58
  sustained. Every interleaved benchmark shows it: round 1 clean, later rounds (after a hot 2M run) slow.
- Exact GPU and CPU numbers were stable (exact GPU has lower power density: level-bound, idle SMs).
- Not a code issue; needs better airflow / lower power limit (admin, owner decision). Benchmark rule: report cool
  ("burst") and hot ("sustained") numbers; wait for temperature < 60 C before burst runs.
### Speed-up vs CPU 10 MPI ranks (c_np10: 0.5M 2.212, 1M 4.374, 2M 8.802 s/it, CV <= 0.4 %)
| mesh | jac1 cool | jac1 hot | jac1+REUSE=5 cool | jac1+REUSE=5 hot | exact GPU |
|---|---|---|---|---|---|
| 0.5M | 0.462 -> 4.79x | 0.64 -> 3.4x | 0.373 -> 5.93x | 0.56-0.58 -> 3.9x | 1.760 -> 1.26x |
| 1M   | 0.927 -> 4.72x | 1.20 -> 3.6x | (not measured cool) | 1.12 -> 3.9x | 2.341 -> 1.87x |
| 2M   | (hot only)     | 2.40 -> 3.7x | (hot only) | 2.29 -> 3.8x | 3.630 -> 2.42x |
Cool 0.5M numbers reproduced 3 times (screen, clock test, rounds 1). Time-to-converge (super_cat, long runs, hence
hot): jac1+REUSE=5 6.68x vs exact GPU.

## 2026-12-01 evening: next speed-up (warp SpMV, register gradient/limiter, Krylov profiler)
- SU2_KOKKOS_KRYLOV_PROFILE=1 (opt-in, fences): per-phase FGMRES timing. At 0.5M: SpMV was 13.6 ms/call (team kernel,
  ~120 GB/s), ILU-Jacobi apply 3.0, CGS2 1.4 ms per Krylov iteration.
- SU2_KOKKOS_SPMV=warp (opt-in): 32 lanes per block row over the contiguous NV*NV block entries, deterministic scratch
  reduction: 2.1 ms/call (~760 GB/s). Same final state as team SpMV (10 digits); converged super_cat PASS, 92 s vs
  exact 979 s (10.6x).
- Gradient (WLSQ) + Venkatakrishnan limiter kernels (DEFAULT path): registers instead of global read-modify-write,
  variable loop outside the neighbour loop (same op sequence per accumulator). Gradient 18.1 -> 5.9 ms, limiter
  26.5 -> 6.3 ms. Strict CPU gate (gate_glim/SUMMARY.txt): 15/15 stages PASS bitwise (np2 not run: no strict-mpi build here).
- 0.5M cool s/iter: 0.371 (jac1+r5) -> 0.255 (+warp) -> 0.211 (+grad/lim) = 10.5x vs CPU np10.
- Breakdown now: upwind+viscous 75 ms (161-255 regs, 4.4-7.7 KB stack/thread), linear 67 (near bandwidth),
  ILU build 23 (amortised), SetPrimVar+gradient 27 (computed twice/iteration), other 19.
- Plan agreed with external review (Stages 0-4): 0 verification debt (base-build G7 for invwedge_mg/dyn/lax, np2,
  converged + sustained); 1 cheap tests (FP32 factors, reuse 10, LINELET, edge color); 2 cached preprocessing,
  Eisenstat-Walker tolerance (choice 2, gamma 0.9, alpha 1.5, [1e-6, 1e-1], ratio from per-equation RMS), adaptive
  reuse (+50% & >=2 its over 2 solves, failure, CFL +-30%, age 10); 3 cooperative assembly; 4 ParILU, GPU FGCRODR, MG.

## Stage 2a: adaptive linear tolerance SU2_LINSOL_TOL=ew (opt-in, EXPERIMENTAL, not verified)
- Eisenstat-Walker choice 2 (gamma 0.9, alpha 1.5, safeguard, bounds [LINEAR_SOLVER_ERROR, 0.1]), ratio = worst
  per-equation drop of the RHS (= nonlinear residual), floor equations ignored. Code: CSysSolve::Solve (+ PerVarSquaredNorms).
- Observed on super_cat (pseudo-transient, local time stepping): ratio ~1 every step -> tolerance pinned at 0.1 ->
  FGMRES ~1 iteration/solve (fixed: 9). rms Rho_0 -8 at 3512 its / 67 s (fixed: 4171 / 95 s).
- VERIFICATION ISSUE FOUND: super_cat is not converged at rms Rho_0 = -8 (stopping test on one equation; RhoE -1.8,
  RhoEve -6.0): the fixed run itself changes fields by 6.6e-2 between it 4171 and 8000 and forces drift 6e-4..3e-3 in
  the last 2000 its. EW vs fixed at it 8000: fields 1.8e-3, forces 6e-5..4e-4 -> smaller than the reference drift,
  i.e. not distinguishable on this case. Earlier PASS results (Jacobi vs exact) remain valid as identical-iterate
  comparisons. Methods that change the iteration path (EW, adaptive reuse, ParILU) need a deeply convergent case
  (all equations) for verification -> next: pick/build one (e.g. super_cat with CONV on all equations, or a
  frozen/simpler NEMO case that converges to machine level).
- EW as such is a poor controller for pseudo-transient continuation (it degenerates to a constant loose tolerance);
  next variant: tolerance tied to the CFL / residual-drop history (SER-like), per external review.
