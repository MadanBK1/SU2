# GPU Jacobi-ILU work — progress log (resume point)

Repo: `~/software/AgenticTest/SU2` on Rocky (`ssh rocky`), branch `su2kokkos_qwenlocal_agent`, HEAD e17aeaa506.
Qwen loop stopped (`~/software/AgenticTest/STOP_AGENT` exists), ollama stopped — keep both stopped for GPU timing.
This folder: `validation_logs/2026-12-01_jacobi-ilu/` (logs, patches, scripts). Last update: 2026-12-01 08:40 EST.

## Status: code written + benchmarked, verification RUNNING
Code is committed on branch **`wip/jacobi-ilu`** (pushed to the fork, owner-approved) — NOT merged into `su2kokkos_qwenlocal_agent`.
Merge only after the gates + converged verification pass and the owner has reviewed (see CLAUDE.local.md).
Runbook for any session: `CLAUDE.md` (public) + `CLAUDE.local.md` (site, git-ignored; template `.example`).

Uncommitted code (also saved as `jacobi-ilu-code.patch`, apply with `git apply`):
- `Common/include/linear_algebra/CSysMatrix.hpp` — scratch buffer, adaptive state, `KokkosILUApplyJacobi`, `KokkosILUJacobiFeedback`
- `Common/src/linear_algebra/CSysMatrix.cpp` — free scratch buffer
- `Common/src/linear_algebra/CSysMatrixKokkos.cpp` — Jacobi ILU kernels (row / rowt / team), dispatch, adaptive sweeps
- `Common/src/linear_algebra/CSysSolve.cpp` — `SU2_LINSOL_TRUE_RESIDUAL=1` diagnostic in device FGMRES; feedback hook
Separate, older script fixes (also uncommitted): `script-fixes.patch` (gpu_resource_report.sh py3.9 fix, rc propagation).

## Feature (all opt-in; exact ILU stays default; CPU paths unchanged)
- `SU2_KOKKOS_ILU_APPLY=jacobi` — ILU(0) triangular solves replaced by Jacobi sweeps on the SAME factors (approximate).
- `SU2_KOKKOS_ILU_SWEEPS=<n>` (default 3) or `auto` (+ `_MIN` 1, `_MAX` 8): double sweeps when Krylov misses tol,
  -1 after 5 easy solves, exact ILU fallback after 3 failures at max.
- `SU2_KOKKOS_ILU_JAC_KERNEL=row|rowt|team` (default team), `SU2_KOKKOS_ILU_JAC_ROWS` (2), `SU2_KOKKOS_ILU_JAC_VEC` (16).
- Launches per apply: 2*S (fused init, no copy, no fence). Persistent scratch buffer (3 x nPD x nVar).

## Results so far (V100S, idle machine, fixed CFL 5, FGMRES exactly 10 its, frozen AIR-5 Mach 3 cylinder)
CPU = 10 MPI ranks (i9-9900X, build-cpu-mpi). GPU = build-kokkos-cuda.
| mesh | CPU s/it | GPU exact ILU | GPU Jacobi 1 sweep | 2 sweeps | 3 sweeps |
|---|---|---|---|---|---|
| 0.15M | 0.654 | 0.869 | 0.200 (3.3x CPU) | 0.223 | 0.223 |
| 0.5M  | 2.151 | 1.757 | 0.473 (4.5x CPU) | 0.576 | 0.684 |
Kernel screening (0.5M, 3 sweeps): row 1.199, rowt 0.786, team 2x16 0.520 (best), team 8-lane 0.72-0.74 s/it.
Registers: row 54-56 + 160 B stack; rowt 72; team 56-66, 0 stack, no spills. ncu/nsys unusable on Rocky
(RmProfilingAdminOnly=1; nsys segfaults at exit, no kernel data) -> bandwidth from sweep slopes ~190-380 GB/s (17-33%).
Same nonlinear rms in all variants at 100 iters; linear residual 1 sweep 1e-10 (0.5M) / 1e-6.5 (0.15M).
Run-to-run noise ~20-30% (screening 0.520 vs scan 0.684 for the same config).

## External review (2026-12-01, 10 points) — triage, owner asked: only important changes
| # | point | decision |
|---|---|---|
| 1 | adaptive max >= min when MAX unset | FIXED (default max = max(8, min); explicit max < min -> error) |
| 2 | validate env vars + team/vector launch config | FIXED for the new switches (strict integer parse, ranges, power-of-2 vector <= backend max, rows*vec <= 1024); tested: invalid values give clear errors |
| 3 | temporary exact fallback with recovery | deferred: permanent fallback goes to exact ILU (always correct, only slower) |
| 4 | adapt on the true residual | deferred: FGMRES (flexible) estimate equals the true residual; documented by LINSOL_TRUE in the verification |
| 5 | retry / nonlinear step rejection | deferred: SU2 CFL adaptation already reacts to failed linear solves |
| 6 | compare by PointID, coordinate check, pass/fail tolerances | DONE (compare_jacobi.py rewritten; adds forces CD/CL, heat flux, shock position, mass imbalance vs reference) |
| 7 | strict CPU + exact GPU gates | DONE: CPU strict 19/19 PASS; GPU G7 see below |
| 8 | converged hypersonic validation (wall p, heat flux, mass, forces, shock) | DONE: PASS (see below, VERIFY_JACOBI.txt) |
| 9 | >= 5 benchmark repeats, median + variability | DONE (bench5/BENCH5.txt) |
| 10 | 32-bit indices in Jacobi kernels | deferred (possible extra speed, not needed for correctness) |
Later (after review): adaptive linear tolerances; selective Jacobian/ILU factorisation reuse.

## Pipeline (detached, resumable): `~/software/AgenticTest/kk/refine_large/pipeline_review.sh`
Steps: build -> verify (+ compare, VERIFY_JACOBI.txt) -> bench5 (bench5/BENCH5.txt) -> gates_cpu (SUMMARY.txt) ->
gates_gpu (G7/). Progress: `PIPELINE.txt` in this folder; done markers in `.pipeline_done/` (rerun skips done steps).
Reference for verification/benchmarks is now the DEFAULT exact path = hybrid ILU (origin commit dccf6e61fe).

## Verification (in progress)
- [x] All builds rebuilt with the change (refine_manual.sh build, OUT=this folder): 7/7 rc=0.
- [ ] GPU, to rms[Rho_0] 1e-8 (1e-10 NOT reachable: super_cat exact plateaus at -8.18 after iter 6000,
      kept as kk/refine_large/verify_jacobi/super_cat/exact_to1e-10_plateau): super_cat + axi_visccone x {exact, jac2, jacauto},
      FGMRES(10,1e-6), true residual + MARKER_ANALYZE mass flow.
      Runs in `~/software/AgenticTest/kk/refine_large/verify_jacobi/<case>/<variant>/`; queue = `verify_jacobi.sh`
      (ONLY="super_cat:jac2 super_cat:jacauto axi_visccone:exact axi_visccone:jac2 axi_visccone:jacauto").
      Compare: `python3 compare_jacobi.py verify_jacobi` (fields, surface, history, true linres, mass imbalance, time).
- [ ] Strict CPU gates: `OUT=<this folder> bash TestCases/kokkos_nemo/refine_manual.sh gate` (expect 18/18, 0 FAIL).
- [ ] Exact-ILU GPU gates: `OUT=... bash TestCases/kokkos_nemo/g7_all.sh` (default exact path).
- [ ] Show user: full diff, profiling table, verification table. ONLY THEN commit + push (user's explicit rule).

## How to resume
1. `ssh rocky 'pgrep -af "SU2_CFD|verify_jacobi|refine_manual"'` — is anything still running?
2. `cat ~/software/AgenticTest/kk/refine_large/verify_jacobi/summary.txt` and run compare_jacobi.py.
3. Continue the unchecked items above. Build env for CUDA: see refine_manual.sh lines 20-24 (gcc-toolset-12, cuda-12.9).
4. Pushing from Rocky needs SSH: `git push git@github.com:MadanBK1/SU2.git HEAD:su2kokkos_qwenlocal_agent`.

## Side findings (same session)
- NEMO hangs with OpenMP threads (8x2 hybrid); CPU NEMO = pure MPI, 10 ranks (10 physical cores).
- Mach 3 cylinder "stall" = bow shock still moving (residual 94-99% at the shock, 0% outlet) + CFL halving;
  next: first-order AUSM with gentler CFL controller. MMG 5.8.0 installed at ~/software/mmg/bin/mmg2d_O3;
  adaptation script scripts/su2_mmg_adapt.py (converters tested, not yet run end-to-end).

## Converged verification result (2026-12-01 11:27, VERIFY_JACOBI.txt: OVERALL PASS)
Reference = default exact path (hybrid ILU). Same FGMRES(10, 1e-6), same CFL schedule; only the ILU apply differs.
| case | variant | iters | wall to target | speed-up | fields | forces CD/CL/HF | shock |
|---|---|---|---|---|---|---|---|
| super_cat (Mach 5 AIR-5, to rms -8) | jac2 | 4171 (ref 4171) | 204 s (ref 979 s) | 4.80x | 3.5e-8 | <1e-8 rel | 0 |
| super_cat | jacauto | 4171 | 233 s | 4.20x | 1.4e-8 | <1e-8 | 0 |
| axi_visccone (limit cycle at rms -6.6, also for exact; 20000 its) | jac2 | 20000 | 1087 s (ref 4768 s) | 4.39x | snapshot 1.8e-2 (info) | mean last 2000: <=5.7e-6 (ref p2p oscillation 2.4e-4) | snapshot 7.9e-3 H (info) |
| axi_visccone | jacauto | 20000 | 1201 s | 3.97x | snapshot 1.9e-2 (info) | <=8.6e-6 | 2.2e-3 H (info) |
True linear residual (recomputed b - A x after every solve): median 3e-7..8e-7, max 1e-6 = tolerance, in all runs.
Comparison fixes in compare_jacobi.py (found during this run): restart/surface files hold conservative variables only ->
shock detected on total density; species partial densities normalised by mixture-density range (trace species sit at
1e-21 floor values: range normalisation gave O(1) noise); axi has no surface points (no MARKER_PLOTTING) -> wall check
skipped there, wall quantities via integrated CD/CL/HF; non-converged reference -> forces compared as means over the
last 2000 iterations and field snapshots reported as information only. "massflow balance" is the Inlet/Exit
average-massflow consistency check vs the reference (the markers are not a closed pair, so it is not absolute conservation).
Data: verify/<case>/<variant>/ (cfg, histories every 20th iteration); full outputs on Rocky in kk/refine_large/verify_jacobi.

## Benchmark, 5 interleaved repeats (bench5/BENCH5.txt, 2026-12-01 12:09), s/iter median
```
mesh   variant      n   median      min      max     CV%   vs gpu_exact    vs cpu_np10
0.15M  cpu_np10     5   0.6647   0.6604   0.7016     2.3          1.31x          1.00x
0.15M  gpu_exact    5   0.8717   0.8695   0.8722     0.1          1.00x          0.76x
0.15M  gpu_jac1     5   0.1729   0.1729   0.2016     6.4          5.04x          3.84x
0.15M  gpu_jac2     5   0.1813   0.1811   0.2115     6.5          4.81x          3.67x
0.15M  gpu_jac3     5   0.1896   0.1895   0.2458    11.2          4.60x          3.51x
0.5M   cpu_np10     5   2.2125   2.2024   2.2159     0.2          0.80x          1.00x
0.5M   gpu_exact    5   1.7597   1.7593   1.7608     0.0          1.00x          1.26x
0.5M   gpu_jac1     5   0.4796   0.4784   0.5875     8.7          3.67x          4.61x
0.5M   gpu_jac2     5   0.6107   0.6092   0.6676     3.7          2.88x          3.62x
0.5M   gpu_jac3     5   0.7017   0.6897   0.7146     1.3          2.51x          3.15x
```
Best: jac1 = 4.61x vs CPU 10 ranks at 0.5M, 5.04x vs exact GPU at 0.15M. Higher CV% of jac variants = first-round warm-up outlier (max), min~median.

## Gates (pipeline finished 2026-12-01 14:02)
- CPU strict (SUMMARY.txt): 19/19 gate lines PASS, 0 FAIL (bitwise G1 default list + specialize/fuse/updmap/spmv/hybrid
  variants, precond-verify, ILU fill 1, FGMRES, np2 + overlap).
- GPU G7 (G7/G7_SUMMARY.txt, default exact path = hybrid ILU; GPU is not bitwise, the noise-floor (NF) column is the
  accuracy gate): NF PASS for 15 cases; NF FAIL for invwedge_mg (ITER 100 ratio 11.58 > 10), invwedge_dyn (ratio 40.7 on
  a 2.9e-8 field difference), invwedge_lax (fields ratio 1.00/0.82 but history column diff); axi_visccone/partial_cat/
  thermalbath have no NF step (strict 1e-6 comparison GPU vs CPU fails for axi_visccone, expected non-bitwise).
- NOT caused by the Jacobi patch: without SU2_KOKKOS_ILU_APPLY=jacobi, ILUJacobiSweeps() returns 0 (Jacobi branch never
  taken) and KokkosILUJacobiFeedback returns immediately; every G7 GPU log shows "ILU device apply: hybrid". The three NF
  failures are behaviour of the base branch (incl. origin R3 dccf6e61fe). NOT yet checked: the same 3 cases on an origin
  build without the Jacobi commits -> recommended before merge (CASES="invwedge_mg invwedge_dyn invwedge_lax" g7_all.sh).
