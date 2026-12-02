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

## Stage 0: GPU G7 failure classification (g7_repro/, 2026-12-01 21:00-) -- base 9bb0ee061e vs SU2 6ced67a897
Script `scripts/g7_repro.sh` (invwedge_mg/dyn/lax, 2 rounds per tree, identical build options).
Perf-branch strict CPU gates (gate_glim/SUMMARY.txt): all 15 GATE lines 0 FAIL (incl. hybrid wide=1/inf/auto).
- **invwedge_lax: false alarm, pre-existing in the checker.** Fields pass (ratio 1.38 / 0.52). History FAIL comes
  from one entry: rms[RhoV] at iteration 0 = 10^-13.47 (round-off, flow aligned with x), GPU 10^-13.50. Same on
  base. With history clamped at 1e-12 the histories are *identical* (0 vs 0) on both trees at ITER 11 and 100.
  Fix: `HIST_FLOOR` (default -12) in check_noisefloor.sh (applied in SU2-perf; applied to SU2 after the repro ends,
  copy waiting in ~/check_noisefloor.floor.sh, so the running repro is not changed mid-way).
- **invwedge_dyn:** base r1 PASS (4.85), SU2 r1 FAIL (40.4; earlier 40.7). History identical; field 2.8e-8 of range
  vs CPU noise 7e-10. Only startup difference: hybrid ILU auto picked `wide >= 64` on SU2 vs `wide >= 1` on base
  (timing near-tie). Jacobi code not active. Test with SU2_KOKKOS_ILU_WIDE pinned 1 / 64 on both trees:
  `scripts/nf_wide.sh` -> g7_repro/nf_wide/RESULT.txt (queued after the repro).
- **invwedge_mg:** r1 PASS on both trees (1.00 / 1.10); earlier gate FAIL -> run-to-run? round 2 decides.
- **Round 2 + pinned-WIDE test (23:00):** dyn base r2 PASS 3.99, SU2 r2 PASS 4.66; mg PASS on both trees in both
  rounds (SU2 r1 it100 lacked the GPU restart -> transient, not reproduced). Pinned SU2_KOKKOS_ILU_WIDE: base w1 FAIL
  40.7 / w64 PASS 4.5, SU2 w1 PASS 1.04 / w64 FAIL 39.4 -> the WIDE hypothesis is WRONG; the result is random.
- **Root cause (determinism/RESULT.txt):** 5 identical GPU runs of invwedge_dyn vs run 1, max rel field diff:
  default (atomic edge) 6.0e-8 1.2e-9 6.8e-10 5.9e-8; ILU persistent 5.9e-8 6.2e-9 6.1e-8 1.2e-7;
  **EDGE=color 0 0 0 0**; color+persistent 0 0 0 0. => atomic flux scatter (origin default) is non-deterministic;
  ILU apply is deterministic. Color upwind kernel 7.6 ms vs atomic 3.4 ms per call (2.2x slower) on this mesh.
- Conclusion: all three G7 failures are pre-existing / test-method issues, none caused by the Jacobi or perf work.
  Gates with EDGE=color + HIST_FLOOR: nf_color/RESULT.txt (running). Perf idea (Stage 3): deterministic AND fast
  edge assembly (flux per edge into a buffer, then fixed-order per-node gather) — removes both atomics and colors.
- **Gates with EDGE=color + HIST_FLOOR (nf_color/RESULT.txt): 10/10 PASS, both rounds bitwise identical.**
  lax 1.22 / 0.96, dyn 0.09, mg 1.00 / 3.91. Caveat: invwedge_mg is not a discriminating gate — even CPU
  strict-vs-prod differs by 1.0 of range (and ~5 decades in history) at ITER 11/100, i.e. the case amplifies any
  rounding difference to O(1); treat it as a smoke test only.
- [x] Stage 0 GPU-gate classification DONE. Remaining Stage 0: strict-MPI np2 gates in SU2-perf; hot/converged
  checks of warp + register kernels on 0.5M/1M/2M; a deeply convergent verification case.

## 2026-12-02: device viscous multigrid (owner request: "add viscous multigrid on gpu ... efficient and accurate")
Cool-GPU benchmark (bench_stage1/raw.txt, 2 rounds identical): best stack 0.5M 0.2106 / 1M 0.3980 / 2M 0.7675 s/it
= 10.5x / 11.0x / 11.5x vs CPU np10. Hot runs dropped (owner: throttling not a concern, future runs on a better system).
"Duplicate preprocessing" is not a pure duplicate: device Cons2Prim uses the previous Tve as Newton start
(NEMOGasKokkos ComputeTemperatures Tve_old) -> skipping it changes the iterate (path-changing, ~6.5 %); parked.
- Before: viscous coarse MG levels ran on the host -> GPU MG1 3.02 s/it, MG2 4.37 s/it (vs MG0 0.213).
- Code (SU2-perf, uncommitted until gates done):
  - Device_MGUnsupported: viscous / viscous-wall no longer force the host path (SU2_KOKKOS_NEMO_MG_VISCOUS=0 = old).
  - Device_ViscousUnsupported: coarse levels allowed; ViscousParams.corrected = (iMesh == MESH_0) ->
    CAvgGradCorrected_NEMO on MESH_0, CAvgGrad_NEMO on coarse levels (CDriver numerics), same device kernel.
  - CNEMOKokkosMG.cpp: no-slip wall operations of CMultiGridIntegration on the device, CPU statement order:
    restriction -> SetVelSolutionVector(0) (= Primitive(rho)*0) -> Euler projection; forcing: momentum
    Res_TruncError zeroed at no-slip points (domain fused, halo separate kernel); prolongation: Euler projection ->
    SetVelocity_Old(0). Unique no-slip point list incl. halo (mgViscPts) + per-point flag.
  - Full MG: SetProlongated_Solution on the device (MGDeviceOp::PROLONG_SOLUTION; idle fine level -> host loop on
    synced arrays, uploaded at its first SetPrimVar); residency guard relaxed to "device MG path required".
  - check.sh: residual-row parser skips the MG agglomeration table.
- Bitwise gate (strict build, REF_MODE=HOST, RES_TOL=FIELD_TOL=0), mg_visc/GATE.txt: super_cat MG1 PASS, MG2 PASS
  (W-cycle, FGMRES, axi_visccone, partial_cat running).
- GPU cost now (mg_cost_visc/RESULT.txt): MG0 0.218, **MG1 0.364 (8.3x faster than before), MG2 0.399 s/it**.
  Fine level does 2 residual evaluations per cycle (2nd one residual-only, SU2 switches to explicit for it).
- Next: time to solution MG0/1/2 with adaptive CFL (tts/), CPU np10 MG0/MG1 counterpart; FMG bitwise gate.
- Bitwise gate set complete (mg_visc/GATE.txt): super_cat MG1, MG2, MG2 W, MG1 FGMRES, FMG2 (250 it, 2 transitions);
  axi_visccone MG1; partial_cat MG1; invwedge_ausm MG2; invwedge FMG2 at 205 it -> all PASS (0 difference).
  invwedge FMG 250 it: identical to it 219, then the case diverges (NaN in a source term); host stops at 219 ("all
  convergence criteria satisfied" on NaN), device continues -> NaN handling in a diverged run differs (pre-existing?
  not investigated). FMG gates need CONV_STARTITER past the coarse phase (else both stop at it ~10 with -inf).
- Cylinder 0.5M from freestream with adaptive CFL does not converge with or without MG (1500 it: Rho_0 flat at -5.4,
  RhoE rising) -> dropped for time to solution. New TTS case: super_cat refined 2x2 levels (meshes/viscwedge_r2.su2,
  0.41M points; viscwedge_r3 1.63M) by scripts/refine_quad_su2.py; wedge_tts.sh (adaptive CFL 3..200, FGMRES20 1e-4).
- Full strict gate suite running (gate_mgvisc/). NOTE: GPU wedge TTS overlapped with it -> wall times perturbed,
  iteration counts valid; rerun timing in a clean window.
- CFL diagnostics (diag_cfl/RESULT.txt, 0.41M wedge, 1000 it): jac1+adaptive best (-7.89, 0.29 s/it); jac3 -7.53
  (0.53 s/it); exact ILU + adaptive: CFL ran to 200 then DIVERGED (2.1 s/it); MG2 fixed CFL 30 jac1: DIVERGED.
  => Owner decision (2026-12-02): use Jacobi ILU (1 sweep) + adaptive CFL, no MG, for now. CFL max set to 50.
  MG2 with adaptive CFL: controller flip-flop rule pins CFL at 3 (MG residual oscillation).
- Owner run: Mach 5 wedge (super_cat conditions, 10 Pa) on viscwedge_r1 (102k pts), 500 it GPU 45 s, VTK every 100:
  kk/refine_large/wedge_m5_100k (final.png, evolution.png). Shock angle/ratios match oblique-shock theory.
- Running: wedge_tts_final (GPU jac1 then CPU np10, both CFL max 50, to rms Rho_0 -9.3).
- Queued overnight (owner: run while away): block-Jacobi (LINEAR_SOLVER_PREC= JACOBI) + adaptive CFL, diag_bjac/.
- 100k Mach 5 wedge, 500 it: GPU jac1 0.09 s/it (converging, CFL ~25) vs CPU np10 exact ILU 0.67 s/it (CFL hit 50,
  DIVERGED ~it 450) -> 7.5x per iteration; CPU needs CFL max ~25 on this case.
- Owner (2026-12-02): no CPU runs now; wants a converged cylinder. Stopped wedge_tts_final GPU (at it 2130, -8.44),
  CPU queue and overnight block-Jacobi queue. Running scripts/cyl_converge_gpu.sh: frozen AIR-5 Mach 3 cylinder 0.5M,
  stage 1 first order to -8, stage 2 MUSCL+Venkat (LIMITER_ITER 2000) to -10, GPU jac1 + adaptive CFL <= 25.
  Output kk/refine_large/cyl_converge, status cyl_converge/STATUS.txt. Device limiter honours LIMITER_ITER.
- Mesh adaptation: MMG 5.8.0 at ~/software/mmg/bin/mmg2d_O3 + scripts/su2_mmg_adapt.py (converters tested, never
  run end-to-end); no pyAMG.
- cyl_converge (0.5M): stage 1 first order reached -8 at it 3770 (27 min GPU; bow shock settled at x=-0.0853 by
  it 3000, CFL floor 5 needed: with floor 1 the controller pinned CFL=1 while the shock moved). Stage 2 running.
- Owner (2026-12-02): test mesh adaptation at ~100k. scripts/adapt_cyl.sh: cyl 401x251 (100,651 pts, same family),
  same two-stage GPU setup, then su2_mmg_adapt.py (Mach Hessian, MMG2D, 100k target) x 3 cycles, restart from
  freestream each cycle. Runs concurrently with cyl_converge stage 2 on the same GPU (timings not clean).
  Output kk/refine_large/adapt_cyl, status adapt_cyl/STATUS.txt.
- Adaptation v1 (adapt_cyl_v1/, su2_mmg_adapt.py, Mach Hessian of FIRST-order solution, all-triangle remesh):
  adapted mesh produced a large spurious separated region on the aft wall reaching the supersonic outlet (100% subsonic,
  3306/4220 reversed-flow points within 4 mm, vs 4/1025 original and 90/5137 on the uniform 0.5M) -> outlet BC ill-posed,
  stage 1 stalled at -6.8. Cause: wall-normal quad layers replaced by stretched triangles (min angle 0.65 deg).
- Owner: implement fixes and rerun. scripts/su2_mmg_adapt_bl.py: keep the first K=45 wall quad rows of the structured
  base mesh (1.9 mm at stagnation, 6.8 mm at shoulder), adapt only outside (MMG -nosurf: interface/farfield/outlet
  fixed), sensors Mach + Temperature_tr (range-normalised |H| sum), stretch cap 15, node count iterated to +-5%.
  Test on v1 first-order solution: 96,159 nodes (18,446 layer + 77,713 outer), slivers only in the shock band.
  Running adapt_cyl.sh (3 cycles, second-order stage 2 capped 4000 it, adaptation from the stage-2 solution).
- Adaptation v2 (adapt_cyl/): cycle 1 mesh 96,159 pts (layers kept): first order converged to -8 (6000 it, CFL 25),
  outlet/aft wall clean (same as original). Cycle 1 second order (AUSM + Venkat 0.05): only -4.35 after 4000 it, strong
  streaks wall->shock, p in shock layer 700..1360, jagged shock. Owner: unacceptable. SAME streaks on the uniform 0.5M
  at second order -> scheme setting, not adaptation. Cycle 2 aborted.
- scheme_test.sh (original 100k quads, restart from converged first order, 4000 it): AUSM+Venkat0.05 (baseline),
  AUSM+VenkatWang0.05, AUSM+M+Wang, MSW+Wang, AUSM+Venkat1.0 -> scheme_test/RESULT.txt. GPU upwind: AUSM, AUSM+M,
  ROE, MSW (AUSM+-up2 explicit only); limiters Venkat, Venkat-Wang, Barth-Jespersen.
- su2_mmg_adapt_bl.py: default = whole domain (no symmetry assumption; owner: flows may be unsteady/asymmetric);
  --symmetric = upper half adapted with metric from BOTH halves (mirrored fields), then mirrored; centreline edges
  may be refined (RequiredEdges for interface/farfield/outlet only). Test: 99,911 nodes, exact mirror.
- SU2 has NO native adaptation since v7.1 (SU2_MSH removed, commit 433cb427c0); pyAMG branches (feature_adap*,
  feat_adap_dev 2022, 4475 behind develop) never merged, need Inria pyAMG. Omega_h (Kokkos/GPU, SCOREC) = later option.
- scheme_test (100k quads, second order from first order, 4000 it, LIMITER_ITER 2000): AUSM+Venkat0.05 (case
  default) DIVERGED it ~945; AUSM+Wang DIVERGED; AUSM+M+Wang DIVERGED; AUSM+Venkat K=1 streaks, -4.6, HF swing 132%;
  MSW+Wang: clean smooth shock layer, HF 1017..1032 while limiter active, rms -5.5..-7; after limiter freeze a hot
  spot (T 60,000 K, theta 96 deg, r 3R, one side) grew -> RhoE +3.3. => frozen limiter harmful. Running MSW+Wang
  without freeze, 10000 it (scheme_test/msw_wang005_nofreeze).
- MSW+Wang WITHOUT limiter freeze also diverged (RhoE rising from ~3000, +16 at 4999): correction, freeze is not the root cause. Open (Phase 5).
- Owner pasted review (2026-12-02): keep MMG2D; 5 phases (correctness, Hessian/metric, quality, solution transfer,
  automated loop), each validated + committed separately, regression tests kept, no accuracy/perf claims without a
  resolved fixed-mesh reference. Phase 1 done: adapt_checks.py, check_run.py, driver gate, tests/test_adapt_phase1.py
  26/26 PASS; real 100k case (full + symmetric) passes all checks (area equal to 1e-10, interface conforming).
- Owner decision 2026-12-02: use what works = first order. adapt_cyl.sh adapts on the converged first-order solution by default; second order opt-in (STAGE2=1), not pursued now.
- Phase 2 done (2026-12-02): hessian.py (whitened quadratic LSQ on full hybrid mesh, cond checks, intersection),
  --hessian quad|lsq2, --combine sum|intersect, sensors T_ve / Density / any field; tests/test_adapt_phase2.py 14/14,
  Phase 1 26/26. Equal-budget comparison (metric_compare/COMPARE.txt): adapted vs unadapted 5-8x lower interpolation
  error of the 0.5M first-order field; quad vs lsq2 ~22% lower in the shock band, min angle 1.1 -> 2.5 deg; intersection
  / 4 sensors within 5% (no gain). Default quad + sum (Mach, T_tr).
- 12-02 06:26 overnight: started overnight_adapt.sh (A adapt cycles, B report, C GPU vs CPU)
- 12-02 07:07 overnight: A: cycle 1 stage 1 ACCEPT /home/mpr7366/software/AgenticTest/kk/refine_large/adapt_cyl_v3/cycle1/stage1: 4077 ite;cycle 1 adapt rc=0 output valid: 101227 nodes, 18000 quads + 165152 tris, area 1.1440780238e-01 (base 1.144078;cycle 2 stage 1 REJECT: not converged: rms[Rho_0] -7.93 > target -8.00 after 15000 iterations;FAILED: cycle 2 stage 1 rejected;FAILED;
- 12-02 07:10 overnight A result: c1 (new tool) converged -8 in 4077 it (394 s); c2 stalled at -7.93 after 15000 it -> gate
  rejected, loop stopped (works as designed). c2 mesh: 14% triangles < 5 deg, 59% < 10 deg (c1: 0.5% / 13%) ->
  re-adapting an anisotropic mesh degrades quality. Vs 0.5M first order: CD +1.1% (base) -> +3.2% (c1) -> +3.5% (c2),
  stand-off 36.3 -> 36.6 -> 36.9 mm (0.5M 35.5); HF -18..-20% on all 100k meshes (wall layers fixed by the 100k base
  mesh). Suspect hmax 0.02 coarsens the post-shock layer -> phase3_study.sh queued (aniso 1/5/10/15 x hmax 0.02/0.005,
  hgrad 1.1/1.5) after the CPU speed-up runs.
- 12-02 07:59 overnight: C: |---|---|---|---| | c0 | 4.4x | 5.2x | 2006 / 1636 | | c1 | 4.7x | 7.3x | 4077 / 2897 | 
- 12-02 08:00 phase3_study.sh started (aniso x hmax x hgrad variants)
- 12-02 08:30 pushed overnight tools/results + --dump-metric for review (GPT); phase3 study still running
- 12-02 09:11 phase3_study.sh done: phase3/QUALITY.md, phase3/ACCURACY.md
- 12-02 09:14 tri_control done: tri_control/RESULT.md (element-type control test)
- 12-02 09:15 early_so.sh started (early adaptation, second order MSW+Wang)
- 12-02 09:15 Phase 3 study done (10 variants, all ACCEPT): no variant beats the structured base on CD (+1.12%; adapted
  +2.17..+3.36%); stretch cap 1 converges in 2224-2328 it (base 2006, cap 15 4077); hgrad 1.1 best stand-off 36.24 mm.
- 12-02 09:17 ELEMENT-TYPE HYPOTHESIS REFUTED (tri_control): base mesh with outer quads split to triangles, same nodes:
  CD +1.05%, stand-off 35.93 mm, HF -17.9%, 1870 it (base quads +1.12%, 36.32, -18.3%, 2006 it). Triangles are not the
  cause; the MMG metric node placement is.
- 12-02 09:20 Reviewing ChatGPT r_adapt_review (ea319fd, fast-forwarded): tests 5/5 pass; on the real mesh shock detection
  correct (symmetric, within 0.1 mm at stagnation); r-adapt step backtracked to 0.3 (relax 1.0 -> 0.5: target violates
  growth 1.5), +1 node in the +-2 mm shock band; redistribute_wall REJECTS both 0.5x/0.25x on the real mesh (interface
  ratio 1.51 / 2.04: last-layer spacing not constrained) -> corrected r_adapt_eval/wall_2sided.py. --norm-p (Lp,
  opt-in) wired into su2_mmg_adapt_bl.py. radapt_cfd.sh queued after early_so (14 runs, same 100,651 nodes).
- 12-02 09:39 early_so.sh done: early_so/RESULT.md, STATUS.txt
- 12-02 09:40 radapt_cfd.sh started (review of ea319fd r-adaptation, controlled CFD)
- 12-02 10:31 radapt_cfd.sh done: r_adapt_eval/ACCURACY.md, QUALITY.md, TIMES.txt
- 12-02 10:31 early_so.sh started (early adaptation, second order MSW+Wang)
- 12-02 10:31 radapt_cfd.sh done, 13/13 ACCEPT (r_adapt_eval/ACCURACY.md, QUALITY.md, TIMES.txt). vs 0.5M, base 100k
  CD +1.12% / stand-off 36.32 mm / HF -18.3% / Mach L1 3.82e-3 / 2006 it / 158 s (clean rerun):
  * split controls (their 3 diagonals): CD +1.01..1.26%, 1679-2111 it -> topology not the cause (confirms tri_control)
  * r-adapt (ChatGPT, 4 variants + cycle 2): CD +1.11..1.15%, stand-off 36.20-36.22, Mach L1 2.83-3.11e-3 (-19..-26%),
    HF -18.7..-19.1%, 2204-2620 it (+10..30%), adapt 2 s; cycle 2 changes nothing -> first adaptation that is not worse,
    small gain in the field / stand-off, neutral drag, slightly worse HF
  * wall spacing (corrected 2-sided): first cell 0.5x HF -16.1%, 0.25x -15.0% (from -18.3), CD +1.00/+1.06%, same it ->
    wall spacing explains only ~3 of the 18 points of HF deficit
  * MMG Lp1 (aniso 5): CD +1.53% (legacy L-inf +3.2%), stand-off 36.03 (closest of all 100k meshes), Mach L1 2.49e-3 (best),
    HF -19.4%, 2813 it; Lp2 CD +1.99%. Lp halves the MMG drag error but still worse than the structured base on CD.
- 12-02 11:06 early_so.sh_cfl10 done: early_so_cfl10/RESULT.md, STATUS.txt
- 12-02 12:18 ref1m.sh done: ref1m/RESULT.md (25k/100k/0.5M/0.8M structured family)
- 12-02 12:18 wedge_study.sh started (inviscid wedge, exact reference)
- 12-02 12:23 wedge_study.sh started (inviscid wedge, exact reference)
- 12-02 wedge_study aborted: first-order 25.8k wedge diverged from it 0 (lin res ~1, CFL 5); wedge_diag.sh probes; deep_conv.sh starts
- 12-02 early_so_cfl10 (second order MSW+Wang, CFL cap 10): base 100k still DIVERGES (it 4706; cap 25: 5098) -> CFL is
  not the cause on the structured mesh. Early-adapted mesh (3 cycles x 1500 it): NO divergence in 15000 it but stalls at
  rms -6.38 (REJECT by gate). Its unconverged solution vs 0.5M: CD -0.77%, stand-off 35.78 mm, Mach L1 1.58e-3 (best of
  all 100k runs, first order base 3.82e-3), HF -21.9%. Second order is stable only on the adapted mesh at CFL 10.
- 12-02 ref1m: 25k (201x126) 1215 it 25 s; 0.8M (1269x635) 6246 it 4164 s, both ACCEPT. Family at -8:
  CD 0.12835 / 0.12634 / 0.12494 / 0.12499 (converged ~0.1250, 100k +1.1%); stand-off 37.09 / 36.32 / 35.49 / 35.53 mm;
  HF 1011 / 1060 / 1298 / 1220 = NON-MONOTONIC.
- 12-02 FINDING: HF is not iteratively converged at rms[Rho_0] = -8: over the last ~10% of iterations HF still falls
  1% (25k), 3% (100k), 9% (0.5M), 6% (0.8M); CD wobbles +-0.4% on 0.5M/0.8M. The "-18% HF" of every earlier comparison is
  mostly the 0.5M reference being unconverged. -> deep_conv.sh: restart 9 key runs to -11, report vs 0.8M.
- 12-02 12:43 deep_conv.sh started (restart key runs to -11: HF iterative convergence)
- 12-02 wedge_diag: CFL>=5 linear solve fails on CPU (no Kokkos) too -> case stiffness, not GPU; CFL 1/3 converge. wedge_study requeued with fixed CFL 3, target 5 orders, after deep_conv
- 12-02 deep_conv (partial): restart to -11. 25k HF 1011->1009.1, CD 0.12845; 100k HF 1060->1044.1, CD 0.12662;
  0.5M (at -10.45, +7000 it) HF 1298.5->1061.2, CD 0.12494->0.12539. => the "-18% HF" was iterative error of the 0.5M
  reference; 100k base vs converged 0.5M: HF ~-1.6%, CD ~+1.0%. rms[Rho_0] = -8 is NOT a sufficient stop for wall HF on
  fine meshes (need ~-10 or an HF Cauchy criterion). All earlier HF comparisons must be re-judged on converged values.
- 12-02 deep_conv 0.5M: 8000 more it, rms -10.60, HF 1060.9 (flat), CD 0.12542 (was 1298.5 / 0.12494 at -8).
- 12-02 biconic set-up: make_biconic_mesh.py (15/30 deg, 25k/100k/400k via refine_quad_su2), biconic_exact.py (Taylor-
  Maccoll, self-test vs Anderson M2/10deg: 31.21 deg, 1.293, 1.834 PASS; M5/15deg: 20.03 deg, p_c/p_inf 3.699).
  Inviscid NEMO probes (biconic/diag, 300 it): residual does not fall at CFL 5 with AUSM/MSW, planar/axi, Euler/sym
  axis; SU2-base (unchanged origin) host AND kokkos fail the same way -> PRE-EXISTING solver behaviour, not our GPU work.
  biconic_study.sh queued after wedge (fixed CFL 3, gated on a 3000-it probe).
- 12-02 16:29 deep_conv.sh done: deep_conv/RESULT.md (all vs 0.8M at -11)
- 12-02 16:29 wedge_study.sh started (inviscid wedge, exact reference)
- 12-02 deep_conv done (deep_conv/RESULT.md, vs 0.8M at -10.5): 100k base HF -2.0% CD +1.1%; wall2_0.5 HF +0.8%;
  wall2_0.25 +2.4%; r-adapt / MMG Lp1 / MMG legacy all HF -2.0% (adaptation does not change HF); field Mach L1: base
  3.16e-3, r-adapt 2.09e-3, Lp1 1.81e-3, legacy 4.23e-3; CD: base 0.12662, ra 0.12655, Lp1 0.12699, legacy 0.12899.
  Extrapolated (first order, two pairs agree): CD ~0.1244, HF ~1075-1081.
- 12-02 wedge o1 structured 25.8k/102k/408k ACCEPT (shock angle 19.388/19.385/19.381 vs exact 19.376, ramp p within
  0.01%). All adapted runs diverged: hmin 1e-5 -> 15-40 um edges (min angle 0.6 deg). hmin 2e-4 fixes it: Lp1 a5 at 26k
  p L1 2.52e-3 (structured 408k 1.98e-3, 102k 3.82e-3), shock width 1.23 mm (408k 1.77), 23 s vs 618 s.
  Second order: struct 25.8k does not converge (-2.71 after 20000 it); o2 stopped. -> wedge_adapt2.sh, then biconic (hmin 5e-5).
- 12-02 second-order divergence located (early_so*/ref_base snapshots): NOT the bow shock. Blow-up starts at the wall on
  the shoulder, 86-110 deg from stagnation, r/R 1.0-1.07; T_ve rises first (302 -> 420 K, T_tr 616 K) then 80,000 K.
  Hypothesis: reconstruction overshoot in stretched wall cells (WLS) + limiter. so2_diag.sh queued after biconic:
  control / GREEN_GAUSS recon / Venkat 0.5 / limiter frozen at 2000 / GG + Venkat 0.5 (CFL cap 10, 8000 it).
- 12-02 17:10 wedge_adapt2.sh done: wedge_adapt/RESULT_o1_hmin.md
- 12-02 17:10 biconic_study.sh started
- 12-02 17:13 so2_diag.sh started (second-order divergence tests)
- 12-02 wedge_adapt2 (hmin 2e-4, RESULT_o1_hmin.md): Lp1 a5 c1 p L1 2.52e-3 (23 s), c2 8.75e-4 / shock width 0.42 mm (45 s)
  = 2.3x better than structured 408k (1.98e-3, 618 s) at 26k nodes. legacy a5 c1 2.08e-3. Failures track min angle:
  lp1 a15 (0.23 deg) diverged, legacy a5 c2 (1.41 deg) diverged, lp2 a5 (3.55 deg) stalled at -2.35. -> adaptation
  needs a min-angle guard / aniso cap 5; Lp1 is the robust choice.
- 12-02 biconic probe at CFL 3: diverged (rms 0.45 after 3000 it, early peak -3.20) -> study not run. Needs set-up work
  (axis treatment / conditions); deferred.
- 12-02 so2_diag: control diverged it 5018 (reproduced); GREEN_GAUSS recon diverged earlier (it 2137) -> WLS is not the culprit.
- 12-02 17:34 so2_diag.sh done: so2_diag/STATUS.txt
- 12-02 so2_diag done: control div 5018, GREEN_GAUSS div 2137, Venkat 0.5 div 2693, GG+0.5 div 951,
  LIMITER_ITER= 2000 (limiter frozen) CONVERGES: 2810 it, 227 s, CD 0.12374, stand-off 35.79 mm (0.8M deep 35.77),
  Mach L1 vs 0.8M 1.40e-3 (first order 3.16e-3), HF 1037 still falling at -8. Cause = limiter dynamics (not WLS
  gradients). so2_next.sh: deep restart, freeze 1000/3000, wall 0.5x mesh, CPU speed-up.
- 12-02 17:41 so2_next.sh started (frozen-limiter second order: deep, sensitivity, wall 0.5x, CPU)
- 12-02 18:45 so2_next.sh done: so2_diag/RESULT.md
- 12-02 18:45 so2_next done (so2_diag/RESULT.md, vs 0.8M deep): LIMITER_ITER 2000 GPU 2810 it 225 s CD -1.17% Mach L1
  1.40e-3; CPU 10 MPI 2847 it 1377 s, same answer (CD -1.20%, L1 1.39e-3) -> second-order GPU speed-up 6.1x. Freeze
  1000 / 3000 DIVERGE. Deep restart (limiter recomputed once at restart, frozen) converges to -11 but to a DIFFERENT
  answer (CD +0.69%, L1 3.13e-3, HF +0.8%) -> frozen limiter makes the result freeze-point dependent: workaround only.
  wall 0.5x + SO: -8 CD -0.98%; deep HF +3.7%.
- 12-02 STATE / NEXT: (1) cylinder production: structured 100k + first wall cell 0.5x, first order, converge to -10
  (HF +0.8% vs 0.8M, CD +1.1%); (2) adaptation pays off where shocks cross the grid (wedge Lp1 a5 c2 2.3x better than
  structured 408k at 26k nodes); add a min-angle guard; (3) second order needs a robust limiter strategy (e.g. limiter
  smoothing / freezing on a residual criterion / positivity fix for T_ve at the wall), not a fixed freeze iteration;
  (4) biconic needs set-up work (diverges at CFL 3); (5) ChatGPT r-adapt review: r_adapt_eval/REVIEW.md.
