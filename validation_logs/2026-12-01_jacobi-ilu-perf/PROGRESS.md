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
