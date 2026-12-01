# SU2 Kokkos NEMO — architectural refinement audit (2026-12-01)

Scope: code-level review of the existing GPU port (branch `su2kokkos_qwenlocal_agent`, reviewed against `su2kokkos` e911a67)
for the 20 refinement items requested on 2026-12-01. Status: **DONE** = implemented and validated, **PARTIAL** = exists
with a clear limitation, **MISSING** = not present. "This round" = implemented in a separate `Dev:` commit, syntax-checked
only (g++ -fsyntax-only, Kokkos Serial), not yet validated. All new paths are opt-in or bitwise-neutral; the existing
implementation stays the selectable reference.

Main files: `SU2_CFD/include/solvers/kokkos/CNEMOKokkosData.hpp` (device state, residency), `SU2_CFD/src/solvers/kokkos/*`
(stages, residual, BCs, MG, halo), `SU2_CFD/include/fluid/kokkos/NEMOGasKokkos.hpp` (thermochemistry),
`Common/src/linear_algebra/CSysMatrixKokkos.cpp` (SpMV, preconditioners, vector halo),
`Common/include/linear_algebra/KokkosVectorOps.hpp` + `CSysSolve.cpp` (Krylov on device).

| # | Item | Status | Where it lives / what is missing |
|---|------|--------|----------------------------------|
| 1 | GPU-resident NEMO execution | DONE (common configs) | `deviceResident`, `Device_ResidentUnsupported` (CNEMOEulerSolver.cpp). Cons/prim/secondaries, gradients, limiters, residual, Jacobian, linear solver, residual norms on device. Host fallback remains for: turbulence, wall functions, mixed precision, nested linear solver, FULL MG cycle, verification solutions, wind gust, adjoint, MUTATIONPP, Chapman-Enskog, AUSM+-up2 implicit, ionization with Roe/LAX/MSW (by decision). |
| 2 | Central ownership / sync | PARTIAL | `CNEMOKokkosData::{Residency, Group, EnsureHost, EnsureDevice, MarkDeviceWritten, DownloadGroup, UploadGroup}` give per-group ownership. Limitation: the staging paths (`EnsureHostBoundaryPrimitive`, `GatherRowsToHost`, `ScatterRowsFromHost`, `AccumulatorRows`) allocate a new host mirror on every call (`create_mirror_view_and_copy`), and the halo host buffers are pageable `std::vector`. **This round: commit A.** |
| 3 | Persistent workspaces | PARTIAL | Device state and Krylov vectors are persistent. Per-iteration host allocations above (commit A); `MultiDot` allocates two `std::vector` per call and launches n kernels (commit B). |
| 4 | Block-CSR storage/assembly | PARTIAL | CSysMatrix block-CSR (`d_matrix`, `d_row_ptr`, `d_col_ind`); device assembly through `edge_nnz` + `JacVal` with atomic/color/level modes. Runtime block size only, `unsigned long` indices. Compile-time block sizes: commit C (SpMV); assembly kernels next. |
| 5 | GPU-native SpMV / block precond / Krylov | PARTIAL | SpMV `SU2::BlockCrsSpMV` is one team per *scalar* row with a team reduction (nPoint·nVar teams, ~60 multiply-adds each -> launch/reduction bound, run-to-run nondeterministic on GPU). Jacobi/ILU/LU-SGS/linelet device builds+applies exist; CG/BCGSTAB/FGMRES on device. Commit B (fused MultiDot), commit C (row SpMV). |
| 6 | Better GPU ILU | PARTIAL | `KokkosComputeILUPreconditioner`: level-scheduled but **one league team** for the whole forward and backward sweeps -> uses one SM on a V100 (80). LU-SGS already has a hybrid (wide-level launches + single-team narrow segments). **Commit D** ports that hybrid to ILU (bitwise identical; persistent kernel stays default). Next: graph coloring / Jacobi-sweep approximate triangular solves (non-bitwise, opt-in). |
| 7 | Compile-time specialization | PARTIAL | Kernels templated on nDim (`<2>/<3>`); everything else runtime with MAXNVAR=13 / MAXNPRIMVAR=21 stack arrays (12–15 kB local frames, 255 regs, see port plan "Warnings"). Commit C adds block-size dispatch for SpMV (NVAR 5..13). Next: `template<int NS, int NDIM>` instantiations of upwind/viscous/source kernels for AIR-5 (NS=5) and N2 (NS=2), runtime generic kept. |
| 8 | Kernel fusion C2P/thermo/transport | PARTIAL | `NEMO::SetPrimVar` fuses Cons2Prim + secondaries (dPdU/dTdU/dTvedU/eves/Cvves/Gamma); transport (`LaminarViscosity`, `DiffusionCoeff`, ...) are separate kernels. Next: fuse transport into SetPrimVar for NS (saves one full read of Primitive per iteration). |
| 9 | Memory layout / team policies / scratch | PARTIAL | All state `LayoutRight` (point-major). Good for per-point loops on CPU, uncoalesced on GPU for (nPoint, nVar) access by consecutive threads. Next: `using StateLayout = Kokkos::DefaultExecutionSpace::array_layout` behind a typedef, plus index-functions in kernels (large, mechanical, bitwise-neutral). Commit A uses `SharedHostPinnedSpace` for staging. |
| 10 | Async GPU-aware MPI + host staging | DONE / PARTIAL | `CNEMOKokkosData::HaloExchange` and `KokkosGPUAwareHaloExchange` use Irecv/Isend + device pack/unpack; host fallback stages through compact buffers. Limitation: host fallback buffers pageable (commit A makes them pinned). |
| 11 | Overlap interior work with halo | MISSING | Halo exchange is pack -> fence -> MPI -> Waitall -> unpack -> fence; no interior/boundary split. Next: split `HaloExchange` into `Begin`/`End`, launch interior-edge residual between them (needs an interior-edge list = edges with no halo point; deterministic colour/level modes keep order). Several fences are global `Kokkos::fence` -> replace by `exec.fence()` on the instance. |
| 12 | Robust thermodynamic inversion | DONE (CPU-verbatim) | `NEMOGasKokkos.hpp` ComputeTemperatures: damped Newton for Tve + bisection fallback, as CSU2TCLib. A different (safeguarded/bracketed Newton) method would change results -> must be an opt-in option; not started. |
| 13 | Positivity-preserving reconstruction | MISSING (CPU behaviour kept) | MUSCL uses CheckNonPhys -> first-order fallback (`EdgeNonPhys`, `NonPhys`), as the CPU. An opt-in Zhang–Shu-type scaling limiter on rho_s, p, T, Tve could be added in the reconstruction step; conservative because it acts on face states only. Not started. |
| 14 | Deterministic vs fast accumulation | DONE | `SU2_KOKKOS_NEMO_EDGE=atomic|color|level` (CNEMOKokkosData.cpp). Commit C adds a deterministic SpMV (fixed per-row order). |
| 15 | Mixed-precision preconditioning | PARTIAL | `su2mixedfloat` build exists on host; device-resident mode rejects it (`"mixed-precision linear solver"`). Next: float copy of the ILU/Jacobi factors only (build in FP64, cast), FP64 Krylov vectors/SpMV. |
| 16 | 32-bit local indices | MISSING | All CSR/edge/vertex indices `unsigned long` (`geo.*`, `d_row_ptr`, `d_col_ind`). Next: `using lidx_t = uint32_t` for edge_nodes/col_ind/point_idx with a startup guard (nnz·nVar² < 2^32 -> else 64-bit); halves index traffic in SpMV/ILU/edge loops. |
| 17 | Reuse intermediates | PARTIAL | `FirstDP`, `TransDP`, `eves/Cvves` cached per point; Jacobian reuses dPdU/dTdU/dTvedU. Further reuse depends on fusion (item 8). |
| 18 | Portability CUDA/SYCL/OpenMP/Serial | PARTIAL | Kokkos-only device code, Serial is the strict gate, CUDA built on V100; SYCL/HIP only in comments. Fixed team sizes (64 in ILU) are capped by `concurrency()`. OpenMP untested (atomics ok; deterministic modes for bitwise). |
| 19 | Preserve host functionality | DONE (policy) | Every stage has a host fallback + `*_HOST` control env; new algorithms opt-in. |
| 20 | Modularity | DONE (policy) | Stage files split per TU (nvcc compile time); dispatch via `Device_*Unsupported`. |

## This round (separate commits, not yet validated)

- **A — persistent pinned staging** [e3abe92] (items 2, 3, 9, 10). Code: `CNEMOKokkosData` staging paths + halo host buffers.
  Limitation: a fresh host allocation + pageable copy on every boundary sync / periodic gather / halo exchange.
  Change: persistent `SharedHostPinnedSpace` mirrors, resized only when the row count grows. Benefit: removes host
  malloc/free per call and turns pageable copies into pinned DMA (roughly 2–3x faster PCIe transfers on V100); bitwise neutral.
- **B — fused MultiDot** [517d924] (items 3, 5). Code: `KokkosLinearAlgebra::MultiDot` (GMRES Gram–Schmidt). Limitation: n separate
  reductions = n launches + n device->host syncs per Krylov iteration (O(m²) per restart). Change: one kernel with an array
  reducer, one Allreduce; `SU2_KOKKOS_MULTIDOT=loop` keeps the old path. Benefit: at restart 30, up to 30 launches/syncs
  become one per iteration; same per-k summation order on Serial (bitwise).
- **C — deterministic row SpMV with compile-time block size** [6419783] (items 4, 5, 7, 14). Code: `KokkosMatrixVectorProduct`.
  Limitation: team-per-scalar-row reduction (launch- and reduction-bound, nondeterministic on GPU). Change:
  `SU2_KOKKOS_SPMV=row`: one thread per scalar row, CPU summation order, NVAR template dispatch 5..13 (runtime fallback).
  Benefit: no team reduction, unrolled inner loops, deterministic on every backend. Default unchanged.
- **D — hybrid level-scheduled ILU apply** [44b83bf] (items 6, 11). Code: `KokkosComputeILUPreconditioner`. Limitation: single-team
  sweeps (one SM). Change: `SU2_KOKKOS_ILU_APPLY=hybrid`: one launch per wide level (all SMs), consecutive narrow levels in
  one single-team launch (as LU-SGS). Rows of a level are independent and each row keeps its statement order -> bitwise
  identical to the persistent kernel. Benefit: the ILU apply is the dominant linear-solver cost; wide levels get full GPU
  occupancy.

## Recommended next rounds (priority = memory traffic, parallelism, sync, linear solver)

1. 32-bit local indices (item 16) for the matrix + edge graph, guarded.
2. Halo Begin/End split + interior-edge overlap, instance fences (item 11).
3. Compile-time NS/NDIM kernels for AIR-5 / N2 (item 7) to cut registers and local memory.
4. GPU-friendly state layout typedef (item 9).
5. FP32 preconditioner factors (item 15).
6. Opt-in approximate (Jacobi-sweep) triangular solves for ILU (item 6), opt-in positivity limiter (item 13),
   opt-in safeguarded Tve inversion (item 12).
