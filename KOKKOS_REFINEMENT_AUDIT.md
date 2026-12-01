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

## Round R2 (2026-12-01): register pressure, assembly maps, Krylov fusion, 32-bit indices

### G — compile-time species capacity (N2 / AIR-5) + optional launch bounds: measurements

Static resources per thread, sm_70, measured in the cloud workspace with clang 18 (CUDA mode) + ptxas 12.3 on the
device code of each translation unit (`ptxas -v`). nvcc numbers differ in absolute value (the port plan quotes nvcc:
KernelBoundaryFlux 15.5 kB, KernelViscousEdges 12.4 kB, KernelUpwindFlux 4.2 kB) but the ratios carry over. Achieved
occupancy needs the GPU: `TestCases/kokkos_nemo/gpu_resource_report.sh occupancy ...` on the V100.

| kernel (ND) | regs | stack before (generic 8 sp., 3D arrays) | stack AIR-5 (NSC=5) | stack N2 (NSC=2) |
|---|---|---|---|---|
| KernelBoundaryFlux 3D | 254 | 14968 B | 9256 B (-38 %) | 4984 B (-67 %) |
| KernelBoundaryFlux 2D | 254 | 14792 B | 7736 B (-48 %) | 3872 B (-74 %) |
| KernelViscousEdges 3D | 223 | 11016 B | 6720 B (-39 %) | 3576 B (-68 %) |
| KernelViscousEdges 2D | 255 (24/28 B spill) | 10696 B | 5448 B (-49 %) | 2616 B (-76 %) |
| KernelUpwindFlux 3D | 255 (32/28 B spill) | 7664 B | 4976 B (-35 %) | 2864 B (-63 %) |
| KernelUpwindFlux 2D | 255 (32/28 B spill) | 7648 B | 4224 B (-45 %) | 2312 B (-70 %) |
| KernelIsothermal 3D | 255 | 4224 B | 2520 B (-40 %) | 1248 B (-70 %) |
| KernelLaxFlux 2D | 255 | 3536 B | 1912 B (-46 %) | 1016 B (-71 %) |
| KernelSource 3D | 242 | 2704 B | 1720 B (-36 %) | 1056 B (-61 %) |

Registers stay at the 255 ceiling: they are driven by the code paths, not by the array sizes (the arrays live in local
memory). The stack frame is what shrinks: less local-memory footprint per thread (L1/L2 hit rate) and a smaller
local-memory reservation at launch. Register cap experiment (ptxas -maxrregcount, AIR-5 3D): 128 registers costs
KernelBoundaryFlux 64/52 B and KernelUpwindFlux ~190/320 B of spills, KernelViscousEdges 3D 52/32 B, and doubles the
theoretical occupancy (8 -> 16 warps/SM). Exposed as opt-in build flags (-DSU2_KOKKOS_NEMO_LB_THREADS=256
-DSU2_KOKKOS_NEMO_LB_BLOCKS=2, Kokkos::LaunchBounds); whether it is faster must be timed on the V100.

### E — persistent ILU update map (items 4, 5) [fc20c6c]
Investigation: edge -> Jacobian block positions (`geo.edge_nnz`, `dia_ptr`), edge colouring / levels, ILU and LU-SGS
level schedules, the ILU(n>0) InitIluRow map and the halo index uploads are already built once and reused while the
connectivity is unchanged. The one repeated sparse search was in the device ILU factorization (GetBlock_ILUMatrix per
(i,j,k), repeated bs times per pair in the team build, every Jacobian rebuild). Now a persistent CSR map of matched
(U_jk, L/U_ik) pairs (32-bit), bitwise identical; `SU2_KOKKOS_ILU_UPDMAP=0` = search path; automatic fallback if
nnz_ilu >= 2^32.

### F — fused BiCGSTAB (item 6) [3c4150e]
All gate cases use BCGSTAB. Same formulation; fused kernels do per entry exactly the AXPY/Scale/Dot operations in the
same order: p-update (3 launches -> 1), x/r update (2 -> 1), A_x.A_x with A_x.r (2 reductions -> 1), final x/r update
fused with |r|^2 and the next iteration's r.r0 (2 launches + 2 reductions -> 1). Per iteration 5 -> 3 reduction
syncs. `SU2_KOKKOS_KRYLOV_FUSE=0` = unfused. GMRES Gram-Schmidt fused in round R1 (B).

### H — 32-bit local indices (item 3) [7661b9f]
32-bit column / ILU-column / level-row copies for the row SpMV and hybrid ILU, 64-bit row and value offsets,
overflow check (nPoint < 2^32) with automatic 64-bit fallback, `SU2_KOKKOS_INDEX32=0`. Measured: registers unchanged,
index traffic ~0.6 % of the block traffic for nVar = 9-10. The fixed-size SpMV now keeps its accumulators in
registers (stack 72-80 B -> 0 B). NEMO edge/vertex connectivity kept 64-bit on purpose: ~48 B of indices per edge out
of ~4.5 kB of state/gradient/Jacobian traffic (~0.5 %), while a runtime fallback would double the heavy-kernel
instantiations (already x3 for the species capacities).

### Notes on the other R2 constraints
- FP64 stays the default everywhere; no FP32 path was added this round.
- SYCL: all new code is Kokkos-only (SharedHostPinnedSpace -> SYCLHostUSMSpace, LaunchBounds ignored where
  unsupported, `#pragma unroll` accepted by icpx/clang/nvcc, no CUDA intrinsics). Not compiled for SYCL here.
- No change to the thermodynamic inversion, reconstruction, fluxes or physical models; no layout refactor.

## Round R3 (2026-12-01, after review of 047dd87)

| # | Request | Result | Commit |
|---|---|---|---|
| 1 | empty-vector edge case in EnsureKokkosILUStructure | fixed: `DeviceCopyNonEmpty` (one value-initialised element for an empty host vector); also the LU-SGS level arrays, which had the same pattern | ffd5723 |
| 2 | exact species counts, register pressure | dispatch is exact (ns == 2 / 5); inside specialized kernels nSpecies / nVar are compile-time (`SU2_NEMO_EXACT_NS/NV`). clang+ptxas sm_70: Isothermal<3,5> 255 -> 91 regs, ViscousEdges<2,2> 255 -> 186 regs (spills gone), Upwind<3,5> spills gone, BoundaryFlux<3,5> stack 9256 -> 8320 B; regressions: ViscousEdges<3,5> 223 -> 255 regs, Upwind<2,2> spills +4 B. `-DSU2_KOKKOS_NEMO_NO_EXACT_COUNTS` keeps R2 behaviour for the nvcc comparison. Live-range restructuring of the 255-register kernels (scoping the Jacobian temporaries, splitting the boundary-flux kernel per BC kind) is the next step, after the nvcc numbers. | 06bab78 |
| 3 | GMRES pointer-table caching | host-side prefix compare, only changed entries uploaded (one pointer per GMRES iteration; MultiAXPY after MultiDot uploads nothing) | ffd5723 |
| 4 | hybrid ILU threshold tuning | `SU2_KOKKOS_ILU_WIDE=auto` (new default): first apply per matrix times thresholds {1,32,...,4096,inf}, keeps the fastest; bitwise identical for every threshold, so tuning cannot change results; adapts to device and mesh | 68385b7 |
| 5 | HaloExchangeBegin/End + overlap | vector halo Begin/End; SpMV overlap (`SU2_KOKKOS_SPMV=row SU2_KOKKOS_SPMV_OVERLAP=1`): send rows first, Begin, interior rows during MPI, End — bitwise identical (per-row results). `CNEMOKokkosData::HaloExchangeBegin/End` (HaloExchange = Begin+End). No NEMO stage overlap yet: splitting the update kernel would change the residual-RMS summation order (bitwise gate); a pointwise overlap (domain Cons2Prim during the SOLUTION exchange) needs a cross-stage "pending halo" guard — designed, not implemented | 564bab0 |
| 6 | fused Krylov reference path / nonfinite | reference paths kept (`SU2_KOKKOS_KRYLOV_FUSE=0`, `SU2_KOKKOS_MULTIDOT=loop`). Found and fixed: Kokkos `Norm` returned `value > 0 ? sqrt : 0`, mapping NaN to 0 (false convergence possible in BOTH fused and reference paths); now `sqrt(dot)` like CPU `CSysVector::norm()` | ffd5723 |
| 7 | GPU layout investigation | `TestCases/kokkos_nemo/layout_bench/` standalone microbenchmark (in-tree Kokkos): pointwise, edge gather/scatter (mesh order), edge with random numbering, AoS vs SoA at NEMO sizes. Expectation: SoA helps pointwise kernels (Cons2Prim, time step, update: consecutive threads, consecutive points), AoS is equal or better for the edge kernels (random point gathers use whole cache lines per row). Serial smoke run: SoA/AoS 0.97 / 0.80 / 0.41. Decide per kernel after the V100 run (refine_manual.sh gpu) | (this round) |
| 8 | SYCL / FP64 | Kokkos-only code; no CUDA intrinsics; `#pragma unroll` and LaunchBounds portable; FP64 everywhere | — |
