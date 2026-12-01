# Review — manual refine R1–R3 (`refine_manual.sh all`, 2026-12-01)

HEAD 003ee6df1d (su2kokkos_qwenlocal_agent), Rocky, stage `all` 00:57 → 02:19 (-05:00). Reviewer: Claude.

## Builds
All rc=0: strict 61 s, serial 62 s, strict-mpi 62 s, cuda 191 s, cuda-generic 175 s, cuda-lb 192 s,
cuda-noexact 379 s (setup + build), layout-bench. No compile errors. The cuda build log has 6232 nvcc warnings, mostly the
sm<75 offline-compilation deprecation notice.

## Gates — 18/18 pass, 0 FAIL
Every gate has PASS = cases + 1 and an `OVERALL: PASS` line, with no `: FAIL` lines in any g1 log.

| gate | PASS / cases | env |
|---|---|---|
| g1-default-19, g1-specialize-off, g1-spmv-row, g1-ilu-hybrid, g1-ilu-hybrid-auto | 20 / 19 each | default, SPECIALIZE=0, SPMV=row, ILU_APPLY=hybrid, hybrid+WIDE=auto |
| g1-krylovfuse-off, g1-iluupdmap-off, g1-ilu-hybrid-allwide, -allnarrow, g1-row-hybrid-idx64, g1-ilu-build-row | 6 / 5 each | KRYLOV_FUSE=0+MULTIDOT=loop, ILU_UPDMAP=0, WIDE=1, WIDE=1e8, row+hybrid+INDEX32=0, ILU_BUILD=row |
| g1-fgmres / g1-fgmres-loop | 4 / 3, 3 / 2 | FGMRES, FGMRES+MULTIDOT=loop |
| g1-precond-verify, g1-ilu-fill1 | 3 / 2 each | PRECOND_VERIFY=1, ILU fill-in 1 + hybrid |
| g1-np2, g1-np2-overlap, g1-np2-overlap-gmres | 4 / 3, 4 / 3, 2 / 1 | MPI np=2 (+SPMV overlap, +GMRES) |

## Timings (`timings.txt`, median of 3, all rc=0; speedup = default / variant)

| variant | super_cat (s) | speedup | axi_visccone (s) | speedup |
|---|---|---|---|---|
| default | 3.48 | 1.000 | 3.50 | 1.000 |
| specialize0 | 3.53 | 0.986 | 3.54 | 0.989 |
| noexact (build) | 3.51 | 0.991 | 3.53 | 0.992 |
| lb256x2 (build) | 3.52 | 0.989 | 3.54 | 0.989 |
| spmv_row | 3.48 | 1.000 | 3.50 | 1.000 |
| unfused (Krylov) | 3.49 | 0.997 | 3.52 | 0.994 |
| ilu_hybrid (WIDE=auto) | 3.38 | 1.030 | 3.40 | 1.029 |
| row+hybrid | 3.39 | 1.027 | 3.41 | 1.026 |
| hybrid_w256 | **3.31** | **1.051** | **3.33** | **1.051** |

There is no timing row for the generic build. Each run takes about 3.5 s and there are only 3 repetitions, so differences
below about 1.5% are within noise.

## Kernel resources (cuobjdump, sm_70; range over template instantiations)
`resources-*.txt` are empty because of a bug in `gpu_resource_report.sh` (line 18). The inline Python uses `\"` inside an
f-string expression, which is a SyntaxError on Rocky's Python 3.9, and the script sends that error to /dev/null. The numbers
below come from calling `cuobjdump --dump-resource-usage` directly; the raw output is in `resources-cuobjdump-manual.txt`.
LOCAL=0 everywhere.

| kernel | default (exact) | generic | noexact | lb (256×2) |
|---|---|---|---|---|
| KernelUpwindFlux | REG 161–255 (8/12 at 255), STACK 1696–7712 | 161–165, 6768–7712 | 161–165, 2368–7712 | 128, 2464–7776 |
| KernelViscousEdges | 168–255 (6/12 at 255), 800–10848 | 168, 9408–10848 | 168, 2592–10848 | 128, 1552–10896 |
| KernelBoundaryFlux | 165–255 (3/6 at 255), 2784–14304 | 165–174, 12496–14304 | 165–178, 3616–14304 | 128, 3392–14416 |
| KernelIsothermal | 128, 928–4224 | 128, 3616–4224 | 128, 928–4224 | 128, 928–4224 |

The exact-count instantiations cut the stack frame by 3–12× compared with generic, but most of them hit the 255-register
cap. noexact keeps the registers at 178 or fewer with an intermediate stack. lb forces 128 registers with a slightly larger
stack. None of these changes runtime by more than about 1% on these cases.

## Layout bench (effective GB/s, nPoint 2 M, nEdge 5.95 M, 20 reps)

| pattern | ns=2 SoA/AoS | ns=5 SoA/AoS |
|---|---|---|
| pointwise | 7.17 | 8.43 |
| edges, mesh order | 5.34 | 5.55 |
| edges, random numbering | 0.53 | 0.52 |

## Startup lines
- Species capacity (refinement G): `2 (specialized)` ×11, `5 (specialized)` ×111, `8 (generic)` ×19. Exact dispatch is
  active wherever it applies.
- ILU `WIDE=auto` picks 1, 32, 128 or 256 rows depending on the matrix (levels 81 → 507). On small level sets the
  candidates are within about 15% of each other, for example 1=384 µs vs 128=330 µs.

## Script issues found (not code under test)
1. `gpu_resource_report.sh static` cannot run on Python < 3.12 (the f-string backslash). Its errors are sent to /dev/null, so
   the resources files come out empty without any warning.
2. `occupancy-super_cat.log`: ncu exits with rc=1 because the output path is malformed (an absolute path appended to the run
   dir), yet SUMMARY.txt reports `OCCUPANCY super_cat rc=0`. A 19 KB csv was still written, so check it before relying on it.
3. The timing cases are too short (about 3.5 s, 3 reps) to tell apart effects of about 1%.

## Conclusion
- **Correctness:** all R1–R3 paths pass every gate, both serially and with MPI np=2 (including SPMV overlap). The
  bitwise-identity claims hold for hybrid ILU at every threshold, row SpMV, and 32- vs 64-bit indices.
- **Switch on:** `SU2_KOKKOS_ILU_APPLY=hybrid` (D) is the only measurable win, 3% with auto and 5% with a fixed
  WIDE=256. It is bitwise identical, so make it the default.
- **Tune:** WIDE=auto (R3-4) loses about 2% against a fixed 256. Its one-shot first-apply timing is noisy at about
  15% spread, so time more than one apply or default to 256 and keep auto as an option.
- **Keep default:** specialization / exact species counts (G) gives a large stack reduction and costs nothing, so keep it.
  Keep the fused Krylov path (F), 32-bit indices (H), the ILU update map (E), pinned staging (A) and fused MultiDot (B).
  They are neutral to slightly positive and gate-clean.
- **Keep available, not default:** `SPMV=row` (C) is speed-neutral but deterministic on GPU. Enable it where
  reproducibility matters, and it is needed for SPMV overlap under MPI.
- **Drop:** the lb 256×2 build and `NO_EXACT_COUNTS`. Both are about 1% slower, and lb only trades registers for stack.
- **Layout:** SoA is 5–8× better for pointwise and mesh-ordered edge access but 2× worse with random numbering. Keep SoA, and
  make sure meshes are renumbered (RCM/locality) before edge loops.
- **Next:** fix the two script bugs, then rerun the timings on a larger case or with more iterations so that effects around
  1% can be resolved.
