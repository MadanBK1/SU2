# Mesh adaptation for SU2 NEMO (2-D, MMG2D) — work in progress

Metric-based anisotropic mesh adaptation driven from outside the solver (no SU2 source changes). SU2 has had no
native adaptation since v7.1 (SU2_MSH removed in commit 433cb427c0); the pyAMG-based branches (`feature_adap*`,
`feat_adap_dev`) were never merged and need Inria's pyAMG, so the open-source MMG2D remesher (5.8.0) is used instead.

Test case: frozen AIR-5, Mach 3 cylinder (R = 0.05 m, 100 Pa, 220 K, isothermal wall 300 K), front half,
structured base mesh 401 x 251 (100,651 points) from `make_cylinder_mesh_ext.py 401 251 mesh.su2 0.05 3 8 2.5 20`.
Solver: GPU (Kokkos) SU2_CFD, Jacobi-ILU + FGMRES(20), adaptive CFL 5..25.

## Files (this folder)

| file | role |
|---|---|
| `su2_mmg_adapt.py` | v1: whole-mesh adaptation (Mach Hessian -> metric -> MMG2D -> SU2), all-triangle output. Kept for reference; it destroys the wall-normal quad layers (see findings). Its readers / Hessian / Medit I/O are reused by v2. |
| `su2_mmg_adapt_bl.py` | **v2 (current)**: viscous adaptation that keeps the first K wall-normal quad rows of the structured base mesh and adapts only outside them. Options below. |
| `adapt_cyl.sh` | Driver: per cycle solve (stage 1 first order to rms[Rho_0] -8, stage 2 second order) then adapt; restarts from freestream each cycle. |
| `scheme_test.sh`, `scheme_summary.py` | Second-order scheme/limiter comparison on the 100k base mesh (restart from the converged first-order solution). |
| `cyl_converge_gpu.sh` | Two-stage convergence of the 0.5M cylinder (reference). |
| `make_cylinder_mesh_ext.py` | Structured cylinder mesh generator (node id = j*Ni + i, markers Wall / Farfield / Outlet). |
| `adapt_checks.py` | Phase 1 correctness checks (raise `AdaptError`; used by `su2_mmg_adapt_bl.py`). |
| `hessian.py` | Phase 2: whitened quadratic least-squares Hessian on the full hybrid mesh, metric intersection, mirrored Hessians. |
| `compare_metrics.py` | Phase 2: formulations at an equal node budget, scored by P1 interpolation error of a 0.5M reference field. |
| `tests/test_adapt_phase2.py` | Phase 2 regression tests (14; manufactured fields, intersection, tool options). |
| `check_run.py` | Gate: accept a solver run only if no error exit, finite last row, no equation diverged, optional convergence target. |
| `tests/test_adapt_phase1.py` | Phase 1 regression tests (26; needs MMG2D, ~15 s): `python3 tests/test_adapt_phase1.py` |
| `plot_vtu.py`, `plot_zoom.py`, `plot_mesh.py`, `where_res.py` | Post-processing: contours (raw-appended VTU reader), zoomed contours with mesh edges, mesh plots, residual localisation. |

## su2_mmg_adapt_bl.py — method

1. **Layer**: quads of the base mesh with all nodes in rows j = 0..K are kept verbatim (default K = 45: 1.9 mm at
   the stagnation point, 6.8 mm at the shoulder). Node ids 0..(K+1)*Ni-1 are identical in every cycle, so the output
   can be the next cycle's input (`--base` = the structured base mesh).
2. **Outer region**: every element of the current mesh not entirely in the layer (quads split into triangles).
3. **Sensors**: Hessian of each field (default `Mach,Temperature_tr`; also `Temperature_ve`, `Density` = sum of
   species densities, any VTU field e.g. `MassFrac_k`), each normalised by its range, recovered on the FULL hybrid
   mesh (`--hessian quad`, Phase 2; `lsq2` = original), then |H|; combined by summation (default) or
   `--combine intersect`.
4. **Metric**: scaled to the node budget (complexity), eigenvalues clipped to [1/hmax^2, 1/hmin^2], stretching
   capped at `--max-aniso` (default 15). MMG's vertex count differs from the complexity, so the scale is iterated
   (up to 5 MMG runs) until the outer node count is within 5% of the target.
5. **MMG2D**: layer interface, farfield and outlet edges are `RequiredEdges` (unchanged: conforming join with the
   layer, farfield keeps its curved shape); corners are `RequiredVertices`.
6. **Merge**: MMG interface vertices are matched to the layer's row K (nearest, must be < 1e-9 m), markers rebuilt
   (Wall from the base mesh, Outlet = layer part + MMG part, Farfield from MMG), triangles oriented CCW.
7. **`--symmetric`** (steady symmetric cases only; default is the whole domain with no symmetry assumption, since
   flows may be unsteady / asymmetric): the upper half (y >= 0) is adapted with the metric computed from both halves
   (each field also sampled at the mirror image), the centreline edges may be refined (points snapped to y = 0),
   then the half mesh is mirrored. The flow is still solved on the full domain (no symmetry BC). Checks: every node
   has an exact mirror image.

Usage:
```
su2_mmg_adapt_bl.py current.su2 flow.vtu out.su2 --base base.su2 --ni 401 --layers 45 --target-nodes 100000 \
    [--fields Mach,Temperature_tr] [--max-aniso 15] [--hmin 1e-5] [--hmax 0.02] [--hgrad 1.3] [--symmetric]
```

## Phase 1 — correctness (done)

`su2_mmg_adapt_bl.py` rejects (exit code 2, `ADAPT ERROR: ...`, no output file written) when:
- base or current mesh is invalid (see `validate_mesh`), or the current mesh's layer nodes differ from the base mesh;
- VTU point k is not mesh node k (coordinates compared, tolerance 1e-6 x domain size; not only the point count);
- a sensor is missing, non-finite or constant; the node target is <= kept layer nodes, below the fixed boundary
  vertices of the outer region, or unreachable with hmin/hmax;
- MMG returns non-zero, or its output is missing / older than the MMG run (old out.mesh/out.sol deleted first);
- interface vertices do not map one-to-one onto layer row K (< 1e-9 m), or the triangle edges on row K are not exactly
  the row-K segments; `--symmetric` output not exactly mirrored.
`validate_mesh` (inputs and output): indices in range, all nodes used, no repeated node in an element, no duplicate
elements, positive area (quads: all four corner triangles), manifold edges (<= 2 elements, consistent orientation),
every boundary edge in exactly one marker and every marker edge on the boundary (catches hanging nodes / open
interfaces), required markers non-empty, closed boundary curves, domain area equal to the base mesh (rel 1e-9).
The output is written to `out.tmp` and renamed only after all checks pass.
`adapt_cyl.sh`: every solver run must pass `check_run.py` (stage 1 with `--target -8`; stage 2 with `S2TARGET` if
set) before its solution is used; any rejection or adaptation failure stops with FAILED and keeps the last valid mesh.

## Phase 2 — Hessian and metric (done)

- `--hessian quad` (default): per vertex, weighted quadratic least squares on a 2-ring stencil in whitened local
  coordinates (offsets scaled by Cov^-1/2, so stretched BL quads are as well conditioned as isotropic cells), Hessian
  mapped back by W^T H W. Computed on the full mesh before the outer region is extracted (interface vertices see the
  layer). Equilibrated 5x5 condition number checked: > 1e8 or < 6 points -> 3-ring refit -> else AdaptError.
  On the 100k cylinder: stencil 8..24 points, cond max 60, no refits.
- Manufactured tests (structured stretched mesh and hybrid adapted mesh): linear -> |H| < 3e-10; quadratic exact to
  1e-10 at all nodes incl. boundary, corners and the quad/triangle interface; the original `lsq2` is off by 76-135%
  on the same quadratic (largest at the boundary and in stretched cells). Smooth field: error decreases with h
  (interior 9.7e-3 -> 2.9e-3 -> 8.0e-4, boundary 7.2e-2 -> 3.6e-2 -> 1.6e-2 for 61x31 -> 121x61 -> 241x121).
- `--combine intersect`: simultaneous-reduction intersection (tests: idempotent, symmetric, contains both).
- `--symmetric`: mirrored-field Hessians from `mirror_hessian` (verified equal to recovering the mirrored field).
- Equal-budget comparison (`compare_metrics.py`, input = first-order solution on the 100k base mesh, target 100k,
  score = P1 interpolation error of the converged first-order 0.5M solution, relative to its range; this is a mesh
  representation measure, not a solution-accuracy claim): see `../metric_compare/COMPARE.txt`.
  - All adapted meshes vs the unadapted structured mesh: Mach / T_tr / Density L1 error 5-6x lower, shock-band L1
    6-8x lower, max error 6-9x lower. T_ve error rises (L1 1.8e-6 -> 6-10e-6, all tiny; frozen case).
  - `quad` vs `lsq2` (both summing Mach+T): shock-band L1 22-23% lower, Density max 28% lower, min angle 1.1 -> 2.5 deg.
  - Among `quad` variants (sum/intersect; 2 or 4 sensors) differences are <= 5% in L1, the size of the node-count
    spread (100.6k-103.8k): no measurable benefit from intersection or the extra sensors on this case.
  - Default kept: `--hessian quad --combine sum --fields Mach,Temperature_tr`.

## Findings so far (details in ../PROGRESS.md)

- v1 (all triangles, Mach from the first-order solution): large spurious separated region on the aft wall reaching
  the supersonic outlet (100% subsonic, 3306/4220 reversed-flow points within 4 mm; original mesh 4/1025, uniform
  0.5M 90/5137) -> outlet BC ill-posed, stall at rms -6.8. Cause: wall quad layers replaced by stretched triangles.
- v2: first order converges to -8 on the adapted mesh (CFL at 25), aft wall / outlet identical to the original mesh.
- Mesh asymmetry produced a kink in the shock on the stagnation line -> `--symmetric` option.
- Second order: post-shock streaks are a scheme issue, also present on the uniform 0.5M quad mesh. On the 100k base
  mesh: AUSM + Venkatakrishnan 0.05 (the case's setting) diverges; AUSM + Venkatakrishnan-Wang and AUSM+M + Wang
  diverge; AUSM + Venkatakrishnan K = 1 survives with streaks (heat flux swing 132%); MSW + Venkatakrishnan-Wang
  is clean while the limiter is active, but diverges later (one-sided hot spot near the shoulder, T ~ 60,000 K) both
  with limiter freezing (from ~2600) and without it (from ~3000): open, Phase 5.

## Known limitations / open items (review welcome)

- No solution transfer between cycles (each cycle restarts from freestream).
- Base mesh must be the structured generator output (layer = rows 0..K by node id); not a general BL detector.
- Slivers: min angle 2.5-2.8 deg with `quad` (0.35 deg with the original outer-only recovery): Phase 3.
- `--symmetric` assumes the current mesh is symmetric (true for the base mesh and for `--symmetric` outputs).
- Only 2-D; MMG is serial (6 s at 100k). Omega_h (Kokkos/GPU) is a candidate for 3-D / large meshes.
