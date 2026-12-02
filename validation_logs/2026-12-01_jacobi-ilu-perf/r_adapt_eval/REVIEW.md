# Technical review: ChatGPT r-adaptation prototype (commit ea319fd, `scripts/r_adapt_review/`)

Scope: `README.md`, `structured_r_adapt.py`, `metric_lp.py`, `structured_controls.py`, `test_adaptation.py`.
Evidence: real 100,651-node cylinder mesh (401x251, 45 wall layers, Mach 3 viscous frozen AIR-5) and 13 controlled CFD runs
(`radapt_cfd.sh`, same first-order GPU configuration, freestream start, -8 gate) plus deep-converged restarts (`deep_conv.sh`).
Reviewed 2026-12-02. Nothing was merged; all work is on `wip/jacobi-ilu-perf`.

## Verdict

The prototype is mathematically sound and very cheap (2 s per adaptation, O(N)), and it is the first adaptation tested
here that is **not worse** than the hand-built structured mesh. Its effect is small: same drag, about 25% lower Mach-field
L1 error, 10 to 30% more solver iterations. It is tied to one structured topology and is not a route to general
geometries or shape optimisation. Its synthetic tests pass but do not exercise the failure modes below.
Its `metric_lp.py` (multiscale Lp metric) is the most valuable piece: wired into our MMG tool as the opt-in `--norm-p`,
it halved MMG's drag error (+3.2% to +1.5%).

## Point-by-point review

| # | Topic | Finding | Evidence | Severity |
|---|---|---|---|---|
| 1 | r-adaptation mathematics | 1-D equidistribution along straight rays from the wall is correct. Rays stay straight; output meshes are valid. | `diag_radapt.py`: all output meshes pass `validate_mesh` (positive area, manifold, markers, area equal). | OK |
| 1b | Step size | The target spacing violates the growth limit 1.5, so the step backtracks to 0.3 (relaxation 1.0) / 0.5 (default 0.6). Spacing at the shock goes 0.616 to 0.465 mm only; +1 node within +-2 mm of the shock. | `diag2.py` | Major (weak effect) |
| 2 | Shock detection | Correct: symmetric; stagnation-line shock within 0.09 mm of the Mach 1.75 crossing. | `diag_radapt.py` | OK |
| 2b | Grid alignment | Not enforced: each column puts the shock at a different j index, so the shock still cuts j-lines. | `diag2.py` | Medium |
| 2c | Undetected columns (B1) | Columns with no detected shock get zero displacement next to columns that move: abrupt jump in the j-line shape. | `diag2.py` | Medium (bug) |
| 2d | Monitor width | Fixed 2 mm band; peak smoothing done in the ray parameter t, not physical distance. | code reading | Minor |
| 3 | Wall redistribution | `redistribute_wall` rejects the real mesh (interface spacing ratio 1.506 / 2.04 > 1.5). Replaced by `r_adapt_eval/wall_2sided.py` (log-quadratic spacing law, both end spacings matched). | `radapt_cfd.sh` section 4 | Major (bug) |
| 3b | Heat flux | Wall spacing **is** the heat-flux lever once runs are converged: first cell 0.5x gives HF -0.4% vs -3.2% (deep-converged, vs extrapolated reference). r-adaptation itself does not change HF. | `deep_conv/RESULT.md` | Key result |
| 4 | Lp metric | `metric_from_hessian` matches the standard multiscale formula M ~ det(|H|)^(-1/(2p+2)) |H|; complexity scaling correct; floor-insensitive for relative floors <= 1e-6. Budget share in the shock band: p=inf 96%, p=2 84%, p=1 69%. | `lp_floor_sensitivity.py` | OK |
| 4b | Error handling | Raises `ValueError`, not the tool's `AdaptError`, so drivers misclassify failures. Wrapped in our `metric()`. | code reading | Minor (fixed) |
| 4c | Anisotropy cap | Cap is applied after normalisation, so the achieved complexity drifts from the target. Should be applied before (and re-normalised). | code reading | Minor |
| 5 | Quality checks | The area check cannot fail (it compares a quantity with itself); the Jacobian limit is lenient (~8.6 deg). No skew / orthogonality check matching SU2's dual-volume metrics. | code reading, `QUALITY.md` | Medium (bug) |
| 5b | Repeated adaptation | Cycle 2 changes nothing measurable (CD +1.15%, stand-off 36.20 mm, same as cycle 1). | `ACCURACY.md` | Info |
| 6 | SU2 vertex-centred FV | Node motion keeps quads, so SU2 dual-CV orthogonality stays high (min 19-36 deg vs base 36 deg; MMG Lp 19.5-20.8 deg) and face aspect ratio unchanged. Compatible. | `QUALITY.md` | OK |
| 7 | General geometry / shape optimisation | Requires a single structured block with rays from the wall; no topology change; not differentiable as written. Not suitable without a redesign. | code reading | Limitation |
| 8 | Efficiency | 1-2 s per adaptation on 100k nodes; MMG takes 37 s. Linear in N. | `TIMES.txt` | OK |

## Controlled CFD (100,651 nodes, first order, -8 gate)

| run | CD vs 0.5M | stand-off mm (ref ~35.5) | Mach L1 | iters | solve s |
|---|---|---|---|---|---|
| base structured | +1.12% | 36.32 | 3.82e-3 | 2006 | 158 |
| split controls (3 diagonals) | +1.01..+1.26% | 36.17-36.31 | 4.2-5.0e-3 | 1679-2111 | 170-198 |
| r-adapt default / relax 1 / ws25 / wl25 / cycle 2 | +1.11..+1.15% | 36.20-36.22 | 2.83-3.11e-3 | 2204-2620 | 171-196 |
| wall 0.5x / 0.25x (two-sided fix) | +1.00% / +1.06% | 36.32 | 3.8e-3 | 2027 / 2048 | 158 |
| wall 0.5x + r-adapt | +1.04% | 36.21 | 2.86e-3 | 2515 | 188 |
| MMG Lp1 / Lp2 (aniso 5) | +1.53% / +1.99% | 36.03 / 36.18 | 2.49e-3 / 3.13e-3 | 2813 / 3184 | 301 / 339 |
| MMG legacy L-inf (earlier default) | +3.22% | 36.64 | 4.89e-3 | 4077 | 394 |

HF in this table is omitted on purpose: at rms[Rho_0] = -8 wall heat flux is not iteratively converged (the 0.5M reference
was 22% high). Deep-converged values are in `deep_conv/RESULT.md`; see the section below.

## Deep-converged reference (rms -10.5 to -11)

Structured family HF 1009.1 / 1044.1 / 1060.9 / 1065.2 and CD 0.12845 / 0.12662 / 0.12542 / 0.12521 (25k / 100k / 0.5M / 0.8M).
First-order extrapolation: CD ~0.1244 (two independent pairs agree to 2e-5), HF ~1075-1081.

| run (100k, deep-converged) | HF vs 0.8M | CD | stand-off mm (0.8M 35.77) | Mach L1 vs 0.8M |
|---|---|---|---|---|
| base structured | -2.0% | 0.12662 | 36.36 | 3.16e-3 |
| wall 0.5x | +0.8% | 0.12659 | 36.36 | 3.15e-3 |
| wall 0.25x | +2.4% | 0.12660 | 36.36 | 3.15e-3 |
| r-adapt relax 1 | -2.0% | 0.12655 | 36.25 | 2.09e-3 |
| MMG Lp1 | -2.0% | 0.12699 | 36.08 | 1.81e-3 |
| MMG legacy L-inf | -2.0% | 0.12899 | 36.68 | 4.23e-3 |

Against the extrapolated HF (~1075-1081): base -3.2%, wall 0.5x -0.4%. Adaptation (either kind) leaves HF unchanged;
only wall spacing moves it. r-adaptation improves the field (Mach L1 -34%) at unchanged drag.

## Proposed corrections (priority order)

1. Wall: replace `redistribute_wall` with the two-sided law (`wall_2sided.py`); expose the first-cell scale. Largest
   accuracy gain found (HF error 3.2% to 0.4%).
2. Make the monitor growth-feasible: choose band width / weight from the growth limit so the step is not backtracked to 0.3.
3. Enforce alignment: fix the shock j-index per column (or blend toward it), so j-lines follow the shock.
4. Taper the displacement into undetected columns (B1) instead of a jump to zero.
5. Real quality checks: signed area against the input, SU2-style dual-CV orthogonality / skew limits, fail with AdaptError.
6. Apply the anisotropy cap before Lp normalisation; raise AdaptError from `metric_lp`.
7. Tests: add the real-mesh cases (interface ratio > 1.5, undetected columns, growth-limited step) to `test_adaptation.py`.
