# SU2-NEMO structured adaptation prototype

Target: MadanBK1/SU2, `wip/jacobi-ilu-perf`, base commit `438714ee58`, scripts directory `validation_logs/2026-12-01_jacobi-ilu-perf/scripts`.

This package is a standalone experimental implementation for review. No SU2 solver source or existing adaptation scripts are changed by this commit. The four Python files are in the `r_adapt_review` subdirectory. NumPy is required; r-adaptation additionally imports the existing `su2_mmg_adapt.read_vtu` and `adapt_checks.check_vtu_matches_mesh` functions. To run the examples from any case directory, set `SCRIPTS` to the absolute path of the parent scripts directory, export `PYTHONPATH="$SCRIPTS/r_adapt_review:$SCRIPTS${PYTHONPATH:+:$PYTHONPATH}"`, and replace the Python script filename in each command with its absolute path under `$SCRIPTS/r_adapt_review`. Alternatively, copy the four Python files into the scripts directory as originally intended. No additional mesh library is needed for the structured controls. Run each experiment in a separate case directory. All output mesh names must be new.

## 1. Topology controls: no node movement

```bash
for mode in forward backward alternating; do
  python3 structured_controls.py split base.su2 split_${mode}.su2 \
    --ni 401 --nj 251 --layers 45 --diagonal "$mode"
done
```

The first 45 radial intervals remain quads; the outer quads are split by the selected diagonal. The NPOIN section and markers are preserved byte-for-byte. Equal node count is intentional; element/edge counts and solver cost will differ. Run the same first-order configuration, initial freestream and stopping gate as the baseline. Do not infer a topology effect until the solution, output convergence and actual run times are compared.

## 2. Structured r-adaptation: shock and shock-layer resolution

```bash
python3 structured_r_adapt.py base.su2 flow.vtu radapt_1.su2 \
  --base base.su2 --ni 401 --nj 251 --layers 45 \
  --field Mach --direction 1 --width 0.002 \
  --shock-fraction 0.18 --layer-fraction 0.18 --relaxation 0.6
```

The input VTU must belong to the input mesh and contain a scalar point field. The field is normalized by its global range; a smoothed positive radial gradient identifies a shock candidate, with a minimum finite jump over a local window. For a pressure field use `--field Pressure --direction -1` if that field exists and the pressure decreases moving outward. Neither detector is guaranteed to distinguish shocks from all other strong gradients. Inspect candidate output and flow contours; the algorithm reports coverage but does not output a shock curve file. The post-shock interval is a geometric proxy, not an explicit Mach < 1 classification.

On each ray, define `t` as the original straight ray coordinate (0 at wall, 1 at farfield). Let `a=t_K`, `s` be the detected shock coordinate, and `F0` be the original outer-grid index CDF. The normalized Gaussian CDF `Fs` concentrates resolution about `s` with physical width 2 mm. `Fl=clip((t-a)/(s-a),0,1)` preserves resolution through the post-shock region. Equidistribute the weighted CDF:

```
F = (1-ws-wl)*F0 + ws*Fs + wl*Fl
new_t[j] = inverse_F(j/(Nj-K-1))
```

Apply tangential smoothing, taper displacements near fixed outlet rays, and relax toward the target from the current mesh. Backtracking rejects negative/poor corner Jacobians, excessively abrupt radial grading, and area changes. Original node count, point indexing, quad connectivity, wall, farfield, outlet rays and first K rows remain unchanged. The baseline distribution is always the anchor; repeated cycles do not simply compound the previous monitor.

For a second cycle, solve `radapt_1.su2` first and use its actual output VTU:

```bash
python3 structured_r_adapt.py radapt_1.su2 radapt_1_flow.vtu radapt_2.su2 \
  --base base.su2 --ni 401 --nj 251 --layers 45
```

Parameters are experimental; suggested screening `ws,wl = (0.15,0.15), (0.25,0.15), (0.15,0.25)` with widths 1, 2, 4 mm. Avoid an exhaustive sweep until topology controls finish. Report actual accepted relaxation and mesh-quality stats. Run the existing independent `validate_mesh`/`mesh_quality.py` checks as well before CFD. Equal-node comparison first; equal-cost comparison after remapping.

## 3. Wall-spacing control, independently of shock adaptation

```bash
python3 structured_controls.py wall base.su2 wall_half.su2 \
  --ni 401 --nj 251 --layers 45 --first-scale 0.5
python3 structured_controls.py wall base.su2 wall_quarter.su2 \
  --ni 401 --nj 251 --layers 45 --first-scale 0.25
```

This changes only interior near-wall nodes (rows 1 through K-1), preserves the layer thickness and outer mesh, and enforces geometric spacing. Outlet rays remain fixed, with a smooth lateral taper. The specified first-spacing ratio applies in the untapered interior. It is rejected when geometric spacing, growth, or mesh quality is infeasible. The first experiment deliberately holds the number of layers fixed; changing K is a separate test, since changing layer thickness or moving the interface confounds spacing effects. Once wall spacing is selected, use the selected wall mesh as `--base` for r-adaptation. This is not an automatic boundary-layer thickness detector. Compare temperature-gradient and heat-flux distributions, not just residuals. Use the actual SU2 heat-flux definition for the chosen NEMO wall model.

## 4. Integrate the Lp metric in current MMG script

`metric_lp.py` implements regularized determinant normalization, anisotropy/size constraints and bisection on log-complexity. To preserve existing behavior, use it only when `--norm-p` is supplied. Apply these edits to a WIP copy of `su2_mmg_adapt_bl.py`:

1. Add `from metric_lp import metric_from_hessian` after the existing imports.
2. Add `norm_p=None` to the end of the `metric(...)` function signature. Immediately after `Hs = combine(Habs, how)`, insert:

```python
    if norm_p is not None:
        return metric_from_hessian(Hs, vol, N, hmin, hmax, aniso, float(norm_p))
```

3. In argparse, add:

```python
    ap.add_argument('--norm-p', choices=['1','2','4','inf'], default=None)
```

4. Pass `a.norm_p` after `a.combine` at the call to `metric(...)` inside the MMG attempt loop. Keep the old code as the default. `--norm-p inf` uses the new regularized implementation and is not strictly identical to the unregularized legacy path.

Example after these edits:

```bash
python3 su2_mmg_adapt_bl.py base.su2 flow.vtu mmg_p1.su2 \
  --base base.su2 --ni 401 --layers 45 --target-nodes 100000 \
  --fields Mach,Temperature_tr --combine sum --norm-p 1 \
  --max-aniso 5 --hgrad 1.3 --workdir mmg_p1_work
```

Keep the existing outer MMG feedback loop for realized node count. Log deviations after the last attempt and reject candidate meshes outside the budget tolerance. The regularization floor is a relative eigenvalue floor (`1e-8` of the combined Hessian peak); test sensitivity to it if needed. These are interpolation-based metrics, not truncation-error estimates.

## 5. Solver-side next implementation: truncation-error diagnostic (not included as executable SU2 code)

First use the finer 0.5M field restricted to the structured, split and adapted candidates. Map the same conservative state (species densities, momenta, total energy and vibrational-electronic energy) with physical-space point-in-element interpolation, check thermodynamic admissibility, and recompute primitives with the existing NEMO thermodynamics. A production conservative remap requires old/new SU2 dual-cell intersections. Do not match states by node ID after coordinates move. Avoid adding a new numerical flux just to estimate defects.

Add an opt-in residual-only diagnostic at the appropriate SU2 NEMO residual assembly entry point, after boundary/halo state updates and before pseudo-time, implicit Jacobian or solver updates. Evaluate the actual spatial residual including inviscid, viscous, applicable source and boundary contributions. Export raw per-equation defects, control-volume sizes and global IDs. Confirm sign and scaling against the solver's residual implementation; avoid a double volume division. Check zero/near-zero residual of a converged state and a manufactured smooth solution before testing shock cases. Compute volume-weighted norms of equation-scaled defects and regional maps; the finer solution is not exact, and a captured discontinuity can dominate pointwise defects. Treat this as a diagnostic before selecting a metric from it. An adjoint-weighted defect requires a separately verified adjoint for the actual NEMO residual and output functional. No C++ entry point or GPU residual API is assumed to be verified here.

## 6. Driver acceptance and validation

- Run the topology-only controls first; preserve the original first-order scheme and freestream start for causal comparison.
- Compare r-adaptation, wall-only redistribution and Lp MMG at the same node count, then compare time-to-accuracy when restart transfer is available.
- Check all active equation residuals and stabilized output histories; the current density-only -8 gate is not sufficient on its own. Inspect thermodynamic admissibility and outlet condition.
- For identical meshes test achieved linear residual vs requested tolerance, Jacobi-ILU sweeps, FGMRES limits and CFL independently. Record wall time with adaptation and interpolation included.
- Accept a candidate only when mesh validity, solver convergence and an independently justified accuracy indicator are satisfied. Compare against the finer reference and a systematic grid family; cycle-to-cycle agreement is not proof of convergence. Suggested provisional output thresholds: drag 0.25%, shock position 0.5%, heat flux 1–2%; adjust to observed reference uncertainty and project goals.
- Save each accepted mesh/solution, keep prior accepted state for rollback, cap failed trials. Do not overwrite production configs or merge into the main Kokkos branch.

## 7. Tests and limitations

Run `python3 test_adaptation.py`. Five synthetic tests cover metric complexity/SPD/cap, invalid input, mesh I/O and topology variants, wall spacing, and r-adaptation with repeated cycles. A separate synthetic 401x251 run uses the same analytic cylinder geometry and stretching as the generator. No actual SU2 run, physical CFD field, MMG run, NEMO restart writing, residual extraction, adjoint, GPU implementation or solution transfer was tested or implemented here. The structured algorithm is limited to straight radial rays and the generator's ordering/connectivity, not arbitrary CAD geometries. It freezes outlet rays and may not improve shock alignment enough; if it fails, consider a full elliptic/optimization-based mesh movement solver with tangential motion. The synthetic tests verify numerical mechanics, not drag or heat-transfer accuracy.
