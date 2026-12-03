# CUBRC 25/55 deg double cone (LENS-I Run 35): mesh, SU2 set-up and MMG adaptation

Axisymmetric laminar hypersonic flow of nitrogen over a sharp 25/55 deg double cone. The fore-cone has an attached
shock. The aft-cone has a detached bow shock. Their interaction separates the boundary layer near x ≈ 0.05 m; the flow
reattaches on the aft-cone, where the heat flux peaks. This is a standard validation case for shock/boundary-layer
interaction and wall heating.

## Files

| File | Purpose |
|---|---|
| `run_case.sh` | Driver. Steps: mesh → first order → second order → MMG adaptation (wall layers kept) → first and second order on the adapted mesh |
| `common_pg.cfg.in` | Perfect-gas N2 (SU2 compressible solver, CPU) |
| `common_nemo.cfg.in` | NEMO two-temperature N2 with frozen chemistry (GPU through `ENABLE_KOKKOS`) |
| `order1.cfg.in`, `order2.cfg.in` | First order (AUSM, CFL 1→20) and second order (MUSCL, Venkatakrishnan-Wang, limiter freeze) |
| `../../scripts/make_double_cone_mesh.py` | Structured quad mesh generator |
| `../../scripts/su2_mmg_adapt_layers.py` | MMG2D metric adaptation that keeps the structured wall layers unchanged, for any geometry |

## Run

```bash
# perfect gas, CPU, 10 MPI ranks
SU2_CFD=/path/to/SU2_CFD NP=10 ./run_case.sh ~/dc_run pg
# NEMO two-temperature, GPU build
SU2_CFD=/path/to/build-perf-cuda/SU2_CFD/src/SU2_CFD ./run_case.sh ~/dc_run_nemo nemo
```

Every step writes its own folder: `o1`, `o2`, `a1_o1` and `a1_o2`. A finished step is marked `DONE` and is skipped on a
re-run. `RUN.log` collects one summary line per step. To redo a step, delete its folder. These environment variables
set the options: `NI`, `NJ`, `DS1`, `LAYERS`, `FREEZE`, `TARGET` and `MMG` (see the header of `run_case.sh`).

To make the mesh only:

```bash
python3 ../../scripts/make_double_cone_mesh.py mesh.su2 --ni 601 --nj 201 --ds1 2.5e-6
```

To adapt from any converged solution on that mesh:

```bash
python3 ../../scripts/su2_mmg_adapt_layers.py mesh.su2 flow.vtu adapted.su2 --ni 601 --layers 40 \
    --target-nodes 120000 --fields Mach,Pressure --norm-p 1 --max-aniso 5 --hmin 5e-5 --hmax 0.01
```

## Geometry (defaults of `make_double_cone_mesh.py`)

| Part | Value | Source |
|---|---|---|
| Fore-cone | 25 deg; slant length 101.6 mm (4 in) → axial 92.08 mm, junction radius 42.94 mm | Axial 92.09 mm appears in Ching et al., JCP 376 (2019) |
| Aft-cone | 55 deg; slant length 101.6 mm → shoulder at x = 150.36 mm, r = 126.17 mm | Literature description of "two equal-length conical sections (L = 10.16 cm)" |
| Afterbody | 30 mm cylinder | **Assumption**; `--lcyl` |
| Tip | sharp | |

**Check the aft-cone length and the afterbody against your model drawing.** Both can be set with `--l2` and `--lcyl`.
The separation and reattachment lie on the two cones, ahead of the shoulder.

## Mesh

- **Default size:** 601 × 201 = 120,801 nodes, all quads. The node id is `j*Ni + i`; this numbering is what the
  layer-keeping adapter relies on.
- **First wall cell:** 2.5 µm. This matches the coarse grid of ARL-MR-1087; that report's fine grid uses 0.2 µm.
- **Grid lines:** the j lines are marched outward along the smoothed normal of the previous layer, so they leave the
  wall at right angles. The smoothing grows with distance so the concave 25/55 junction does not fold.
- **Checks:** the generator verifies every quad (area, angles) and refuses to write an invalid mesh. Default mesh:
  minimum angle 46 deg, first spacing 2.50e-6 m, 0 deg skew at the wall. Domain normal height up to 0.16 m (`--H`),
  so the aft-cone bow shock leaves through the outlet, not the farfield (it hit the farfield with 0.12).
- **Markers:**

  | Marker | Location | SU2 condition |
  |---|---|---|
  | `Inlet` | straight line ahead of the tip | `MARKER_FAR` |
  | `Axis` | x < 0 | `MARKER_SYM` |
  | `Wall` | body | isothermal, 296.11 K |
  | `Outlet` | vertical, at the end of the afterbody | supersonic outlet |
  | `Farfield` | last marched layer | `MARKER_FAR` |

## Flow conditions: LENS-I Run 35, frozen-vibration inflow

The values come from Table 1 of SAND2023-07135J, which uses the frozen inflow of Nompelis et al.

| Quantity | U∞ | ρ∞ | T∞ | T_v∞ | p∞ = ρRT | M∞ | T_wall | Gas |
|---|---|---|---|---|---|---|---|---|
| Value | 2545 m/s | 5.848e-4 kg/m³ | 98.27 K | 2562 K | 17.06 Pa | 12.59 | 296.11 K | N2 |

The original CUBRC numbers assumed thermal equilibrium. The nozzle flow is vibrationally frozen, so the vibrational
energy plays little part in the wall pressure and heat flux, and the published simulations of Run 35 use an
ideal-gas model. That is why `pg` is the default. `nemo` carries the frozen T_v = 2562 K explicitly.

## Adaptation (`su2_mmg_adapt_layers.py`)

- **What is kept and what is adapted:** the first `--layers` wall rows (default 40, about 0.2–0.25 mm above the wall)
  stay as the original quads. Outside them, MMG2D triangles follow the Hessian metric of Mach and pressure.
- **Metric:** the multiscale Lp metric (`--norm-p 1`), anisotropy capped at 5. This was the best set-up in our
  cylinder and wedge studies.
- **Interface:** row K is a required (unchanged) interface, so the layer joins conformingly.
- **Markers:** all markers are kept.
- **Checks:**
  - input and output are validated (positive areas, markers, domain area preserved exactly);
  - the interface must survive intact;
  - the output is re-adaptable with the same `--ni` / `--layers`.
- **Test result:** adapting a first-order perfect-gas solution on the default mesh gives 119,016 nodes: 24,641 kept in
  the layer plus 94,375 adapted, as 24,000 quads and 188,378 triangles, with the area identical to the input.

## Lessons from the cylinder study (PROGRESS.md, 2026-12-02)

1. **The outlet must not cut separated or reversed flow.** A supersonic outlet on a separating boundary layer crashed
   every second-order run. Here the outlet sits at the end of an attached afterbody. If you shorten `--lcyl` to 0, or
   see reverse flow at the outlet, use `MARKER_OUTLET= (Outlet, p)` instead.
2. **Second order needs a limiter freeze.** Venkatakrishnan-Wang keeps switching, so the residual cycles between about
   −5 and −8. Freezing it (`LIMITER_ITER`) once the residual is near −8 converges to −11. Set `FREEZE` to that iteration
   for this case; the second-order run counts iterations from 0.
3. **Adaptation is not a substitute for wall resolution.** The heat flux depends on the wall layer, which the adapter
   keeps. Adaptation sharpens the shocks and the separation and reattachment region.

## Known issues

| Issue | Workaround |
|---|---|
| **NEMO axisymmetric diverged on our 15/30 deg biconic, first order, on CPU, GPU and stock SU2 8.6.0.** Perfect gas and planar NEMO converge on the same mesh. The NEMO axisymmetric path is under investigation. | Use `pg` first. Watch `NONPHYSICAL_POINTS` and the residual. |
| Viscous NEMO with an exactly-zero species mass fraction gives NaN at iteration 1. | The trace 1e-5 in `GAS_COMPOSITION`. |
| `run_case.sh` starts the adapted-mesh run from the freestream; there is no solution transfer yet. | The adapted run costs as much as the base run. |

## References

- Sandia, *An Assessment of the Laminar Hypersonic Double-Cone Experiments in the LENS-XX*, SAND2023-07135J (Table 1, Run 35 frozen inflow).
- Sandia, SAND2018-13668C (LENS-XX double-cone validation).
- Nompelis, Candler, Holden, *Effect of vibrational nonequilibrium on hypersonic double-cone experiments*, AIAA J. 41(11), 2003.
- Ching et al., *Shock capturing for discontinuous Galerkin methods ...*, JCP 376 (2019) 54–75 (L = 0.09209 m).
- ARL-MR-1087, *Toward high-enthalpy simulations for hypersonic applications: the double cone test case*.
