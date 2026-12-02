#!/usr/bin/env python3
"""Independent diagnostics of r_adapt_review/structured_r_adapt.py on the real cylinder mesh and solution.
usage: diag_radapt.py base.su2 flow.vtu adapted.su2 --ni 401 --nj 251 --layers 45 [--width 0.002 ...]"""
import argparse, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(H)
sys.path[:0] = [os.path.join(S, "r_adapt_review"), S]
from structured_r_adapt import read_structured, ray_parameters, detect_shock, quality
from su2_mmg_adapt import read_vtu
from su2_mmg_adapt_bl import read_mesh
from adapt_checks import validate_mesh
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("vtu"); ap.add_argument("adapted")
ap.add_argument("--ni", type=int, default=401); ap.add_argument("--nj", type=int, default=251)
ap.add_argument("--layers", type=int, default=45); ap.add_argument("--width", type=float, default=0.002)
a = ap.parse_args(); K = a.layers
B, _, _ = read_structured(a.base, a.ni, a.nj); Q, _, _ = read_structured(a.adapted, a.ni, a.nj)
t0, L = ray_parameters(B, B); tq, _ = ray_parameters(Q, B)
_, vf = read_vtu(a.vtu); M = np.asarray(vf["Mach"], float).reshape(a.nj, a.ni)
peak, ok = detect_shock(t0, L, M, K, a.width, 0.05, 1)
print("detected columns %d / %d; undetected at i = %s" % (ok.sum(), a.ni, np.where(~ok)[0][:20]))
# where is the Mach = 1.75 crossing on each ray (physical shock proxy) vs detected peak (max smoothed dM/ds)
xs = []
for i in range(a.ni):
    s = t0[:, i] * L[i]; m = M[:, i]; k = np.where((m[:-1] < 1.75) & (m[1:] >= 1.75))[0]
    xs.append(np.interp(1.75, m[k[0]:k[0] + 2], s[k[0]:k[0] + 2]) if len(k) else np.nan)
xs = np.array(xs); dp = peak * L - xs
c = a.ni // 2
print("stagnation ray: detected peak %.2f mm from wall, Mach=1.75 crossing %.2f mm (diff %.2f mm)"
      % (1e3 * peak[c] * L[c], 1e3 * xs[c], 1e3 * dp[c]))
print("peak - Mach1.75 crossing over detected columns: median %.2f mm, max |.| %.2f mm"
      % (1e3 * np.nanmedian(dp[ok]), 1e3 * np.nanmax(np.abs(dp[ok]))))
# radial spacing at the shock: before and after
def spacing_at(t, i, sc):
    s = t[:, i] * L[i]; j = np.searchsorted(s, sc); return s[j] - s[j - 1]
for i in (c, c + 100, c + 150):
    print("ray i=%d (%.0f deg from stagnation): radial spacing at shock %.3f mm -> %.3f mm; nodes within +-2 mm: %d -> %d"
          % (i, 180.0 * (i - c) / (a.ni - 1) * 1.0, 1e3 * spacing_at(t0, i, xs[i]), 1e3 * spacing_at(tq, i, xs[i]),
             np.sum(np.abs(t0[:, i] * L[i] - xs[i]) < 2e-3), np.sum(np.abs(tq[:, i] * L[i] - xs[i]) < 2e-3)))
# alignment: on the adapted mesh, which grid row j holds the shock (Mach=1.75 crossing) on each detected ray
rowpos = np.array([np.interp(xs[i], tq[:, i] * L[i], np.arange(a.nj)) for i in range(a.ni)])
sel = ok & np.isfinite(rowpos); r0 = np.array([np.interp(xs[i], t0[:, i] * L[i], np.arange(a.nj)) for i in range(a.ni)])
print("shock crossing row index (alignment; constant = aligned): base %.1f..%.1f (spread %.1f rows), adapted %.1f..%.1f (spread %.1f rows)"
      % (r0[sel].min(), r0[sel].max(), np.ptp(r0[sel]), rowpos[sel].min(), rowpos[sel].max(), np.ptp(rowpos[sel])))
# lateral discontinuity of displacement (shear) between neighbouring columns
d = (tq - t0) * L[None]
jump = np.abs(np.diff(d, axis=1)).max()
print("max displacement %.2f mm; max lateral displacement jump between neighbouring columns %.3f mm" % (1e3 * np.abs(d).max(), 1e3 * jump))
q0, g0, A0 = quality(B); q1, g1, A1 = quality(Q)
print("quality: min scaled corner Jacobian %.3f -> %.3f; max radial ratio %.3f -> %.3f" % (q0, q1, g0, g1))
P, E, Mk = read_mesh(a.adapted); P0, E0, M0 = read_mesh(a.base)
s = validate_mesh(P, E, Mk, ref_area=validate_mesh(P0, E0, M0)["area"])
print("validate_mesh: OK (%d nodes, %d quads, area %.10e)" % (s["nodes"], s["quads"], s["area"]))
