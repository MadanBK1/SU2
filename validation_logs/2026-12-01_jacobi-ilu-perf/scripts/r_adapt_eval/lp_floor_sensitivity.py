"""Sensitivity of metric_lp.metric_from_hessian to its relative eigenvalue floor (applied before det normalisation).
Share of the node budget (metric complexity) placed in the shock band vs the shock layer, per p and floor."""
import os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(H)
sys.path[:0] = [os.path.join(S, "r_adapt_review"), S]
from metric_lp import metric_from_hessian
from hessian import quad_hessian, abs_metric
from su2_mmg_adapt import read_vtu
from su2_mmg_adapt_bl import read_mesh
mesh, vtu = sys.argv[1:3]
P, E, _ = read_mesh(mesh); _, vf = read_vtu(vtu)
nl = 46 * 401
Hs = 0
for f in ("Mach", "Temperature_tr"):
    v = np.asarray(vf[f], float); Hh, g = quad_hessian(P, E, v / np.ptp(v)); Hs = Hs + abs_metric(Hh)
    if f == "Mach": gm = np.linalg.norm(g, axis=1)
T = np.concatenate([[e[[0, 1, 2]], e[[0, 2, 3]]] for e in E])
a = 0.5 * np.abs(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]))
vol = np.bincount(T.ravel(), np.repeat(a / 3, 3), len(P))
out = np.arange(len(P)) >= nl                                  # outer region (what MMG would remesh)
r = np.hypot(P[:, 0], P[:, 1]); band = out & (gm * np.sqrt(vol) > np.quantile((gm * np.sqrt(vol))[out], 0.95))
layer = out & ~band & (P[:, 0] < 0) & (r < 0.05 + 0.034) & (np.abs(P[:, 1]) < 0.06)   # subsonic shock layer (front)
print("p      floor   shock-band share  shock-layer share  h_min mm  (band = top 5%% |grad M|h, %d nodes)" % band.sum())
for p in (1.0, 2.0, np.inf):
    for fl in (1e-10, 1e-8, 1e-6, 1e-4):
        m, C = metric_from_hessian(Hs[out], vol[out], 82000, 1e-5, 0.02, 5, p, fl)
        d = np.sqrt(np.maximum(m[:, 0] * m[:, 2] - m[:, 1] ** 2, 0)) * vol[out]
        hmin = 1 / np.sqrt(np.linalg.eigvalsh(np.stack([np.stack([m[:, 0], m[:, 1]], 1), np.stack([m[:, 1], m[:, 2]], 1)], 1))[:, 1].max())
        print("%-5s %7.0e  %8.1f%%  %15.1f%%  %10.4f" % (p, fl, 100 * d[band[out]].sum() / C, 100 * d[layer[out]].sum() / C, 1e3 * hmin))
