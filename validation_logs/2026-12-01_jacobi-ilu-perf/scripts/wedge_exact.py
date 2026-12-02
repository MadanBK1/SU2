#!/usr/bin/env python3
"""Error of an inviscid Mach 5, 10-degree wedge solution against the EXACT oblique-shock solution.

Frozen air treated as a perfect gas gamma = 1.4 (T2 ~ 560 K: vibrational energy < 1.5% of RT, so the exact state is
accurate to well below the errors measured here). Exact: shock from the ramp corner (0,0) at angle beta; uniform
freestream ahead, uniform state 2 behind.
Measures: shock angle (straight-line fit through the corner of the (p1+p2)/2 crossing on vertical stations),
ramp pressure (mean over 0.3 < x < 0.9) vs p2, area-weighted L1 error of p, Mach vs exact (relative to the jump),
L1 error outside a +-5 mm band around the exact shock (smooth-region accuracy), shock thickness (10-90% width
normal to the shock, from the 0.5 m station).
usage: wedge_exact.py LABEL mesh.su2 run_dir   (or --header)
"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.tri as mtri

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from su2_mmg_adapt import read_vtu            # noqa: E402
from su2_mmg_adapt_bl import read_mesh        # noqa: E402

G, M1, TH = 1.4, 5.0, np.radians(10.0)


def exact():
    f = lambda b: np.tan(TH) - 2 / np.tan(b) * (M1 ** 2 * np.sin(b) ** 2 - 1) / (M1 ** 2 * (G + np.cos(2 * b)) + 2)
    lo, hi = np.arcsin(1 / M1) + 1e-9, np.radians(60)     # weak solution bracket
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if f(lo) * f(m) <= 0: hi = m
        else: lo = m
    b = 0.5 * (lo + hi); Mn = M1 * np.sin(b)
    p21 = 1 + 2 * G / (G + 1) * (Mn ** 2 - 1)
    Mn2 = np.sqrt((1 + 0.5 * (G - 1) * Mn ** 2) / (G * Mn ** 2 - 0.5 * (G - 1)))
    return b, p21, Mn2 / np.sin(b - TH)


HDR = ("| mesh | nodes | iters | solve s | shock angle deg (exact %.3f) | ramp p/p_exact-1 | p L1 | Mach L1 | "
       "p L1 off-shock | shock 10-90%% width mm |")


def final_vtu(run):
    v = [f for f in os.listdir(run) if f.startswith("flow") and f.endswith(".vtu")]
    return os.path.join(run, max(v, key=lambda f: os.path.getmtime(os.path.join(run, f))))


def main():
    b, p21, M2 = exact()
    if sys.argv[1] == "--header":
        print(HDR % np.degrees(b)); print("|" + "---|" * 10); return
    lab, mesh, run = sys.argv[1:4]
    P, E, _ = read_mesh(mesh)
    T = np.concatenate([[e[[0, 1, 2]], e[[0, 2, 3]]] if len(e) == 4 else [e] for e in E])
    _, vf = read_vtu(final_vtu(run))
    p, M = np.asarray(vf["Pressure"], float), np.asarray(vf["Mach"], float)
    p1 = np.median(p[P[:, 0] < -0.04])                    # freestream pressure (inlet region)
    p2 = p1 * p21
    ab = np.abs(0.5 * ((P[T[:, 1], 0] - P[T[:, 0], 0]) * (P[T[:, 2], 1] - P[T[:, 0], 1])
                       - (P[T[:, 1], 1] - P[T[:, 0], 1]) * (P[T[:, 2], 0] - P[T[:, 0], 0])))
    vol = np.bincount(T.ravel(), np.repeat(ab / 3, 3), len(P))
    behind = (P[:, 0] > 0) & (np.arctan2(P[:, 1], np.maximum(P[:, 0], 1e-12)) < b)
    pe = np.where(behind, p2, p1); Me = np.where(behind, M2, M1)
    d = np.abs(P[:, 1] * np.cos(b) - P[:, 0] * np.sin(b))                     # distance to the exact shock line
    off = (d > 0.005) | (P[:, 0] < 0)
    L1 = lambda e, m: float(np.sum(e[m] * vol[m]) / np.sum(vol[m]))
    ep, eM = np.abs(p - pe) / (p2 - p1), np.abs(M - Me) / (M1 - M2)
    tri = mtri.Triangulation(P[:, 0], P[:, 1], T); ip = mtri.LinearTriInterpolator(tri, p)
    xs, ys = [], []
    for x in np.linspace(0.2, 0.9, 15):
        y = np.linspace(np.tan(TH) * x + 1e-4, 0.52, 4000); pp = np.ma.filled(ip(np.full_like(y, x), y), np.nan)
        k = np.where((pp[:-1] >= 0.5 * (p1 + p2)) & (pp[1:] < 0.5 * (p1 + p2)))[0]
        if len(k):
            k = k[-1]; xs.append(x); ys.append(y[k] + (0.5 * (p1 + p2) - pp[k]) * (y[k + 1] - y[k]) / (pp[k + 1] - pp[k]))
    xs, ys = np.array(xs), np.array(ys)
    beta_h = np.degrees(np.arctan(np.sum(xs * ys) / np.sum(xs * xs)))
    # shock thickness normal to the exact shock at x = 0.5
    c = np.array([0.5, 0.5 * np.tan(b)]); nrm = np.array([-np.sin(b), np.cos(b)])
    s = np.linspace(-0.03, 0.03, 6000); q = c[None] + s[:, None] * nrm[None]
    pp = np.ma.filled(ip(q[:, 0], q[:, 1]), np.nan); fr = (pp - p1) / (p2 - p1)
    i10 = np.where(fr > 0.1)[0]; i90 = np.where(fr > 0.9)[0]
    width = (s[i10.max()] - s[i90.max()]) if len(i10) and len(i90) else np.nan
    wall = P[:, 1] <= np.tan(TH) * P[:, 0] + 1e-6
    rw = wall & (P[:, 0] > 0.3) & (P[:, 0] < 0.9)
    r = list(csv.reader(open(os.path.join(run, "history.csv"))))
    v = np.array([[float(x) for x in q_] for q_ in r[1:]])
    print("| %s | %d | %d | %.0f | %.3f | %+.2f%% | %.2e | %.2e | %.2e | %.2f |" % (
        lab, len(P), len(v), v[:, 3].sum(), beta_h, 100 * (np.mean(p[rw]) / p2 - 1), L1(ep, np.ones(len(P), bool)),
        L1(eM, np.ones(len(P), bool)), L1(ep, off), 1e3 * width))


if __name__ == "__main__":
    main()
