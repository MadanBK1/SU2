#!/usr/bin/env python3
"""Biconic (15/30 deg, Mach 5) accuracy report. Exact part: Taylor-Maccoll conical flow on cone 1 (perfect gas
gamma 1.4; frozen air at 220 K: T behind both shocks < 700 K, vibration negligible). Reference part: a fine-mesh run.

Columns: cone-1 shock angle (fit through the tip of the (p_inf + p_shock)/2 crossing on vertical stations
0.03 < x < 0.09) vs TM; cone-1 surface pressure (mean 0.03 < x < 0.09) vs TM; pressure drag coefficient
CDp = int (p - p_inf) 2 pi r dr / (q_inf pi r_base^2) over the wall; cone-2 mean surface pressure (x1+5mm .. x2-5mm);
area-weighted Mach L1 vs the reference run (interpolated) relative to M_inf.
usage: biconic_exact.py --selftest | --header | LABEL mesh.su2 run_dir REF_mesh.su2 REF_run_dir
"""
import csv, os, sys
import numpy as np
from scipy.integrate import solve_ivp

G = 1.4; M1 = 5.0; T1 = np.radians(15.0); X1, X2 = 0.10, 0.15


def oblique(M, b):
    Mn = M * np.sin(b); p21 = 1 + 2 * G / (G + 1) * (Mn ** 2 - 1)
    d = np.arctan(2 / np.tan(b) * (Mn ** 2 - 1) / (M ** 2 * (G + np.cos(2 * b)) + 2))
    Mn2 = np.sqrt((1 + 0.5 * (G - 1) * Mn ** 2) / (G * Mn ** 2 - 0.5 * (G - 1)))
    return d, p21, Mn2 / np.sin(b - d)


def cone_angle(M, b):
    """Integrate Taylor-Maccoll from the shock angle b toward the body; returns (cone angle, surface V', state 2)."""
    d, p21, M2 = oblique(M, b)
    V2 = (2 / ((G - 1) * M2 ** 2) + 1) ** -0.5
    k = 0.5 * (G - 1)
    def f(th, y):
        vr, vt = y; a = k * (1 - vr ** 2 - vt ** 2)
        return [vt, (vt ** 2 * vr - a * (2 * vr + vt / np.tan(th))) / (a - vt ** 2)]
    ev = lambda th, y: y[1]; ev.terminal = True
    s = solve_ivp(f, [b, 1e-3], [V2 * np.cos(b - d), -V2 * np.sin(b - d)], events=ev, rtol=1e-11, atol=1e-13, max_step=1e-3)
    return s.t_events[0][0], s.y_events[0][0][0], (p21, M2)


def taylor_maccoll(M=M1, tc=T1):
    lo, hi = np.arcsin(1 / M) + 1e-6, np.radians(60)
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if cone_angle(M, m)[0] < tc: lo = m
        else: hi = m
    b = 0.5 * (lo + hi); _, Vc, (p21, M2) = cone_angle(M, b)
    Mc = np.sqrt(2 / (G - 1) * Vc ** 2 / (1 - Vc ** 2))
    pc = p21 * ((1 + 0.5 * (G - 1) * M2 ** 2) / (1 + 0.5 * (G - 1) * Mc ** 2)) ** (G / (G - 1))
    return b, pc, Mc, p21


def selftest():
    # textbook (Anderson, Modern Compressible Flow, Taylor-Maccoll example): M 2, 10 deg cone: shock 31.2 deg,
    # p_c/p_inf 1.29, M_c 1.83
    # limits: thin cone -> Mach angle; conical shock weaker than the 2-D one for the same angle.
    b, pc, Mc, _ = taylor_maccoll(2.0, np.radians(10))
    print("M2 cone10: beta %.2f (table 31.2), p_c/p_inf %.3f (table 1.29), Mc %.3f (table 1.83)" % (np.degrees(b), pc, Mc))
    ok = abs(np.degrees(b) - 31.2) < 0.1 and abs(pc - 1.29) < 0.01 and abs(Mc - 1.83) < 0.01
    b0 = taylor_maccoll(5.0, np.radians(0.5))[0]
    ok &= abs(np.degrees(b0) - np.degrees(np.arcsin(0.2))) < 0.5
    bw = np.radians(np.degrees(np.arcsin(0.2)))
    b, pc, Mc, _ = taylor_maccoll()
    print("M5 cone15: beta %.3f deg, p_c/p_inf %.4f, M_c %.3f; thin-cone limit %.2f vs Mach angle %.2f" %
          (np.degrees(b), pc, Mc, np.degrees(b0), np.degrees(bw)))
    print("selftest", "PASS" if ok else "FAIL"); return ok


def final_vtu(run):
    v = [f for f in os.listdir(run) if f.startswith("flow") and f.endswith(".vtu")]
    return os.path.join(run, max(v, key=lambda f: os.path.getmtime(os.path.join(run, f))))


HDR = ("| mesh | nodes | iters | solve s | cone-1 shock deg (TM %.3f) | cone-1 p err vs TM | CDp | CDp vs ref | "
       "cone-2 p vs ref | Mach L1 vs ref |")


def main():
    if sys.argv[1] == "--selftest":
        sys.exit(0 if selftest() else 1)
    b, pc, Mc, p21 = taylor_maccoll()
    if sys.argv[1] == "--header":
        print(HDR % np.degrees(b)); print("|" + "---|" * 10); return
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.tri as mtri
    from su2_mmg_adapt import read_vtu
    from su2_mmg_adapt_bl import read_mesh
    def load(mesh, run):
        P, E, Mk = read_mesh(mesh)
        T = np.concatenate([[e[[0, 1, 2]], e[[0, 2, 3]]] if len(e) == 4 else [e] for e in E])
        _, vf = read_vtu(final_vtu(run))
        return P, T, Mk, np.asarray(vf["Pressure"], float), np.asarray(vf["Mach"], float)
    lab, mesh, run, rmesh, rrun = sys.argv[1:6]
    def quantities(P, T, Mk, p, M):
        pinf = np.median(p[P[:, 0] < -0.015]); ps = pinf * p21
        ip = mtri.LinearTriInterpolator(mtri.Triangulation(P[:, 0], P[:, 1], T), p)
        xs, ys = [], []
        for x in np.linspace(0.03, 0.09, 13):
            y = np.linspace(x * np.tan(T1) + 1e-5, 0.1, 6000); pp = np.ma.filled(ip(np.full_like(y, x), y), np.nan)
            k = np.where((pp[:-1] >= 0.5 * (pinf + ps)) & (pp[1:] < 0.5 * (pinf + ps)))[0]
            if len(k):
                k = k[-1]; xs.append(x); ys.append(y[k] + (0.5 * (pinf + ps) - pp[k]) * (y[k + 1] - y[k]) / (pp[k + 1] - pp[k]))
        xs, ys = np.array(xs), np.array(ys); beta = np.degrees(np.arctan(np.sum(xs * ys) / np.sum(xs * xs)))
        W = np.array(Mk["Wall"]); xa, xb = P[W[:, 0]], P[W[:, 1]]; pm = 0.5 * (p[W[:, 0]] + p[W[:, 1]]); xm = 0.5 * (xa[:, 0] + xb[:, 0])
        L = np.hypot(*(xb - xa).T)
        c1 = (xm > 0.03) & (xm < 0.09); c2 = (xm > X1 + 0.005) & (xm < X2 - 0.005)
        pc1 = np.sum(pm[c1] * L[c1]) / np.sum(L[c1]) / pinf; pc2 = np.sum(pm[c2] * L[c2]) / np.sum(L[c2]) / pinf
        rbase = P[np.unique(W), 1].max(); qinf = 0.5 * G * pinf * M1 ** 2
        F = np.sum((pm - pinf) * np.pi * np.abs(xb[:, 1] ** 2 - xa[:, 1] ** 2) * np.sign(xb[:, 1] - xa[:, 1]))
        return beta, pc1, pc2, F / (qinf * np.pi * rbase ** 2)
    P, T, Mk, p, M = load(mesh, run); Q = quantities(P, T, Mk, p, M)
    RP, RT, RMk, rp, rM = load(rmesh, rrun); RQ = quantities(RP, RT, RMk, rp, rM)
    iM = mtri.LinearTriInterpolator(mtri.Triangulation(RP[:, 0], RP[:, 1], RT), rM)
    Mr = np.ma.filled(iM(P[:, 0], P[:, 1]), np.nan)
    ab = np.abs(0.5 * ((P[T[:, 1], 0] - P[T[:, 0], 0]) * (P[T[:, 2], 1] - P[T[:, 0], 1])
                       - (P[T[:, 1], 1] - P[T[:, 0], 1]) * (P[T[:, 2], 0] - P[T[:, 0], 0])))
    vol = np.bincount(T.ravel(), np.repeat(ab / 3, 3), len(P)); ok = np.isfinite(Mr)
    L1 = np.sum(np.abs(M - Mr)[ok] * vol[ok]) / np.sum(vol[ok]) / M1
    r = list(csv.reader(open(os.path.join(run, "history.csv")))); v = np.array([[float(x) for x in q] for q in r[1:]])
    print("| %s | %d | %d | %.0f | %.3f | %+.2f%% | %.5f | %+.2f%% | %+.2f%% | %.2e |" % (
        lab, len(P), len(v), v[:, 3].sum(), Q[0], 100 * (Q[1] / pc - 1), Q[3], 100 * (Q[3] / RQ[3] - 1),
        100 * (Q[2] / RQ[2] - 1), L1))


if __name__ == "__main__":
    main()
