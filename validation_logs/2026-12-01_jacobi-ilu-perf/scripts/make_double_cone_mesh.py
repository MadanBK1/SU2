#!/usr/bin/env python3
"""Structured quad mesh (native SU2) for the axisymmetric sharp 25/55 deg double cone (CUBRC LENS experiments).

Axisymmetric 2-D half plane: x = axis, y = radius, sharp tip at the origin, flow in +x.
Body (defaults, metres):
  fore-cone  25 deg, slant length 0.1016 (4 in)  -> junction  x = 0.09208, r = 0.04294
  aft-cone   55 deg, slant length 0.1016 (4 in)  -> shoulder  x = 0.15036, r = 0.12617
  afterbody  cylinder of length --lcyl (default 0.03, 0 = domain ends at the shoulder)
The fore-cone length (axial 92.08 mm) is the value used in the CFD literature; the aft-cone slant length follows the
"two equal-length conical sections (L = 10.16 cm)" description. CHECK the aft-cone / afterbody against your drawing;
both are options. Separation (x ~ 0.05) and reattachment lie on the two cones, ahead of the shoulder.

Grid (node id = j*Ni + i, as su2_mmg_adapt_layers.py expects):
  i (streamwise) along the j = 0 line: Axis (x < 0) -> tip -> fore-cone -> aft-cone -> afterbody, tanh clustering
    toward the tip, the junction and the shoulder;
  j (wall-normal): marched outward along the smoothed normal of the previous layer (lines are normal at the wall, the
    smoothing grows with distance so the concave junction does not fold); domain height h0 + hslope*(x+xu), capped at
    H; tanh wall clustering with first spacing --ds1. The outer boundary (Farfield) is the last marched layer.
Markers: Inlet (i = 0), Axis (j = 0, x < 0), Wall (j = 0, x >= 0), Outlet (i = Ni-1), Farfield (j = Nj-1).
The script checks every quad (positive area, min angle) and reports the near-wall skew; it refuses to write an invalid
mesh.

usage: make_double_cone_mesh.py out.su2 [--ni 601 --nj 201 --ds1 2.5e-6 --xu 0.005 --h0 0.012 --hslope 1.0 --H 0.16
                                        --lcyl 0.03]
"""
import argparse
import sys
import numpy as np


def tanh2(n, a, b, fa, fb):
    """n+1 points from a to b, clustered at both ends; fa/fb in (0, 1]: end spacing relative to uniform (1 = none)."""
    s = np.linspace(0.0, 1.0, n + 1)
    def one(s, f):  # one-sided stretching with end spacing ratio ~f
        if f >= 0.999:
            return s
        lo, hi = 1e-6, 20.0
        for _ in range(100):  # solve beta: first step / uniform step = f
            m = 0.5 * (lo + hi)
            g = 1 + np.tanh(m * (s - 1)) / np.tanh(m)
            if (g[1] - g[0]) * n > f:
                lo = m
            else:
                hi = m
        return 1 + np.tanh(m * (s - 1)) / np.tanh(m)
    ga, gb = one(s, fa), 1 - one(s, fb)[::-1]
    w = s  # blend: left clustering near a, right clustering near b
    g = (1 - w) * ga + w * gb
    g = (g - g[0]) / (g[-1] - g[0])
    return a + (b - a) * g


def first_step_dist(n, ds):
    """n+1 points on [0, 1], wall-clustered so the first step is ds (< 1/n)."""
    s = np.linspace(0.0, 1.0, n + 1)
    if ds * n >= 1:
        return s
    lo, hi = 1e-6, 50.0
    for _ in range(200):
        m = 0.5 * (lo + hi)
        g = 1 + np.tanh(m * (s - 1)) / np.tanh(m)
        if g[1] > ds:
            lo = m
        else:
            hi = m
    return 1 + np.tanh(m * (s - 1)) / np.tanh(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--ni', type=int, default=601); ap.add_argument('--nj', type=int, default=201)
    ap.add_argument('--ds1', type=float, default=2.5e-6, help='first wall-normal spacing [m]')
    ap.add_argument('--t1', type=float, default=25.0); ap.add_argument('--t2', type=float, default=55.0)
    ap.add_argument('--l1', type=float, default=0.1016, help='fore-cone slant length [m]')
    ap.add_argument('--l2', type=float, default=0.1016, help='aft-cone slant length [m]')
    ap.add_argument('--lcyl', type=float, default=0.03, help='afterbody cylinder length [m] (0 = none)')
    ap.add_argument('--xu', type=float, default=0.005, help='inlet distance ahead of the tip [m]')
    ap.add_argument('--h0', type=float, default=0.012, help='domain height at the inlet [m]')
    ap.add_argument('--H', type=float, default=0.16, help='max normal height of the domain [m]')
    ap.add_argument('--hslope', type=float, default=1.0, help='domain height growth per metre of x')
    ap.add_argument('--smooth', type=float, default=0.004, help='normal smoothing length along the body [m]')
    a = ap.parse_args()

    t1, t2 = np.radians(a.t1), np.radians(a.t2)
    xj, rj = a.l1 * np.cos(t1), a.l1 * np.sin(t1)
    xs, rs = xj + a.l2 * np.cos(t2), rj + a.l2 * np.sin(t2)
    xe = xs + a.lcyl
    corners = [(-a.xu, 0.0), (0.0, 0.0), (xj, rj), (xs, rs)] + ([(xe, rs)] if a.lcyl > 0 else [])
    seg = [np.hypot(corners[k + 1][0] - corners[k][0], corners[k + 1][1] - corners[k][1]) for k in range(len(corners) - 1)]
    # streamwise budget: axis segment coarse, cones fine (separation / reattachment), afterbody moderate
    wgt = np.array([0.4, 1.0, 1.6, 0.8][:len(seg)]) * np.array(seg)
    n_int = a.ni - 1
    cnt = np.maximum(8, np.round(wgt / wgt.sum() * n_int).astype(int)); cnt[2] += n_int - cnt.sum()
    ends = [(1.0, 0.15), (0.15, 0.3), (0.3, 0.3), (0.3, 1.0)]  # end-spacing ratios (tip, junction, shoulder clustered)
    pts = []
    for k in range(len(seg)):
        u = tanh2(cnt[k], 0.0, 1.0, *ends[k])
        p0, p1 = np.array(corners[k]), np.array(corners[k + 1])
        pp = p0[None, :] + u[:, None] * (p1 - p0)[None, :]
        pts.append(pp if k == len(seg) - 1 else pp[:-1])
    B = np.concatenate(pts)
    assert len(B) == a.ni, (len(B), a.ni)
    i_tip = int(np.argmin(np.hypot(B[:, 0], B[:, 1])))
    assert np.hypot(*B[i_tip]) < 1e-14

    # body normals (outward = left of the streamwise tangent), smoothed along the arc length
    t = np.gradient(B, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.column_stack([-t[:, 1], t[:, 0]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(B, axis=0).T))])
    W = np.exp(-0.5 * ((s[:, None] - s[None, :]) / a.smooth) ** 2)
    n = W @ n; n /= np.linalg.norm(n, axis=1)[:, None]
    # domain height (normal distance to the outer boundary) grows along the body: h0 at the inlet, +--hslope per metre
    # of x, capped at --H (encloses the fore-cone shock, the separation / bow shocks and the shoulder expansion)
    Htot = np.minimum(a.h0 + a.hslope * np.maximum(B[:, 0] + a.xu, 0.0), a.H)
    eta = first_step_dist(a.nj - 1, a.ds1 / a.H)  # same layer fractions on every line (ds1 at the tallest line)
    eta_i = [first_step_dist(a.nj - 1, a.ds1 / h) for h in Htot]

    # march outward layer by layer along the smoothed normal of the CURRENT layer (algebraic hyperbolic-like grid):
    # lines stay normal at the wall; the normal smoothing grows with the distance so concave corners do not fold
    X = np.empty((a.nj, a.ni, 2)); X[0] = B
    for j in range(1, a.nj):
        C = X[j - 1]
        tt = np.gradient(C, axis=0); tt /= np.linalg.norm(tt, axis=1)[:, None]
        nn = np.column_stack([-tt[:, 1], tt[:, 0]])
        sj = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(C, axis=0).T))])
        dist = np.mean([eta_i[i][j - 1] * Htot[i] for i in range(0, a.ni, 25)])
        sig = a.smooth + 0.5 * dist
        Wj = np.exp(-0.5 * ((sj[:, None] - sj[None, :]) / sig) ** 2)
        nn = Wj @ nn; nn /= np.linalg.norm(nn, axis=1)[:, None]
        nn[-1] = [0.0, 1.0]  # vertical outlet line (the inlet line follows the smoothed normal, leaning upstream)
        if j == 1:
            nn = n.copy(); nn[-1] = [0.0, 1.0]
        step = np.array([(eta_i[i][j] - eta_i[i][j - 1]) * Htot[i] for i in range(a.ni)])
        X[j] = C + step[:, None] * nn
    # straight inlet: column 0 on the segment from the axis point to its marched end (same fractions), so the inlet is
    # one straight boundary segment (adaptation can coarsen along it without changing the domain)
    d0 = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(X[:, 0], axis=0).T))]); d0 /= d0[-1]
    X[:, 0] = X[0, 0][None, :] + d0[:, None] * (X[-1, 0] - X[0, 0])[None, :]
    P = X.reshape(-1, 2)
    idx = lambda i, j: j * a.ni + i
    quads = np.array([(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))
                      for j in range(a.nj - 1) for i in range(a.ni - 1)])

    # checks: signed areas (counter-clockwise), min interior angle, near-wall skew
    q = P[quads]
    area = 0.5 * np.sum(q[:, :, 0] * np.roll(q[:, :, 1], -1, 1) - np.roll(q[:, :, 0], -1, 1) * q[:, :, 1], axis=1)
    ang = []
    for k in range(4):
        u = q[:, (k + 1) % 4] - q[:, k]; v = q[:, (k - 1) % 4] - q[:, k]
        ang.append(np.degrees(np.arccos(np.clip(np.sum(u * v, 1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)), -1, 1))))
    ang = np.min(ang, axis=0)
    first = P[idx(np.arange(a.ni), 1)] - P[idx(np.arange(a.ni), 0)]
    skew = np.degrees(np.arccos(np.clip(np.abs(np.sum(first * n, 1)) / np.linalg.norm(first, axis=1), -1, 1)))
    if area.min() <= 0:
        bad = np.where(area <= 0)[0]; bi, bj = bad % (a.ni - 1), bad // (a.ni - 1)
        print("bad quads: i %d..%d, j %d..%d, at x %.4f..%.4f" % (bi.min(), bi.max(), bj.min(), bj.max(),
              q[bad][:, 0, 0].min(), q[bad][:, 0, 0].max()))
        sys.exit("INVALID mesh: %d non-positive quads (min area %.3e); change --smooth / --H / --ni" % ((area <= 0).sum(), area.min()))

    marks = {'Inlet': [(idx(0, j + 1), idx(0, j)) for j in range(a.nj - 1)],
             'Axis': [(idx(i, 0), idx(i + 1, 0)) for i in range(i_tip)],
             'Wall': [(idx(i, 0), idx(i + 1, 0)) for i in range(i_tip, a.ni - 1)],
             'Outlet': [(idx(a.ni - 1, j), idx(a.ni - 1, j + 1)) for j in range(a.nj - 1)],
             'Farfield': [(idx(i + 1, a.nj - 1), idx(i, a.nj - 1)) for i in range(a.ni - 1)]}
    with open(a.out, 'w') as fo:
        fo.write("%% 25/55 double cone, Ni=%d Nj=%d ds1=%g l1=%g l2=%g lcyl=%g\nNDIME= 2\nNELEM= %d\n"
                 % (a.ni, a.nj, a.ds1, a.l1, a.l2, a.lcyl, len(quads)))
        for k, qq in enumerate(quads):
            fo.write("9 %d %d %d %d %d\n" % (*qq, k))
        fo.write("NPOIN= %d\n" % len(P))
        for k, p in enumerate(P):
            fo.write("%.16e %.16e %d\n" % (p[0], p[1], k))
        fo.write("NMARK= %d\n" % len(marks))
        for nm, e in marks.items():
            fo.write("MARKER_TAG= %s\nMARKER_ELEMS= %d\n" % (nm, len(e)))
            for p0, p1 in e:
                fo.write("3 %d %d\n" % (p0, p1))
    w = slice(i_tip, None)
    print("%s: %d points, %d quads; junction (%.5f, %.5f) shoulder (%.5f, %.5f) end x %.5f; streamwise intervals %s"
          % (a.out, len(P), len(quads), xj, rj, xs, rs, xe, list(cnt)))
    print("checks: min quad area %.3e, min angle %.2f deg; wall: first spacing %.2e, max skew of the first wall-normal "
          "edge %.1f deg (mean %.1f)" % (area.min(), ang.min(), np.linalg.norm(first[w], axis=1).min(), skew[w].max(),
                                          skew[w].mean()))


if __name__ == '__main__':
    main()
