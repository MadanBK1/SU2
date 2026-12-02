#!/usr/bin/env python3
"""Structured all-quad mesh for an axisymmetric sharp biconic (x = axis, y = radius), inviscid.

Body: tip (0,0); cone 1 half-angle T1 to x1; cone 2 half-angle T2 to x2; cylindrical afterbody to x3.
Domain: axis ahead of the tip from -xu, inlet x = -xu (0..h0), farfield straight line (-xu,h0)-(x3,H), exit x = x3.
Grid lines i = vertical (x = const), j = wall-normal fraction with tanh clustering to the wall (factor --beta).
Every segment end (tip, cone junction, shoulder) is a grid node. Markers: Inlet, Axis, Wall, Exit, Farfield.
usage: make_biconic_mesh.py out.su2 [--ni 201 --nj 126 --t1 15 --t2 30 --x1 0.1 --x2 0.15 --x3 0.2]
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--ni', type=int, default=201); ap.add_argument('--nj', type=int, default=126)
    ap.add_argument('--t1', type=float, default=15.0); ap.add_argument('--t2', type=float, default=30.0)
    ap.add_argument('--x1', type=float, default=0.10); ap.add_argument('--x2', type=float, default=0.15)
    ap.add_argument('--x3', type=float, default=0.20); ap.add_argument('--xu', type=float, default=0.02)
    ap.add_argument('--h0', type=float, default=0.03); ap.add_argument('--H', type=float, default=0.16)
    ap.add_argument('--beta', type=float, default=1.5)
    a = ap.parse_args()
    t1, t2 = np.radians(a.t1), np.radians(a.t2)
    r1 = a.x1 * np.tan(t1); r2 = r1 + (a.x2 - a.x1) * np.tan(t2)
    xs = [-a.xu, 0.0, a.x1, a.x2, a.x3]
    def rb(x):
        return np.where(x <= 0, 0.0, np.where(x <= a.x1, x * np.tan(t1), np.where(x <= a.x2, r1 + (x - a.x1) * np.tan(t2), r2)))
    seg_len = [a.xu, a.x1 / np.cos(t1), (a.x2 - a.x1) / np.cos(t2), a.x3 - a.x2]
    n_int = a.ni - 1
    cnt = np.maximum(4, np.round(np.array(seg_len) / sum(seg_len) * n_int).astype(int)); cnt[-1] = n_int - cnt[:-1].sum()
    x = np.concatenate([np.linspace(xs[k], xs[k + 1], cnt[k] + 1)[:-1] for k in range(4)] + [[a.x3]])
    assert len(x) == a.ni and np.all(np.diff(x) > 0)
    yb = rb(x); yt = a.h0 + (x + a.xu) / (a.x3 + a.xu) * (a.H - a.h0)
    assert np.all(yt > yb + 0.02), "farfield too close to the body"
    eta = np.linspace(0, 1, a.nj); f = 1 + np.tanh(a.beta * (eta - 1)) / np.tanh(a.beta)
    X = np.repeat(x[:, None], a.nj, 1); Y = yb[:, None] + f[None, :] * (yt - yb)[:, None]
    idx = lambda i, j: i * a.nj + j
    quads = [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)) for i in range(a.ni - 1) for j in range(a.nj - 1)]
    i_tip = int(np.argmin(np.abs(x)))
    assert abs(x[i_tip]) < 1e-14
    marks = {'Inlet': [(idx(0, j + 1), idx(0, j)) for j in range(a.nj - 1)],
             'Axis': [(idx(i, 0), idx(i + 1, 0)) for i in range(i_tip)],
             'Wall': [(idx(i, 0), idx(i + 1, 0)) for i in range(i_tip, a.ni - 1)],
             'Exit': [(idx(a.ni - 1, j), idx(a.ni - 1, j + 1)) for j in range(a.nj - 1)],
             'Farfield': [(idx(i + 1, a.nj - 1), idx(i, a.nj - 1)) for i in range(a.ni - 1)]}
    P = np.column_stack([X.ravel(), Y.ravel()])
    with open(a.out, 'w') as fo:
        fo.write("NDIME= 2\nNELEM= %d\n" % len(quads))
        for k, q in enumerate(quads):
            fo.write("9 %d %d %d %d %d\n" % (*q, k))
        fo.write("NPOIN= %d\n" % len(P))
        for k, p in enumerate(P):
            fo.write("%.16e %.16e %d\n" % (p[0], p[1], k))
        fo.write("NMARK= %d\n" % len(marks))
        for n, e in marks.items():
            fo.write("MARKER_TAG= %s\nMARKER_ELEMS= %d\n" % (n, len(e)))
            for p, q in e:
                fo.write("3 %d %d\n" % (p, q))
    print("%s: %d quads, %d points, r1 %.5f r2 %.5f, segment intervals %s" % (a.out, len(quads), len(P), r1, r2, list(cnt)))


if __name__ == '__main__':
    main()
