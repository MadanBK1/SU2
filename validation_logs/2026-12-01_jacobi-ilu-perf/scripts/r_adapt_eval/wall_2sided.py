#!/usr/bin/env python3
"""Corrected wall-spacing control (review fix for structured_controls.redistribute_wall).
The original fixes the first spacing and the layer thickness but not the spacing at row K, so a smaller first cell
makes the last layer cell larger and creates a jump to the unchanged outer cell (1.51 at 0.5x, 2.04 at 0.25x on the
real mesh -> rejected). Here the log-spacing is quadratic in the cell index, log w_k = a + b k + c k^2, with
w_0 = first_scale * original first spacing, w_{K-1} = original last layer spacing (continuity with the outer cells
kept exactly as in the base mesh), and sum w_k = layer thickness; c by bisection (sum is monotone in c).
usage: wall_2sided.py base.su2 out.su2 --ni 401 --nj 251 --layers 45 --first-scale 0.5 [--max-growth 1.3]"""
import argparse, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(H)
sys.path[:0] = [os.path.join(S, "r_adapt_review"), S]
from structured_r_adapt import read_structured, write_mesh, quality, ray_parameters


def two_sided(D, K, w0, w1):
    k = np.arange(K, dtype=float); a = np.log(w0); n = K - 1
    def w(c):
        b = (np.log(w1) - a - c * n * n) / n
        return np.exp(a + b * k + c * k * k)
    lo, hi = -1.0, 1.0
    while w(lo).sum() < D: lo *= 2
    while w(hi).sum() > D: hi *= 2
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if w(m).sum() > D: lo = m
        else: hi = m
    ww = w(0.5 * (lo + hi)); return ww * D / ww.sum()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--ni", type=int, required=True); ap.add_argument("--nj", type=int, required=True)
    ap.add_argument("--layers", type=int, default=45); ap.add_argument("--first-scale", type=float, required=True)
    ap.add_argument("--max-growth", type=float, default=1.3)
    a = ap.parse_args(); K = a.layers
    P, lines, pi = read_structured(a.mesh, a.ni, a.nj); t, L = ray_parameters(P, P)
    Q = P.copy(); d = P[-1] - P[0]; worst = 1.0
    for col in range(a.ni):   # all rays incl. outlet rays: the wall-normal resolution must change everywhere
        D = t[K, col]; w0 = (t[1, col] - t[0, col]) * a.first_scale; w1 = t[K, col] - t[K - 1, col]
        ww = two_sided(D, K, w0, w1); r = ww[1:] / ww[:-1]; worst = max(worst, r.max(), (1 / r).max())
        s = np.r_[0., np.cumsum(ww)]; Q[1:K, col] = P[0, col] + s[1:K, None] * d[col]
    q, g, A = quality(Q); q0, g0, A0 = quality(P)
    if worst > a.max_growth or q < 0.5 * q0 or g > max(a.max_growth, 1.05 * g0) or abs(A - A0) > 1e-9 * abs(A0):
        sys.exit("rejected: layer growth %.3f, global growth %.3f, min corner Jacobian %.3f (base %.3f)" % (worst, g, q, q0))
    write_mesh(a.out, Q, lines, pi)
    c = a.ni // 2
    print("first spacing (stagnation) %.3e -> %.3e m; max layer growth %.3f; global max radial ratio %.3f; min corner Jacobian %.3f; wrote %s"
          % (np.linalg.norm(P[1, c] - P[0, c]), np.linalg.norm(Q[1, c] - Q[0, c]), worst, g, q, a.out))


if __name__ == "__main__":
    main()
