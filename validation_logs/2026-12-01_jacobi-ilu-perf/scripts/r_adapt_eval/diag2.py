import os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(H)
sys.path[:0] = [os.path.join(S, "r_adapt_review"), S]
from structured_r_adapt import read_structured, ray_parameters, detect_shock, quality, adapt
from structured_controls import redistribute_wall
from su2_mmg_adapt import read_vtu
base, vtu = sys.argv[1:3]; ni, nj, K = 401, 251, 45
B, _, _ = read_structured(base, ni, nj); t0, L = ray_parameters(B, B)
_, vf = read_vtu(vtu); M = np.asarray(vf["Mach"], float).reshape(nj, ni)
peak, ok = detect_shock(t0, L, M, K, 0.002, 0.05, 1)
Minf = M[-1].max()
print("i  angle  detected_mm  shock_front_mm(first M<Minf-0.05 from outside)  layer_edge_mm")
for i in list(range(0, 60, 10)) + [100, 150, 200, 250, 300, 340, 360, 380, 390, 400]:
    s = t0[:, i] * L[i]; m = M[:, i]
    j = nj - 1
    while j > 0 and m[j] > Minf - 0.05: j -= 1
    print("%3d %6.1f %9.2f %9.2f %8.2f %s" % (i, 180 * (i - 200) / 400 * 1.222, 1e3 * peak[i] * L[i], 1e3 * s[j], 1e3 * s[K], "" if ok[i] else "undetected"))
# wall redistribution: why rejected
t, _ = ray_parameters(B, B)
for fs in (0.5, 0.25):
    try:
        redistribute_wall(B, K, fs)
    except ValueError as e:
        # recompute the candidate without the final check
        import structured_controls as sc
        src = sc.redistribute_wall.__code__
        P = B; i = np.arange(ni); taper = np.minimum(1., np.minimum(i, ni - 1 - i) / max(2, .05 * (ni - 1))); taper = taper * taper * (3 - 2 * taper)
        Q = P.copy(); d = P[-1] - P[0]; k = np.arange(K, dtype=float)
        for col in range(1, ni - 1):
            D = t[K, col]; first = t[1, col] * fs; a_, b_ = 0., np.log(1.5)
            for _ in range(70):
                mid = .5 * (a_ + b_)
                if first * np.exp(mid * k).sum() < D: a_ = mid
                else: b_ = mid
            w = first * np.exp(.5 * (a_ + b_) * k); s_ = np.r_[0., np.cumsum(w)]; s_ *= D / s_[-1]
            new = t[:K + 1, col] + taper[col] * (s_ - t[:K + 1, col]); Q[1:K, col] = P[0, col] + new[1:K, None] * d[col]
        q, g, A = quality(Q); q0, g0, A0 = quality(P)
        ds = np.linalg.norm(np.diff(Q, axis=0), axis=-1); rat = ds[1:] / ds[:-1]
        jj, ii = np.unravel_index(np.argmax(np.maximum(rat, 1 / rat)), rat.shape)
        print("wall first-scale %.2f rejected: q %.3f (q0 %.3f, limit %.3f), growth %.3f (limit %.3f) at row %d col %d; base growth there %.3f"
              % (fs, q, q0, .5 * q0, g, max(1.5, 1.05 * g0), jj + 1, ii,
                 (lambda d0: max(d0[jj + 1, ii] / d0[jj, ii], d0[jj, ii] / d0[jj + 1, ii]))(np.linalg.norm(np.diff(P, axis=0), axis=-1))))
# r-adapt: relaxation sweep -> what limits the step
for rel in (1.0, 0.6, 0.3):
    try:
        _, st = adapt(B, B, M, K, relaxation=rel); print("relaxation %.1f -> accepted %.3f growth %.3f" % (rel, st["accepted_relaxation"], st["max_radial_spacing_ratio"]))
    except ValueError as e: print(rel, e)
