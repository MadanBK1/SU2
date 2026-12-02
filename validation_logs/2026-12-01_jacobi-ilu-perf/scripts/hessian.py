#!/usr/bin/env python3
"""Phase 2: Hessian recovery and metric combination for the MMG2D adaptation workflow.

quad_hessian(P, elems, F): per-vertex weighted quadratic least-squares fit on the full hybrid mesh (quads +
triangles), f(x_j) - f(x_i) = g.xi + 1/2 xi^T H xi, on a 2-ring node stencil. Coordinates are whitened per vertex
(xi = W (x_j - x_i), W = Cov^-1/2 of the stencil offsets), so stretched boundary-layer cells are as well conditioned
as isotropic ones; the Hessian is mapped back with H_x = W^T H_xi W. Exact for quadratic fields at every vertex,
including boundary and corner nodes. Vertices whose 5x5 normal matrix is ill-conditioned (or with < 6 stencil
points) are refitted on a 3-ring stencil; if any remain ill-conditioned, AdaptError.

intersect(M1, M2): metric intersection (simultaneous reduction), the largest metric contained in both unit balls.
"""
import numpy as np
import scipy.sparse as sp

from adapt_checks import AdaptError

COND_MAX = 1e8


def node_adjacency(n, elems):
    """Sparse symmetric node-node adjacency: nodes sharing an element (quads include diagonals)."""
    r, c = [], []
    for k in (3, 4):
        E = np.array([e for e in elems if len(e) == k], dtype=np.int64).reshape(-1, k)
        for a in range(k):
            for b in range(k):
                if a != b:
                    r.append(E[:, a]); c.append(E[:, b])
    r, c = np.concatenate(r), np.concatenate(c)
    A = sp.csr_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(n, n))
    A.data[:] = 1
    return A


def ring_pairs(A, rings):
    B = A.copy().astype(np.int32)
    R = B.copy()
    for _ in range(rings - 1):
        R = R + R @ B
        R.data[:] = 1
    R = R.tocoo()
    m = R.row != R.col
    return R.row[m].astype(np.int64), R.col[m].astype(np.int64)


def _fit(P, F, i, j, n):
    """Weighted quadratic fit for all vertices; returns g (n,k,2), H (n,k,2,2), cond (n,), count (n,)."""
    d = P[j] - P[i]
    cnt = np.bincount(i, minlength=n).astype(float)
    C = np.zeros((n, 2, 2))
    for a in range(2):
        for b in range(2):
            C[:, a, b] = np.bincount(i, d[:, a] * d[:, b], n) / np.maximum(cnt, 1)
    lam, R = np.linalg.eigh(C)
    lam = np.maximum(lam, 1e-300)
    W = np.einsum('nij,nj,nkj->nik', R, lam ** -0.5, R)            # Cov^-1/2 (symmetric)
    xi = np.einsum('mab,mb->ma', W[i], d)
    x, y = xi[:, 0], xi[:, 1]
    phi = np.stack([x, y, 0.5 * x * x, x * y, 0.5 * y * y], axis=1)  # (m,5)
    w = 1.0 / np.maximum(x * x + y * y, 1e-300)
    ATA = np.zeros((n, 5, 5))
    for a in range(5):
        for b in range(a, 5):
            ATA[:, a, b] = ATA[:, b, a] = np.bincount(i, w * phi[:, a] * phi[:, b], n)
    F2 = F.reshape(len(P), -1)
    df = F2[j] - F2[i]                                               # (m,k)
    ATb = np.stack([np.stack([np.bincount(i, w * phi[:, a] * df[:, c], n) for c in range(F2.shape[1])], 1)
                    for a in range(5)], 1)                           # (n,5,k)
    # condition number of the column-equilibrated system
    s = np.sqrt(np.maximum(np.einsum('nii->ni', ATA), 1e-300))
    As = ATA / s[:, :, None] / s[:, None, :]
    ev = np.linalg.eigvalsh(As)
    cond = ev[:, -1] / np.maximum(ev[:, 0], 1e-300)
    ok = (cnt >= 6) & (cond < COND_MAX)
    sol = np.zeros((n, 5, F2.shape[1]))
    if ok.any():
        sol[ok] = np.linalg.solve(As[ok], ATb[ok] / s[ok][:, :, None]) / s[ok][:, :, None]
    gx = sol[:, 0:2, :].transpose(0, 2, 1)                           # (n,k,2) in xi coords
    Hxi = np.zeros((n, F2.shape[1], 2, 2))
    Hxi[..., 0, 0], Hxi[..., 0, 1], Hxi[..., 1, 1] = sol[:, 2], sol[:, 3], sol[:, 4]
    Hxi[..., 1, 0] = Hxi[..., 0, 1]
    H = np.einsum('nab,nkbc,ncd->nkad', W.transpose(0, 2, 1), Hxi, W)   # W^T H_xi W (W symmetric)
    g = np.einsum('nba,nkb->nka', W, gx)
    return g, H, cond, cnt, ok


def quad_hessian(P, elems, F, stats=None):
    """F: (n,) or (n,k). Returns H (n,k,2,2) (or (n,2,2) for 1-D F) and gradient likewise."""
    P = np.asarray(P, float)[:, :2]
    n = len(P)
    F = np.asarray(F, float)
    one = F.ndim == 1
    A = node_adjacency(n, elems)
    i, j = ring_pairs(A, 2)
    g, H, cond, cnt, ok = _fit(P, F, i, j, n)
    nbad2 = int((~ok).sum())
    if nbad2:
        i3, j3 = ring_pairs(A, 3)
        sel = np.isin(i3, np.where(~ok)[0])
        g3, H3, cond3, cnt3, ok3 = _fit(P, F, i3[sel], j3[sel], n)
        fix = ~ok & ok3
        g[fix], H[fix], cond[fix] = g3[fix], H3[fix], cond3[fix]
        ok = ok | fix
    if not ok.all():
        b = np.where(~ok)[0]
        raise AdaptError("Hessian recovery ill-conditioned at %d vertices even on a 3-ring stencil (first %d at %s)"
                         % (len(b), b[0], P[b[0]]))
    if stats is not None:
        stats.update(cond_max=float(cond.max()), cond_median=float(np.median(cond)), refit_3ring=nbad2,
                     stencil_min=int(cnt.min()), stencil_median=float(np.median(cnt)))
    return (H[:, 0], g[:, 0]) if one else (H, g)


# --------------------------------------------------------------------------- metrics
def abs_metric(H):
    """|H| = R |Lambda| R^T for symmetric (n,2,2)."""
    lam, R = np.linalg.eigh(0.5 * (H + H.transpose(0, 2, 1)))
    return np.einsum('nij,nj,nkj->nik', R, np.abs(lam), R)


def intersect(M1, M2, floor=None):
    """Metric intersection of SPD (n,2,2) fields. A tiny isotropic floor keeps semi-definite |H| invertible."""
    if floor is None:
        floor = 1e-12 * max(np.einsum('nii->n', M1).max(), np.einsum('nii->n', M2).max(), 1e-300)
    I = np.eye(2)[None]
    A, B = M1 + floor * I, M2 + floor * I
    L = np.linalg.cholesky(A)
    Li = np.linalg.inv(L)
    C = Li @ B @ Li.transpose(0, 2, 1)
    mu, Q = np.linalg.eigh(0.5 * (C + C.transpose(0, 2, 1)))
    D = np.maximum(1.0, mu)
    LQ = L @ Q
    return np.einsum('nij,nj,nkj->nik', LQ, D, LQ)


def combine(Ms, how):
    if how == 'sum':
        return np.sum(Ms, axis=0)
    if how == 'intersect':
        out = Ms[0]
        for M in Ms[1:]:
            out = intersect(out, M)
        return out
    raise AdaptError("unknown metric combination %s" % how)


def mirror_hessian(H, mirror):
    """Hessian of g(x,y) = f(x,-y) at node k = Hessian of f at mirror[k] with the xy terms negated."""
    Hm = H[mirror].copy()
    Hm[:, 0, 1] *= -1; Hm[:, 1, 0] *= -1
    return Hm
