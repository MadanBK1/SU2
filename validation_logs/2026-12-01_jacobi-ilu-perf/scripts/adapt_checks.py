#!/usr/bin/env python3
"""Correctness checks for the SU2 <-> MMG2D adaptation workflow (Phase 1).

All checks raise AdaptError with a specific message; nothing is silently repaired.
"""
import os
import numpy as np


class AdaptError(RuntimeError):
    pass


def _fail(msg):
    raise AdaptError(msg)


# --------------------------------------------------------------------------- geometry
def signed_area(P, cell):
    """Shoelace area of a polygon (cell = node ids in order)."""
    x, y = P[cell, 0], P[cell, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def element_areas(P, elems):
    out = np.empty(len(elems))
    tri = [k for k, e in enumerate(elems) if len(e) == 3]
    if tri:
        T = np.array([elems[k] for k in tri])
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        out[tri] = 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    for k, e in enumerate(elems):
        if len(e) != 3:
            out[k] = signed_area(P, np.asarray(e))
    return out


def domain_scale(P):
    return float(max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), 1e-300))


# --------------------------------------------------------------------------- inputs
def check_vtu_matches_mesh(mesh_pts, vtu_pts, rel_tol=1e-6):
    """VTU point k must be mesh node k (coordinates), not just the same count. SU2 may write float32 points."""
    if len(vtu_pts) != len(mesh_pts):
        _fail("vtu has %d points, mesh has %d" % (len(vtu_pts), len(mesh_pts)))
    d = np.abs(np.asarray(vtu_pts, float)[:, :2] - mesh_pts[:, :2]).max(axis=1)
    tol = rel_tol * domain_scale(mesh_pts)
    bad = np.where(d > tol)[0]
    if len(bad):
        _fail("vtu points do not correspond to mesh nodes: %d of %d differ (max %.3e > tol %.3e, first node %d)"
              % (len(bad), len(d), d.max(), tol, bad[0]))
    return float(d.max())


def check_sensor(name, f, n):
    f = np.asarray(f, float)
    if f.shape[0] != n:
        _fail("sensor %s has %d values, mesh has %d nodes" % (name, f.shape[0], n))
    if not np.all(np.isfinite(f)):
        _fail("sensor %s has %d non-finite values" % (name, int((~np.isfinite(f)).sum())))
    rng = float(np.ptp(f))
    if rng <= 1e-12 * max(1.0, float(np.abs(f).max())):
        _fail("sensor %s is constant (range %.3e): no information for a metric" % (name, rng))
    return rng


def check_target(want_outer, n_required, area_outer, hmin, hmax):
    """Outer node target must exceed the fixed boundary vertices and be reachable within [hmin, hmax]."""
    if want_outer <= n_required:
        _fail("target leaves %d outer nodes but %d boundary vertices of the outer region are fixed"
              % (want_outer, n_required))
    cmin, cmax = area_outer / hmax ** 2, area_outer / hmin ** 2   # metric complexity at h = hmax / h = hmin
    if want_outer < 0.5 * cmin:
        _fail("target %d outer nodes is below what hmax=%g allows (~%d): lower hmax or raise the target"
              % (want_outer, hmax, cmin))
    if want_outer > 2.0 * cmax:
        _fail("target %d outer nodes is above what hmin=%g allows (~%d)" % (want_outer, hmin, cmax))


# --------------------------------------------------------------------------- MMG output
def fresh_output(path, t_start):
    """Accept an MMG output only if it was written by this run (guards against stale files)."""
    if not os.path.exists(path):
        _fail("MMG output %s missing" % path)
    if os.path.getmtime(path) < t_start - 1e-3:
        _fail("MMG output %s is older than this MMG run (stale)" % path)


def match_interface(mp_xy, rowK_xy, tol):
    """One-to-one map of MMG interface vertices onto the layer's row K. Returns index into rowK per vertex."""
    if len(mp_xy) > len(rowK_xy):
        _fail("interface has %d vertices, row K has %d" % (len(mp_xy), len(rowK_xy)))
    d = np.linalg.norm(mp_xy[:, None, :] - rowK_xy[None, :, :], axis=2)
    j = d.argmin(1)
    dist = d[np.arange(len(mp_xy)), j]
    if dist.max() > tol:
        _fail("interface vertex moved by %.3e (> %.3e)" % (dist.max(), tol))
    if len(np.unique(j)) != len(j):
        _fail("interface matching is not one-to-one (%d vertices -> %d row-K nodes)" % (len(j), len(np.unique(j))))
    return j


def check_interface_edges(got_edges, expected_edges, what="interface"):
    g = set(map(tuple, np.sort(np.asarray(got_edges), axis=1)))
    e = set(map(tuple, np.sort(np.asarray(expected_edges), axis=1)))
    if g != e:
        _fail("%s edges differ: %d missing, %d extra" % (what, len(e - g), len(g - e)))


# --------------------------------------------------------------------------- full mesh validation
def validate_mesh(P, elems, markers, ref_area=None, area_rtol=1e-9, required_markers=None, label="mesh"):
    """Connectivity, duplicates, positive areas, manifold edges, closed boundary fully covered by disjoint markers,
    domain area. Returns a dict of statistics."""
    n = len(P)
    if not np.all(np.isfinite(P)):
        _fail("%s: non-finite coordinates" % label)
    allv = np.concatenate([np.asarray(e) for e in elems])
    if allv.min() < 0 or allv.max() >= n:
        _fail("%s: element node index out of range [0, %d)" % (label, n))
    used = np.zeros(n, bool); used[allv] = True
    if not used.all():
        _fail("%s: %d nodes not used by any element" % (label, int((~used).sum())))
    for e in elems:
        if len(set(e)) != len(e):
            _fail("%s: element with a repeated node %s" % (label, list(e)))
    keys = [tuple(sorted(e)) for e in elems]
    if len(set(keys)) != len(keys):
        _fail("%s: %d duplicate elements" % (label, len(keys) - len(set(keys))))
    A = element_areas(P, elems)
    scale2 = domain_scale(P) ** 2
    if (A <= 1e-14 * scale2).any():
        _fail("%s: %d elements with non-positive area (min %.3e)" % (label, int((A <= 1e-14 * scale2).sum()), A.min()))
    # quads: also each split triangle positive (convexity guard)
    for e in elems:
        if len(e) == 4:
            for t in ((0, 1, 2), (0, 2, 3), (1, 2, 3), (0, 1, 3)):
                if signed_area(P, np.asarray(e)[list(t)]) <= 0:
                    _fail("%s: non-convex / folded quad %s" % (label, list(e)))
    # edges
    E = np.concatenate([np.column_stack([np.asarray(e), np.roll(np.asarray(e), -1)]) for e in elems])
    Es = np.sort(E, axis=1)
    ue, cnt = np.unique(Es, axis=0, return_counts=True)
    if (cnt > 2).any():
        _fail("%s: %d non-manifold edges (shared by > 2 elements)" % (label, int((cnt > 2).sum())))
    bnd = set(map(tuple, ue[cnt == 1]))
    # directed check: interior edges must appear once in each direction (consistent orientation)
    dirs = set(map(tuple, E))
    for p, q in map(tuple, ue[cnt == 2]):
        if not ((p, q) in dirs and (q, p) in dirs):
            _fail("%s: inconsistent orientation across edge %d-%d" % (label, p, q))
    # markers
    seen = {}
    for name, me in markers.items():
        me = np.asarray(me).reshape(-1, 2)
        for p, q in map(tuple, np.sort(me, axis=1)):
            if (p, q) in seen:
                _fail("%s: edge %d-%d in markers %s and %s" % (label, p, q, seen[(p, q)], name))
            if (p, q) not in bnd:
                _fail("%s: marker %s edge %d-%d is not a boundary edge of the mesh" % (label, name, p, q))
            seen[(p, q)] = name
    missing = bnd - set(seen)
    if missing:
        p, q = next(iter(missing))
        _fail("%s: %d boundary edges not in any marker (e.g. %d-%d at %s %s): hanging node or open interface"
              % (label, len(missing), p, q, P[p], P[q]))
    if required_markers:
        for m in required_markers:
            if m not in markers or len(markers[m]) == 0:
                _fail("%s: marker %s missing or empty" % (label, m))
    # closed boundary: every boundary vertex has degree 2
    deg = np.bincount(np.array(list(bnd)).ravel(), minlength=n)
    if ((deg != 0) & (deg != 2)).any():
        _fail("%s: boundary not a set of closed curves (%d vertices with degree != 2)" % (label, int(((deg != 0) & (deg != 2)).sum())))
    total = float(A.sum())
    if ref_area is not None and abs(total - ref_area) > area_rtol * abs(ref_area):
        _fail("%s: domain area %.12e differs from reference %.12e (rel %.2e)" % (label, total, ref_area, abs(total - ref_area) / ref_area))
    return dict(nodes=n, elements=len(elems), area=total, boundary_edges=len(bnd),
                min_area=float(A.min()), quads=sum(len(e) == 4 for e in elems), tris=sum(len(e) == 3 for e in elems))
