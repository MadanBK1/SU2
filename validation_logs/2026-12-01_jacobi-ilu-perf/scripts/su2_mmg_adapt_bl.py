#!/usr/bin/env python3
"""Viscous (boundary-layer preserving) metric adaptation of the structured 2-D cylinder mesh with MMG2D.

The first K wall-normal quad layers of the structured base mesh (make_cylinder_mesh_ext.py, node id = j*Ni + i,
markers Wall / Farfield / Outlet) are kept unchanged in every cycle; only the region outside layer K is adapted:
  - sensors: Hessians of several fields (default Mach, Temperature_tr), each normalised by its range, summed as |H|
  - anisotropic metric scaled to the node budget, eigenvalues clipped to [1/hmax^2, 1/hmin^2],
    stretching capped at --max-aniso (h_max/h_min per cell)
  - default: whole domain, no symmetry assumption (safe for unsteady / asymmetric flow, angle of attack)
  - --symmetric (steady symmetric cases): upper half adapted with a metric from BOTH halves, then mirrored;
    the flow is still solved on the full domain (no symmetry boundary condition)
  - MMG2D: layer interface, farfield and outlet edges are RequiredEdges (unchanged, so the layer joins
    conformingly and the farfield keeps its shape); the centreline edges may be refined (points stay on y = 0)
Output: hybrid SU2 mesh (layer quads + outer triangles); node ids 0..(K+1)*Ni-1 = the layer, as in the base mesh,
so the output can itself be the input of the next cycle (same --base / --layers).

usage: su2_mmg_adapt_bl.py current.su2 flow.vtu out.su2 --base base.su2 --ni 401 --layers 45
         [--fields Mach,Temperature_tr] [--target-nodes 100000] [--max-aniso 15] [--hmin 1e-5] [--hmax 0.02]
         [--hgrad 1.3] [--workdir DIR] [--hessian quad|lsq2] [--combine sum|intersect]
"""
import argparse, os, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from su2_mmg_adapt import (read_vtu, tri_areas, min_angles, unique_edges, recover_hessian,  # noqa: E402
                           write_medit, write_sol, read_medit)
from adapt_checks import (AdaptError, validate_mesh, check_vtu_matches_mesh, check_sensor,  # noqa: E402
                          check_target, fresh_output, match_interface, check_interface_edges)
from hessian import quad_hessian, abs_metric, combine, mirror_hessian  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r_adapt_review'))


def read_mesh(path):
    """Return pts (n,2), elems (list of int arrays, 3 or 4 nodes), markers {name: (ne,2)}."""
    L = [l.strip() for l in open(path) if l.strip() and not l.lstrip().startswith('%')]
    elems, pts, marks, i = [], None, {}, 0
    while i < len(L):
        k, _, v = L[i].partition('=')
        k = k.strip()
        if k == 'NELEM':
            n = int(v.split()[0])
            for ln in L[i + 1:i + 1 + n]:
                t = ln.split()
                elems.append(np.array(t[1:5] if t[0] == '9' else t[1:4], dtype=np.int64))
            i += n
        elif k == 'NPOIN':
            n = int(v.split()[0])
            pts = np.array(' '.join(L[i + 1:i + 1 + n]).split(), dtype=float).reshape(n, -1)[:, :2]
            i += n
        elif k == 'MARKER_TAG':
            name = v.strip()
            ne = int(L[i + 1].partition('=')[2].split()[0])
            e = np.array(' '.join(L[i + 2:i + 2 + ne]).split(), dtype=np.int64).reshape(ne, -1)[:, 1:3]
            marks[name] = e
            i += 1 + ne
        i += 1
    return pts, elems, marks


def write_medit_req(path, pts, tris, edges, refs, corners, free_ref=4):
    """Medit mesh; every boundary edge except ref free_ref is a RequiredEdge, corners are RequiredVertices."""
    with open(path, 'w') as f:
        f.write("MeshVersionFormatted 2\nDimension 2\n\nVertices\n%d\n" % len(pts))
        np.savetxt(f, pts, fmt='%.16e %.16e 0')
        f.write("\nTriangles\n%d\n" % len(tris))
        np.savetxt(f, np.column_stack([tris + 1, np.zeros(len(tris), dtype=np.int64)]), fmt='%d')
        f.write("\nEdges\n%d\n" % len(edges))
        np.savetxt(f, np.column_stack([edges + 1, refs]), fmt='%d')
        req = np.where(refs != free_ref)[0] + 1
        f.write("\nRequiredEdges\n%d\n" % len(req))
        np.savetxt(f, req, fmt='%d')
        if len(corners):
            f.write("\nCorners\n%d\n" % len(corners)); np.savetxt(f, corners + 1, fmt='%d')
            f.write("\nRequiredVertices\n%d\n" % len(corners)); np.savetxt(f, corners + 1, fmt='%d')
        f.write("\nEnd\n")


def sensor_hessians(P, elems, flds, method):
    """|H| of each range-normalised sensor on the FULL hybrid mesh (layer quads + outer cells), so vertices on the
    layer interface see both sides. method: quad (Phase 2, whitened quadratic LSQ) or lsq2 (original two-pass
    gradient-of-gradient, kept for comparison)."""
    out, stats = [], {}
    if method == 'lsq2':
        E = np.unique(np.sort(np.concatenate([np.column_stack([e, np.roll(e, -1)]) for e in elems]), axis=1), axis=0)
    for f in flds:
        g = f / np.ptp(f)
        if method == 'quad':
            H, _ = quad_hessian(P, elems, g, stats)
        elif method == 'lsq2':
            h = recover_hessian(P, E, g)
            H = np.empty((len(P), 2, 2))
            H[:, 0, 0], H[:, 0, 1], H[:, 1, 0], H[:, 1, 1] = h[:, 0], h[:, 1], h[:, 1], h[:, 2]
        else:
            raise AdaptError("unknown --hessian %s" % method)
        out.append(abs_metric(H))
    return out, stats


def dump_metric(path, P, T, M, Habs, names, flds):
    """Legacy VTK (ASCII) of the adapted region with the criteria: requested sizes h = 1/sqrt(eig M), stretching
    h_max/h_min, direction of h_min (unit vector), per-sensor Frobenius |H| (range-normalised) and the sensor fields."""
    Mm = np.stack([np.stack([M[:, 0], M[:, 1]], 1), np.stack([M[:, 1], M[:, 2]], 1)], 1)
    lam, R = np.linalg.eigh(Mm)                       # ascending: lam[:,1] largest -> smallest size
    h_small, h_large = 1 / np.sqrt(lam[:, 1]), 1 / np.sqrt(lam[:, 0])
    with open(path, 'w') as f:
        f.write("# vtk DataFile Version 3.0\nadaptation criteria\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write("POINTS %d double\n" % len(P)); np.savetxt(f, np.column_stack([P, np.zeros(len(P))]), fmt='%.10e')
        f.write("CELLS %d %d\n" % (len(T), 4 * len(T))); np.savetxt(f, np.column_stack([np.full(len(T), 3), T]), fmt='%d')
        f.write("CELL_TYPES %d\n" % len(T)); np.savetxt(f, np.full(len(T), 5), fmt='%d')
        f.write("POINT_DATA %d\n" % len(P))
        sc = [('h_min_requested', h_small), ('h_max_requested', h_large), ('stretching', h_large / h_small),
              ('log10_h_min', np.log10(h_small))]
        nm = names + ([n + '_mirror' for n in names] if len(Habs) > len(names) else [])
        sc += [('absH_' + n, np.sqrt((H ** 2).sum((1, 2)))) for n, H in zip(nm, Habs)]
        sc += [(n, v) for n, v in zip(names, flds)]
        for n, v in sc:
            f.write("SCALARS %s double 1\nLOOKUP_TABLE default\n" % n); np.savetxt(f, v, fmt='%.8e')
        f.write("VECTORS dir_h_min double\n"); np.savetxt(f, np.column_stack([R[:, :, 1], np.zeros(len(P))]), fmt='%.6e')


def metric(pts, tris, Habs, N, hmin, hmax, aniso, how='sum', norm_p=None):
    areas = np.abs(tri_areas(pts, tris))
    vol = np.bincount(tris.ravel(), np.repeat(areas / 3.0, 3), len(pts))
    Hs = combine(Habs, how)
    if norm_p is not None:   # opt-in multiscale Lp normalisation (r_adapt_review/metric_lp.py); default path unchanged
        from metric_lp import metric_from_hessian
        try:
            return metric_from_hessian(Hs, vol, N, hmin, hmax, aniso, float(norm_p))
        except ValueError as e:
            raise AdaptError("Lp metric: %s" % e)
    lam, R = np.linalg.eigh(Hs)
    lam = np.maximum(lam, 0.0)
    lo, hi, r2 = 1.0 / hmax ** 2, 1.0 / hmin ** 2, 1.0 / aniso ** 2

    def clip(c):
        L = np.clip(c * lam, lo, hi)
        L[:, 0] = np.maximum(L[:, 0], L[:, 1] * r2)   # cap stretching: lam_min >= lam_max / aniso^2
        L[:, 1] = np.maximum(L[:, 1], L[:, 0] * r2)
        return L

    cplx = lambda L: np.sum(np.sqrt(L[:, 0] * L[:, 1]) * vol)
    c0 = np.sum(np.sqrt(np.maximum(lam[:, 0] * lam[:, 1], 1e-300)) * vol)
    c = N / c0 if c0 > 0 else 1.0
    for _ in range(60):
        C = cplx(clip(c))
        if abs(C - N) < 1e-3 * N:
            break
        c *= N / C
    L = clip(c)
    M = np.einsum('nij,nj,nkj->nik', R, L, R)
    return np.stack([M[:, 0, 0], M[:, 0, 1], M[:, 1, 1]], axis=1), cplx(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mesh'); ap.add_argument('vtu'); ap.add_argument('out')
    ap.add_argument('--base', required=True); ap.add_argument('--ni', type=int, required=True)
    ap.add_argument('--layers', type=int, required=True)
    ap.add_argument('--fields', default='Mach,Temperature_tr')
    ap.add_argument('--target-nodes', type=float, default=None)
    ap.add_argument('--max-aniso', type=float, default=15.0)
    ap.add_argument('--hmin', type=float, default=1e-5); ap.add_argument('--hmax', type=float, default=0.02)
    ap.add_argument('--hgrad', type=float, default=1.3)
    ap.add_argument('--mmg', default=os.path.expanduser('~/software/mmg/bin/mmg2d_O3'))
    ap.add_argument('--workdir', default='mmg_bl')
    ap.add_argument('--symmetric', action='store_true',
                    help='steady symmetric cases only: adapt the upper half with a metric from both halves, then mirror')
    ap.add_argument('--hessian', choices=['quad', 'lsq2'], default='quad',
                    help='quad: whitened quadratic least squares on the full hybrid mesh (default); lsq2: original')
    ap.add_argument('--dump-metric', default=None,
                    help='write the adaptation criteria (per-sensor |H|, requested sizes h_min/h_max, stretching, '
                         'direction) on the region being adapted to this legacy .vtk file (ParaView)')
    ap.add_argument('--norm-p', choices=['1', '2', '4', 'inf'], default=None,
                    help='opt-in multiscale Lp normalisation det(|H|)^(-1/(2p+2)) (default: legacy complexity scaling)')
    ap.add_argument('--combine', choices=['sum', 'intersect'], default='sum',
                    help='combine the per-sensor metrics by summation (default) or metric intersection')
    a = ap.parse_args()
    ni, K = a.ni, a.layers
    nl = (K + 1) * ni                                   # layer nodes: ids 0..nl-1 (rows j = 0..K)

    bp, be, bm = read_mesh(a.base)
    cp, ce, cm = read_mesh(a.mesh)
    MK = ['Wall', 'Farfield', 'Outlet']
    sb = validate_mesh(bp, be, bm, required_markers=MK, label="base mesh")
    sc = validate_mesh(cp, ce, cm, ref_area=sb['area'], required_markers=MK, label="current mesh")
    print("inputs valid: base %d nodes area %.10e; current %d nodes, %d quads + %d tris"
          % (sb['nodes'], sb['area'], sc['nodes'], sc['quads'], sc['tris']))
    if len(cp) < nl or not np.allclose(bp[:nl], cp[:nl], atol=1e-12):
        raise AdaptError("layer nodes (ids < %d) of the current mesh differ from the base mesh" % nl)
    vp, vf = read_vtu(a.vtu)
    dv = check_vtu_matches_mesh(cp, vp)
    print("vtu <-> mesh node correspondence verified (max coordinate difference %.2e)" % dv)
    N = a.target_nodes or float(len(cp))
    if N <= nl:
        raise AdaptError("target %d nodes <= %d nodes in the kept wall layers" % (N, nl))

    # layer (from the base mesh): quads with all nodes in rows 0..K
    layer = [q for q in be if len(q) == 4 and q.max() < nl]
    if len(layer) != K * (ni - 1):
        raise AdaptError("unexpected layer size %d (expected %d): base mesh not the structured generator output?"
                         % (len(layer), K * (ni - 1)))
    # outer region of the current mesh: every element not entirely in the layer; adapted on the upper half (y >= 0)
    # only, with the centreline as a fixed boundary, then mirrored -> exactly symmetric mesh
    EPS = 1e-10
    outer = [e for e in ce if not (len(e) == 4 and e.max() < nl)]
    tris = np.concatenate([np.array([e[[0, 1, 2]], e[[0, 2, 3]]]) if len(e) == 4 else e[None, :] for e in outer])
    if a.symmetric:
        tris = tris[(cp[tris, 1] >= -EPS).all(1)]
    on = np.unique(tris)
    g2l = -np.ones(len(cp), dtype=np.int64); g2l[on] = np.arange(len(on))
    op, ot = cp[on], g2l[tris]
    fl = tri_areas(op, ot) < 0; ot[fl] = ot[fl][:, [0, 2, 1]]
    # boundary edges of the half region, classified: 1 interface (row K), 2 Farfield, 3 Outlet, 4 centreline
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    be_ = ue[cnt == 1]
    key = lambda E2: set(map(tuple, np.sort(E2, axis=1)))
    far, outs = key(cm['Farfield']), key(cm['Outlet'])
    rowk = lambda v: (v >= K * ni) & (v < (K + 1) * ni)
    ref = np.zeros(len(be_), dtype=np.int64)
    for k, (p, q) in enumerate(be_):
        if rowk(p) and rowk(q): ref[k] = 1
        elif (p, q) in far: ref[k] = 2
        elif (p, q) in outs: ref[k] = 3
        elif a.symmetric and abs(cp[p, 1]) < EPS and abs(cp[q, 1]) < EPS: ref[k] = 4
        else: raise AdaptError("unclassified boundary edge %d-%d at %s %s (current mesh not symmetric?)" % (p, q, cp[p], cp[q]))
    E, Rf = g2l[be_], ref
    pm = np.unique(np.column_stack([E.ravel(), np.repeat(Rf, 2)]), axis=0)
    nodes, c2 = np.unique(pm[:, 0], return_counts=True)
    corners = nodes[c2 > 1]

    flds = []
    for f in a.fields.split(','):
        if f == 'Density' and f not in vf:   # mixture density = sum of species densities
            ks = sorted(k for k in vf if k.startswith('Density_'))
            if not ks:
                raise AdaptError("sensor Density: no Density_k fields in vtu")
            vf[f] = np.sum([np.asarray(vf[k], float) for k in ks], axis=0)
        if f not in vf:
            raise AdaptError("sensor field %s not in vtu (available: %s)" % (f, ", ".join(sorted(vf))))
        v = np.asarray(vf[f], float)
        v = np.linalg.norm(v, axis=1) if v.ndim > 1 else v
        check_sensor(f, v, len(cp))
        flds.append(v)
    if a.symmetric:   # metric must see both halves: add each field sampled at the mirror image (x, -y)
        q = np.round(cp * 1e9).astype(np.int64); idx = {tuple(t): k for k, t in enumerate(q)}
        mirror = np.array([idx.get((x, -y), -1) for x, y in q])
        miss = (mirror < 0).sum()
        if miss:
            raise AdaptError("--symmetric: current mesh is not symmetric (%d nodes without a mirror image)" % miss)
    Habs, hst = sensor_hessians(cp, ce, flds, a.hessian)
    if hst:
        print("hessian %s: stencil min %d median %.0f, cond max %.2e median %.2e, 3-ring refits %d"
              % (a.hessian, hst['stencil_min'], hst['stencil_median'], hst['cond_max'], hst['cond_median'],
                 hst['refit_3ring']))
    if a.symmetric:
        Habs += [mirror_hessian(H, mirror) for H in Habs]
    print("sensors %s, combination %s" % (a.fields, a.combine))
    rowK = cp[K * ni:(K + 1) * ni]

    def nearest_row(xy):
        return K * ni + match_interface(xy, rowK, 1e-9 * max(1.0, float(np.abs(rowK).max())))

    def assemble(mp, mt, me, mr):
        ki = np.unique(me[mr == 1]); sy = np.unique(me[mr == 4])
        if len(sy) and np.abs(mp[sy, 1]).max() > 1e-9:
            raise AdaptError('centreline vertex left y = 0 (%.3e)' % np.abs(mp[sy, 1]).max())
        mp = mp.copy(); mp[sy, 1] = 0.0
        sy = np.union1d(sy, np.where(np.abs(mp[:, 1]) < EPS)[0])
        up = -np.ones(len(mp), dtype=np.int64); lo = -np.ones(len(mp), dtype=np.int64)
        up[ki] = nearest_row(mp[ki])
        if a.symmetric:
            lo[ki] = nearest_row(mp[ki] * [1, -1])
        rest = np.setdiff1d(np.arange(len(mp)), ki)
        up[rest] = nl + np.arange(len(rest))
        mir = np.setdiff1d(rest, sy) if a.symmetric else np.zeros(0, dtype=np.int64)  # mirrored copies
        lo[np.intersect1d(rest, sy)] = up[np.intersect1d(rest, sy)]
        lo[mir] = nl + len(rest) + np.arange(len(mir))
        P = np.concatenate([cp[:nl], mp[rest], mp[mir] * [1, -1]])
        T = np.concatenate([up[mt], lo[mt][:, [0, 2, 1]]]) if a.symmetric else up[mt]
        a2 = tri_areas(P, T); T[a2 < 0] = T[a2 < 0][:, [0, 2, 1]]
        lower = (lambda r: lo[me[mr == r]][:, ::-1]) if a.symmetric else (lambda r: np.zeros((0, 2), dtype=np.int64))
        marks = {'Wall': bm['Wall'],
                 'Farfield': np.concatenate([up[me[mr == 2]], lower(2)]),
                 'Outlet': np.concatenate([bm['Outlet'][~(bm['Outlet'] >= nl).any(1)], up[me[mr == 3]], lower(3)])}
        return P, T, marks

    w = os.path.abspath(a.workdir); os.makedirs(w, exist_ok=True)
    fin, fsol, fout = [os.path.join(w, x) for x in ('in.mesh', 'in.sol', 'out.mesh')]
    write_medit_req(fin, op, ot, E, Rf, corners)
    want = N - nl; Neff = want / 2.0 if a.symmetric else want
    n_req = len(np.unique(E[Rf != 4]))
    check_target(Neff, n_req, float(np.abs(tri_areas(op, ot)).sum()), a.hmin, a.hmax)
    for attempt in range(5):   # MMG's vertex count is not exactly the metric complexity: rescale until within 5%
        M, C = metric(op, ot, [H[on] for H in Habs], Neff, a.hmin, a.hmax, a.max_aniso, a.combine, a.norm_p)
        write_sol(fsol, M)
        if a.dump_metric:
            dump_metric(a.dump_metric, op, ot, M, [H[on] for H in Habs], a.fields.split(','), [f[on] for f in flds])
        for old in (fout, fout[:-5] + '.sol'):
            if os.path.exists(old):
                os.remove(old)
        t0 = time.time()
        cmd = [a.mmg, '-in', fin, '-sol', fsol, '-out', fout, '-hgrad', str(a.hgrad),
               '-hmin', str(a.hmin), '-hmax', str(a.hmax), '-v', '1']
        r = subprocess.run(cmd, cwd=w, stdout=open(os.path.join(w, 'mmg.log'), 'w'), stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise AdaptError("mmg failed (return code %d), see %s/mmg.log" % (r.returncode, w))
        fresh_output(fout, t0)
        P, T, marks = assemble(*read_medit(fout))
        got = len(P) - nl
        print("attempt %d: metric complexity %.4g -> outer vertices (both halves) %d (target %d)"
              % (attempt, C, got, want))
        if abs(got - want) < 0.05 * want:
            break
        Neff *= want / got
    print("layer: %d rows, %d nodes, %d quads" % (K, nl, len(layer)))
    # symmetry check: every node has a mirror image
    q = np.round(P * 1e9).astype(np.int64); qs = set(map(tuple, q))
    nm_ = sum((x, -y) not in qs for x, y in q)
    print("symmetry: %d of %d nodes without an exact mirror image" % (nm_, len(P)))
    if a.symmetric and nm_:
        raise AdaptError("--symmetric output is not symmetric (%d nodes without a mirror image)" % nm_)
    # interface conformity: the triangle edges lying on row K are exactly the row-K segments
    TE = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    onK = ((TE >= K * ni) & (TE < (K + 1) * ni)).all(1)
    check_interface_edges(np.unique(TE[onK], axis=0),
                          np.column_stack([K * ni + np.arange(ni - 1), K * ni + np.arange(1, ni)]))
    so = validate_mesh(P, list(layer) + list(T), marks, ref_area=sb['area'], required_markers=MK, label="adapted mesh")
    print("output valid: %d nodes, %d quads + %d tris, area %.10e (base %.10e), min element area %.3e"
          % (so['nodes'], so['quads'], so['tris'], so['area'], sb['area'], so['min_area']))
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as f:
        f.write("NDIME= 2\nNELEM= %d\n" % (len(layer) + len(T)))
        k = 0
        for qd in layer:
            f.write("9 %d %d %d %d %d\n" % (*qd, k)); k += 1
        for t in T:
            f.write("5 %d %d %d %d\n" % (*t, k)); k += 1
        f.write("NPOIN= %d\n" % len(P))
        np.savetxt(f, np.column_stack([P, np.arange(len(P))]), fmt='%.16e %.16e %d')
        f.write("NMARK= 3\n")
        for nm in ('Wall', 'Farfield', 'Outlet'):
            e2 = marks[nm]
            f.write("MARKER_TAG= %s\nMARKER_ELEMS= %d\n" % (nm, len(e2)))
            np.savetxt(f, np.column_stack([np.full(len(e2), 3), e2]), fmt='%d')
    os.replace(tmp, a.out)
    print("nodes %d -> %d (layer %d + outer %d); elements: %d quads + %d triangles"
          % (len(cp), len(P), nl, len(P) - nl, len(layer), len(T)))
    print("markers: " + ", ".join("%s %d" % (n, len(e2)) for n, e2 in marks.items()))
    print("outer min angle %.2f deg (input outer %.2f deg)" % (min_angles(P, T), min_angles(op, ot)))
    print("wrote", a.out)


if __name__ == '__main__':
    try:
        main()
    except AdaptError as err:
        print("ADAPT ERROR:", err, file=sys.stderr)
        sys.exit(2)
