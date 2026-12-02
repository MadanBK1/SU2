#!/usr/bin/env python3
"""Metric-based adaptation of a 2D SU2 mesh with MMG2D (numpy only).

usage: su2_mmg_adapt.py mesh.su2 flow.vtu out.su2 [--field Mach] [--target-nodes N]
         [--hmin 2e-6] [--hmax 0.02] [--hgrad 1.3] [--mmg PATH] [--workdir DIR]
         [--keep] [--dry-run]
"""
import argparse, os, re, subprocess, sys, tempfile, shutil
import numpy as np


# --------------------------------------------------------------------------- readers
def read_su2(path):
    """Return dict(tris (nt,3) 0-based, pts (n,2), markers [(name, edges(ne,2))], n_quads)."""
    with open(path) as f:
        lines = [l.strip() for l in f]
    lines = [l for l in lines if l and not l.startswith('%')]
    tris, quads, pts, markers = [], [], None, []
    i, nl = 0, len(lines)
    while i < nl:
        l = lines[i]
        key, _, val = l.partition('=')
        key = key.strip()
        if key == 'NDIME':
            assert int(val.split()[0]) == 2, "only 2D meshes supported"
        elif key == 'NELEM':
            n = int(val.split()[0])
            for ln in lines[i + 1:i + 1 + n]:
                t = ln.split()
                if t[0] == '9':
                    quads.append(t[1:5])
                elif t[0] == '5':
                    tris.append(t[1:4])
                else:
                    raise ValueError("unsupported element type %s" % t[0])
            i += n
        elif key == 'NPOIN':
            n = int(val.split()[0])
            pts = np.array(' '.join(lines[i + 1:i + 1 + n]).split(), dtype=float)
            pts = pts.reshape(n, -1)[:, :2]   # x y [idx]  (idx column dropped)
            i += n
        elif key == 'MARKER_TAG':
            name = val.strip()
            ne = int(lines[i + 1].partition('=')[2].split()[0])
            e = np.array(' '.join(lines[i + 2:i + 2 + ne]).split(), dtype=np.int64).reshape(ne, -1)
            markers.append((name, e[:, 1:3]))   # drop leading '3'
            i += 1 + ne
        i += 1
    tris = np.array(tris, dtype=np.int64).reshape(-1, 3)
    quads = np.array(quads, dtype=np.int64).reshape(-1, 4)
    # split each quad (a b c d) into (a b c) and (a c d)
    qt = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]) if len(quads) else quads[:, :3]
    return dict(tris=np.concatenate([tris, qt]), pts=pts, markers=markers,
                n_in_elems=len(tris) + len(quads))


_VTK_DT = {'Float32': '<f4', 'Float64': '<f8', 'Int32': '<i4', 'Int64': '<i8',
           'UInt8': 'u1', 'Int8': 'i1', 'UInt32': '<u4', 'UInt64': '<u8', 'Int16': '<i2', 'UInt16': '<u2'}


def read_vtu(path):
    """Parse SU2's raw-appended VTU. Return (points (n,3), {name: array})."""
    raw = open(path, 'rb').read()
    m = re.search(rb'<AppendedData[^>]*encoding="raw"[^>]*>\s*_', raw)
    if m is None:
        raise ValueError("no raw AppendedData section in %s" % path)
    head = raw[:m.start()].decode('latin-1')
    base = m.end()
    hdr = re.search(r'header_type="(\w+)"', head)
    hsz = 4 if (hdr and hdr.group(1) == 'UInt32') else 8
    arrays = {}
    for tag in re.finditer(r'<DataArray\s[^>]*?/?>', head):
        t = tag.group(0)
        if 'offset=' not in t:
            continue
        g = lambda k: (re.search(k + r'\s*=\s*"([^"]*)"', t) or [None, None])[1]
        name, dt, off = g('Name') or '', g('type'), int(g('offset'))
        nc = int(g('NumberOfComponents') or 1)
        nbytes = int.from_bytes(raw[base + off:base + off + hsz], 'little')
        a = np.frombuffer(raw, dtype=_VTK_DT[dt], count=nbytes // np.dtype(_VTK_DT[dt]).itemsize,
                          offset=base + off + hsz)
        arrays.setdefault(name, a.reshape(-1, nc) if nc > 1 else a)
    if '' not in arrays:
        raise ValueError("no unnamed Points DataArray found")
    return arrays.pop(''), arrays


# --------------------------------------------------------------------------- geometry helpers
def tri_areas(pts, tris):
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def min_angles(pts, tris):
    ang = np.full(len(tris), np.pi)
    for k in range(3):
        p, q, r = pts[tris[:, k]], pts[tris[:, (k + 1) % 3]], pts[tris[:, (k + 2) % 3]]
        u, v = q - p, r - p
        cr = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        ang = np.minimum(ang, np.arctan2(cr, (u * v).sum(1)))
    return np.degrees(ang.min()) if len(tris) else 0.0


def unique_edges(tris):
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e.sort(axis=1)
    return np.unique(e, axis=0)


# --------------------------------------------------------------------------- Hessian recovery
def lsq_gradient(pts, edges, f):
    """Per-vertex weighted least-squares gradient of scalar/vector f (n,) or (n,k) from edge neighbours."""
    n = len(pts)
    i = np.concatenate([edges[:, 0], edges[:, 1]])
    j = np.concatenate([edges[:, 1], edges[:, 0]])
    d = pts[j] - pts[i]
    w = 1.0 / np.maximum((d ** 2).sum(1), 1e-300)           # inverse-distance^2 weights
    A = [np.bincount(i, w * d[:, p] * d[:, q], n) for p, q in ((0, 0), (0, 1), (1, 1))]
    tr = A[0] + A[2]
    reg = 1e-12 * tr + 1e-300                                # guard against singular systems
    a00, a01, a11 = A[0] + reg, A[1], A[2] + reg
    det = a00 * a11 - a01 ** 2
    f2 = f.reshape(n, -1)
    out = np.zeros((n, f2.shape[1], 2))
    for c in range(f2.shape[1]):
        df = f2[j, c] - f2[i, c]
        b0 = np.bincount(i, w * d[:, 0] * df, n)
        b1 = np.bincount(i, w * d[:, 1] * df, n)
        out[:, c, 0] = (a11 * b0 - a01 * b1) / det
        out[:, c, 1] = (a00 * b1 - a01 * b0) / det
    return out


def vertex_smooth(edges, q):
    """Average each vertex value (rows of q) with the mean of its edge neighbours (self + neighbours)."""
    n = len(q)
    i = np.concatenate([edges[:, 0], edges[:, 1]])
    j = np.concatenate([edges[:, 1], edges[:, 0]])
    cnt = np.bincount(i, minlength=n) + 1.0
    out = np.empty_like(q)
    for c in range(q.shape[1]):
        out[:, c] = (q[:, c] + np.bincount(i, q[j, c], n)) / cnt
    return out


def recover_hessian(pts, edges, f):
    g = lsq_gradient(pts, edges, f)[:, 0, :]                 # (n,2): fx, fy
    gg = lsq_gradient(pts, edges, g)                         # (n,2,2): d(fx)/dx,y ; d(fy)/dx,y
    hxx, hyy = gg[:, 0, 0], gg[:, 1, 1]
    hxy = 0.5 * (gg[:, 0, 1] + gg[:, 1, 0])                  # symmetrise
    return vertex_smooth(edges, np.stack([hxx, hxy, hyy], axis=1))


# --------------------------------------------------------------------------- metric
def build_metric(H, vol, N, hmin, hmax):
    """M = c |H| (eigen-decomposition), complexity sum sqrt(det M) vol ~= N, eigenvalues clipped."""
    n = len(H)
    Hm = np.empty((n, 2, 2))
    Hm[:, 0, 0], Hm[:, 0, 1], Hm[:, 1, 0], Hm[:, 1, 1] = H[:, 0], H[:, 1], H[:, 1], H[:, 2]
    lam, R = np.linalg.eigh(Hm)
    lam = np.abs(lam)
    lo, hi = 1.0 / hmax ** 2, 1.0 / hmin ** 2
    c = 1.0
    for _ in range(30):   # c from the un-clipped complexity, then refine because clipping changes it
        L = np.clip(c * lam, lo, hi)
        C = np.sum(np.sqrt(L[:, 0] * L[:, 1]) * vol)
        if c == 1.0:      # first pass: analytic scale  c = N / sum sqrt(det|H|) vol
            c0 = np.sum(np.sqrt(lam[:, 0] * lam[:, 1]) * vol)
            c = N / c0 if c0 > 0 else 1.0
            continue
        if abs(C - N) < 1e-3 * N:
            break
        c *= (N / C) ** 1.0
    L = np.clip(c * lam, lo, hi)
    C = np.sum(np.sqrt(L[:, 0] * L[:, 1]) * vol)
    M = np.einsum('nij,nj,nkj->nik', R, L, R)
    return np.stack([M[:, 0, 0], M[:, 0, 1], M[:, 1, 1]], axis=1), C


# --------------------------------------------------------------------------- Medit I/O
def write_medit(path, pts, tris, edges, edge_refs, corners):
    with open(path, 'w') as f:
        f.write("MeshVersionFormatted 2\nDimension 2\n\nVertices\n%d\n" % len(pts))
        np.savetxt(f, pts, fmt='%.16e %.16e 0')
        f.write("\nTriangles\n%d\n" % len(tris))
        np.savetxt(f, np.column_stack([tris + 1, np.zeros(len(tris), dtype=np.int64)]), fmt='%d')
        f.write("\nEdges\n%d\n" % len(edges))
        np.savetxt(f, np.column_stack([edges + 1, edge_refs]), fmt='%d')
        if len(corners):
            f.write("\nCorners\n%d\n" % len(corners))
            np.savetxt(f, corners + 1, fmt='%d')
        f.write("\nEnd\n")


def write_sol(path, M):
    with open(path, 'w') as f:
        f.write("MeshVersionFormatted 2\nDimension 2\n\nSolAtVertices\n%d\n1 3\n" % len(M))
        np.savetxt(f, M, fmt='%.16e %.16e %.16e')
        f.write("\nEnd\n")


def read_medit(path):
    """Read Vertices / Triangles / Edges; all other sections are skipped."""
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.lstrip().startswith('#')]
    ncol = {'Vertices': 3, 'Triangles': 4, 'Edges': 3}
    out, i = {}, 0
    while i < len(lines):
        kw = lines[i].split()[0]
        if kw == 'End':
            break
        if kw in ('MeshVersionFormatted', 'Dimension'):
            i += 1 if len(lines[i].split()) > 1 else 2
            continue
        if not re.match(r'^[A-Za-z]', kw):
            i += 1
            continue
        rest = lines[i].split()[1:]
        if rest:
            n, i = int(rest[0]), i + 1
        else:
            n, i = int(lines[i + 1].split()[0]), i + 2
        if kw in ncol:
            out[kw] = np.array(' '.join(lines[i:i + n]).split(), dtype=float).reshape(n, -1)[:, :ncol[kw]]
        i += n
    return (out['Vertices'][:, :2], out['Triangles'][:, :3].astype(np.int64) - 1,
            out['Edges'][:, :2].astype(np.int64) - 1, out['Edges'][:, 2].astype(np.int64))


def write_su2(path, pts, tris, edges, refs, names):
    with open(path, 'w') as f:
        f.write("NDIME= 2\nNELEM= %d\n" % len(tris))
        np.savetxt(f, np.column_stack([np.full(len(tris), 5), tris, np.arange(len(tris))]), fmt='%d')
        f.write("NPOIN= %d\n" % len(pts))
        np.savetxt(f, np.column_stack([pts, np.arange(len(pts))]), fmt='%.16e %.16e %d')
        f.write("NMARK= %d\n" % len(names))
        for k, name in enumerate(names, start=1):
            e = edges[refs == k]
            f.write("MARKER_TAG= %s\nMARKER_ELEMS= %d\n" % (name, len(e)))
            np.savetxt(f, np.column_stack([np.full(len(e), 3), e]), fmt='%d')


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mesh'); ap.add_argument('vtu'); ap.add_argument('out')
    ap.add_argument('--field', default='Mach')
    ap.add_argument('--target-nodes', type=float, default=None, help='default: input node count')
    ap.add_argument('--hmin', type=float, default=2e-6)
    ap.add_argument('--hmax', type=float, default=0.02)
    ap.add_argument('--hgrad', type=float, default=1.3)
    ap.add_argument('--mmg', default=os.path.expanduser('~/software/mmg/bin/mmg2d_O3'))
    ap.add_argument('--workdir', default=None)
    ap.add_argument('--keep', action='store_true', help='keep the work directory')
    ap.add_argument('--dry-run', action='store_true', help='write in.mesh/in.sol and stop')
    a = ap.parse_args()
    a.mmg = os.path.abspath(os.path.expanduser(a.mmg))   # run with cwd=workdir, so absolutise
    a.mesh, a.vtu, a.out = [os.path.abspath(p) for p in (a.mesh, a.vtu, a.out)]

    # 1. read mesh and field
    m = read_su2(a.mesh)
    pts, tris = m['pts'], m['tris']
    vp, vf = read_vtu(a.vtu)
    assert len(vp) == len(pts), "vtu has %d points, mesh has %d" % (len(vp), len(pts))
    if a.field not in vf:
        sys.exit("field '%s' not in vtu; available: %s" % (a.field, ', '.join(sorted(vf))))
    f = np.asarray(vf[a.field], dtype=float)
    if f.ndim > 1:
        f = np.linalg.norm(f, axis=1)
    N = a.target_nodes or float(len(pts))
    areas = tri_areas(pts, tris)
    flip = areas < 0
    tris = tris.copy(); tris[flip] = tris[flip][:, [0, 2, 1]]   # make CCW for MMG
    areas = np.abs(areas)

    # 2-4. Hessian, metric
    edges = unique_edges(tris)
    H = recover_hessian(pts, edges, f)
    vol = np.bincount(tris.ravel(), np.repeat(areas / 3.0, 3), len(pts))
    M, C = build_metric(H, vol, N, a.hmin, a.hmax)
    print("metric complexity %.4g (target %.4g)" % (C, N))

    # 5. Medit files. Marker m (1-based, file order) -> edge ref m; corners = nodes in >=2 markers.
    names = [nm for nm, _ in m['markers']]
    be = np.concatenate([e for _, e in m['markers']]) if names else np.zeros((0, 2), dtype=np.int64)
    br = np.concatenate([np.full(len(e), k) for k, (_, e) in enumerate(m['markers'], 1)]) if names \
        else np.zeros(0, dtype=np.int64)
    pm = np.unique(np.concatenate([np.column_stack([e.ravel(), np.full(e.size, k)])
                                   for k, (_, e) in enumerate(m['markers'], 1)]), axis=0)
    nodes, cnt = np.unique(pm[:, 0], return_counts=True)
    corners = nodes[cnt > 1]
    work = os.path.abspath(a.workdir) if a.workdir else tempfile.mkdtemp(prefix='su2mmg_')
    os.makedirs(work, exist_ok=True)
    fin, fsol, fout = [os.path.join(work, x) for x in ('in.mesh', 'in.sol', 'out.mesh')]
    write_medit(fin, pts, tris, be, br, corners)
    write_sol(fsol, M)
    print("input: %d nodes, %d elements (%d after quad split), %d corners" %
          (len(pts), m['n_in_elems'], len(tris), len(corners)))
    print("wrote %s, %s" % (fin, fsol))
    if a.dry_run:
        return

    # 6. run MMG
    cmd = [a.mmg, '-in', fin, '-sol', fsol, '-out', fout, '-hgrad', str(a.hgrad),
           '-hmin', str(a.hmin), '-hmax', str(a.hmax), '-v', '1']
    print(' '.join(cmd))
    r = subprocess.run(cmd, cwd=work)
    if r.returncode != 0 or not os.path.exists(fout):
        sys.exit("mmg failed (returncode %d); work dir kept: %s" % (r.returncode, work))

    # 7. back to SU2
    op, ot, oe, orf = read_medit(fout)
    oa = tri_areas(op, ot)
    fl = oa < 0
    ot[fl] = ot[fl][:, [0, 2, 1]]
    oa = np.abs(oa)
    write_su2(a.out, op, ot, oe, orf, names)

    # 8. summary
    print("nodes: %d -> %d   elements: %d -> %d" % (len(pts), len(op), m['n_in_elems'], len(ot)))
    for k, (nm, e) in enumerate(m['markers'], 1):
        print("  marker %-10s edges %6d -> %6d" % (nm, len(e), int((orf == k).sum())))
    print("element area min/max: %.3e / %.3e (input %.3e / %.3e)" % (oa.min(), oa.max(), areas.min(), areas.max()))
    print("min angle: %.2f deg (input %.2f deg); flipped %d triangles" % (min_angles(op, ot), min_angles(pts, tris), fl.sum()))
    print("wrote %s" % a.out)
    if not a.keep and not a.workdir:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
