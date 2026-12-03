#!/usr/bin/env python3
"""Metric adaptation with MMG2D that KEEPS the structured wall layers of a structured 2-D SU2 mesh (any geometry).

For meshes with node id = j*Ni + i and j = 0 along the wall line (make_double_cone_mesh.py, make_biconic... with that
ordering): every element whose nodes all lie in rows j <= K (--layers K) is kept unchanged (quads, node ids
0..(K+1)*Ni-1 preserved, so the result can be adapted again with the same --ni / --layers). The region outside row K is
triangulated and adapted with the Hessian metric (Mach / Pressure / ... sensors, optional multiscale Lp --norm-p).
Row K becomes a RequiredEdges interface (unchanged, conforming). All markers are kept: their edges inside the layer
come from the input, the outer ones are rebuilt from MMG edge references. Unlike su2_mmg_adapt_bl.py this does not
assume the cylinder topology, symmetry or marker names.

usage: su2_mmg_adapt_layers.py mesh.su2 flow.vtu out.su2 --ni NI --layers K --target-nodes N
         [--fields Mach,Pressure] [--norm-p 1] [--max-aniso 5] [--hmin 1e-5] [--hmax 0.02] [--hgrad 1.3] [--workdir DIR]
"""
import argparse, os, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from su2_mmg_adapt import read_vtu, tri_areas, min_angles, write_sol, read_medit           # noqa: E402
from adapt_checks import (AdaptError, validate_mesh, check_vtu_matches_mesh, check_sensor,  # noqa: E402
                          check_target, fresh_output)
from su2_mmg_adapt_bl import read_mesh, sensor_hessians, metric                             # noqa: E402
from su2_mmg_adapt_any import triangulate, corners_of                                       # noqa: E402


def write_medit_req(path, P, T, edges, refs, corners, required_edges):
    with open(path, 'w') as f:
        f.write("MeshVersionFormatted 2\nDimension 2\n\nVertices\n%d\n" % len(P))
        np.savetxt(f, np.column_stack([P, np.zeros(len(P))]), fmt='%.16e %.16e %d')
        f.write("\nTriangles\n%d\n" % len(T)); np.savetxt(f, np.column_stack([T + 1, np.zeros(len(T), int)]), fmt='%d')
        f.write("\nEdges\n%d\n" % len(edges)); np.savetxt(f, np.column_stack([edges + 1, refs]), fmt='%d')
        f.write("\nRequiredEdges\n%d\n" % len(required_edges)); np.savetxt(f, required_edges + 1, fmt='%d')
        f.write("\nCorners\n%d\n" % len(corners)); np.savetxt(f, corners + 1, fmt='%d')
        f.write("\nRequiredVertices\n%d\n" % len(corners)); np.savetxt(f, corners + 1, fmt='%d')
        f.write("\nEnd\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mesh'); ap.add_argument('vtu'); ap.add_argument('out')
    ap.add_argument('--ni', type=int, required=True, help='nodes per row of the structured base (node id = j*Ni + i)')
    ap.add_argument('--layers', type=int, required=True, help='wall rows kept: elements with all nodes in rows <= K')
    ap.add_argument('--target-nodes', type=float, required=True, help='total node count of the output mesh')
    ap.add_argument('--fields', default='Mach,Pressure')
    ap.add_argument('--max-aniso', type=float, default=5.0)
    ap.add_argument('--hmin', type=float, default=1e-5); ap.add_argument('--hmax', type=float, default=0.02)
    ap.add_argument('--hgrad', type=float, default=1.3)
    ap.add_argument('--combine', choices=['sum', 'intersect'], default='sum')
    ap.add_argument('--norm-p', choices=['1', '2', '4', 'inf'], default=None)
    ap.add_argument('--corner-angle', type=float, default=1e-6, help='boundary turn [deg] above which a vertex is pinned (tiny = keep curved boundaries exactly)')
    ap.add_argument('--mmg', default=os.path.expanduser('~/software/mmg/bin/mmg2d_O3'))
    ap.add_argument('--workdir', default='mmg_layers')
    a = ap.parse_args()
    if a.norm_p is not None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r_adapt_review'))

    P, E, marks = read_mesh(a.mesh)
    names = list(marks)
    s0 = validate_mesh(P, E, marks, required_markers=names, label="input mesh")
    Ni, K = a.ni, a.layers
    nl = (K + 1) * Ni           # nodes of rows 0..K (kept, ids unchanged)
    k0 = K * Ni                 # first node of the interface row K
    if nl >= len(P) or len(P) < Ni * (K + 2):
        raise AdaptError("--ni %d / --layers %d do not fit a mesh of %d nodes" % (Ni, K, len(P)))
    # the base rows must still be the structured layer: row j node i at j*Ni+i, contiguous along the row
    for j in (0, K):
        d = np.hypot(*np.diff(P[j * Ni:(j + 1) * Ni], axis=0).T)
        if d.min() <= 0 or d.max() > 50 * np.median(d):
            raise AdaptError("row %d is not a structured row of %d nodes (check --ni)" % (j, Ni))
    kept = [e for e in E if e.max() < nl]
    outer = [e for e in E if e.max() >= nl]
    if any(e.min() < k0 for e in outer):
        raise AdaptError("an element spans rows < K and > K: the mesh is not layered as node id = j*Ni + i")
    if any(len(e) != 4 for e in kept):
        raise AdaptError("the kept layer must be all quads")

    vp, vf = read_vtu(a.vtu); check_vtu_matches_mesh(P, vp)
    flds = []
    for f in a.fields.split(','):
        if f not in vf:
            raise AdaptError("sensor %s not in vtu (available: %s)" % (f, ", ".join(sorted(vf))))
        v = np.asarray(vf[f], float); v = np.linalg.norm(v, axis=1) if v.ndim > 1 else v
        check_sensor(f, v, len(P)); flds.append(v)
    Habs, hst = sensor_hessians(P, E, flds, 'quad')

    # outer region, local numbering (interface row K first)
    gid = np.arange(k0, len(P)); loc = np.full(len(P), -1); loc[gid] = np.arange(len(gid))
    Po = P[gid]
    To = loc[triangulate(outer)]; fl = tri_areas(Po, To) < 0; To[fl] = To[fl][:, [0, 2, 1]]
    om_in = {n: loc[e] for n, e in ((n, marks[n][marks[n].max(1) >= nl]) for n in names)}
    om_in = {n: e for n, e in om_in.items() if len(e)}
    inter = np.column_stack([np.arange(Ni - 1), np.arange(1, Ni)])  # local ids 0..Ni-1 = row K
    onames = list(om_in) + ['__interface__']
    omarks = dict(om_in); omarks['__interface__'] = inter
    edges = np.concatenate([omarks[n] for n in onames])
    refs = np.concatenate([np.full(len(omarks[n]), k + 1) for k, n in enumerate(onames)])
    req = np.arange(len(edges) - len(inter), len(edges))
    cor = corners_of(Po, omarks, a.corner_angle)
    cor = np.union1d(cor, np.arange(Ni))  # keep every interface vertex
    N_out = a.target_nodes - k0
    so0 = validate_mesh(Po, list(To), {n: omarks[n] for n in onames}, required_markers=onames, label="outer region")
    check_target(N_out, len(cor), so0['area'], a.hmin, a.hmax)
    print("input valid: %d nodes (%d kept in rows 0..%d), %d quads + %d tris; outer region %d nodes, area %.6e; "
          "hessian cond max %.1e" % (s0['nodes'], nl, K, s0['quads'], s0['tris'], len(Po), so0['area'], hst['cond_max']))

    w = os.path.abspath(a.workdir); os.makedirs(w, exist_ok=True)
    fin, fsol, fout = [os.path.join(w, x) for x in ('in.mesh', 'in.sol', 'out.mesh')]
    write_medit_req(fin, Po, To, edges, refs, cor, req)
    # pinned boundary vertices cannot be removed: give them (at least) the size of their boundary edges, so MMG grades
    # away from closely spaced pinned points instead of leaving slivers next to them
    hb = np.full(len(Po), np.inf)
    for p, q in edges:
        L = np.hypot(*(Po[p] - Po[q]))
        hb[p] = min(hb[p], L); hb[q] = min(hb[q], L)
    pin = cor[np.isfinite(hb[cor])]
    Neff = N_out
    for attempt in range(6):
        M, C = metric(Po, To, [h[gid] for h in Habs], Neff, a.hmin, a.hmax, a.max_aniso, a.combine, a.norm_p)
        lam_max = 0.5 * (M[pin, 0] + M[pin, 2]) + np.sqrt(0.25 * (M[pin, 0] - M[pin, 2]) ** 2 + M[pin, 1] ** 2)
        hloc = 1.0 / np.sqrt(lam_max)                      # smallest size the metric asks for at the pinned vertex
        fix = pin[hloc > 1.5 * hb[pin]]                    # metric much coarser than the pinned boundary spacing
        M[fix] = np.column_stack([1 / hb[fix] ** 2, np.zeros(len(fix)), 1 / hb[fix] ** 2])
        write_sol(fsol, M)
        for old in (fout, fout[:-5] + '.sol'):
            if os.path.exists(old):
                os.remove(old)
        t0 = time.time()
        r = subprocess.run([a.mmg, '-in', fin, '-sol', fsol, '-out', fout, '-hgrad', str(a.hgrad), '-hmin', str(a.hmin),
                            '-hmax', str(a.hmax), '-v', '1'], cwd=w, stdout=open(os.path.join(w, 'mmg.log'), 'w'),
                           stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise AdaptError("mmg failed (return code %d), see %s/mmg.log" % (r.returncode, w))
        fresh_output(fout, t0)
        mp, mt, me, mr = read_medit(fout)
        print("attempt %d: complexity %.4g -> %d outer vertices (target %d)" % (attempt, C, len(mp), N_out))
        if abs(len(mp) - N_out) < 0.03 * N_out:
            break
        Neff *= N_out / len(mp)

    # merge: interface vertices of the MMG output must coincide with row K (RequiredEdges)
    from scipy.spatial import cKDTree
    rowpts = P[k0:nl]
    tol = 1e-9 * max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))
    dd, ii = cKDTree(rowpts).query(mp)
    gmap = np.empty(len(mp), dtype=np.int64); nxt = nl; newpts = []
    hit = 0
    for v in range(len(mp)):
        if dd[v] < tol:
            gmap[v] = k0 + ii[v]; hit += 1
        else:
            gmap[v] = nxt; nxt += 1; newpts.append(mp[v])
    if hit != Ni:
        raise AdaptError("interface not preserved by MMG: %d of %d row-K vertices found" % (hit, Ni))
    PF = np.vstack([P[:nl], np.array(newpts)])
    TF = gmap[mt]; a2 = tri_areas(PF, TF); TF[a2 < 0] = TF[a2 < 0][:, [0, 2, 1]]
    out_marks = {}
    for n in names:
        parts = [marks[n][marks[n].max(1) < nl]]
        if n in om_in:
            parts.append(gmap[me[mr == onames.index(n) + 1]])
        out_marks[n] = np.concatenate(parts)
    elems = list(kept) + list(TF)
    so = validate_mesh(PF, elems, out_marks, ref_area=s0['area'], required_markers=names, label="adapted mesh")
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as f:
        f.write("NDIME= 2\nNELEM= %d\n" % len(elems))
        for k, e in enumerate(elems):
            f.write(("9 %d %d %d %d %d\n" % (*e, k)) if len(e) == 4 else ("5 %d %d %d %d\n" % (*e, k)))
        f.write("NPOIN= %d\n" % len(PF)); np.savetxt(f, np.column_stack([PF, np.arange(len(PF))]), fmt='%.16e %.16e %d')
        f.write("NMARK= %d\n" % len(names))
        for n in names:
            e2 = out_marks[n]; f.write("MARKER_TAG= %s\nMARKER_ELEMS= %d\n" % (n, len(e2)))
            np.savetxt(f, np.column_stack([np.full(len(e2), 3), e2]), fmt='%d')
    os.replace(tmp, a.out)
    print("output valid: %d nodes (%d kept layer + %d adapted), %d quads + %d triangles, area %.10e (input %.10e), "
          "min triangle angle %.2f deg; markers %s; wrote %s"
          % (so['nodes'], nl, len(PF) - nl, len(kept), len(TF), so['area'], s0['area'], min_angles(PF, TF),
             ", ".join("%s %d" % (n, len(out_marks[n])) for n in names), a.out))


if __name__ == '__main__':
    try:
        main()
    except AdaptError as err:
        print("ADAPT ERROR:", err, file=sys.stderr)
        sys.exit(2)
