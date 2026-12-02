#!/usr/bin/env python3
"""Whole-domain metric adaptation of an arbitrary 2-D SU2 mesh (inviscid cases, no wall layers kept) with MMG2D.

Reuses the verified Phase 1/2 pieces: validate_mesh (input/output), VTU<->mesh correspondence, sensor checks, quad
Hessian on the full input mesh, metric (sum/intersect, legacy scaling or --norm-p Lp), stale-output guard.
Boundary: every marker edge goes to MMG with its marker as reference; edges may be split/collapsed along the boundary
(straight-segment geometry), vertices where the marker changes or the boundary turns by > --corner-angle are
Corners + RequiredVertices. Markers are rebuilt from the edge references. Output: all-triangle SU2 mesh.

usage: su2_mmg_adapt_any.py mesh.su2 flow.vtu out.su2 --target-nodes N [--fields Mach,Pressure] [--norm-p 1]
         [--max-aniso 15] [--hmin 1e-5] [--hmax 0.05] [--hgrad 1.3] [--combine sum] [--workdir DIR] [--dump-metric f.vtk]
"""
import argparse, os, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from su2_mmg_adapt import read_vtu, tri_areas, min_angles, write_sol, read_medit           # noqa: E402
from adapt_checks import (AdaptError, validate_mesh, check_vtu_matches_mesh, check_sensor,  # noqa: E402
                          check_target, fresh_output)
from su2_mmg_adapt_bl import read_mesh, sensor_hessians, metric, dump_metric                # noqa: E402


def triangulate(E):
    out = []
    for e in E:
        out += [e[[0, 1, 2]], e[[0, 2, 3]]] if len(e) == 4 else [e]
    return np.array(out)


def corners_of(P, marks, angle):
    names = list(marks)
    inc = {}
    for k, n in enumerate(names):
        for p, q in marks[n]:
            for v, w in ((p, q), (q, p)):
                inc.setdefault(v, []).append((k, w))
    cs = []
    for v, lst in inc.items():
        if len({k for k, _ in lst}) > 1:
            cs.append(v); continue
        (_, a), (_, b) = lst[0], lst[1]
        d1, d2 = P[v] - P[a], P[b] - P[v]
        c = np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2))
        if np.degrees(np.arccos(np.clip(c, -1, 1))) > angle:
            cs.append(v)
    return np.array(sorted(cs), dtype=np.int64)


def write_medit(path, P, T, edges, refs, corners):
    with open(path, 'w') as f:
        f.write("MeshVersionFormatted 2\nDimension 2\n\nVertices\n%d\n" % len(P))
        np.savetxt(f, np.column_stack([P, np.zeros(len(P))]), fmt='%.16e %.16e %d')
        f.write("\nTriangles\n%d\n" % len(T)); np.savetxt(f, np.column_stack([T + 1, np.zeros(len(T), int)]), fmt='%d')
        f.write("\nEdges\n%d\n" % len(edges)); np.savetxt(f, np.column_stack([edges + 1, refs]), fmt='%d')
        f.write("\nCorners\n%d\n" % len(corners)); np.savetxt(f, corners + 1, fmt='%d')
        f.write("\nRequiredVertices\n%d\n" % len(corners)); np.savetxt(f, corners + 1, fmt='%d')
        f.write("\nEnd\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mesh'); ap.add_argument('vtu'); ap.add_argument('out')
    ap.add_argument('--target-nodes', type=float, required=True)
    ap.add_argument('--fields', default='Mach,Pressure')
    ap.add_argument('--max-aniso', type=float, default=15.0)
    ap.add_argument('--hmin', type=float, default=1e-5); ap.add_argument('--hmax', type=float, default=0.05)
    ap.add_argument('--hgrad', type=float, default=1.3)
    ap.add_argument('--combine', choices=['sum', 'intersect'], default='sum')
    ap.add_argument('--norm-p', choices=['1', '2', '4', 'inf'], default=None)
    ap.add_argument('--corner-angle', type=float, default=1.0)
    ap.add_argument('--mmg', default=os.path.expanduser('~/software/mmg/bin/mmg2d_O3'))
    ap.add_argument('--workdir', default='mmg_any'); ap.add_argument('--dump-metric', default=None)
    a = ap.parse_args()
    if a.norm_p is not None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r_adapt_review'))

    P, E, marks = read_mesh(a.mesh)
    names = list(marks)
    s0 = validate_mesh(P, E, marks, required_markers=names, label="input mesh")
    vp, vf = read_vtu(a.vtu); check_vtu_matches_mesh(P, vp)
    flds = []
    for f in a.fields.split(','):
        if f not in vf:
            raise AdaptError("sensor %s not in vtu (available: %s)" % (f, ", ".join(sorted(vf))))
        v = np.asarray(vf[f], float); v = np.linalg.norm(v, axis=1) if v.ndim > 1 else v
        check_sensor(f, v, len(P)); flds.append(v)
    Habs, hst = sensor_hessians(P, E, flds, 'quad')
    print("input valid: %d nodes, %d quads + %d tris, area %.10e; hessian cond max %.1e, 3-ring refits %d"
          % (s0['nodes'], s0['quads'], s0['tris'], s0['area'], hst['cond_max'], hst['refit_3ring']))
    T = triangulate(E); fl = tri_areas(P, T) < 0; T[fl] = T[fl][:, [0, 2, 1]]
    edges = np.concatenate([marks[n] for n in names])
    refs = np.concatenate([np.full(len(marks[n]), k + 1) for k, n in enumerate(names)])
    cor = corners_of(P, marks, a.corner_angle)
    N = a.target_nodes
    check_target(N, len(cor), s0['area'], a.hmin, a.hmax)

    w = os.path.abspath(a.workdir); os.makedirs(w, exist_ok=True)
    fin, fsol, fout = [os.path.join(w, x) for x in ('in.mesh', 'in.sol', 'out.mesh')]
    write_medit(fin, P, T, edges, refs, cor)
    Neff = N
    for attempt in range(6):
        M, C = metric(P, T, Habs, Neff, a.hmin, a.hmax, a.max_aniso, a.combine, a.norm_p)
        write_sol(fsol, M)
        if a.dump_metric:
            dump_metric(a.dump_metric, P, T, M, Habs, a.fields.split(','), flds)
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
        print("attempt %d: complexity %.4g -> %d vertices (target %d)" % (attempt, C, len(mp), N))
        if abs(len(mp) - N) < 0.03 * N:
            break
        Neff *= N / len(mp)
    a2 = tri_areas(mp, mt); mt[a2 < 0] = mt[a2 < 0][:, [0, 2, 1]]
    om = {n: me[mr == k + 1] for k, n in enumerate(names)}
    so = validate_mesh(mp, list(mt), om, ref_area=s0['area'], required_markers=names, label="adapted mesh")
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as f:
        f.write("NDIME= 2\nNELEM= %d\n" % len(mt))
        np.savetxt(f, np.column_stack([np.full(len(mt), 5), mt, np.arange(len(mt))]), fmt='%d')
        f.write("NPOIN= %d\n" % len(mp)); np.savetxt(f, np.column_stack([mp, np.arange(len(mp))]), fmt='%.16e %.16e %d')
        f.write("NMARK= %d\n" % len(names))
        for n in names:
            e2 = om[n]; f.write("MARKER_TAG= %s\nMARKER_ELEMS= %d\n" % (n, len(e2)))
            np.savetxt(f, np.column_stack([np.full(len(e2), 3), e2]), fmt='%d')
    os.replace(tmp, a.out)
    print("output valid: %d nodes, %d triangles, area %.10e (input %.10e), min angle %.2f deg; markers %s; wrote %s"
          % (so['nodes'], so['tris'], so['area'], s0['area'], min_angles(mp, mt),
             ", ".join("%s %d" % (n, len(om[n])) for n in names), a.out))


if __name__ == '__main__':
    try:
        main()
    except AdaptError as err:
        print("ADAPT ERROR:", err, file=sys.stderr)
        sys.exit(2)
