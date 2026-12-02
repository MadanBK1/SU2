#!/usr/bin/env python3
"""Phase 3: mesh quality of an adapted mesh (physical space, metric space, SU2 dual control volumes, solver).

usage: mesh_quality.py LABEL mesh.su2 MMG_WORKDIR [RUN_DIR]  -> one markdown table row on stdout (--header for header)
physical : outer triangles: min angle, % triangles with min angle < 5 / < 10 deg, aspect ratio (circumradius /
           (2 inradius), 1 = equilateral) 99th percentile and max
metric   : MMG output (out.mesh + out.sol, the metric interpolated to the new vertices): edge length in the metric
           (unit = what the metric asks for), % edges in [1/sqrt2, sqrt2]; element quality in the metric
           Q = 4 sqrt3 A_M / sum l_M^2 (1 = equilateral in the metric): median, % < 0.3
SU2      : dual control-volume statistics from the solver log (min orthogonality angle, max CV face area aspect
           ratio, max CV sub-volume ratio)
solver   : iterations, final rms[Rho_0], mean linear iterations and mean log10 linear residual over the run
"""
import csv, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from su2_mmg_adapt import read_medit        # noqa: E402
from su2_mmg_adapt_bl import read_mesh      # noqa: E402

HDR = ("| mesh | nodes | min angle | %tri<5deg | %tri<10deg | AR p99 | AR max | metric %edges in [0.71,1.41] | "
       "metric Q median | metric %Q<0.3 | SU2 min orth deg | SU2 max CV face AR | SU2 max subvol ratio | "
       "iters | rms Rho0 | mean lin iters | mean log10 lin res |")


def read_sol(path):
    t = open(path).read().split()
    k = t.index("SolAtVertices")
    n = int(t[k + 1]); typ = int(t[k + 3])
    if typ != 3:
        raise ValueError("expected a 2-D tensor metric")
    return np.array(t[k + 4:k + 4 + 3 * n], float).reshape(n, 3)


def tri_stats(P, T):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    la, lb, lc = np.linalg.norm(b - c, axis=1), np.linalg.norm(c - a, axis=1), np.linalg.norm(a - b, axis=1)
    A = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    cosA = np.clip((lb ** 2 + lc ** 2 - la ** 2) / (2 * lb * lc), -1, 1)
    cosB = np.clip((la ** 2 + lc ** 2 - lb ** 2) / (2 * la * lc), -1, 1)
    ang = np.degrees(np.arccos(np.stack([cosA, cosB], 1)))
    ang = np.column_stack([ang, 180 - ang.sum(1)]).min(1)
    s = 0.5 * (la + lb + lc)
    ar = (la * lb * lc / (4 * A)) / (2 * A / s)
    return ang, ar


def main():
    if sys.argv[1] == "--header":
        print(HDR); print("|" + "---|" * HDR.count("|")[:-1] if False else "|" + "---|" * (HDR.count("|") - 1)); return
    label, mesh, wd = sys.argv[1:4]
    run = sys.argv[4] if len(sys.argv) > 4 else None
    P, E, _ = read_mesh(mesh)
    T = np.array([e for e in E if len(e) == 3]).reshape(-1, 3)
    if len(T):
        ang, ar = tri_stats(P, T)
        row = [label, "%d" % len(P), "%.2f" % ang.min(), "%.3f" % (100 * (ang < 5).mean()),
               "%.2f" % (100 * (ang < 10).mean()), "%.1f" % np.percentile(ar, 99), "%.0f" % ar.max()]
    else:   # all-quad mesh: triangle statistics do not apply
        row = [label, "%d" % len(P)] + ["- (quads)"] + ["-"] * 4
    try:
        mp, mt, _, _ = read_medit(os.path.join(wd, "out.mesh"))
        M = read_sol(os.path.join(wd, "out.sol"))
        Mt = lambda i: np.stack([np.stack([M[i, 0], M[i, 1]], 1), np.stack([M[i, 1], M[i, 2]], 1)], 1)
        L2 = []
        for p, q in ((0, 1), (1, 2), (2, 0)):
            e = mp[mt[:, q]] - mp[mt[:, p]]
            Mm = 0.5 * (Mt(mt[:, p]) + Mt(mt[:, q]))
            L2.append(np.einsum("ni,nij,nj->n", e, Mm, e))
        L2 = np.array(L2).T
        l = np.sqrt(L2)
        Mc = (Mt(mt[:, 0]) + Mt(mt[:, 1]) + Mt(mt[:, 2])) / 3
        a, b, c = mp[mt[:, 0]], mp[mt[:, 1]], mp[mt[:, 2]]
        A = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        AM = A * np.sqrt(np.maximum(np.linalg.det(Mc), 0))
        Q = 4 * np.sqrt(3) * AM / L2.sum(1)
        row += ["%.1f" % (100 * ((l > 2 ** -0.5) & (l < 2 ** 0.5)).mean()), "%.3f" % np.median(Q), "%.2f" % (100 * (Q < 0.3).mean())]
    except Exception as ex:   # metric files missing
        row += ["-", "-", "-"]
        print("metric-space quality unavailable: %s" % ex, file=sys.stderr)
    if run and os.path.exists(os.path.join(run, "log.txt")):
        txt = open(os.path.join(run, "log.txt"), errors="replace").read()
        g = lambda name: re.search(re.escape(name) + r"\|\s*([-\d.eE+]+)\|\s*([-\d.eE+]+)\|", txt)
        o, f, s = g("Orthogonality Angle (deg.)"), g("CV Face Area Aspect Ratio"), g("CV Sub-Volume Ratio")
        row += ["%.2f" % float(o.group(1)) if o else "-", "%.1f" % float(f.group(2)) if f else "-",
                "%.1f" % float(s.group(2)) if s else "-"]
        r = list(csv.reader(open(os.path.join(run, "history.csv"))))
        h = [c.strip().strip('"') for c in r[0]]
        v = np.array([[float(x) for x in q] for q in r[1:]])
        col = lambda n: v[:, h.index(n)]
        row += ["%d" % len(v), "%.2f" % col("rms[Rho_0]")[-1], "%.1f" % col("Linear_Solver_Iterations").mean(),
                "%.2f" % col("LinSolRes").mean()]
    else:
        row += ["-"] * 7
    print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
