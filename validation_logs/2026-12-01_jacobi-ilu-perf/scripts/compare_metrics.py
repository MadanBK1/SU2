#!/usr/bin/env python3
"""Phase 2: compare Hessian / metric formulations at an equal node budget.

For each variant, su2_mmg_adapt_bl.py adapts the same input (mesh + solution) to the same node target. Each mesh
(and the unadapted input mesh) is scored by how well it represents a REFERENCE field from a finer mesh:
  e = f_ref - I_h(f_ref), I_h = P1 interpolant on the candidate mesh of f_ref sampled at its nodes,
evaluated at the reference nodes, area-weighted L1 and max over the domain (and over the shock band). This is a
mesh-representation (interpolation) error of a fixed field, NOT a solution-accuracy claim.

usage: compare_metrics.py --mesh cur.su2 --vtu flow.vtu --base base.su2 --ni 401 --layers 45 --target 100000
         --ref-mesh fine.su2 --ref-vtu fine.vtu --out DIR
"""
import argparse, os, subprocess, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.tri as mtri

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from su2_mmg_adapt import read_vtu, min_angles    # noqa: E402
from su2_mmg_adapt_bl import read_mesh            # noqa: E402

VARIANTS = [   # tag, --hessian, --combine, --fields
    ("lsq2_sum_M-T", "lsq2", "sum", "Mach,Temperature_tr"),
    ("quad_sum_M-T", "quad", "sum", "Mach,Temperature_tr"),
    ("quad_int_M-T", "quad", "intersect", "Mach,Temperature_tr"),
    ("quad_sum_4", "quad", "sum", "Mach,Temperature_tr,Temperature_ve,Density"),
    ("quad_int_4", "quad", "intersect", "Mach,Temperature_tr,Temperature_ve,Density"),
]
SCORE = ["Mach", "Temperature_tr", "Temperature_ve", "Density"]


def tris_of(E):
    out = []
    for e in E:
        out += [e[[0, 1, 2]], e[[0, 2, 3]]] if len(e) == 4 else [e]
    return np.array(out)


def fields(vf):
    d = {k: np.asarray(vf[k], float) for k in SCORE if k in vf}
    if "Density" not in d:
        d["Density"] = np.sum([np.asarray(vf[k], float) for k in vf if k.startswith("Density_")], axis=0)
    return d


def main():
    ap = argparse.ArgumentParser()
    for k in ("mesh", "vtu", "base", "ref-mesh", "ref-vtu", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--ni", type=int, required=True); ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    t = time.time()
    RP, RE, _ = read_mesh(a.ref_mesh)
    _, rvf = read_vtu(a.ref_vtu); RF = fields(rvf)
    RT = tris_of(RE)
    ar = 0.5 * np.abs((RP[RT[:, 1], 0] - RP[RT[:, 0], 0]) * (RP[RT[:, 2], 1] - RP[RT[:, 0], 1])
                      - (RP[RT[:, 1], 1] - RP[RT[:, 0], 1]) * (RP[RT[:, 2], 0] - RP[RT[:, 0], 0]))
    vol = np.bincount(RT.ravel(), np.repeat(ar / 3, 3), len(RP))
    rtri = mtri.Triangulation(RP[:, 0], RP[:, 1], RT)
    # shock band: reference nodes where the Mach gradient is large (top 5% of |grad M|*h)
    gM = mtri.LinearTriInterpolator(rtri, RF["Mach"]).gradient(RP[:, 0], RP[:, 1])
    gm = np.hypot(np.ma.filled(gM[0], 0), np.ma.filled(gM[1], 0)) * np.sqrt(vol)
    band = gm > np.quantile(gm, 0.95)
    print("reference: %d nodes, area %.10e, read in %.0f s" % (len(RP), vol.sum(), time.time() - t), flush=True)

    meshes = [("input (unadapted)", a.mesh)]
    for tag, hess, comb, flds in VARIANTS:
        if a.only and tag not in a.only.split(","):
            continue
        o = os.path.join(a.out, tag + ".su2")
        if not os.path.exists(o):
            cmd = [sys.executable, os.path.join(HERE, "su2_mmg_adapt_bl.py"), a.mesh, a.vtu, o, "--base", a.base,
                   "--ni", str(a.ni), "--layers", str(a.layers), "--target-nodes", str(a.target),
                   "--hessian", hess, "--combine", comb, "--fields", flds, "--workdir", os.path.join(a.out, "mmg_" + tag)]
            t = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            open(os.path.join(a.out, tag + ".log"), "w").write(r.stdout + r.stderr)
            print("%s: rc %d, %.0f s" % (tag, r.returncode, time.time() - t), flush=True)
            if r.returncode:
                continue
        meshes.append((tag, o))

    rows = []
    for tag, path in meshes:
        P, E, _ = read_mesh(path)
        T = tris_of(E)
        ctri = mtri.Triangulation(P[:, 0], P[:, 1], T)
        row = [tag, len(P), min_angles(P, T[[len(e) == 3 for e in E for _ in ((0, 1) if len(e) == 4 else (0,))]])
               if any(len(e) == 3 for e in E) else 90.0]
        for k in SCORE:
            fr = RF[k]
            s = mtri.LinearTriInterpolator(rtri, fr)(P[:, 0], P[:, 1])
            miss = np.ma.getmaskarray(s)
            s = np.ma.filled(s, np.nan)
            if miss.any():   # nodes just outside the reference's discrete boundary: nearest reference value
                from scipy.spatial import cKDTree
                s[miss] = fr[cKDTree(RP).query(P[miss])[1]]
            back = mtri.LinearTriInterpolator(ctri, s)(RP[:, 0], RP[:, 1])
            ok = ~np.ma.getmaskarray(back)
            e = np.abs(np.ma.filled(back, np.nan) - fr) / np.ptp(fr)
            l1 = np.sum(e[ok] * vol[ok]) / vol[ok].sum()
            l1b = np.sum(e[ok & band] * vol[ok & band]) / vol[ok & band].sum()
            row += [l1, l1b, np.nanmax(e[ok])]
        rows.append(row)
        print("scored", tag, flush=True)

    hdr = "%-18s %7s %7s" % ("mesh", "nodes", "minang") + "".join(
        " | %-14s L1 %8s %8s" % (k[:14], "L1band", "max") for k in SCORE)
    lines = [hdr]
    for r in rows:
        s = "%-18s %7d %7.2f" % tuple(r[:3])
        for k in range(len(SCORE)):
            s += " | %-14s %9.2e %8.2e %8.2e" % ("", *r[3 + 3 * k:6 + 3 * k])
        lines.append(s)
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(a.out, "COMPARE.txt"), "w").write(
        "errors = |f_ref - I_h f_ref| / range(f_ref) at reference nodes; L1 area-weighted (whole domain / shock band)\n"
        + txt + "\nDONE\n")


if __name__ == "__main__":
    main()
