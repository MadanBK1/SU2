#!/usr/bin/env python3
"""Adaptation-cycle validation report (cylinder, first order).

usage: cycle_report.py --ref-mesh fine.su2 --ref-run DIR --out REPORT.md  label:mesh.su2:run_dir [...]
For every run: gate (check_run.py), nodes, iterations, solve wall time (sum of per-iteration times), final rms,
integrated wall heat flux HF, max heat flux, CD, bow-shock stand-off on the stagnation line (Mach = 1.75 crossing,
P1 interpolation along y = 0), field difference to the reference run and to the previous run (Mach, T_tr sampled
at the reference nodes, area-weighted L1 relative to the range). Reference = a finer fixed mesh, NOT a proven
mesh-converged solution.
"""
import argparse, csv, os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.tri as mtri

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from su2_mmg_adapt import read_vtu            # noqa: E402
from su2_mmg_adapt_bl import read_mesh        # noqa: E402
from compare_metrics import tris_of           # noqa: E402

R_CYL = 0.05


def history(run):
    rows = list(csv.reader(open(os.path.join(run, "history.csv"))))
    h = [c.strip().strip('"') for c in rows[0]]
    v = np.array([[float(x) for x in r] for r in rows[1:]])
    col = lambda n: v[:, h.index(n)]
    return dict(iters=len(v), wall=float(v[:, 3].sum()), rho=col("rms[Rho_0]")[-1], rhoe=col("rms[RhoE]")[-1],
                HF=col("HF")[-1], maxHF=col("maxHF")[-1], CD=col("CD")[-1], cfl=col("Avg CFL")[-1])


def final_vtu(run):
    v = [f for f in os.listdir(run) if f.startswith("flow") and f.endswith(".vtu")]
    return os.path.join(run, max(v, key=lambda f: os.path.getmtime(os.path.join(run, f))))


def standoff(tri, M):
    x = np.linspace(-0.2, -R_CYL - 1e-6, 4000)
    m = np.ma.filled(mtri.LinearTriInterpolator(tri, M)(x, np.zeros_like(x)), np.nan)
    ok = np.isfinite(m)
    x, m = x[ok], m[ok]
    k = np.where((m[:-1] >= 1.75) & (m[1:] < 1.75))[0]
    if not len(k):
        return np.nan
    k = k[-1]
    xs = x[k] + (1.75 - m[k]) * (x[k + 1] - x[k]) / (m[k + 1] - m[k])
    return -xs - R_CYL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-mesh", required=True); ap.add_argument("--ref-run", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    RP, RE, _ = read_mesh(a.ref_mesh); RT = tris_of(RE)
    rtri = mtri.Triangulation(RP[:, 0], RP[:, 1], RT)
    ar = 0.5 * np.abs((RP[RT[:, 1], 0] - RP[RT[:, 0], 0]) * (RP[RT[:, 2], 1] - RP[RT[:, 0], 1])
                      - (RP[RT[:, 1], 1] - RP[RT[:, 0], 1]) * (RP[RT[:, 2], 0] - RP[RT[:, 0], 0]))
    vol = np.bincount(RT.ravel(), np.repeat(ar / 3, 3), len(RP))
    _, rvf = read_vtu(final_vtu(a.ref_run))
    ref = {k: np.asarray(rvf[k], float) for k in ("Mach", "Temperature_tr")}

    def sample(tri, f):   # field of a run at the reference nodes
        s = mtri.LinearTriInterpolator(tri, f)(RP[:, 0], RP[:, 1])
        return np.ma.filled(s, np.nan)

    def l1(s, r, k):
        ok = np.isfinite(s) & np.isfinite(r)
        return float(np.sum(np.abs(s[ok] - r[ok]) * vol[ok]) / vol[ok].sum() / np.ptp(ref[k]))

    out, prev = [], None
    entries = [("0.5M reference", a.ref_mesh, a.ref_run)] + [tuple(r.split(":", 2)) for r in a.runs]
    for label, mesh, run in entries:
        g = subprocess.run([sys.executable, os.path.join(HERE, "check_run.py"), run, "--target", "-8"],
                           capture_output=True, text=True).stdout.strip()
        H = history(run)
        P, E, _ = read_mesh(mesh)
        tri = mtri.Triangulation(P[:, 0], P[:, 1], tris_of(E))
        _, vf = read_vtu(final_vtu(run))
        M, T = np.asarray(vf["Mach"], float), np.asarray(vf["Temperature_tr"], float)
        so = standoff(tri, M)
        sM, sT = sample(tri, M), sample(tri, T)
        row = dict(label=label, gate="ACCEPT" if g.startswith("ACCEPT") else g, nodes=len(P), so=so, **H)
        row["dM_ref"], row["dT_ref"] = l1(sM, ref["Mach"], "Mach"), l1(sT, ref["Temperature_tr"], "Temperature_tr")
        if prev is not None and label != "0.5M reference":
            row["dM_prev"] = l1(sM, prev[0], "Mach") if prev[0] is not None else np.nan
            row["dHF_prev"] = (H["HF"] - prev[1]["HF"]) / prev[1]["HF"]
            row["dCD_prev"] = (H["CD"] - prev[1]["CD"]) / prev[1]["CD"]
            row["dso_prev"] = (so - prev[1]["so"]) / prev[1]["so"]
        if label != "0.5M reference":
            prev = (sM, row)
        out.append(row)
        print("done", label, flush=True)

    r0 = out[0]
    L = ["| run | gate | nodes | iters | solve s | rms Rho0 | HF | dHF vs 0.5M | maxHF | CD | dCD vs 0.5M | stand-off mm | "
         "Mach L1 vs 0.5M | T L1 vs 0.5M | Mach L1 vs prev | dHF prev | dCD prev | d stand-off prev |",
         "|" + "---|" * 18]
    for r in out:
        f = lambda k, fmt="%.2e": (fmt % r[k]) if k in r and np.isfinite(r[k]) else "-"
        L.append("| %s | %s | %d | %d | %.0f | %.2f | %.1f | %+.1f%% | %.0f | %.5f | %+.2f%% | %.3f | %s | %s | %s | %s | %s | %s |" % (
            r["label"], r["gate"][:40], r["nodes"], r["iters"], r["wall"], r["rho"], r["HF"],
            100 * (r["HF"] - r0["HF"]) / r0["HF"], r["maxHF"], r["CD"], 100 * (r["CD"] - r0["CD"]) / r0["CD"],
            1e3 * r["so"], f("dM_ref"), f("dT_ref"), f("dM_prev"),
            f("dHF_prev", "%+.2e"), f("dCD_prev", "%+.2e"), f("dso_prev", "%+.2e")))
    txt = "\n".join(L)
    print(txt)
    open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
