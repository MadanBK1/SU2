#!/usr/bin/env python3
"""CPU (20 MPI ranks) vs GPU (1 V100) comparison of one NEMO benchmark case, and the summary report.

  compare <cpu_dir> <gpu_dir> <out.json> [--R 0.05] [--tol 1e-5] [--plots <prefix>]
      Physics: wall pressure / heat flux / temperatures (matched by PointID), stagnation values, stagnation-wall
      mass fractions, bow-shock standoff distance on the stagnation line, whole-field max relative difference of
      every common restart column (normalised by the CPU column's max |value|), final residuals.
      Performance: median time per iteration (history "Time(sec)" = ITER_TIME, iterations >= 20), wall time,
      iterations to convergence. Optional PNG plots (matplotlib).
  report <results_dir> <out.md>
      Collects every *.json written by "compare" into one markdown table per phase.
Only the Python standard library is required (matplotlib optional for plots).
"""
import csv
import glob
import json
import math
import os
import statistics
import sys


def read_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    hdr = [h.strip().strip('"').strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        if len(r) != len(hdr):
            continue
        vals = []
        for v in r:
            try:
                vals.append(float(v))
            except ValueError:
                vals.append(float("nan"))
        data.append(vals)
    return hdr, data


def col(hdr, data, name, nth=0):
    idx = [k for k, h in enumerate(hdr) if h == name]
    if len(idx) <= nth:
        return None
    return [r[idx[nth]] for r in data]


def history(d):
    p = next((os.path.join(d, n) for n in ("history.csv", "history.dat") if os.path.exists(os.path.join(d, n))), None)
    if p is None:
        return {}
    hdr, data = read_csv(p)
    out = {"iterations": len(data)}
    it_t = col(hdr, data, "Time(sec)", 0)  # ITER_TIME (first "Time(sec)" column)
    if it_t:
        sel = it_t[20:] if len(it_t) > 40 else it_t[len(it_t) // 2:]
        sel = [t for t in sel if t == t and t > 0]
        if sel:
            out["time_per_iter_s"] = statistics.median(sel)
    rho = col(hdr, data, "rms[Rho_0]")
    if rho:
        out["final_rms_rho0"] = rho[-1]
        out["rms_rho0"] = rho
    wt = col(hdr, data, "Time(sec)", 1)
    if wt:
        out["avg_wall_time_per_iter_s"] = wt[-1]
    return out


def wall_time(d):
    p = os.path.join(d, "wall_seconds.txt")
    return float(open(p).read().split()[0]) if os.path.exists(p) else None


def by_id(hdr, data):
    k = hdr.index("PointID")
    return {int(r[k]): r for r in data}


def rel_linf(a, b):
    scale = max((abs(x) for x in a if x == x), default=0.0)
    if scale == 0.0:
        return 0.0
    d = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
    return d / scale if d == d else float("inf")


def standoff(d, R):
    p = os.path.join(d, "restart_flow.csv")
    if not os.path.exists(p):
        return None, None
    hdr, data = read_csv(p)
    ix, iy = hdr.index("x"), hdr.index("y")
    dens = [k for k, h in enumerate(hdr) if h.startswith("Density_")]
    line = sorted((r[ix], sum(r[k] for k in dens)) for r in data if abs(r[iy]) <= 1e-9 * R and r[ix] < 0)
    if len(line) < 3:
        return None, line
    rho_inf = line[0][1]
    for (x0, r0), (x1, r1) in zip(line, line[1:]):
        if r1 > 2.0 * rho_inf:
            xs = x0 + (2.0 * rho_inf - r0) * (x1 - x0) / (r1 - r0) if r1 != r0 else x1
            return (-R) - xs, line
    return None, line


def compare(cpu, gpu, out, R, tol, plots):
    res = {"cpu_dir": cpu, "gpu_dir": gpu, "tol": tol}
    hc, hg = history(cpu), history(gpu)
    res["cpu"] = {k: v for k, v in hc.items() if k != "rms_rho0"}
    res["gpu"] = {k: v for k, v in hg.items() if k != "rms_rho0"}
    res["cpu"]["wall_s"], res["gpu"]["wall_s"] = wall_time(cpu), wall_time(gpu)
    if hc.get("time_per_iter_s") and hg.get("time_per_iter_s"):
        res["speedup_per_iter"] = hc["time_per_iter_s"] / hg["time_per_iter_s"]
    if res["cpu"]["wall_s"] and res["gpu"]["wall_s"]:
        res["speedup_wall"] = res["cpu"]["wall_s"] / res["gpu"]["wall_s"]
    checks = {}
    # Wall distributions
    sc, sg = os.path.join(cpu, "surface.csv"), os.path.join(gpu, "surface.csv")
    if os.path.exists(sc) and os.path.exists(sg):
        h1, d1 = read_csv(sc)
        h2, d2 = read_csv(sg)
        m1, m2 = by_id(h1, d1), by_id(h2, d2)
        ids = sorted(set(m1) & set(m2))
        res["wall_points"] = len(ids)
        for name in ("Pressure", "Heat_Flux", "Temperature_tr", "Temperature_ve"):
            if name in h1 and name in h2:
                a = [m1[i][h1.index(name)] for i in ids]
                b = [m2[i][h2.index(name)] for i in ids]
                checks["wall_" + name] = rel_linf(a, b)
        if "Pressure" in h1:
            ip = h1.index("Pressure")
            istag = max(ids, key=lambda i: m1[i][ip])
            stag = {}
            for name in ("Pressure", "Heat_Flux", "Temperature_tr", "Temperature_ve"):
                if name in h1 and name in h2:
                    a, b = m1[istag][h1.index(name)], m2[istag][h2.index(name)]
                    stag[name] = {"cpu": a, "gpu": b, "rel": abs(a - b) / max(abs(a), 1e-300)}
            dk1 = [k for k, h in enumerate(h1) if h.startswith("Density_")]
            dk2 = [k for k, h in enumerate(h2) if h.startswith("Density_")]
            if dk1 and len(dk1) == len(dk2):
                r1 = sum(m1[istag][k] for k in dk1)
                r2 = sum(m2[istag][k] for k in dk2)
                y1 = [m1[istag][k] / r1 for k in dk1]
                y2 = [m2[istag][k] / r2 for k in dk2]
                stag["mass_fractions"] = {"cpu": y1, "gpu": y2, "max_abs": max(abs(a - b) for a, b in zip(y1, y2))}
                checks["stag_mass_fractions_abs"] = stag["mass_fractions"]["max_abs"]
            res["stagnation"] = stag
            for name in ("Pressure", "Heat_Flux"):
                if name in stag:
                    checks["stag_" + name] = stag[name]["rel"]
        if plots:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                ix, iy = h1.index("x"), h1.index("y")
                ang = [math.degrees(math.atan2(m1[i][iy], -m1[i][ix])) for i in ids]
                order = sorted(range(len(ids)), key=lambda k: ang[k])
                fig, axs = plt.subplots(1, 2, figsize=(11, 4))
                for ax, name in zip(axs, ("Pressure", "Heat_Flux")):
                    if name in h1 and name in h2:
                        ax.plot([ang[k] for k in order], [m1[ids[k]][h1.index(name)] for k in order], "-", label="CPU 20 ranks")
                        ax.plot([ang[k] for k in order], [m2[ids[k]][h2.index(name)] for k in order], "--", label="GPU V100")
                        ax.set_xlabel("angle from stagnation point (deg)")
                        ax.set_ylabel(name)
                        ax.legend()
                fig.tight_layout()
                fig.savefig(plots + "_wall.png", dpi=150)
                plt.close(fig)
            except Exception as e:  # plots are optional
                res["plot_error"] = str(e)
    # Shock standoff and whole field
    s1, l1 = standoff(cpu, R)
    s2, l2 = standoff(gpu, R)
    res["standoff_m"] = {"cpu": s1, "gpu": s2}
    if s1 and s2:
        checks["standoff"] = abs(s1 - s2) / abs(s1)
    rc, rg = os.path.join(cpu, "restart_flow.csv"), os.path.join(gpu, "restart_flow.csv")
    if os.path.exists(rc) and os.path.exists(rg):
        h1, d1 = read_csv(rc)
        h2, d2 = read_csv(rg)
        m1, m2 = by_id(h1, d1), by_id(h2, d2)
        ids = sorted(set(m1) & set(m2))
        field = {}
        for name in h1:
            if name in ("PointID", "x", "y", "z") or name not in h2:
                continue
            a = [m1[i][h1.index(name)] for i in ids]
            b = [m2[i][h2.index(name)] for i in ids]
            field[name] = rel_linf(a, b)
        res["field_rel_linf"] = field
        if field:
            checks["field_max"] = max(field.values())
    res["checks"] = checks
    res["physics_pass"] = bool(checks) and all(v == v and v <= tol for k, v in checks.items())
    conv_c = hc.get("final_rms_rho0")
    conv_g = hg.get("final_rms_rho0")
    res["converged_both"] = None if conv_c is None or conv_g is None else (conv_c, conv_g)
    if plots and hc.get("rms_rho0") and hg.get("rms_rho0"):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 4))
            for h, lab in ((hc, "CPU 20 ranks"), (hg, "GPU V100")):
                t = h.get("avg_wall_time_per_iter_s")
                x = [(k + 1) * t for k in range(len(h["rms_rho0"]))] if t else list(range(len(h["rms_rho0"])))
                ax.plot(x, h["rms_rho0"], label=lab)
            ax.set_xlabel("wall time (s)" if hc.get("avg_wall_time_per_iter_s") else "iteration")
            ax.set_ylabel("log10 rms[Rho_0]")
            ax.legend()
            fig.tight_layout()
            fig.savefig(plots + "_convergence.png", dpi=150)
            plt.close(fig)
        except Exception as e:
            res["plot_error"] = str(e)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res.get(k) for k in ("speedup_per_iter", "speedup_wall", "physics_pass", "checks")}, indent=1))
    return 0


def report(d, out):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(p))
        rows.append((os.path.basename(p)[:-5], r))
    with open(out, "w") as f:
        f.write("# NEMO benchmark: 20-core CPU (MPI) vs 1 V100\n\n")
        f.write("| case | CPU s/iter | GPU s/iter | speedup/iter | CPU wall s | GPU wall s | speedup wall | "
                "iters CPU / GPU | physics | worst check |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for name, r in rows:
            c, g = r.get("cpu", {}), r.get("gpu", {})
            worst = max(r.get("checks", {}).items(), key=lambda kv: kv[1], default=("-", 0))
            fmt = lambda v, s="%.3g": (s % v) if isinstance(v, (int, float)) and v is not None else "-"
            f.write("| %s | %s | %s | %s | %s | %s | %s | %s / %s | %s | %s %s |\n" % (
                name, fmt(c.get("time_per_iter_s")), fmt(g.get("time_per_iter_s")), fmt(r.get("speedup_per_iter"), "%.1fx"),
                fmt(c.get("wall_s"), "%.0f"), fmt(g.get("wall_s"), "%.0f"), fmt(r.get("speedup_wall"), "%.1fx"),
                c.get("iterations", "-"), g.get("iterations", "-"),
                "PASS" if r.get("physics_pass") else "FAIL", worst[0], fmt(worst[1], "%.1e")))
        f.write("\nPhysics checks: relative max differences (wall P, q, T_tr, T_ve; stagnation P and q; stagnation-wall mass "
                "fractions, absolute; shock standoff; every restart field) must be <= tol (see each JSON). Timing phase "
                "rows (\"_time\") compare a fixed iteration count, so their physics check is informational only; the "
                "converged rows (\"_conv\") are the accuracy evidence.\n")
    print("wrote", out)
    return 0


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    if a[0] == "compare" and len(a) >= 4:
        return compare(a[1], a[2], a[3], float(opt("--R", 0.05)), float(opt("--tol", 1e-5)), opt("--plots", None))
    if a[0] == "report" and len(a) >= 3:
        return report(a[1], a[2])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
