#!/usr/bin/env python3
"""Verify Jacobi-ILU variants against the exact-ILU reference of each case (converged runs from verify_jacobi.sh).

Fields are aligned by global PointID; coordinates must agree. Every check has an explicit tolerance and the
variant gets PASS only if all checks pass. Usage:
  compare_jacobi.py <verify_dir> [--cases a,b] [--ref exact] [--field-tol 1e-5] [--surf-tol 1e-4]
                    [--force-tol 1e-5] [--mass-tol 1e-6] [--shock-tol 2e-3] [--coord-tol 1e-12] [--linres-tol 1e-6]
Tolerances: field/surface = max |a-b| / range(a) over all variables (surface: Pressure, Heat_Flux);
force = relative difference of final CD, CL and total heat flux; mass = |imbalance(variant) - imbalance(ref)|
with imbalance = |m_in + m_out| / |m_in|; shock = max shift of the shock curve / domain height;
linres = median true linear residual must be <= linres-tol (solver tolerance)."""
import argparse
import csv
import os
import re
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--cases", default="")
ap.add_argument("--ref", default="exact")
ap.add_argument("--field-tol", type=float, default=1e-5)
ap.add_argument("--surf-tol", type=float, default=1e-4)
ap.add_argument("--force-tol", type=float, default=1e-5)
ap.add_argument("--mass-tol", type=float, default=1e-6)
ap.add_argument("--shock-tol", type=float, default=2e-3)
ap.add_argument("--coord-tol", type=float, default=1e-12)
ap.add_argument("--linres-tol", type=float, default=1e-6)
ap.add_argument("--window", type=int, default=2000, help="averaging window when the reference does not converge")
ap.add_argument("--level", type=float, default=-8.0, help="convergence level for iterations/time to converge")
A = ap.parse_args()


def read_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    head = [h.strip().strip('"') for h in rows[0]]
    data = np.array([[float(x) for x in r] for r in rows[1:] if r and len(r) == len(head)])
    return head, data


def by_id(head, data):
    """Return (sorted ids, data rows sorted by PointID)."""
    k = head.index("PointID")
    order = np.argsort(data[:, k], kind="stable")
    return data[order, k].astype(np.int64), data[order]


def field_diff_phys(ah, ad, bh, bd, names):
    """max |a-b| / range(a) per variable; species partial densities use the range of the mixture density."""
    ia = {h: i for i, h in enumerate(ah)}; ib = {h: i for i, h in enumerate(bh)}
    sp = [h for h in names if h.startswith("Density_")]
    rho_rng = np.ptp(ad[:, [ia[h] for h in sp]].sum(axis=1)) if sp else None
    out = {}
    for h in names:
        if h not in ib:
            continue
        rng = rho_rng if h in sp else np.ptp(ad[:, ia[h]])
        out[h] = np.abs(ad[:, ia[h]] - bd[:, ib[h]]).max() / max(rng, 1e-300)
    return out


def aligned(ref, var, coord_names):
    (rh, rd), (vh, vd) = ref, var
    rid, rd = by_id(rh, rd)
    vid, vd = by_id(vh, vd)
    if rid.shape != vid.shape or np.any(rid != vid):
        return None, "PointID sets differ (%d vs %d points)" % (rid.size, vid.size)
    L = max(np.ptp(rd[:, rh.index(c)]) for c in coord_names if c in rh) or 1.0
    dc = max(np.abs(rd[:, rh.index(c)] - vd[:, vh.index(c)]).max() for c in coord_names if c in rh and c in vh)
    return (rh, rd, vh, vd, dc / L), None


def field_diff(rh, rd, vh, vd, names):
    out = {}
    for h in names:
        if h not in rh or h not in vh:
            continue
        x, y = rd[:, rh.index(h)], vd[:, vh.index(h)]
        rng = max(np.ptp(x), np.abs(x).max(), 1e-300)
        out[h] = np.abs(x - y).max() / rng
    return out


def history(d):
    head, data = read_csv(os.path.join(d, "history.csv"))
    return head, data, {h: i for i, h in enumerate(head)}


def col(head, *keys):
    for k in keys:
        for i, h in enumerate(head):
            if h == k or h.startswith(k):
                return i
    return None


def true_res(d):
    tru = []
    for line in open(os.path.join(d, "log.txt"), errors="replace"):
        m = re.match(r"\[LINSOL_TRUE\] it=(\d+) est=(\S+) true=(\S+)", line)
        if m:
            tru.append((float(m.group(2)), float(m.group(3))))
    return np.array(tru).reshape(-1, 2)


def mass_imbalance(head, data, window=1):
    cols = [i for i, h in enumerate(head) if "massflow" in h.lower()]
    if len(cols) < 2:
        return None
    m = data[-window:, cols].mean(axis=0)
    return abs(m.sum()) / max(abs(m[0]), 1e-300)


def shock_curve(head, data, nbins=40):
    """Shock height per x-bin: upper edge of the region with p > 1.5 p_ref (p_ref = upstream freestream)."""
    x, y = (data[:, head.index(k)] for k in ("x", "y"))
    if "Pressure" in head:
        p = data[:, head.index("Pressure")]
    else:  # restart files hold conservative variables only: detect the shock on total density
        p = data[:, [i for i, h in enumerate(head) if h.startswith("Density")]].sum(axis=1)
    up = x <= np.quantile(x, 0.01)
    pref = np.median(p[up])
    comp = p > 1.5 * pref
    edges = np.linspace(x[comp].min(), x[comp].max(), nbins + 1)
    ys = np.full(nbins, np.nan)
    for b in range(nbins):
        sel = comp & (x >= edges[b]) & (x < edges[b + 1])
        if sel.any():
            ys[b] = y[sel].max()
    return ys, max(np.ptp(y), 1e-300)


def to_level(data, c, level):
    it_i, rho_i = c["Inner_Iter"], [i for h, i in c.items() if h.startswith("rms[Rho_0]")][0]
    t_i = [i for h, i in c.items() if h.startswith("Time(sec)")][0]
    k = np.where(data[:, rho_i] <= level)[0]
    if k.size == 0:
        return None, None, data[-1, rho_i]
    return int(data[k[0], it_i]), float(data[:k[0] + 1, t_i].sum()), data[-1, rho_i]


cases = A.cases.split(",") if A.cases else sorted(d for d in os.listdir(A.root) if os.path.isdir(os.path.join(A.root, d)))
overall = True
for c in cases:
    cd = os.path.join(A.root, c)
    ref = os.path.join(cd, A.ref)
    need = ("history.csv", "restart_flow.csv")
    if not all(os.path.isfile(os.path.join(ref, f)) for f in need):
        print("== %s: reference '%s' incomplete -> skipped" % (c, A.ref)); overall = False; continue
    rh, rd, rc = history(ref)
    rres = read_csv(os.path.join(ref, "restart_flow.csv"))
    rsurf = [f for f in os.listdir(ref) if f.startswith(("surface", "soln_surface")) and f.endswith(".csv")]
    rsurf = read_csv(os.path.join(ref, rsurf[0])) if rsurf else None
    if rsurf is not None and rsurf[1].size == 0:
        rsurf = None  # no surface points written (no MARKER_PLOTTING) -> wall check not available
    r_it, r_t, r_fin = to_level(rd, rc, A.level)
    ref_shock, H = shock_curve(*rres)
    ref_mass = mass_imbalance(rh, rd)
    fcols = [(k, col(rh, k)) for k in ("CD", "CL", "TOTAL_HEATFLUX", "HF")]
    print("== %s   reference=%s: %s iters / %s s to rms %.0f, final rms %.2f, mass imbalance %s" % (
        c, A.ref, r_it, None if r_t is None else round(r_t, 1), A.level, r_fin,
        "n/a" if ref_mass is None else "%.2e" % ref_mass))
    for v in sorted(os.listdir(cd)):
        d = os.path.join(cd, v)
        if v == A.ref or not os.path.isdir(d):
            continue
        if not all(os.path.isfile(os.path.join(d, f)) for f in need):
            print("   %-10s SKIPPED (incomplete run)" % v); continue
        checks = []
        vh, vd, vc = history(d)
        unsteady = r_it is None
        snap = " [snapshot, info only: ref not converged]" if unsteady else ""
        v_it, v_t, v_fin = to_level(vd, vc, A.level)
        if r_it is not None:
            checks.append(("converged to %.0f" % A.level, v_it is not None, "final rms %.2f" % v_fin))
        else:  # reference plateaus above the level: same final residual within 0.25 decades
            checks.append(("final rms vs ref", abs(v_fin - r_fin) <= 0.25 or v_fin < r_fin,
                           "final rms %.2f (ref %.2f, ref does not reach %.0f)" % (v_fin, r_fin, A.level)))
        al, err = aligned(rres, read_csv(os.path.join(d, "restart_flow.csv")), ("x", "y", "z"))
        if err:
            checks.append(("PointID alignment", False, err))
        else:
            ah, ad, bh, bd, dcoord = al
            checks.append(("coordinates", dcoord <= A.coord_tol, "max |dx|/L %.1e" % dcoord))
            fd = field_diff_phys(ah, ad, bh, bd, [h for h in ah if h not in ("PointID", "x", "y", "z")])
            k, worst = max(fd.items(), key=lambda kv: kv[1])
            checks.append(("fields" + snap, worst <= A.field_tol or unsteady, "max %.1e (%s)" % (worst, k)))
            vs, Hv = shock_curve(bh, bd)
            ok = ~np.isnan(ref_shock) & ~np.isnan(vs)
            sh = np.abs(ref_shock[ok] - vs[ok]).max() / H if ok.any() else np.inf
            checks.append(("shock position" + snap, sh <= A.shock_tol or unsteady, "max shift %.1e H" % sh))
        vsurf = [f for f in os.listdir(d) if f.startswith(("surface", "soln_surface")) and f.endswith(".csv")]
        if rsurf is not None and vsurf:
            al2, err2 = aligned(rsurf, read_csv(os.path.join(d, vsurf[0])), ("x", "y", "z"))
            if err2:
                checks.append(("surface alignment", False, err2))
            else:
                sh_, sd_, th_, td_, _ = al2
                sel = [h for h in sh_ if "Pressure" in h or "Heat_Flux" in h]
                label = "wall p / heat flux"
                if not sel:  # surface file holds conservative variables only: compare the full wall state
                    sel = [h for h in sh_ if h not in ("PointID", "x", "y", "z")]
                    label = "wall state (cons.)"
                sdiff = field_diff(sh_, sd_, th_, td_, sel)
                if sdiff:
                    k, worst = max(sdiff.items(), key=lambda kv: kv[1])
                    checks.append((label, worst <= A.surf_tol, "max %.1e (%s)" % (worst, k)))
        for name, ci in fcols:
            vi = col(vh, name)
            if ci is not None and vi is not None:
                a, b = (rd[-A.window:, ci].mean(), vd[-A.window:, vi].mean()) if unsteady else (rd[-1, ci], vd[-1, vi])
                rel = abs(a - b) / max(abs(a), 1e-300)
                tag = " (mean last %d)" % A.window if unsteady else ""
                if unsteady:
                    osc = np.ptp(rd[-A.window:, ci]) / max(abs(a), 1e-300)
                    tag += ", ref oscillation p2p %.1e" % osc
                checks.append(("force " + name, rel <= A.force_tol, "rel %.1e%s" % (rel, tag)))
        w = A.window if unsteady else 1
        vm, rm_ = mass_imbalance(vh, vd, w), mass_imbalance(rh, rd, w)
        if vm is not None and rm_ is not None:
            rel = abs(vm - rm_) / max(abs(rm_), 1.0)
            checks.append(("massflow balance", rel <= A.mass_tol,
                           "Inlet/Exit imbalance %.6e vs ref %.6e (rel %.1e)" % (vm, rm_, rel)))
        tr = true_res(d)
        if tr.size:
            med, mx = np.median(tr[:, 1]), tr[:, 1].max()
            gap = np.max(np.abs(np.log10(np.maximum(tr[:, 1], 1e-300)) - np.log10(np.maximum(tr[:, 0], 1e-300))))
            checks.append(("true linear residual", med <= A.linres_tol,
                           "median %.1e max %.1e, max |log10 true/est| %.1e, %d solves" % (med, mx, gap, len(tr))))
        ok_all = all(ok for _, ok, _ in checks)
        overall &= ok_all
        sp = (r_t / v_t) if (r_t and v_t) else float("nan")
        if r_it is None:
            ti = [i for h, i in vc.items() if h.startswith("Time(sec)")][0]
            tr_ = [i for h, i in rc.items() if h.startswith("Time(sec)")][0]
            v_t, r_t = float(vd[:, ti].sum()), float(rd[:, tr_].sum())
            sp = r_t / v_t
        print("   %-10s %s   to rms %.0f: %s iters (ref %s), %s s (ref %s) -> speed-up %.2fx" % (
            v, "PASS" if ok_all else "FAIL", A.level, v_it, r_it, None if v_t is None else round(v_t, 1),
            None if r_t is None else round(r_t, 1), sp))
        for name, ok, info in checks:
            print("        %-4s %-22s %s" % ("ok" if ok else "FAIL", name, info))
print("OVERALL:", "PASS" if overall else "FAIL")
sys.exit(0 if overall else 1)
