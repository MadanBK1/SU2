#!/usr/bin/env python3
"""Compare Jacobi ILU variants against exact ILU for each case in a verify_jacobi output directory.
Usage: compare_jacobi.py <verify_dir> [case ...]"""
import csv
import math
import os
import re
import sys

import numpy as np

root = sys.argv[1]
cases = sys.argv[2:] or sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def read_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    head = [h.strip().strip('"') for h in rows[0]]
    data = np.array([[float(x) for x in r] for r in rows[1:] if r and len(r) == len(head)])
    return head, data


def history(d):
    head, data = read_csv(os.path.join(d, "history.csv"))
    col = {h: i for i, h in enumerate(head)}
    return head, data, col


def true_res(d):
    est, tru = [], []
    for line in open(os.path.join(d, "log.txt"), errors="replace"):
        m = re.match(r"\[LINSOL_TRUE\] it=(\d+) est=(\S+) true=(\S+)", line)
        if m:
            est.append(float(m.group(2)))
            tru.append(float(m.group(3)))
    return np.array(est), np.array(tru)


def field_diff(a_head, a, b_head, b, skip=("PointID", "x", "y", "z")):
    out = {}
    for k, h in enumerate(a_head):
        if h in skip or h not in b_head:
            continue
        x, y = a[:, k], b[:, b_head.index(h)]
        rng = max(np.ptp(x), np.abs(x).max(), 1e-300)
        out[h] = (np.abs(x - y).max() / rng, np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-300))
    return out


def first_below(data, rho_i, t_i, it_i, thr):
    k = np.where(data[:, rho_i] <= thr)[0]
    if k.size == 0:
        return None, None
    return int(data[k[0], it_i]), float(data[:k[0] + 1, t_i].sum())


def massflow(head, data):
    cols = [i for i, h in enumerate(head) if "massflow" in h.lower() and ("Inlet" in h or "Exit" in h)]
    return {head[i]: data[-1, i] for i in cols}


for c in cases:
    cd = os.path.join(root, c)
    ref = os.path.join(cd, "exact")
    if not os.path.isfile(os.path.join(ref, "history.csv")):
        print("== %s: no exact reference" % c)
        continue
    rh, rd, rc = history(ref)
    rr_head, rr = read_csv(os.path.join(ref, "restart_flow.csv"))
    sfile = [f for f in os.listdir(ref) if f.startswith("surface") and f.endswith(".csv")]
    rs_head, rs = read_csv(os.path.join(ref, sfile[0])) if sfile else ([], None)
    rho_col = [h for h in rh if h.startswith("rms[Rho_0]")][0]
    t_col = [i for i, h in enumerate(rh) if h.startswith("Time(sec)")]
    print("== %s (exact: %d iters, %.1f s solver time)" % (c, rd[-1, rc["Inner_Iter"]], rd[:, t_col[0]].sum()))
    ri8 = first_below(rd, rc[rho_col], t_col[0], rc["Inner_Iter"], -8)
    print("   %-8s %13s %15s | %6s %8s %7s | %-26s | %-22s | %-14s | %-28s | %s" % (
        "variant", "it@1e-8 (x)", "t@1e-8 s (x)", "it@end", "solve_s", "speedup", "field max rel diff (var)",
        "surface max rel diff", "hist max dlog", "true lin res med/max/miss", "mass imbalance"))
    for v in sorted(os.listdir(cd)):
        d = os.path.join(cd, v)
        if not os.path.isfile(os.path.join(d, "history.csv")) or not os.path.isfile(os.path.join(d, "restart_flow.csv")):
            print("   %-8s skipped (no history/restart: run stopped early)" % v)
            continue
        vh, vd, vc = history(d)
        it = vd[-1, vc["Inner_Iter"]]
        ts = vd[:, [i for i, h in enumerate(vh) if h.startswith("Time(sec)")][0]].sum()
        n = min(len(rd), len(vd))
        dlog = np.abs(rd[:n, rc[rho_col]] - vd[:n, vc[rho_col]]).max()
        vr_head, vr = read_csv(os.path.join(d, "restart_flow.csv"))
        fd = field_diff(rr_head, rr, vr_head, vr)
        worst = max(fd.items(), key=lambda kv: kv[1][0]) if fd else ("-", (0, 0))
        sd = "-"
        vs = [f for f in os.listdir(d) if f.startswith("surface") and f.endswith(".csv")]
        if rs is not None and vs:
            vsh, vsd = read_csv(os.path.join(d, vs[0]))
            sdd = field_diff(rs_head, rs, vsh, vsd, skip=("PointID", "x", "y", "z", "Global_Index"))
            sel = {k: v for k, v in sdd.items() if "Heat" in k or "Pressure" in k}
            if sel:
                k, val = max(sel.items(), key=lambda kv: kv[1][0])
                sd = "%.1e (%s)" % (val[0], k[:12])
        est, tru = true_res(d)
        tr = "-" if tru.size == 0 else "%.1e/%.1e/%d of %d" % (np.median(tru), tru.max(), int((tru > 1e-6 * 1.01).sum()), tru.size)
        mf = massflow(vh, vd)
        if len(mf) >= 2:
            vals = list(mf.values())
            imb = "%.2e (%s)" % (abs(sum(vals)) / max(abs(vals[0]), 1e-300), ", ".join("%.4e" % x for x in vals))
        else:
            imb = "n/a (%s)" % ",".join(mf) if mf else "n/a"
        vi8 = first_below(vd, vc[rho_col], [i for i, h in enumerate(vh) if h.startswith("Time(sec)")][0], vc["Inner_Iter"], -8)
        a8 = "-" if vi8[0] is None or ri8[0] is None else "%d (%.2f)" % (vi8[0], ri8[0] / max(vi8[0], 1))
        b8 = "-" if vi8[1] is None or ri8[1] is None else "%.1f (%.2f)" % (vi8[1], ri8[1] / max(vi8[1], 1e-9))
        print("   %-8s %13s %15s | %6d %8.1f %7.2f | %.1e (%-14s) | %-22s | %14.2e | %-28s | %s" % (
            v, a8, b8, it, ts, rd[:, t_col[0]].sum() / ts if ts else 0, worst[1][0], worst[0][:14], sd, dlog, tr, imb))
