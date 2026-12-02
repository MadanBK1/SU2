#!/usr/bin/env python3
"""Where is the residual concentrated? Usage: where_res.py flow.vtu [field=Residual_Energy] [R=0.05]"""
import sys, numpy as np
exec(open(__file__.replace("where_res.py", "plot_vtu.py")).read().split("def main")[0])
f = sys.argv[1]; fld = sys.argv[2] if len(sys.argv) > 2 else "Residual_Energy"; R = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
a = read(f); p = a["Points"].astype(float); x, y = p[:, 0], p[:, 1]
r = np.abs(np.asarray(a[fld], float)); o = np.argsort(r)[::-1]; tot = (r ** 2).sum()
for n in (10, 100): print("%s: top %d points hold %.0f%% of residual^2" % (fld, n, 100 * (r[o[:n]] ** 2).sum() / tot))
M = np.asarray(a["Mach"], float); T = np.asarray(a["Temperature_tr"], float)
for k in o[:8]:
    print("  x %.4f y %.4f r/R %.3f theta %.1f  Mach %.2f T %.0f  res %.2e" % (x[k], y[k], np.hypot(x[k], y[k]) / R, np.degrees(np.arctan2(y[k], x[k])), M[k], T[k], r[k]))
