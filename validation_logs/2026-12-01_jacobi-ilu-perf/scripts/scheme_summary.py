#!/usr/bin/env python3
"""Summarise scheme_test runs: residual history, heat-flux swing over the last 1000 iterations, final CFL."""
import csv, os, sys
import numpy as np
R = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/software/AgenticTest/kk/refine_large/scheme_test")
for t in sorted(os.listdir(R)):
    f = os.path.join(R, t, "history.csv")
    if not os.path.exists(f):
        continue
    r = list(csv.reader(open(f))); h = [c.strip().strip('"') for c in r[0]]
    D = np.array([[float(x) for x in row] for row in r[1:]]); col = lambda n: D[:, h.index(n)]
    rho = col("rms[Rho_0]"); n = len(D)
    at = lambda k: rho[min(k, n - 1)]
    s = "%-15s it %5d | rms Rho0 @500 %6.2f @1000 %6.2f @2000 %6.2f end %6.2f min %6.2f" % (t, n, at(499), at(999), at(1999), rho[-1], rho.min())
    hk = [k for k in h if "HF" in k or "Heat" in k]
    if hk and n > 1000:
        hf = col(hk[0])[-1000:]
        s += " | %s last1000 mean %.1f swing %.1f%%" % (hk[0], hf.mean(), 100 * np.ptp(hf) / abs(hf.mean()))
    s += " | CFL end %.1f" % col("Avg CFL")[-1]
    print(s)
