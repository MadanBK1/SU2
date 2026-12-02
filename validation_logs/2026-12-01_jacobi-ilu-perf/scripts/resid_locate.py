#!/usr/bin/env python3
"""Where is the residual? For each SU2 flow_*.vtu with Residual_* fields: top points by |Residual_Density_0|-like
fields (log10), and the share of the summed squared residual by region (wall layer, shock band, outlet strip, rest).
Usage: resid_locate.py R file1.vtu [file2.vtu ...]"""
import re
import sys

import numpy as np

R = float(sys.argv[1])
TYPES = {"Float32": np.float32, "Int32": np.int32, "UInt8": np.uint8, "Float64": np.float64}


def read(f):
    raw = open(f, "rb").read()
    he = raw.index(b'<AppendedData encoding="raw">')
    base = raw.index(b"_", he) + 1
    out = {}
    for m in re.finditer(r'<DataArray type="(\w+)" Name="([^"]*)" NumberOfComponents= "(\d+)" offset="(\d+)"',
                         raw[:he].decode()):
        t, n, nc, off = m.group(1), m.group(2) or "Points", int(m.group(3)), int(m.group(4))
        nb = int(np.frombuffer(raw, np.uint64, 1, base + off)[0])
        a = np.frombuffer(raw, TYPES[t], nb // np.dtype(TYPES[t]).itemsize, base + off + 8).astype(float)
        out[n] = a.reshape(-1, nc) if nc > 1 else a
    return out


for f in sys.argv[2:]:
    a = read(f)
    x, y = a["Points"][:, 0], a["Points"][:, 1]
    r, th = np.hypot(x, y) / R, np.degrees(np.arctan2(y, x)) % 360  # 180 = stagnation, 70/290 = outlets
    res = [k for k in a if k.startswith("Residual_")]
    # shock band: largest |grad| of pressure along each ray is hard without connectivity; use pressure jump proxy:
    p = a["Pressure"]
    pinf = np.median(p[r > 0.9 * r.max()])
    shock = (p > 1.3 * pinf) & (p < 0.98 * p.max()) & (r > 1.05)  # compressed but not the wall layer
    wall = r < 1.05
    outlet = (np.minimum(np.abs(th - 70), np.abs(th - 290)) < 4) & ~wall
    print("== %s  (%d pts)  fields: %s" % (f.split("/")[-1], len(x), ", ".join(res)))
    for k in res:
        v = np.abs(a[k])
        if v.ndim > 1:
            v = np.linalg.norm(v, axis=1)
        tot = (v ** 2).sum() or 1.0
        share = {nm: 100 * (v[msk] ** 2).sum() / tot for nm, msk in
                 (("wall r<1.05R", wall), ("outlet strip", outlet), ("shock/compressed", shock & ~outlet))}
        share["rest"] = 100 - sum(share.values())
        top = np.argsort(v)[-6:][::-1]
        print("  %-22s rms %.3e | share %s" % (k, np.sqrt((v ** 2).mean()),
              ", ".join("%s %.0f%%" % kv for kv in share.items())))
        print("     top: " + "; ".join("%.1e @ r/R=%.3f th=%.1f M=%.2f" % (v[i], r[i], th[i], a["Mach"][i]) for i in top))
