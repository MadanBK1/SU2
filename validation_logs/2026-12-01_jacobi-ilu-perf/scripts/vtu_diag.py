#!/usr/bin/env python3
"""Locate suspicious points in an SU2 NEMO flow.vtu: min/max of each field with (x, y, r/R, theta),
negative species densities, and the temperature extremes. Usage: vtu_diag.py flow.vtu [R=0.05]"""
import math
import sys

import numpy as np
import re

f = sys.argv[1]
R = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
raw = open(f, "rb").read()
hdr_end = raw.index(b"<AppendedData encoding=\"raw\">")
base = raw.index(b"_", hdr_end) + 1
hdr = raw[:hdr_end].decode()
TYPES = {"Float32": np.float32, "Int32": np.int32, "UInt8": np.uint8, "Float64": np.float64}
arrays = {}
for m in re.finditer(r'<DataArray type="(\w+)" Name="([^"]*)" NumberOfComponents= "(\d+)" offset="(\d+)"', hdr):
    t, n, nc, off = m.group(1), m.group(2) or "Points", int(m.group(3)), int(m.group(4))
    nb = int(np.frombuffer(raw, np.uint64, 1, base + off)[0])
    a = np.frombuffer(raw, TYPES[t], nb // np.dtype(TYPES[t]).itemsize, base + off + 8)
    arrays[n] = a.reshape(-1, nc) if nc > 1 else a
xyz = arrays.pop("Points")
for k in ("connectivity", "offsets", "types"):
    arrays.pop(k, None)
x, y = xyz[:, 0].astype(float), xyz[:, 1].astype(float)
r = np.hypot(x, y) / R
th = np.degrees(np.arctan2(y, x))  # 180 = stagnation line (upstream), +-90 = shoulders
names = list(arrays)
print("points", len(x), "fields:", ", ".join(names))


def where(i):
    return "x=%.4g y=%.4g r/R=%.3f theta=%.1f" % (x[i], y[i], r[i], th[i])


for n in names:
    a = arrays[n].astype(float)
    if a.ndim > 1:
        a = np.linalg.norm(a, axis=1)
    i0, i1 = int(np.argmin(a)), int(np.argmax(a))
    print("%-14s min %+.4e at %s | max %+.4e at %s" % (n, a[i0], where(i0), a[i1], where(i1)))
    if n.startswith("Density_"):
        neg = np.where(a < 0)[0]
        if len(neg):
            print("    %d negative points; r/R range %.3f-%.3f, theta range %.1f-%.1f" %
                  (len(neg), r[neg].min(), r[neg].max(), th[neg].min(), th[neg].max()))
for n in ("Temperature_tr", "Temperature_ve", "Temperature", "Pressure"):
    if n in names:
        a = arrays[n].astype(float)
        for lab, idx in (("lowest", np.argsort(a)[:8]), ("highest", np.argsort(a)[-5:])):
            print("  %s %s:" % (n, lab), "; ".join("%.4g @ r/R=%.3f th=%.1f" % (a[i], r[i], th[i]) for i in idx))
