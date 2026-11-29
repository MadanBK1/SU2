#!/usr/bin/env python3
"""4.6-AnalyzeInv: build a TargetCp.dat for INV_DESIGN_CP= YES from an SU2 surface CSV.

Usage: make_targetcp.py <surface_flow.csv> <TargetCp.dat> [scale]
Writes "PointID, x, y[, z], Pressure, Pressure_Coefficient" (the column order CFlowOutput::SetCpInverseDesign parses).
scale (default 1.0) multiplies Pressure_Coefficient so the Cp difference is not ~0.
"""
import csv, sys

src, dst = sys.argv[1], sys.argv[2]
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
with open(src) as f:
    rows = list(csv.reader(f))
hdr = [h.strip().strip('"') for h in rows[0]]
cols = ["PointID", "x", "y"] + (["z"] if "z" in hdr else []) + ["Pressure", "Pressure_Coefficient"]
idx = [hdr.index(c) for c in cols]
with open(dst, "w") as f:
    f.write(", ".join('"%s"' % c for c in cols) + "\n")
    for r in rows[1:]:
        if not r:
            continue
        v = [r[i].strip() for i in idx]
        v[-1] = repr(float(v[-1]) * scale)
        f.write(", ".join(v) + "\n")
print("wrote %s (%d points, scale %g)" % (dst, len(rows) - 1, scale))
