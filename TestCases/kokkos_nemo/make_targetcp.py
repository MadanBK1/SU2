#!/usr/bin/env python3
"""4.6-AnalyzeInv: build a TargetCp.dat for INV_DESIGN_CP= YES.

Mode 1 (surface CSV): make_targetcp.py <surface_flow.csv> <TargetCp.dat> [scale]
  Needs "PointID, x, y[, z], Pressure, Pressure_Coefficient" columns (compressible-solver surface CSV).
  scale (default 1.0) multiplies Pressure_Coefficient so the Cp difference is not ~0.

Mode 2 (mesh, NEMO gate): make_targetcp.py --mesh <mesh.su2> --marker <TAG>[,<TAG>...] <TargetCp.dat>
  The NEMO surface CSV carries only the conservative state (no Pressure_Coefficient), so the gate target
  is synthetic: every point of the given marker(s) of a native SU2 mesh gets Cp_target = 0.2 + 0.1*x
  (Pressure column 0; SetCpInverseDesign reads but does not use it). CP_DIFF = sum Area*(Cp_target-Cp)^2
  is then O(0.01..1) and depends on the solver's wall Cp at every wall vertex -> bitwise gate on CP_DIFF.
Writes "PointID, x, y[, z], Pressure, Pressure_Coefficient" (the order CFlowOutput::SetCpInverseDesign parses;
first line is a header and is skipped by the solver).
"""
import csv, sys


def from_mesh(mesh, tags, dst):
    with open(mesh) as f:
        lines = [l.split('%')[0].strip() for l in f]
    ndim, coords, nodes, i = 2, [], set(), 0
    while i < len(lines):
        l = lines[i]
        if l.startswith('NDIME='):
            ndim = int(l.split('=')[1].split()[0])
        elif l.startswith('NPOIN='):
            n = int(l.split('=')[1].split()[0])
            for k in range(n):
                i += 1
                coords.append([float(v) for v in lines[i].split()[:ndim]])
        elif l.startswith('MARKER_TAG='):
            tag = l.split('=')[1].strip()
            i += 1
            m = int(lines[i].split('=')[1].split()[0])
            for k in range(m):
                i += 1
                if tag in tags:
                    nodes.update(int(v) for v in lines[i].split()[1:])
        i += 1
    if not nodes:
        sys.exit("make_targetcp: no points found for marker(s) %s in %s" % (",".join(tags), mesh))
    cols = ["PointID", "x", "y"] + (["z"] if ndim == 3 else []) + ["Pressure", "Pressure_Coefficient"]
    with open(dst, "w") as f:
        f.write(", ".join('"%s"' % c for c in cols) + "\n")
        for p in sorted(nodes):
            x = coords[p]
            f.write(", ".join([str(p)] + [repr(c) for c in x] + ["0.0", repr(0.2 + 0.1 * x[0])]) + "\n")
    print("wrote %s (%d points of marker(s) %s, ndim %d)" % (dst, len(nodes), ",".join(tags), ndim))


if len(sys.argv) > 1 and sys.argv[1] == "--mesh":
    if len(sys.argv) != 6 or sys.argv[3] != "--marker":
        sys.exit("usage: make_targetcp.py --mesh <mesh.su2> --marker <TAG>[,<TAG>] <TargetCp.dat>")
    from_mesh(sys.argv[2], sys.argv[4].split(","), sys.argv[5])
    sys.exit(0)

src, dst = sys.argv[1], sys.argv[2]
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
with open(src) as f:
    rows = list(csv.reader(f))
hdr = [h.strip().strip('"') for h in rows[0]]
cols = ["PointID", "x", "y"] + (["z"] if "z" in hdr else []) + ["Pressure", "Pressure_Coefficient"]
missing = [c for c in cols if c not in hdr]
if missing or len(rows) < 2:
    sys.exit("make_targetcp: %s has %s; use --mesh mode for NEMO" %
             (src, "no data rows" if len(rows) < 2 else "no column(s) %s" % missing))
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
