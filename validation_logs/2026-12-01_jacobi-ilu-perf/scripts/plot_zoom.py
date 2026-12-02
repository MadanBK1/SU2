#!/usr/bin/env python3
"""Zoomed contour plots (with mesh edges) of SU2 .vtu files.
Usage: plot_zoom.py out.png x0,x1,y0,y1 field1,field2 file1.vtu [file2.vtu ...]"""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
exec(open(__file__.replace("plot_zoom.py", "plot_vtu.py")).read().split("def main")[0])
out, box, fields, files = sys.argv[1], [float(v) for v in sys.argv[2].split(",")], sys.argv[3].split(","), sys.argv[4:]
fig, ax = plt.subplots(len(files), len(fields), figsize=(5.5 * len(fields), 6 * len(files)), squeeze=False)
for i, f in enumerate(files):
    a = read(f); p = a["Points"]; tri = mtri.Triangulation(p[:, 0], p[:, 1], triangles(a))
    inb = (p[:, 0] > box[0]) & (p[:, 0] < box[1]) & (p[:, 1] > box[2]) & (p[:, 1] < box[3])
    for j, fld in enumerate(fields):
        v = np.asarray(a[fld], float); lo, hi = np.percentile(v[inb], 1), np.percentile(v[inb], 99)
        x = ax[i][j]; cs = x.tricontourf(tri, np.clip(v, lo, hi), levels=40, cmap="turbo")
        x.triplot(tri, lw=0.08, color="k", alpha=0.4); fig.colorbar(cs, ax=x, shrink=0.8)
        x.set_xlim(box[0], box[1]); x.set_ylim(box[2], box[3]); x.set_aspect("equal")
        x.set_title(f"{fld}  {'/'.join(f.split('/')[-3:])}", fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=110); print("wrote", out)
