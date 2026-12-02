#!/usr/bin/env python3
"""Plot 2-D SU2 meshes side by side (full view + nose zoom). Usage: plot_mesh.py out.png a.su2 [b.su2 ...]"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np


def read(path):
    L = open(path).read().split("\n"); i = 0; cells = []; pts = None
    while i < len(L):
        s = L[i].strip()
        if s.startswith("NELEM="):
            n = int(s.split("=")[1]); cells = [list(map(int, L[i + 1 + k].split()[1:-1])) for k in range(n)]; i += n
        elif s.startswith("NPOIN="):
            n = int(s.split("=")[1].split()[0])
            pts = np.array([list(map(float, L[i + 1 + k].split()[:2])) for k in range(n)]); i += n
        i += 1
    return cells, pts


out, files = sys.argv[1], sys.argv[2:]
views = [((-0.16, 0.06), (-0.41, 0.41)), ((-0.10, -0.03), (-0.035, 0.035)), ((-0.0525, -0.048), (-0.003, 0.003))]
fig, ax = plt.subplots(len(files), 3, figsize=(16, 5.5 * len(files)), squeeze=False)
for r, f in enumerate(files):
    cells, p = read(f)
    segs = set()
    for c in cells:
        for k in range(len(c)):
            a, b = c[k], c[(k + 1) % len(c)]; segs.add((min(a, b), max(a, b)))
    segs = np.array(list(segs))
    lines = np.stack([p[segs[:, 0]], p[segs[:, 1]]], axis=1)
    for j, (xl, yl) in enumerate(views):
        a = ax[r][j]; a.add_collection(LineCollection(lines, linewidths=0.15 if j == 0 else 0.3, colors="k"))
        a.set_xlim(*xl); a.set_ylim(*yl); a.set_aspect("equal")
        a.set_title(f"{f.split('/')[-1]}: {len(p)} pts, {len(cells)} cells" + ["", " (nose / shock)", " (wall)"][j], fontsize=9)
fig.tight_layout(); fig.savefig(out, dpi=120); print("wrote", out)
