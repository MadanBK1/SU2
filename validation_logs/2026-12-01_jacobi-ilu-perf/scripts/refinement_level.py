"""Refinement level of meshes vs the structured base: local edge length (mean length of edges touching a node) in
regions defined on the stagnation streamline and around the shock (Mach=1.75 crossing on the base solution)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from su2_mmg_adapt_bl import read_mesh
R, SO = 0.05, 0.03632 + 0.05            # shock radius on the stagnation line (base solution, x<0)
def stats(path):
    P, E, _ = read_mesh(path)
    Ed = np.unique(np.sort(np.concatenate([np.column_stack([e, np.roll(e, -1)]) for e in E]), axis=1), axis=0)
    l = np.linalg.norm(P[Ed[:, 0]] - P[Ed[:, 1]], axis=1)
    h = np.bincount(Ed.ravel(), np.repeat(l, 2), len(P)) / np.bincount(Ed.ravel(), minlength=len(P))
    r = np.hypot(P[:, 0], P[:, 1]); ang = np.degrees(np.arctan2(P[:, 1], -P[:, 0]))
    front = np.abs(ang) < 20
    reg = {"shock (+-2mm, |angle|<20deg)": front & (np.abs(r - SO) < 0.002),
           "shock layer (BL edge..shock-3mm)": front & (r > R + 0.003) & (r < SO - 0.003),
           "upstream (shock+5..+30mm)": front & (r > SO + 0.005) & (r < SO + 0.03),
           "far field (r > 0.3 m)": r > 0.3}
    return len(P), {k: (np.median(h[m]), m.sum()) for k, m in reg.items()}
base = stats(sys.argv[1][sys.argv[1].index(":") + 1:])
for arg in sys.argv[1:]:
    lab, path = arg.split(":", 1); n, st = stats(path)
    print("%-26s %6d nodes | " % (lab, n) + " | ".join("%s: h %.3f mm (%dx, %d nodes)" % (k.split(" ")[0], 1e3 * v[0], round(base[1][k][0] / v[0]) if v[0] < base[1][k][0] else -round(v[0] / base[1][k][0]), v[1]) for k, v in st.items()))
