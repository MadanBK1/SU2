#!/usr/bin/env python3
"""Control test: the structured base mesh with every quad OUTSIDE the first K wall rows split into two triangles
(no node moved or added; diagonal alternated). Separates 'element type' from 'adaptation criteria'.
usage: split_outer_quads.py base.su2 out.su2 --ni 401 --layers 45"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from su2_mmg_adapt_bl import read_mesh
from adapt_checks import validate_mesh
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("out")
ap.add_argument("--ni", type=int, required=True); ap.add_argument("--layers", type=int, required=True)
a = ap.parse_args()
P, E, M = read_mesh(a.base); nl = (a.layers + 1) * a.ni
new = []
for k, e in enumerate(E):
    if len(e) == 4 and e.max() >= nl:
        new += [e[[0, 1, 2]], e[[0, 2, 3]]] if k % 2 == 0 else [e[[0, 1, 3]], e[[1, 2, 3]]]
    else:
        new.append(e)
s0 = validate_mesh(P, E, M); s1 = validate_mesh(P, new, M, ref_area=s0["area"])
with open(a.out, "w") as f:
    f.write("NDIME= 2\nNELEM= %d\n" % len(new))
    for k, e in enumerate(new):
        f.write("%d %s %d\n" % (9 if len(e) == 4 else 5, " ".join(map(str, e)), k))
    f.write("NPOIN= %d\n" % len(P)); np.savetxt(f, np.column_stack([P, np.arange(len(P))]), fmt="%.16e %.16e %d")
    f.write("NMARK= %d\n" % len(M))
    for n, m in M.items():
        f.write("MARKER_TAG= %s\nMARKER_ELEMS= %d\n" % (n, len(m))); np.savetxt(f, np.column_stack([np.full(len(m), 3), m]), fmt="%d")
print("valid: %d nodes, %d quads + %d tris (area %.10e = base)" % (len(P), s1["quads"], s1["tris"], s1["area"]))
