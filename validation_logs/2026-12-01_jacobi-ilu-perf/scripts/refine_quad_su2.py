#!/usr/bin/env python3
"""Uniform 2x refinement (per level) of a 2-D all-quad SU2 mesh: every quad -> 4 quads (edge midpoints + centre),
every boundary line -> 2 lines. Linear midpoints (straight edges), so the stretching/grading of the original mesh is
kept. Usage: refine_quad_su2.py in.su2 out.su2 [levels=1]"""
import sys


def read(path):
    L = open(path).read().split("\n")
    i = 0
    quads, pts, marks = [], [], []
    while i < len(L):
        s = L[i].strip()
        if s.startswith("NELEM="):
            n = int(s.split("=")[1])
            for k in range(n):
                t = L[i + 1 + k].split()
                assert t[0] == "9", "only quads supported"
                quads.append(tuple(int(x) for x in t[1:5]))
            i += n
        elif s.startswith("NPOIN="):
            n = int(s.split("=")[1].split()[0])
            for k in range(n):
                t = L[i + 1 + k].split()
                pts.append((float(t[0]), float(t[1])))
            i += n
        elif s.startswith("MARKER_TAG="):
            tag = s.split("=")[1].strip()
            n = int(L[i + 1].split("=")[1])
            lines = []
            for k in range(n):
                t = L[i + 2 + k].split()
                assert t[0] == "3"
                lines.append((int(t[1]), int(t[2])))
            marks.append((tag, lines))
            i += n + 1
        i += 1
    return quads, pts, marks


def refine(quads, pts, marks):
    pts = list(pts)
    mid = {}

    def m(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in mid:
            mid[k] = len(pts)
            pts.append(((pts[a][0] + pts[b][0]) / 2, (pts[a][1] + pts[b][1]) / 2))
        return mid[k]

    nq = []
    for a, b, c, d in quads:
        ab, bc, cd, da = m(a, b), m(b, c), m(c, d), m(d, a)
        ctr = len(pts)
        pts.append(tuple(sum(pts[p][j] for p in (a, b, c, d)) / 4 for j in range(2)))
        nq += [(a, ab, ctr, da), (ab, b, bc, ctr), (ctr, bc, c, cd), (da, ctr, cd, d)]
    nm = []
    for tag, lines in marks:
        nl = []
        for a, b in lines:
            x = m(a, b)
            nl += [(a, x), (x, b)]
        nm.append((tag, nl))
    return nq, pts, nm


def write(path, quads, pts, marks):
    with open(path, "w") as f:
        f.write("NDIME= 2\n")
        f.write(f"NELEM= {len(quads)}\n")
        for k, q in enumerate(quads):
            f.write(f"9 {q[0]} {q[1]} {q[2]} {q[3]} {k}\n")
        f.write(f"NPOIN= {len(pts)}\n")
        for k, p in enumerate(pts):
            f.write(f"{p[0]:.17g} {p[1]:.17g} {k}\n")
        f.write(f"NMARK= {len(marks)}\n")
        for tag, lines in marks:
            f.write(f"MARKER_TAG= {tag}\nMARKER_ELEMS= {len(lines)}\n")
            for a, b in lines:
                f.write(f"3 {a} {b}\n")


if __name__ == "__main__":
    q, p, mk = read(sys.argv[1])
    for _ in range(int(sys.argv[3]) if len(sys.argv) > 3 else 1):
        q, p, mk = refine(q, p, mk)
    write(sys.argv[2], q, p, mk)
    print(f"{sys.argv[2]}: {len(q)} quads, {len(p)} points, markers " + ", ".join(f"{t}:{len(l)}" for t, l in mk))
