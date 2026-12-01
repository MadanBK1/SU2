#!/usr/bin/env python3
"""Hypersonic 2D cylinder (front half) structured quad mesh in native SU2 format, for the CPU-vs-GPU NEMO benchmark.

Body: circle of radius R centred at the origin, flow in +x. Grid: i along the body from the top shoulder (theta = 90 deg)
through the stagnation point (180 deg) to the bottom shoulder (270 deg); j from the wall to an elliptic outer boundary
x = -A cos.., y = B sin.. (A = upstream extent, B = lateral extent) that encloses the bow shock. Wall-normal tanh
clustering. Markers: Wall (j = 0), Farfield (j = Nj-1), Outlet (the two radial lines at x = 0).

Usage: make_cylinder_mesh_ext.py <Ni> <Nj> <out.su2> [R=0.05] [A=2.2] [B=4.0] [beta=3.5] [ext_deg=0]
       nPoint = Ni*Nj (e.g. 500x250 = 0.125M, 1000x500 = 0.5M, 1414x707 = 1M, 2000x1000 = 2M)
"""
import math
import sys


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    ni, nj, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    R = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
    A = float(sys.argv[5]) if len(sys.argv) > 5 else 2.2   # outer boundary at x = -A*R on the stagnation line
    B = float(sys.argv[6]) if len(sys.argv) > 6 else 4.0   # outer boundary at y = +-B*R at the shoulders
    beta = float(sys.argv[7]) if len(sys.argv) > 7 else 3.5
    ext = math.radians(float(sys.argv[8])) if len(sys.argv) > 8 else 0.0  # arc extension past each shoulder
    if ni < 3 or nj < 3:
        sys.exit("Ni, Nj must be >= 3")
    pid = lambda i, j: j * ni + i
    with open(out, "w") as f:
        f.write("%% Hypersonic cylinder (front half), Ni=%d Nj=%d R=%g A=%g B=%g beta=%g\n" % (ni, nj, R, A, B, beta))
        f.write("NDIME= 2\n")
        f.write("NELEM= %d\n" % ((ni - 1) * (nj - 1)))
        e = 0
        for j in range(nj - 1):
            for i in range(ni - 1):
                # (i,j) -> (i,j+1) -> (i+1,j+1) -> (i+1,j): counter-clockwise for theta increasing, r outward
                f.write("9 %d %d %d %d %d\n" % (pid(i, j), pid(i, j + 1), pid(i + 1, j + 1), pid(i + 1, j), e))
                e += 1
        f.write("NPOIN= %d\n" % (ni * nj))
        for j in range(nj):
            eta = j / (nj - 1)
            s = 1.0 - math.tanh(beta * (1.0 - eta)) / math.tanh(beta)  # clustered at the wall
            for i in range(ni):
                th = math.pi / 2 - ext + (math.pi + 2 * ext) * i / (ni - 1)
                xw, yw = R * math.cos(th), R * math.sin(th)
                xo, yo = A * R * math.cos(th), B * R * math.sin(th)
                f.write("%.15e %.15e %d\n" % (xw + s * (xo - xw), yw + s * (yo - yw), pid(i, j)))
        f.write("NMARK= 3\n")
        f.write("MARKER_TAG= Wall\nMARKER_ELEMS= %d\n" % (ni - 1))
        for i in range(ni - 1):
            f.write("3 %d %d\n" % (pid(i, 0), pid(i + 1, 0)))
        f.write("MARKER_TAG= Farfield\nMARKER_ELEMS= %d\n" % (ni - 1))
        for i in range(ni - 1):
            f.write("3 %d %d\n" % (pid(i + 1, nj - 1), pid(i, nj - 1)))
        f.write("MARKER_TAG= Outlet\nMARKER_ELEMS= %d\n" % (2 * (nj - 1)))
        for j in range(nj - 1):
            f.write("3 %d %d\n" % (pid(0, j + 1), pid(0, j)))
            f.write("3 %d %d\n" % (pid(ni - 1, j), pid(ni - 1, j + 1)))
    s1 = 1.0 - math.tanh(beta * (1.0 - 1.0 / (nj - 1))) / math.tanh(beta)
    print("wrote %s: %d points, %d quads, first wall spacing %.3e m (stagnation line)" %
          (out, ni * nj, (ni - 1) * (nj - 1), s1 * (A * R - R)))


if __name__ == "__main__":
    main()
