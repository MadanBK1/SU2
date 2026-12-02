#!/usr/bin/env python3
"""Contour plots of SU2 NEMO volume .vtu files (raw appended binary, 2-D quads).
Usage: plot_vtu.py out.png field1,field2,... file1.vtu [file2.vtu ...]
One row per file, one column per field. Field names as in the .vtu (e.g. Mach, Pressure, Temperature_tr)."""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

TYPES = {"Float32": np.float32, "Int32": np.int32, "UInt8": np.uint8, "Float64": np.float64, "Int64": np.int64}


def read(path):
    raw = open(path, "rb").read()
    hdr_end = raw.index(b'<AppendedData encoding="raw">')
    base = raw.index(b"_", hdr_end) + 1
    hdr = raw[:hdr_end].decode()
    arrays = {}
    for m in re.finditer(r'<DataArray type="(\w+)" Name="([^"]*)" NumberOfComponents= "(\d+)" offset="(\d+)"', hdr):
        t, n, nc, off = m.group(1), m.group(2) or "Points", int(m.group(3)), int(m.group(4))
        nb = int(np.frombuffer(raw, np.uint64, 1, base + off)[0])
        a = np.frombuffer(raw, TYPES[t], nb // np.dtype(TYPES[t]).itemsize, base + off + 8)
        arrays[n] = a.reshape(-1, nc) if nc > 1 else a
    return arrays


def triangles(arr):
    conn, offs = arr["connectivity"].astype(np.int64), arr["offsets"].astype(np.int64)
    start = np.concatenate([[0], offs[:-1]])
    tris = []
    for s, e in zip(start, offs):
        c = conn[s:e]
        for k in range(1, len(c) - 1):
            tris.append((c[0], c[k], c[k + 1]))
    return np.array(tris)


def main():
    out, fields, files = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
    data = [read(f) for f in files]
    fig, axes = plt.subplots(len(files), len(fields), figsize=(5.2 * len(fields), 3.0 * len(files)), squeeze=False)
    tri = None
    for i, (f, a) in enumerate(zip(files, data)):
        xyz = a["Points"]
        if tri is None:
            tri = mtri.Triangulation(xyz[:, 0], xyz[:, 1], triangles(a))
        for j, fld in enumerate(fields):
            ax = axes[i][j]
            if fld not in a:
                ax.set_title(f"{fld}: not in file")
                continue
            v = np.asarray(a[fld], float)
            lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
            cs = ax.tricontourf(tri, np.clip(v, lo, hi), levels=40, cmap="turbo")
            fig.colorbar(cs, ax=ax, shrink=0.85)
            it = re.search(r"_(\d+)\.vtu$", f)
            ax.set_title(f"{fld}" + (f"  (iter {int(it.group(1))})" if it else ""), fontsize=10)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("wrote", out, "fields available:", ", ".join(k for k in data[0] if k not in ("Points", "connectivity", "offsets", "types")))


main()
