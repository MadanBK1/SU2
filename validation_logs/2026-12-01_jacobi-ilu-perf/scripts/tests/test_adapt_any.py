#!/usr/bin/env python3
"""Regression test for su2_mmg_adapt_any.py on the inviscid wedge mesh with a manufactured oblique shock (needs MMG).
Checks: valid output (validate_mesh, area, all markers), node target within 3%, corners kept, refinement concentrated
at the shock, boundary still straight, Lp option runs; and wedge_exact.exact() against tabulated oblique-shock values."""
import os, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(HERE)
sys.path[:0] = [S, HERE]
from su2_mmg_adapt_bl import read_mesh
from adapt_checks import validate_mesh
import test_adapt_phase1 as p1
import wedge_exact
MESH = os.path.expanduser("~/software/AgenticTest/kk/meshes/invwedge.su2")
fails = 0
def check(name, ok, info=""):
    global fails; fails += not ok; print("%-60s %s %s" % (name, "PASS" if ok else "FAIL", info))
b, p21, M2 = wedge_exact.exact()
check("exact oblique shock M5/10deg: beta 19.38, p2/p1 3.05, M2 4.0",
      abs(np.degrees(b) - 19.38) < 0.02 and abs(p21 - 3.045) < 0.01 and abs(M2 - 4.00) < 0.02,
      "beta %.3f p21 %.4f M2 %.4f" % (np.degrees(b), p21, M2))
P, E, M = read_mesh(MESH); A0 = validate_mesh(P, E, M)["area"]
d = P[:, 1] * np.cos(b) - P[:, 0] * np.sin(b); s = 0.5 * (1 + np.tanh(-d / 0.003)) * (P[:, 0] > -0.01)
w = tempfile.mkdtemp(prefix="adapt_any_"); vtu = os.path.join(w, "f.vtu")
p1.write_vtu(vtu, P, {"Mach": 5 - 1.0 * s, "Pressure": 101325 * (1 + (p21 - 1) * s)})
for tag, extra in (("legacy", []), ("lp1", ["--norm-p", "1"])):
    out = os.path.join(w, tag + ".su2")
    r = subprocess.run([sys.executable, os.path.join(S, "su2_mmg_adapt_any.py"), MESH, vtu, out, "--target-nodes", str(len(P)),
                        "--workdir", os.path.join(w, tag)] + extra, capture_output=True, text=True)
    check("adapt_any %s: exit 0" % tag, r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-1][:150])
    if r.returncode: continue
    Q, F, N = read_mesh(out); st = validate_mesh(Q, F, N, ref_area=A0, required_markers=list(M))
    check("  valid, area equal, all 5 markers", True, "%d nodes %d tris" % (st["nodes"], st["tris"]))
    check("  node count within 3%", abs(len(Q) - len(P)) < 0.03 * len(P), "%d vs %d" % (len(Q), len(P)))
    # compare with the INPUT mesh (its own coordinates carry ~2e-7 offsets from the analytic geometry)
    import su2_mmg_adapt_any as ad
    cs = P[ad.corners_of(P, M, 1.0)]
    check("  input corners kept exactly", all(np.min(np.linalg.norm(Q - c, axis=1)) < 1e-12 for c in cs), "%d corners" % len(cs))
    t = np.tan(np.radians(10)); w0 = np.unique(M["Wall"]); wall = np.unique(N["Wall"])
    off0 = np.abs(P[w0, 1] - t * P[w0, 0]).max(); off = np.abs(Q[wall, 1] - t * Q[wall, 0]).max()
    check("  ramp boundary as straight as the input", off <= off0 + 1e-12, "max offset %.1e (input %.1e)" % (off, off0))
    dq = np.abs(Q[:, 1] * np.cos(b) - Q[:, 0] * np.sin(b)); dp = np.abs(d)
    fq, fp = np.mean(dq < 0.005), np.mean(dp < 0.005)
    check("  nodes within 5 mm of the shock: more than input", fq > 2 * fp, "%.1f%% vs %.1f%%" % (100 * fq, 100 * fp))
print("\nadapt_any tests: %s" % ("all passed" if not fails else "%d FAILED" % fails)); sys.exit(1 if fails else 0)
