#!/usr/bin/env python3
"""Phase 2 regression tests: Hessian recovery (manufactured fields, incl. boundary / corner / interface nodes),
metric intersection, mirrored Hessians, conditioning failure, end-to-end tool options. Needs MMG2D (~30 s).
usage: python3 test_adapt_phase2.py [--keep]
"""
import os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS); sys.path.insert(0, HERE)
from adapt_checks import AdaptError                                          # noqa: E402
from hessian import quad_hessian, intersect, mirror_hessian, abs_metric      # noqa: E402
from su2_mmg_adapt_bl import read_mesh                                       # noqa: E402
from su2_mmg_adapt import recover_hessian                                    # noqa: E402
import test_adapt_phase1 as p1                                               # noqa: E402

GEN = os.path.join(SCRIPTS, "make_cylinder_mesh_ext.py")
results = []


def case(name, fn):
    t = time.time()
    try:
        info = fn() or ""; ok = True
    except Exception as e:
        ok, info = False, "%s: %s" % (type(e).__name__, e)
    results.append((name, ok))
    print("%-50s %s %5.1fs %s" % (name, "PASS" if ok else "FAIL", time.time() - t, info))


def boundary_nodes(P, E):
    Ed = np.concatenate([np.column_stack([e, np.roll(e, -1)]) for e in E])
    ue, c = np.unique(np.sort(Ed, axis=1), axis=0, return_counts=True)
    return np.unique(ue[c == 1])


def corner_nodes(P, E, bnd):
    # boundary nodes belonging to a single element
    cnt = np.bincount(np.concatenate(E), minlength=len(P))
    return bnd[cnt[bnd] == 1]


def make_mesh(work, ni, nj, name):
    path = os.path.join(work, name)
    subprocess.run([sys.executable, GEN, str(ni), str(nj), path, "0.05", "3", "8", "2.5", "20"], check=True,
                   capture_output=True)
    return read_mesh(path)


Q = np.array([[6.0, -4.0], [-4.0, 10.0]])
quadf = lambda P: 1 + P[:, 0] + 2 * P[:, 1] + 3 * P[:, 0] ** 2 - 4 * P[:, 0] * P[:, 1] + 5 * P[:, 1] ** 2
quadg = lambda P: np.column_stack([1 + 6 * P[:, 0] - 4 * P[:, 1], 2 - 4 * P[:, 0] + 10 * P[:, 1]])


def herr(H, Hex):
    return np.abs(H - Hex).max(axis=(1, 2)) / np.abs(Hex).max()


def main():
    work = tempfile.mkdtemp(prefix="adapt_p2_")
    P, E, M = make_mesh(work, 61, 31, "s.su2")
    bnd = boundary_nodes(P, E); cor = corner_nodes(P, E, bnd)
    meshes = {"structured 61x31 (stretched BL quads)": (P, E, bnd, cor)}

    # hybrid adapted mesh from the Phase 1 fixture (layer quads + MMG triangles)
    p1.MMG = os.path.expanduser("~/software/mmg/bin/mmg2d_O3")
    base = os.path.join(work, "base.su2"); shutil.copy(os.path.join(work, "s.su2"), base)
    vtu = os.path.join(work, "base.vtu"); p1.write_vtu(vtu, P, p1.fields_at(P))
    hyb = os.path.join(work, "hyb.su2")
    rc, out = p1.run_tool(work, base, vtu, hyb)
    if rc != 0:
        print(out); sys.exit(1)
    Ph, Eh, _ = read_mesh(hyb)
    bh = boundary_nodes(Ph, Eh)
    meshes["hybrid adapted (quads + triangles)"] = (Ph, Eh, bh, corner_nodes(Ph, Eh, bh))
    iface = np.arange(p1.K * p1.NI, (p1.K + 1) * p1.NI)    # layer row K = quad/triangle interface

    for name, (Pm, Em, b, c) in meshes.items():
        def t_lin(Pm=Pm, Em=Em, b=b):
            f = 3 + 2 * Pm[:, 0] - 5 * Pm[:, 1]
            H, g = quad_hessian(Pm, Em, f)
            e = np.abs(H).max(axis=(1, 2)) / 10.0
            ge = np.abs(g - [2, -5]).max(axis=1).max() / 5
            assert e.max() < 1e-6 and ge < 1e-8, "linear: max |H| rel %.2e (boundary %.2e), grad err %.2e" % (e.max(), e[b].max(), ge)
            return "max |H|/scale %.1e, boundary %.1e, grad %.1e" % (e.max(), e[b].max(), ge)
        case("linear field -> H = 0: " + name, t_lin)

        def t_quad(Pm=Pm, Em=Em, b=b, c=c, hybrid=("hybrid" in name)):
            st = {}
            H, g = quad_hessian(Pm, Em, quadf(Pm), st)
            e = herr(H, Q)
            ge = (np.abs(g - quadg(Pm)).max(axis=1) / 10).max()
            extra = (", interface %.1e" % e[iface].max()) if hybrid else ""
            msg = ("max rel err %.1e (interior %.1e, boundary %.1e, corners %.1e%s), grad %.1e, cond max %.1e, 3-ring %d"
                   % (e.max(), np.delete(e, b).max(), e[b].max(), e[c].max() if len(c) else 0, extra, ge,
                      st['cond_max'], st['refit_3ring']))
            assert e.max() < 1e-4 and ge < 1e-6, msg
            return msg
        case("quadratic field exact (all nodes): " + name, t_quad)

        def t_lsq2(Pm=Pm, Em=Em, b=b):   # comparison with the original recovery (informational + must be worse)
            Ed = np.unique(np.sort(np.concatenate([np.column_stack([e, np.roll(e, -1)]) for e in Em]), axis=1), axis=0)
            h = recover_hessian(Pm, Ed, quadf(Pm))
            H = np.stack([np.stack([h[:, 0], h[:, 1]], 1), np.stack([h[:, 1], h[:, 2]], 1)], 1)
            e = herr(H, Q); eq = herr(quad_hessian(Pm, Em, quadf(Pm))[0], Q)
            assert eq.max() < e.max(), "new recovery not better than lsq2"
            return "lsq2 max rel err %.2f (boundary %.2f, interior %.2f) vs quad %.1e" % (
                e.max(), e[b].max(), np.delete(e, b).max(), eq.max())
        case("original lsq2 on quadratic (comparison): " + name, t_lsq2)

    def t_conv():   # smooth non-polynomial field: Hessian error decreases with refinement (interior and boundary)
        out, errs = [], []
        for ni, nj in ((61, 31), (121, 61), (241, 121)):
            Pm, Em, _ = make_mesh(work, ni, nj, "c%d.su2" % ni)
            b = boundary_nodes(Pm, Em)
            x, y = Pm[:, 0] / 0.1, Pm[:, 1] / 0.1
            f = np.sin(x) * np.cos(0.7 * y)
            Hex = np.zeros((len(Pm), 2, 2))
            Hex[:, 0, 0] = -np.sin(x) * np.cos(0.7 * y) / 0.01
            Hex[:, 0, 1] = Hex[:, 1, 0] = -0.7 * np.cos(x) * np.sin(0.7 * y) / 0.01
            Hex[:, 1, 1] = -0.49 * np.sin(x) * np.cos(0.7 * y) / 0.01
            near = np.hypot(Pm[:, 0], Pm[:, 1]) < 0.3          # resolved region (outer cells are ~0.5 m)
            e = np.abs(quad_hessian(Pm, Em, f)[0] - Hex).max(axis=(1, 2)) * 0.01
            ib = np.intersect1d(b, np.where(near)[0]); ii = np.setdiff1d(np.where(near)[0], b)
            errs.append((np.sqrt(np.mean(e[ii] ** 2)), np.sqrt(np.mean(e[ib] ** 2))))
            out.append("%dx%d int %.2e bnd %.2e" % (ni, nj, *errs[-1]))
        for k in range(2):
            assert errs[k + 1][0] < 0.7 * errs[k][0] and errs[k + 1][1] < 0.85 * errs[k][1], "not converging: " + "; ".join(out)
        return "; ".join(out)
    case("smooth field: Hessian error decreases with h", t_conv)

    def t_mirror():
        Pm, Em, _ = read_mesh(base)
        q = np.round(Pm * 1e9).astype(np.int64); idx = {tuple(t): k for k, t in enumerate(q)}
        mir = np.array([idx[(x, -y)] for x, y in q])
        f = np.exp(Pm[:, 0] * 3) * (1 + Pm[:, 1] + Pm[:, 0] * Pm[:, 1] * 4)
        Hf, _ = quad_hessian(Pm, Em, f); Hg, _ = quad_hessian(Pm, Em, f[mir])
        d = np.abs(mirror_hessian(Hf, mir) - Hg).max() / np.abs(Hg).max()
        assert d < 1e-8, "mirror Hessian mismatch %.2e" % d
        return "rel diff %.1e" % d
    case("mirrored-field Hessian = mirror_hessian", t_mirror)

    def t_intersect():
        rng = np.random.default_rng(1)
        A = rng.normal(size=(500, 2, 2)); M1 = A @ A.transpose(0, 2, 1) + 0.1 * np.eye(2)
        B = rng.normal(size=(500, 2, 2)); M2 = B @ B.transpose(0, 2, 1) + 0.1 * np.eye(2)
        I = intersect(M1, M2)
        assert np.allclose(intersect(M1, M1), M1, rtol=1e-8), "not idempotent"
        assert np.allclose(I, intersect(M2, M1), rtol=1e-8), "not symmetric"
        for Mi in (M1, M2):   # contains both: I - Mi positive semi-definite
            assert np.linalg.eigvalsh(I - Mi).min() > -1e-8 * np.abs(I).max(), "does not contain both metrics"
        D = intersect(np.diag([1.0, 4.0])[None], np.diag([4.0, 1.0])[None])[0]
        assert np.allclose(D, np.diag([4.0, 4.0])), "diag case %s" % D
        Sm = M1 + M2   # intersection is never larger than the sum (unit balls)
        assert np.linalg.eigvalsh(Sm - I).min() > -1e-8 * np.abs(Sm).max(), "intersection exceeds sum"
        return "idempotent, symmetric, contains both, diag(1,4)^diag(4,1)=diag(4,4)"
    case("metric intersection properties", t_intersect)

    def t_illcond():   # all nodes on two straight lines: d2f/dn2 not determinable -> must be rejected
        n = 20
        Pm = np.array([[i * 0.1, j] for j in range(2) for i in range(n)], float)
        Em = [np.array([i, i + 1, n + i + 1, n + i]) for i in range(n - 1)]
        try:
            quad_hessian(Pm, Em, Pm[:, 0] ** 2)
        except AdaptError as e:
            assert "ill-conditioned" in str(e); return "rejected: " + str(e)[:60]
        raise AssertionError("degenerate stencil accepted")
    case("degenerate stencil rejected", t_illcond)

    def run_opts(tag, *extra):
        o = os.path.join(work, tag + ".su2"); rc, out = p1.run_tool(work, base, vtu, o, *extra)
        assert rc == 0, out[-400:]
        nl = [l for l in out.splitlines() if l.startswith(("nodes", "hessian", "sensors"))]
        return " | ".join(nl)[:150]
    # the fixture vtu has Mach and Temperature_tr only: add Temperature_ve, Density_k for the multi-sensor run
    vtu2 = os.path.join(work, "multi.vtu"); fa = p1.fields_at(P)
    fa.update(Temperature_ve=200 + 0.5 * fa["Temperature_tr"] ** 1.1, Density_0=1e-3 * (5 - fa["Mach"]),
              Density_1=3e-4 * (5 - fa["Mach"]) ** 1.2)
    p1.write_vtu(vtu2, P, fa)
    case("tool: --combine intersect", lambda: run_opts("int", "--combine", "intersect"))
    case("tool: --hessian lsq2 (original)", lambda: run_opts("lsq2", "--hessian", "lsq2"))
    case("tool: --symmetric --combine intersect", lambda: run_opts("symint", "--symmetric", "--combine", "intersect"))

    def t_multi():
        o = os.path.join(work, "multi.su2")
        rc, out = p1.run_tool(work, base, vtu2, o, "--fields", "Mach,Temperature_tr,Temperature_ve,Density",
                              "--combine", "intersect")
        assert rc == 0, out[-400:]
        return [l for l in out.splitlines() if l.startswith("nodes")][0]
    case("tool: sensors Mach,T_tr,T_ve,Density (derived)", t_multi)

    if "--keep" in sys.argv:
        print("work dir kept:", work)
    else:
        shutil.rmtree(work, ignore_errors=True)
    nf = sum(not ok for _, ok in results)
    print("\nPhase 2 tests: %d passed, %d failed" % (len(results) - nf, nf))
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
