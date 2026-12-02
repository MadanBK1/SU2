#!/usr/bin/env python3
"""Phase 1 regression tests for su2_mmg_adapt_bl.py / adapt_checks.py (needs MMG2D; ~1 min).

Small structured cylinder (61 x 31, 5 kept layers) with synthetic Mach / temperature fields (a smooth "bow shock").
Positive cases: whole domain, --symmetric, a second cycle on the adapted mesh. Negative cases: every Phase 1 check
must reject a deliberately broken input. Usage: python3 test_adapt_phase1.py [--mmg PATH] [--keep]
"""
import os, shutil, struct, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)
from adapt_checks import AdaptError, validate_mesh, fresh_output, check_target   # noqa: E402
from su2_mmg_adapt_bl import read_mesh                                          # noqa: E402

TOOL = os.path.join(SCRIPTS, "su2_mmg_adapt_bl.py")
GEN = os.path.join(SCRIPTS, "make_cylinder_mesh_ext.py")
MMG = os.path.expanduser("~/software/mmg/bin/mmg2d_O3")
NI, NJ, K = 61, 31, 5
results = []


def write_vtu(path, P, fields):
    """Minimal raw-appended VTU (as SU2 writes it: float32 points, UInt64 headers) readable by read_vtu."""
    arrays = [("", np.column_stack([P, np.zeros(len(P))]).astype("<f4"), 3)] + \
             [(k, np.asarray(v, "<f4"), 1) for k, v in fields.items()]
    head, blob, off = [], b"", 0
    for name, a, nc in arrays:
        tag = '<DataArray type="Float32" %sNumberOfComponents="%d" format="appended" offset="%d"/>' % (
            ('Name="%s" ' % name) if name else "", nc, off)
        head.append(tag)
        data = a.tobytes(); blob += struct.pack("<Q", len(data)) + data; off += 8 + len(data)
    xml = ('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" '
           'header_type="UInt64">\n<UnstructuredGrid>\n<Piece NumberOfPoints="%d" NumberOfCells="0">\n<Points>\n%s\n'
           '</Points>\n<PointData>\n%s\n</PointData>\n</Piece>\n</UnstructuredGrid>\n<AppendedData encoding="raw">\n_'
           % (len(P), head[0], "\n".join(head[1:])))
    with open(path, "wb") as f:
        f.write(xml.encode() + blob + b"\n</AppendedData>\n</VTKFile>\n")


def fields_at(P):
    r = np.hypot(P[:, 0], P[:, 1])
    s = 0.5 * (1 + np.tanh((0.085 - r) / 0.004))          # 1 inside the "shock", 0 outside
    return {"Mach": 3.0 - 2.6 * s, "Temperature_tr": 220.0 + 380.0 * s}


def run_tool(work, mesh, vtu, out, *extra):
    cmd = [sys.executable, TOOL, mesh, vtu, out, "--base", os.path.join(work, "base.su2"), "--ni", str(NI),
           "--layers", str(K), "--target-nodes", "3000", "--hmin", "1e-5", "--hmax", "0.05",
           "--workdir", os.path.join(work, "mmg_" + os.path.basename(out)), "--mmg", MMG] + list(extra)
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def case(name, fn):
    t = time.time()
    try:
        fn(); ok, msg = True, ""
    except Exception as e:   # assertion or unexpected error: both are failures
        ok, msg = False, "%s: %s" % (type(e).__name__, e)
    results.append((name, ok))
    print("%-44s %s %5.1fs %s" % (name, "PASS" if ok else "FAIL", time.time() - t, msg))


def expect_reject(rc, out, needle):
    assert rc == 2, "expected rejection (rc 2), got rc %d: %s" % (rc, out[-300:])
    assert needle in out, "rejected for the wrong reason (wanted '%s'): %s" % (needle, out[-300:])


def main():
    global MMG
    if "--mmg" in sys.argv:
        MMG = sys.argv[sys.argv.index("--mmg") + 1]
    work = tempfile.mkdtemp(prefix="adapt_p1_")
    base = os.path.join(work, "base.su2")
    subprocess.run([sys.executable, GEN, str(NI), str(NJ), base, "0.05", "3", "8", "2.5", "20"], check=True,
                   capture_output=True)
    bp, be, bm = read_mesh(base)
    vtu = os.path.join(work, "base.vtu"); write_vtu(vtu, bp, fields_at(bp))
    base_area = validate_mesh(bp, be, bm)["area"]

    def check_output(path, symmetric=False):
        P, E, M = read_mesh(path)
        s = validate_mesh(P, E, M, ref_area=base_area, required_markers=["Wall", "Farfield", "Outlet"])
        nl = (K + 1) * NI
        assert np.array_equal(P[:nl], bp[:nl]), "layer nodes changed"
        assert s["quads"] == K * (NI - 1), "layer quads changed"
        if symmetric:
            q = set(map(tuple, np.round(P * 1e9).astype(np.int64)))
            assert all((x, -y) in q for x, y in q), "not symmetric"
        return P

    out_full = os.path.join(work, "full.su2")

    def t_full():
        rc, out = run_tool(work, base, vtu, out_full)
        assert rc == 0, out[-500:]
        check_output(out_full)
    case("positive: whole domain", t_full)

    def t_sym():
        o = os.path.join(work, "sym.su2"); rc, out = run_tool(work, base, vtu, o, "--symmetric")
        assert rc == 0, out[-500:]
        check_output(o, symmetric=True)
    case("positive: --symmetric", t_sym)

    def t_cycle2():
        P, _, _ = read_mesh(out_full)
        v2 = os.path.join(work, "full.vtu"); write_vtu(v2, P, fields_at(P))
        o = os.path.join(work, "cycle2.su2"); rc, out = run_tool(work, out_full, v2, o)
        assert rc == 0, out[-500:]
        check_output(o)
    case("positive: second cycle on adapted mesh", t_cycle2)

    def t_perm():
        P = bp.copy(); P[[10, 1500]] = P[[1500, 10]]
        v = os.path.join(work, "perm.vtu"); write_vtu(v, P, fields_at(bp))
        expect_reject(*run_tool(work, base, v, os.path.join(work, "x.su2")), "do not correspond")
    case("reject: vtu node order differs from mesh", t_perm)

    def t_nan():
        f = fields_at(bp); f["Mach"][5] = np.nan
        v = os.path.join(work, "nan.vtu"); write_vtu(v, bp, f)
        expect_reject(*run_tool(work, base, v, os.path.join(work, "x.su2")), "non-finite")
    case("reject: NaN in sensor", t_nan)

    def t_const():
        f = fields_at(bp); f["Temperature_tr"][:] = 300.0
        v = os.path.join(work, "const.vtu"); write_vtu(v, bp, f)
        expect_reject(*run_tool(work, base, v, os.path.join(work, "x.su2")), "constant")
    case("reject: constant sensor", t_const)

    def t_missing_field():
        expect_reject(*run_tool(work, base, vtu, os.path.join(work, "x.su2"), "--fields", "Mach,Nope"), "not in vtu")
    case("reject: sensor field not in vtu", t_missing_field)

    def t_target_low():
        rc, out = run_tool(work, base, vtu, os.path.join(work, "x.su2"), "--target-nodes", "300")
        expect_reject(rc, out, "kept wall layers")
    case("reject: target below kept layer nodes", t_target_low)

    def t_target_hmax():
        rc, out = run_tool(work, base, vtu, os.path.join(work, "x.su2"), "--hmax", "1e-4")
        expect_reject(rc, out, "hmax")
    case("reject: target unreachable with hmax", t_target_hmax)

    def t_mmg_fail():
        rc, out = run_tool(work, base, vtu, os.path.join(work, "x.su2"), "--mmg", "/bin/false")
        expect_reject(rc, out, "mmg failed")
    case("reject: MMG failure", t_mmg_fail)

    def t_mmg_stale():
        # a fake MMG that exits 0 without writing: an old out.mesh must not be accepted
        fake = os.path.join(work, "fake_mmg.sh"); open(fake, "w").write("#!/bin/sh\nexit 0\n"); os.chmod(fake, 0o755)
        wd = os.path.join(work, "mmg_stale.su2"); os.makedirs(wd, exist_ok=True)
        shutil.copy(os.path.join(work, "mmg_full.su2", "out.mesh"), os.path.join(wd, "out.mesh"))
        rc, out = run_tool(work, base, vtu, os.path.join(work, "stale.su2"), "--mmg", fake)
        expect_reject(rc, out, "missing")
        p = os.path.join(work, "old.txt"); open(p, "w").write("x"); os.utime(p, (1, 1))
        try:
            fresh_output(p, time.time()); assert False, "stale file accepted"
        except AdaptError as e:
            assert "stale" in str(e)
    case("reject: stale MMG output", t_mmg_stale)

    def t_no_output_on_failure():
        o = os.path.join(work, "nofile.su2")
        run_tool(work, base, vtu, o, "--mmg", "/bin/false")
        assert not os.path.exists(o), "output written despite failure"
    case("no output file on failure", t_no_output_on_failure)

    def mesh_reject(mutate, needle):
        P, E, M = read_mesh(out_full)
        E = [np.array(e) for e in E]; M = {k: np.array(v) for k, v in M.items()}
        P, E, M = mutate(P, E, M)
        try:
            validate_mesh(P, E, M, ref_area=base_area, required_markers=["Wall", "Farfield", "Outlet"])
        except AdaptError as e:
            assert needle in str(e), "wrong reason: %s" % e
            return
        assert False, "invalid mesh accepted (%s)" % needle

    def tri(E):   # first triangle with no edge on the boundary (mutations must not depend on the mesh produced)
        Ed = np.sort(np.concatenate([np.column_stack([e, np.roll(e, -1)]) for e in E]), axis=1)
        ue, c = np.unique(Ed, axis=0, return_counts=True)
        bset = set(map(tuple, ue[c == 1]))
        return next(k for k, e in enumerate(E) if len(e) == 3 and
                    not any(tuple(sorted((e[m], e[(m + 1) % 3]))) in bset for m in range(3)))
    case("validate: duplicate element", lambda: mesh_reject(lambda P, E, M: (P, E + [E[tri(E)].copy()], M), "duplicate"))
    case("validate: flipped element", lambda: mesh_reject(
        lambda P, E, M: (P, [e[::-1] if k == tri(E) else e for k, e in enumerate(E)], M), "non-positive area"))
    case("validate: marker edge missing", lambda: mesh_reject(
        lambda P, E, M: (P, E, {**M, "Farfield": M["Farfield"][1:]}), "not in any marker"))
    case("validate: marker empty", lambda: mesh_reject(
        lambda P, E, M: (P, E, {**M, "Outlet": np.zeros((0, 2), int)}), "not in any marker"))

    def hanging(P, E, M):   # split one triangle's edge on one side only -> hanging node
        k = tri(E); a, b, c = E[k]
        P2 = np.vstack([P, 0.5 * (P[a] + P[b])]); m = len(P)
        E2 = [e for i, e in enumerate(E) if i != k] + [np.array([a, m, c]), np.array([m, b, c])]
        return P2, E2, M
    case("validate: hanging node / open interface", lambda: mesh_reject(hanging, "not in any marker"))

    def moved(P, E, M):
        P = P.copy(); far = np.unique(M["Farfield"]); P[far] *= 1.01
        return P, E, M
    case("validate: domain area changed", lambda: mesh_reject(moved, "domain area"))

    def nonmanifold(P, E, M):
        k = tri(E); a, b, c = E[k]
        P2 = np.vstack([P, P[c] + 1e-3]); return P2, E + [np.array([a, b, len(P)])], M
    case("validate: non-manifold edge", lambda: mesh_reject(nonmanifold, "non-manifold"))

    def t_check_target():
        try:
            check_target(10, 50, 0.1, 1e-5, 0.02); assert False
        except AdaptError as e:
            assert "boundary vertices" in str(e)
    case("check_target: fewer nodes than fixed boundary", t_check_target)

    # check_run.py gate (driver): synthetic run directories
    CR = os.path.join(SCRIPTS, "check_run.py")

    def fake_run(name, rho, rhoe=None, log=""):
        d = os.path.join(work, "run_" + name); os.makedirs(d, exist_ok=True)
        rhoe = rhoe if rhoe is not None else rho
        with open(os.path.join(d, "history.csv"), "w") as f:
            f.write('"Inner_Iter","rms[Rho_0]","rms[RhoE]","Avg CFL"\n')
            for k, (a, b) in enumerate(zip(rho, rhoe)):
                f.write("%d,%r,%r,10.0\n" % (k, a, b))
        open(os.path.join(d, "log.txt"), "w").write(log)
        return d

    def gate(d, *args):
        r = subprocess.run([sys.executable, CR, d] + list(args), capture_output=True, text=True)
        return r.returncode, r.stdout

    ramp = list(np.linspace(-5, -8.2, 300))
    def t_ok():
        rc, out = gate(fake_run("ok", ramp), "--target", "-8"); assert rc == 0, out
    case("gate: converged run accepted", t_ok)
    def t_gate(name, rho, needle, rhoe=None, log="", target=("--target", "-8")):
        rc, out = gate(fake_run(name, rho, rhoe, log), *target)
        assert rc == 1 and needle in out, "gate did not reject (%s): %s" % (needle, out)
    case("gate: not converged rejected", lambda: t_gate("slow", list(np.linspace(-5, -6, 300)), "not converged"))
    case("gate: diverged equation rejected", lambda: t_gate("div", ramp, "diverged", rhoe=list(np.linspace(-6, 2, 300)), target=()))
    case("gate: NaN in last row rejected", lambda: t_gate("nan", ramp[:-1] + [float("nan")], "non-finite", target=()))
    case("gate: SU2 error exit rejected", lambda: t_gate("err", ramp, "Error Exit", log="------ Error Exit ------", target=()))
    def t_nohist():
        d = fake_run("nohist", ramp); os.remove(os.path.join(d, "history.csv"))
        rc, out = gate(d); assert rc == 1 and "no history" in out, out
    case("gate: missing history rejected", t_nohist)

    if "--keep" in sys.argv:
        print("work dir kept:", work)
    else:
        shutil.rmtree(work, ignore_errors=True)
    nf = sum(not ok for _, ok in results)
    print("\nPhase 1 tests: %d passed, %d failed" % (len(results) - nf, nf))
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
