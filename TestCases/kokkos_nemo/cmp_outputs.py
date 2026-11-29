#!/usr/bin/env python3
"""2(a)-force gate: bitwise comparison of the force / heat-flux outputs of two check.sh run directories.

Usage: cmp_outputs.py <dir_ref> <dir_dev>   (e.g. $RUN/chk_super_cat_wallf_NO $RUN/chk_super_cat_wallf_YES)
Compares the history file (convergence.dat [SU2 VTK-ASCII] / convergence.csv / history.csv) and the surface file
(soln_surface.csv [SU2 SURFACE_CSV] / surface_flow.csv) cell by cell as printed (columns whose header
contains "Time" are skipped). Run check.sh with
  EXTRA_CFG="HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF, HEAT);OUTPUT_PRECISION= 17;OUTPUT_FILES= (RESTART_ASCII, PARAVIEW_ASCII, SURFACE_CSV)"
Prints "CMP_OUTPUTS <file>: PASS|FAIL ..." per file and "CMP_OUTPUTS OVERALL: PASS|FAIL"; exit 1 on FAIL.
"""
import csv, os, re, sys


def load(p):
    with open(p, newline="") as f:
        lines = f.read().splitlines()
    if lines and lines[0].lstrip().startswith("VARIABLES"):
        # SU2 VTK legacy ASCII: quoted column names, backslash-continued header, comma-separated rows.
        hdr, body, inhdr = [], [], True
        for ln in lines:
            if inhdr:
                hdr += [h.strip() for h in re.findall(r'"([^"]*)"', ln)]
                if not ln.rstrip().endswith("\\"):
                    inhdr = False
            elif ln.strip():
                body.append([c.strip() for c in ln.split(",") if c.strip() != ""])
        return hdr, body
    rows = [[c.strip().strip('"') for c in r] for r in csv.reader(lines) if r]
    return rows[0], rows[1:]


def main():
    a, b = sys.argv[1], sys.argv[2]
    ok, seen = True, 0
    for names in (("convergence.dat", "convergence.csv", "history.csv"), ("soln_surface.csv", "surface_flow.csv")):
        fa = next((os.path.join(a, n) for n in names if os.path.exists(os.path.join(a, n))), None)
        fb = next((os.path.join(b, n) for n in names if os.path.exists(os.path.join(b, n))), None)
        if not fa and not fb:
            # Neither run produces this file (e.g. analyze gates without SURFACE_CSV): nothing to compare.
            print(f"CMP_OUTPUTS {names[0]}: SKIP (absent in both dirs)")
            continue
        if not fa or not fb:
            print(f"CMP_OUTPUTS {names[0]}: MISSING (ref={fa}, dev={fb})")
            ok = False
            continue
        seen += 1
        ha, ra = load(fa)
        hb, rb = load(fb)
        if ha != hb or len(ra) != len(rb):
            print(f"CMP_OUTPUTS {os.path.basename(fa)}: FAIL header/rows differ ({len(ra)} vs {len(rb)} rows)")
            ok = False
            continue
        bad = [(n, i, len(r)) for n, rows in (("ref", ra), ("dev", rb)) for i, r in enumerate(rows) if len(r) != len(ha)]
        if not ra or bad:
            print(f"CMP_OUTPUTS {os.path.basename(fa)}: FAIL malformed rows (header has {len(ha)} columns; "
                  f"{'no data rows' if not ra else 'first bad: %s row %d has %d' % bad[0]}; {len(bad)} bad rows)")
            ok = False
            continue
        cols = [j for j, h in enumerate(ha) if "Time" not in h]
        nd, maxd, first = 0, 0.0, []
        for i, (x, y) in enumerate(zip(ra, rb)):
            for j in cols:
                if x[j] != y[j]:
                    nd += 1
                    try:
                        maxd = max(maxd, abs(float(x[j]) - float(y[j])))
                    except ValueError:
                        pass
                    if len(first) < 5:
                        first.append(f"row {i} {ha[j]}: {x[j]} vs {y[j]}")
        print(f"CMP_OUTPUTS {os.path.basename(fa)}: {'PASS' if nd == 0 else 'FAIL'} cells_differ={nd} "
              f"max|d|={maxd:.3e} cols={len(cols)} rows={len(ra)}")
        for s in first:
            print("   " + s)
        ok = ok and nd == 0
    # seen >= 1: at least one file class actually compared (a case with no surface output still compares history).
    print(f"CMP_OUTPUTS OVERALL: {'PASS' if ok and seen >= 1 else 'FAIL'}")
    sys.exit(0 if ok and seen >= 1 else 1)


if __name__ == "__main__":
    main()
