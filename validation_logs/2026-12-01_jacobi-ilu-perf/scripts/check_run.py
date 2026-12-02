#!/usr/bin/env python3
"""Accept or reject an SU2 run before its solution is used (adaptation driver gate).

usage: check_run.py RUN_DIR [--target -8] [--blowup 3.0]
Checks: log has no SU2 error exit; history.csv exists and has rows; every value in the last row is finite;
no rms residual ended more than --blowup orders above its peak over the first 100 iterations (divergence;
the start itself is not a reference: from a uniform freestream some residuals start near machine zero); with --target, the final
rms[Rho_0] reached the target (converged). Prints one line; exit 0 = accepted, 1 = rejected.
"""
import argparse, csv, math, os, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--target", type=float, default=None)
    ap.add_argument("--blowup", type=float, default=3.0)
    a = ap.parse_args()
    log = os.path.join(a.run, "log.txt"); hist = os.path.join(a.run, "history.csv")
    if os.path.exists(log):
        txt = open(log, errors="replace").read()
        for bad in ("Error Exit", "SU2 has diverged", "Segmentation fault", "terminate called"):
            if bad in txt:
                return reject("log contains '%s'" % bad)
    if not os.path.exists(hist):
        return reject("no history.csv")
    rows = list(csv.reader(open(hist)))
    if len(rows) < 2:
        return reject("history.csv has no iterations")
    h = [c.strip().strip('"') for c in rows[0]]
    try:
        early = [[float(x) for x in r] for r in rows[1:101]]; last = [float(x) for x in rows[-1]]
    except ValueError as e:
        return reject("unparsable history row (%s)" % e)
    if not all(math.isfinite(v) for v in last):
        return reject("non-finite value in the last history row")
    rms = [k for k, n in enumerate(h) if n.startswith("rms[")]
    for k in rms:
        peak = max(r[k] for r in early)
        if last[k] > peak + a.blowup:
            return reject("%s ended at %.2f, %.1f orders above its early peak %.2f (diverged)" % (h[k], last[k], last[k] - peak, peak))
    rho = h.index("rms[Rho_0]")
    if a.target is not None and last[rho] > a.target + 1e-6:
        return reject("not converged: rms[Rho_0] %.2f > target %.2f after %d iterations" % (last[rho], a.target, len(rows) - 1))
    print("ACCEPT %s: %d iterations, rms[Rho_0] %.2f" % (a.run, len(rows) - 1, last[rho]))
    return 0


def reject(msg):
    print("REJECT: " + msg)
    return 1


if __name__ == "__main__":
    sys.exit(main())
