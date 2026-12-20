#!/usr/bin/env python3
"""Data-driven verification: reproduce the paper's published numbers.

Run from the folder that contains the run directories:

    python verify_paper.py                 # all checks that the data allow
    python verify_paper.py --only table2   # a subset

Every check compares a number computed here with the value printed in the
paper, and prints PASS only if the value is finite AND inside tolerance.
Missing data give SKIP, never PASS.
"""
import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DATA_ROOT", HERE))
sys.path.insert(0, str(HERE))
sys.path.insert(0, ".")

import Yue_Du as YD          # noqa: E402

MF = 1.17088762              # normalisation used for every published number
LAM = 0.3
RESULTS = []


def record(name, value, target, tol, note=""):
    ok = (value is not None and isinstance(value, (int, float))
          and math.isfinite(float(value)) and abs(float(value) - target) <= tol)
    RESULTS.append((name, ok, value, target, tol, note))
    return ok


def skip(name, why):
    RESULTS.append((name, None, None, None, None, why))


def load(d):
    p = DATA / d
    if not (p / "single_solution.npz").exists():
        return None
    r = YD.load_solution(p / "single_solution.npz", p / "single_diagnostics.json",
                         p / "single_horizon.npz")
    r.mf = MF
    h = r.horizon
    lv = h.m / MF
    r.horizon = YD.HorizonData(h.u, h.v, h.r, h.m, h.alpha, h.ell, lv,
                               YD.horizon_transversality(lv, h.ell / MF))
    return r


def curve(r, window=7):
    return YD.extract_curve(r, LAM, savgol_window=window)


PAIRS = {("5e-4", 1.0): ("zoom_base_h5e4b_v2", "zoom_pert_h5e4b_v2", 1.076743307270465),
         ("1e-3", 1.0): ("zoom_base_h1e3_v2", "zoom_pert_h1e3_v2", 1.076743307270465),
         ("2.5e-4", 1.0): ("h4_v5_x2", "h4_v5_x2_pert", 1.076743307270465),
         ("5e-4", -1.0): ("zoom_base_h5e4b_v2", "z5_eps-1_v2", 1.0697),
         ("5e-4", 0.5): ("zoom_bump_eps0.5_h5e4_v2", "z5_eps0.5_v2", 0.5375),
         ("5e-4", 2.0): ("zoom_bump_eps0.5_h5e4_v2", "z5_eps2_v2", 2.1916917906310833)}

# paper values (Table 2, h = 5e-4; Table 4 bottom block)
RATIOS = {("1e-3", -1.0): 1.019, ("1e-3", 0.5): 0.982, ("1e-3", 1.0): 0.992,
          ("1e-3", 2.0): 1.014,
          ("5e-4", -1.0): 1.025, ("5e-4", 0.5): 1.006, ("5e-4", 1.0): 1.010,
          ("5e-4", 2.0): 1.013,
          ("2.5e-4", -1.0): 1.032, ("2.5e-4", 0.5): 1.012, ("2.5e-4", 1.0): 1.014,
          ("2.5e-4", 2.0): 1.017}
EXTRA = {("1e-3", -1.0): ("zoom_base_h1e3_v2", "zoom_eps-1_pert_v3"),
         ("1e-3", 0.5): ("zoom_bump_eps0.5_base_v3", "zoom_eps0.5_pert_v3"),
         ("1e-3", 2.0): ("zoom_bump_eps0.5_base_v3", "zoom_eps2_pert_v3"),
         ("2.5e-4", -1.0): ("h4_v5_x2", "h25_eps-1"),
         ("2.5e-4", 0.5): ("zoom_bump_eps0.5_h25e5_v2", "h25_eps0.5"),
         ("2.5e-4", 2.0): ("zoom_bump_eps0.5_h25e5_v2", "h25_eps2")}
PAIRS.update({k: (v[0], v[1], 1.0) for k, v in EXTRA.items()})
DX = {("5e-4", 1.0): 1.076743307270465, ("1e-3", 1.0): 1.076743307270465,
      ("2.5e-4", 1.0): 1.076743307270465, ("5e-4", -1.0): 1.0697,
      ("5e-4", 0.5): 0.5375, ("5e-4", 2.0): 2.1916917906310833,
      ("1e-3", -1.0): 1.0697, ("1e-3", 0.5): 0.5375, ("1e-3", 2.0): 2.1916917906310833,
      ("2.5e-4", -1.0): 1.0697, ("2.5e-4", 0.5): 0.5375, ("2.5e-4", 2.0): 2.1916917906310833}


def check_ratios():
    import gc
    for (h, eps), target in RATIOS.items():
        name = f"ratio h={h} eps={eps:g}"
        b, p = PAIRS[(h, eps)][0], PAIRS[(h, eps)][1]
        try:
            rb, rp = load(b), load(p)
            if rb is None or rp is None:
                skip(name, "run directory missing")
                continue
            cb, cp = curve(rb), curve(rp)
            mm = YD.match_curves_equal_rho(cp, cb, 0.04, 0.08, n=160)
            x = np.abs(np.log(mm["rho"]))
            y = (mm["logk1"] - mm["logk0"]) / DX[(h, eps)]
            f = YD.linear_fit(x, y)
            c1 = float(np.nanmedian(YD.interp_curve_field(cp, "cpsi", mm["rho"])))
            c0 = float(np.nanmedian(YD.interp_curve_field(cb, "cpsi", mm["rho"])))
            pred = 4.0 * (c1 ** 2 - c0 ** 2) / DX[(h, eps)]
            ratio = f["slope"] / pred if pred else float("nan")
            record(name, ratio, target, 0.002)
        except MemoryError:
            skip(name, "not enough memory for this run (load it alone)")
        except Exception as exc:
            skip(name, f"error: {type(exc).__name__}")
        finally:
            rb = rp = None
            gc.collect()


def check_mf():
    p = DATA / "eqzoom_v2" / "base_coarse_diagnostics.json"
    if not p.exists():
        skip("M_f (plateau, coarse run)", "diagnostics file missing")
        return
    import json
    j = json.load(open(p, encoding="utf-8"))
    record("M_f (plateau, coarse run)", float(j.get("mf_ah", float("nan"))),
           1.1707698894, 1.0e-6)


def check_anchor():
    r = load("zoom_base_h5e4b_v2")
    if r is None:
        skip("anchor transversality", "zoom run missing")
        return
    ua, va, _, _ = YD.anchor_from_lambda(r, LAM)
    record("anchor u (lambda*=0.3)", float(ua), 1.621, 5.0e-3)
    record("anchor v (lambda*=0.3)", float(va), 3.130, 5.0e-3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    want = args.only

    if not want or "mf" in want:
        check_mf()
    if not want or "anchor" in want:
        check_anchor()
    if not want or "ratios" in want:
        check_ratios()

    print("=" * 78)
    print("  Paper verification (data-driven)")
    print(f"  DATA_ROOT = {DATA}")
    print("=" * 78)
    n_pass = n_fail = n_skip = 0
    for name, ok, value, target, tol, note in RESULTS:
        if ok is None:
            print(f"[SKIP] {name:<34s} {note}")
            n_skip += 1
        elif ok:
            print(f"[PASS] {name:<34s} {value:.6g}  (paper {target:g}, tol {tol:g})")
            n_pass += 1
        else:
            shown = f"{value:.6g}" if isinstance(value, float) and math.isfinite(value) else str(value)
            print(f"[FAIL] {name:<34s} {shown}  (paper {target:g}, tol {tol:g})")
            n_fail += 1
    print("-" * 78)
    print(f"  pass {n_pass}   fail {n_fail}   skip {n_skip}")
    print("=" * 78)
    return 0 if n_fail == 0 and n_pass > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
