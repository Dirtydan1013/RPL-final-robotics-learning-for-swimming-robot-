"""Table for experiment E1: relative force error of every model at a few look-ahead
times, mean over seeds (and the spread between seeds), for each level of unseen flow.

    python scripts/summarise_prediction.py            # reads runs/predictor
    python scripts/summarise_prediction.py --runs runs/ns/predictor --levels ns-L1 ns-L2 ns-L3-gusts \
        ns-L3-flap ns-L3-pairs --kinds ns-wake ns-diverse ns-gusts ns-flap ns-pairs ns-all     # viscous flow
"""
import argparse
import glob
import json
import os

import numpy as np

LEVELS = ["L1", "L2", "L3-gas", "L3-dipoles"]
KINDS = ["blackbox", "structured", "joint", "residual", "oracle",
         "blackbox-gasonly", "blackbox-mix", "blackbox-gasspeeds",
         "blackbox-diverse"]      # the last four: black box trained on other flows (diverse = street + gas at several speeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/predictor")
    ap.add_argument("--subset", default="station", choices=["station", "all"])
    ap.add_argument("--metric", default="force", choices=["force", "drift"])
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 12])
    ap.add_argument("--levels", nargs="+", default=LEVELS)
    ap.add_argument("--kinds", nargs="+", default=KINDS, help="run names without the seed suffix")
    args = ap.parse_args()

    base = json.load(open(os.path.join(args.runs, "baselines", "metrics.json")))["results"]
    rows = [(k, [base[k]]) for k in ("persistence", "no_vortex_physics") if k in base]
    for kind in args.kinds:
        files = sorted(glob.glob(os.path.join(args.runs, f"{kind}_s*", "metrics.json")))
        if files:
            rows.append((kind, [json.load(open(f))["results"] for f in files]))
    idx = [s - 1 for s in args.steps]
    print(f"{args.metric} error, windows: {args.subset}; look-ahead in time units "
          f"{[0.25 * s for s in args.steps]}; mean over seeds (max - min)")
    for level in args.levels:
        print(f"\n{level}")
        for name, runs in rows:
            y = np.array([r[level][args.subset][args.metric] for r in runs])[:, idx]
            spread = y.max(0) - y.min(0)
            cells = "  ".join(f"{m:.3f}" + (f" ({s:.3f})" if len(runs) > 1 else "        ")
                              for m, s in zip(y.mean(0), spread))
            print(f"  {name:>18} n={len(runs)}  {cells}")


if __name__ == "__main__":
    main()
