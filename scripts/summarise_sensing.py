"""Table for the sensing experiment: what the force predictor gains from other surface
sensors, and how far training on the test family itself can go.

    python scripts/summarise_sensing.py            # reads runs/sensing

One row per sensor layout (see ``fsi_sim.models.sensors``), relative force error on
on-station windows at three look-ahead times, mean over training seeds.  ``diverse``:
trained on street + random vortices, so L3-dipoles is transfer to an unseen family.
``dipoles``: trained on vortex pairs, so L3-dipoles is the ceiling for that layout.
"""
import argparse
import glob
import json
import os

import numpy as np

LEVELS = ["L1", "L2", "L3-gas", "L3-dipoles"]
SPECS = ["p8", "dp8", "p8+dp8", "p16", "p32", "p8+q8", "p32+q32"]
TRAINED_ON = ["diverse", "dipoles"]


def load(runs, spec, label):
    files = sorted(glob.glob(os.path.join(runs, f"{glob.escape(spec)}-{label}_s*", "metrics.json")))
    return [json.load(open(f))["results"] for f in files]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/sensing")
    ap.add_argument("--subset", default="station", choices=["station", "all"])
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 4, 12])
    args = ap.parse_args()
    idx = [s - 1 for s in args.steps]

    def row(name, runs):
        cells = []
        for level in LEVELS:
            y = np.array([r[level][args.subset]["force"] for r in runs])[:, idx]
            cells.append(" ".join(f"{m:.3f}" for m in y.mean(0)) + f" ±{(y.max(0) - y.min(0)).max() / 2:.3f}")
        print(f"  {name:>18} n={len(runs)}  " + "   ".join(cells))

    print(f"force error, windows: {args.subset}; look-ahead {[0.25 * s for s in args.steps]} time units; "
          "mean over seeds, ± half the largest spread between seeds")
    print(f"  {'':>18}      " + "   ".join(f"{level:<24}" for level in LEVELS))
    base = os.path.join(args.runs, "baselines", "metrics.json")
    if os.path.exists(base):
        for k, r in json.load(open(base))["results"].items():
            row(k, [r])
    for label in TRAINED_ON:
        print(f"trained on: {label}")
        for spec in SPECS:
            runs = load(args.runs, spec, label)
            if runs:
                row(spec, runs)


if __name__ == "__main__":
    main()
