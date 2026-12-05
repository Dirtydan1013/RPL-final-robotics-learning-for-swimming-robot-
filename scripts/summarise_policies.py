"""Table for the control experiment: every controller on every test level.

    python scripts/summarise_policies.py            # reads runs/policy/evaluation.json

Learned policies: mean over training seeds (lowest to highest seed in brackets).
C4, the planner that sees the true flow, was only scored on 16 episodes per level
(``runs/calibration``); its row is printed with the 16-episode set.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

LEVELS = ["L1", "L2", "L3-gas", "L3-dipoles"]
ORDER = ["C0", "C1", "C2-random", "C2-street", "C2-diverse",
         "C1-recurrent",                                                     # own LSTM, trained from scratch
         "C1-long", "C2-random-long", "C1-recurrent-long",                   # 10M steps instead of 3.3M
         "C1-mix", "C2-random-mix", "C2-street-mix", "C2-diverse-mix",       # policy trained on train-mix
         "C1-fail", "C2-random-fail", "C2-street-fail", "C2-diverse-fail",   # leaving the bound is a failure
         "C1-recurrent-dip", "C2-diverse-dip", "C2-dipoles-dip",             # policy trained on vortex pairs
         "C1-recurrent-all", "C2-diverse-all",                               # policy trained on every family
         "C1-recurrent-all-long", "C2-diverse-all-long"]                     # the same, 10M steps
LOST_RADIUS = 3.0


def load(paths=("runs/policy/evaluation.json",)):
    """{(episodes, suite, controller): [per-seed dict of per-episode arrays]}, from one or
    several files written by ``scripts/evaluate_policies.py``."""
    table = defaultdict(list)
    for path in [paths] if isinstance(paths, str) else paths:
        for r in json.load(open(path))["results"]:
            name = r["controller"].rsplit("_s", 1)[0]
            table[(r["episodes"], r["suite"], name)].append({k: np.array(v) for k, v in r["metrics"].items()})
    return table


def planner(calibration="runs/calibration"):
    """{suite: summary metrics of C4}, from the calibration sweeps at the benchmark setting."""
    out = {}
    for name in ("gap_sweep.json", "suites_s1.5.json"):
        for r in json.load(open(os.path.join(calibration, name)))["results"]:
            c = r["cfg"]
            if r["controller"] == "C4" and c["strength"] == 1.5 and c["f_max"] == 1.5:
                out[r["suite"]] = r["metrics"]
    return out


def stats(run):
    """Summary of one evaluation: share of episodes swept away, mean and median position
    error, and the position error over the episodes that were not swept away."""
    kept = run["lost"] == 0
    return dict(lost=run["lost"].mean(), rms=run["rms"].mean(), median=np.median(run["rms"]),
                held=run["rms"][kept].mean() if kept.any() else np.nan,
                saturated=run["saturated"].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", nargs="+", default=sorted(glob.glob("runs/policy/evaluation*.json")))
    ap.add_argument("--levels", nargs="+", default=LEVELS)
    args = ap.parse_args()
    table, c4 = load(args.file), planner()
    order = ORDER + sorted({k[2] for k in table} - set(ORDER))          # unlisted controllers last
    sizes = sorted({k[0] for k in table}, reverse=True)
    for n in sizes:
        print(f"\n=== {n} episodes per level ===")
        print(f"{'':>26} {'swept away':>22} {'rms error, all':>22} {'rms error, held':>22} {'at thrust limit':>16}")
        for level in args.levels:
            print(level)
            for name in order:
                runs = [stats(r) for r in table.get((n, level, name), [])]
                if not runs:
                    continue
                cells = []
                for key, fmt in (("lost", "{:6.1%}"), ("rms", "{:6.3f}"), ("held", "{:6.3f}")):
                    v = np.array([r[key] for r in runs])
                    cell = fmt.format(v.mean())
                    if len(v) > 1:
                        cell += " [" + fmt.format(v.min()).strip() + " to " + fmt.format(v.max()).strip() + "]"
                    cells.append(f"{cell:>22}")
                sat = np.mean([r["saturated"] for r in runs])
                print(f"  {name:>20} seeds={len(runs)} " + " ".join(cells) + f" {sat:16.1%}")
            if n == 16 and level in c4:
                m = c4[level]
                print(f"  {'C4 (planner)':>20} seeds=1 {m['lost'][0]:>22.1%} {m['rms'][0]:>22.3f} "
                      f"{'':>22} {m['saturated'][0]:16.1%}")


if __name__ == "__main__":
    main()
