"""How hard is station keeping in the viscous flows, and how much is there to gain?

    python scripts/calibrate_ns.py --variants wake gusts --f-max 1.1 1.3      # needs a GPU and the banks

For every flow and thrust limit, on the same episodes: the reactive baseline C0 over a grid
of gains (the best one is the baseline), and the foresight planner, which is told the water
force recorded in the previous pass (first from the best C0, then from itself).  The gap
between the two is what anticipating the flow can buy at most.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim.benchmark import evaluate                             # noqa: E402
from fsi_sim.controllers import DOBController, ForesightController, ZeroController      # noqa: E402

GAINS = [(4.0, 5.0, 1.0), (2.0, 4.0, 1.0), (4.0, 8.0, 1.0), (8.0, 8.0, 1.0), (8.0, 3.0, 1.0), (4.0, 5.0, 0.5)]
# name -> (suite whose snapshots are used, flows to run on them; None: the suite's own)
VARIANTS = {
    "wake": ("ns-L1", None),
    "wake-L2": ("ns-L2", None),
    "gusts": ("ns-L3-gusts", None),
    "gusts-strong": ("ns-L3-gusts", [("gusts", dict(impulse=(2.5, 5.0), every=2.0))]),
    "pairs": ("ns-L3-pairs", None),
    "pairs-strong": ("ns-L3-pairs", [("pairs", dict(impulse=(4.0, 7.0), every=3.0, aim=0.25))]),
    "pairs-big": ("ns-L3-pairs", [("pairs", dict(impulse=(8.0, 14.0), size=0.9, every=4.0, aim=0.25))]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["wake"], choices=list(VARIANTS))
    ap.add_argument("--f-max", type=float, nargs="+", default=[1.5])
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--passive", action="store_true", help="also run without thrust")
    ap.add_argument("--passes", type=int, default=2, help="passes of the foresight planner")
    ap.add_argument("--out", default="runs/ns/calibration.json")
    args = ap.parse_args()
    torch.backends.cudnn.enabled = False
    results = []

    def run(name, f_max, label, ctrl):
        suite, flows = VARIANTS[name]
        t0 = time.time()
        m = evaluate(ctrl, suite, n_episodes=args.episodes, f_max=f_max, flows=flows, return_traces=True)
        kept = m["lost"] == 0
        f = np.abs(m["traces"]["f_water"])
        row = dict(variant=name, f_max=f_max, controller=label, lost=float(m["lost"].mean()),
                   held=float(m["rms"][kept].mean()) if kept.any() else float("nan"),
                   saturated=float(m["saturated"].mean()), force_mean=float(f.mean()),
                   force_p95=float(np.quantile(f, 0.95)))
        results.append(row)
        print(f"{name:>13} f_max {f_max}  {label:<22} swept away {row['lost']:4.0%}  held error {row['held']:.3f}  "
              f"at the limit {row['saturated']:4.0%}  water force mean {row['force_mean']:.2f}, 95th pct "
              f"{row['force_p95']:.2f}  ({time.time() - t0:.0f} s)", flush=True)
        return row, m["traces"]["f_water"]

    for name in args.variants:
        for f_max in args.f_max:
            if args.passive:
                run(name, f_max, "no thrust", ZeroController())
            best = None
            for gains in GAINS:
                row, force = run(name, f_max, f"C0{gains}", DOBController(*gains))
                key = (row["lost"], row["held"])
                if best is None or key < best[0]:
                    best = (key, force)
            force = best[1]
            for i in range(args.passes):
                _, force = run(name, f_max, f"foresight, pass {i + 1}", ForesightController(force))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
