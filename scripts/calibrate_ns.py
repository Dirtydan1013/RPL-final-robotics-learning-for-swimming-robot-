"""How hard is station keeping in the viscous flows?  The reactive baseline C0 over a few
gains and thrust limits, on the same episodes.

    python scripts/calibrate_ns.py --suites ns-L1 --f-max 1.5 2.0      # needs a GPU and the banks
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim.benchmark import evaluate                             # noqa: E402
from fsi_sim.controllers import DOBController, ZeroController      # noqa: E402

GAINS = [(8.0, 3.0, 1.0), (4.0, 5.0, 1.0), (16.0, 6.0, 1.0), (8.0, 3.0, 0.0), (8.0, 6.0, 0.5), (16.0, 3.0, 1.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["ns-L1"])
    ap.add_argument("--f-max", type=float, nargs="+", default=[1.5])
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--out", default="runs/ns/calibration.json")
    args = ap.parse_args()
    torch.backends.cudnn.enabled = False
    results = []
    for suite in args.suites:
        for f_max in args.f_max:
            for gains in [None] + GAINS:
                ctrl = ZeroController() if gains is None else DOBController(*gains)
                t0 = time.time()
                m = evaluate(ctrl, suite, n_episodes=args.episodes, f_max=f_max)
                kept = m["lost"] == 0
                row = dict(suite=suite, f_max=f_max, gains=gains, lost=float(m["lost"].mean()),
                           held=float(m["rms"][kept].mean()) if kept.any() else None,
                           effort=float(m["effort"][kept].mean()) if kept.any() else None,
                           saturated=float(m["saturated"].mean()))
                results.append(row)
                print(f"{suite:>12} f_max {f_max}  C0{gains}  swept away {row['lost']:.0%}  held error {row['held']}  "
                      f"effort {row['effort']}  at the limit {row['saturated']:.0%}  ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
