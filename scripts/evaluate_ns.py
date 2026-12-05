"""Stage II scoring in viscous flow: trained policies, the reactive baseline C0 and the
foresight planner, on the same episodes of every viscous test level.

    python scripts/evaluate_ns.py --runs runs/ns/policy                      # needs a GPU and the banks
    python scripts/evaluate_ns.py --match "C2-*" --no-baselines --out runs/ns/policy/evaluation_c2.json
    python scripts/summarise_policies.py --file runs/ns/policy/evaluation*.json --levels ns-L1 ns-L2 ...

C0 uses the gains that were best on the training family (``scripts/calibrate_ns.py``).
The foresight planner is told the water force recorded in an earlier pass on the same
episodes, first from C0 and then from itself; it brackets what anticipation can buy.
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim.benchmark import evaluate                                        # noqa: E402
from fsi_sim.controllers import DOBController, ForesightController            # noqa: E402

LEVELS = ["ns-L1", "ns-L2", "ns-L3-gusts", "ns-L3-flap", "ns-L3-pairs"]
C0_GAINS = dict(kp=4.0, kd=8.0, alpha=1.0)        # best on the wake at the benchmark thrust limit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/ns/policy")
    ap.add_argument("--suites", nargs="+", default=LEVELS)
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--match", default="*", help="score only the runs whose directory name matches")
    ap.add_argument("--no-baselines", action="store_true", help="leave out C0 and the foresight planner")
    ap.add_argument("--no-policies", action="store_true")
    ap.add_argument("--passes", type=int, default=2, help="passes of the foresight planner")
    ap.add_argument("--out", default="runs/ns/policy/evaluation.json")
    args = ap.parse_args()
    torch.backends.cudnn.enabled = False
    torch.set_num_threads(2)

    runs = [] if args.no_policies else sorted(
        os.path.dirname(f) for f in glob.glob(os.path.join(args.runs, args.match, "policy.zip")))
    results = []

    def run(name, ctrl, suite):
        t0 = time.time()
        m = evaluate(ctrl, suite, n_episodes=args.episodes, return_traces=True)
        force = m.pop("traces")["f_water"]
        results.append(dict(controller=name, suite=suite, episodes=args.episodes, seconds=time.time() - t0,
                            metrics={k: v.tolist() for k, v in m.items()}))
        kept = m["lost"] == 0
        print(f"{suite:>12} {name:>24}  swept away {m['lost'].mean():5.1%}  held error "
              f"{m['rms'][kept].mean() if kept.any() else float('nan'):.3f}  at the limit "
              f"{m['saturated'].mean():4.0%}  ({time.time() - t0:.0f} s)", flush=True)
        with open(args.out, "w") as f:
            json.dump(dict(args=vars(args), c0_gains=C0_GAINS, results=results), f)
        return force

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for suite in args.suites:
        if not args.no_baselines:
            force = run("C0", DOBController(**C0_GAINS), suite)
            for i in range(args.passes):
                force = run("foresight" if i == args.passes - 1 else f"foresight-pass{i + 1}",
                            ForesightController(force), suite)
        if runs:
            from fsi_sim.policy import load_policy
            for r in runs:
                run(os.path.basename(r), load_policy(r), suite)


if __name__ == "__main__":
    main()
