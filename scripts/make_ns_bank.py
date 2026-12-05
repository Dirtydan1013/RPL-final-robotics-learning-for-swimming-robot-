"""Run the viscous flows in and store the snapshots that episodes start from.

    python scripts/make_ns_bank.py --suites ns-train ns-L1        # into data/ns_bank/

Needs a GPU.  One suite takes a few minutes: every draw of the flow settings is run for
``--spin`` time units with the robot held at the target, then stored ``snapshots`` times.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim.benchmark import BANK_DIR, NS_BANK_SIZE, NS_SUITES, SUITE_SEED     # noqa: E402
from fsi_sim.ns_env import build_bank, save_bank                                 # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=list(NS_SUITES))
    ap.add_argument("--flows", type=int, default=None, help="draws of the flow settings (default: by suite)")
    ap.add_argument("--snapshots", type=int, default=None)
    ap.add_argument("--spin", type=float, default=60.0)
    ap.add_argument("--gap", type=float, default=6.0)
    ap.add_argument("--out", default=BANK_DIR)
    args = ap.parse_args()
    torch.backends.cudnn.enabled = False
    for suite in args.suites:
        flows, snaps = NS_BANK_SIZE["train" if "train" in suite or "calib" in suite else "test"]
        t0 = time.time()
        bank = build_bank(NS_SUITES[suite], n_flows=args.flows or flows, n_phases=args.snapshots or snaps,
                          spin=args.spin, gap=args.gap, seed=SUITE_SEED[suite] + 999)
        path = os.path.join(args.out, suite + ".pt")
        save_bank(bank, path)
        speed = bank["u"].float().pow(2).sum(1).sqrt()
        print(f"{suite:>18}: {len(bank['t'])} snapshots -> {path} ({os.path.getsize(path) / 1e6:.0f} MB, "
              f"{time.time() - t0:.0f} s); flows {np.bincount(bank['flow_id']).tolist()}, "
              f"largest speed {speed.max().item():.2f}", flush=True)


if __name__ == "__main__":
    main()
