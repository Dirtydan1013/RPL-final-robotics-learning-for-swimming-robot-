"""Generate reward-free pretraining data and held-out sets for every level.

    python scripts/make_dataset.py                      # the standard sets, into data/
    python scripts/make_dataset.py --suites train --episodes 256 --name small

Standard sets: ``train`` (4096 episodes), 512 episodes each of ``L1``, ``L2``,
``L3-gas`` and ``L3-dipoles``, and ``calib`` (1024 episodes without vortices).  See ``fsi_sim/data.py`` for the file layout.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np                                               # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim.data import collect, concatenate                     # noqa: E402

STANDARD = {"train": 4096, "L1": 512, "L2": 512, "L3-gas": 512, "L3-dipoles": 512, "calib": 1024}


def _chunk(job):
    suite, seed, n, vortices, sensing = job
    return collect(suite, n_episodes=n, seed=seed, vortices=vortices, sensing=sensing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=list(STANDARD))
    ap.add_argument("--episodes", type=int, default=None, help="episodes per suite (default: standard sizes)")
    ap.add_argument("--chunk", type=int, default=64, help="episodes simulated together")
    ap.add_argument("--vortices", action="store_true", help="also store vortex positions (large)")
    ap.add_argument("--sensing", type=int, default=0,
                    help="also store pressure and surface flow speed at this many surface points")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="data")
    ap.add_argument("--name", default=None, help="file name suffix")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with Pool(args.workers) as pool:
        for suite in args.suites:
            n = args.episodes or STANDARD.get(suite, 4096)
            jobs = [(suite, i, min(args.chunk, n - i * args.chunk), args.vortices, args.sensing)
                    for i in range(-(-n // args.chunk))]
            t0 = time.time()
            data = concatenate(pool.map(_chunk, jobs, chunksize=1))
            path = os.path.join(args.out, suite + (f"_{args.name}" if args.name else "") + ".npz")
            np.savez_compressed(path, **data)
            E, T = data["action"].shape[:2]
            lost = (np.linalg.norm(data["pos"], axis=-1).max(1) > 3.0).mean()
            print(f"{suite:>11}: {E} episodes x {T} steps -> {path} "
                  f"({os.path.getsize(path) / 1e6:.0f} MB, {time.time() - t0:.0f} s); "
                  f"force rms {np.sqrt((data['f_water'] ** 2).sum(-1).mean()):.2f}, "
                  f"episodes leaving 3 units: {lost:.0%}")


if __name__ == "__main__":
    main()
