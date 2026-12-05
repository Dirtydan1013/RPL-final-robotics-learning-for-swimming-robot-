"""Generate reward-free pretraining data and held-out sets for every level.

    python scripts/make_dataset.py                      # the standard sets, into data/
    python scripts/make_dataset.py --suites train --episodes 256 --name small
    python scripts/make_dataset.py --suites ns-train ns-L1 --gpus 4 --out data/ns     # viscous flow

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

STANDARD = {"train": 4096, "L1": 512, "L2": 512, "L3-gas": 512, "L3-dipoles": 512, "calib": 1024,
            "ns-train": 4096, "ns-train-gusts": 4096, "ns-train-flap": 2048, "ns-train-pairs": 2048,
            "ns-L1": 512, "ns-L2": 512, "ns-L3-gusts": 512, "ns-L3-flap": 512, "ns-L3-pairs": 512,
            "ns-calib": 1024}


def _pin_gpu(queue):
    """Give this worker process a GPU of its own (viscous-flow suites)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(queue.get())
    import torch
    torch.backends.cudnn.enabled = False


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
    ap.add_argument("--gpus", type=int, default=1,
                    help="viscous-flow suites (ns-...): GPUs to spread the chunks over, one process each")
    ap.add_argument("--out", default="data")
    ap.add_argument("--name", default=None, help="file name suffix")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    viscous = [s.startswith("ns-") for s in args.suites]
    if any(viscous) and not all(viscous):
        ap.error("generate point-vortex suites and viscous-flow suites in separate calls")
    if all(viscous):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")                 # CUDA does not survive a fork
        queue = ctx.Queue()
        visible = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]      # set by Slurm
        for g in (visible or [str(i) for i in range(args.gpus)])[:args.gpus]:
            queue.put(g)
        pool = ctx.Pool(args.gpus, initializer=_pin_gpu, initargs=(queue,))
    else:
        pool = Pool(args.workers)
    with pool:
        for suite in args.suites:
            n = args.episodes or STANDARD.get(suite, 4096)
            jobs = [(suite, i, min(args.chunk, n - i * args.chunk), args.vortices, args.sensing)
                    for i in range(-(-n // args.chunk))]
            t0 = time.time()
            data = concatenate(pool.map(_chunk, jobs, chunksize=1))
            path = os.path.join(args.out, suite + (f"_{args.name}" if args.name else "") + ".npz")
            np.savez_compressed(path, **data)
            E, T = data["action"].shape[:2]
            lost = 1 - data["valid"][:, -1].mean()
            print(f"{suite:>11}: {E} episodes x {T} steps -> {path} "
                  f"({os.path.getsize(path) / 1e6:.0f} MB, {time.time() - t0:.0f} s); "
                  f"force rms {np.sqrt((data['f_water'] ** 2).sum(-1).mean()):.2f}, "
                  f"episodes leaving the bounds: {lost:.0%}")


if __name__ == "__main__":
    main()
