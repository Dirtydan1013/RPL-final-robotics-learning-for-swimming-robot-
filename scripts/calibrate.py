"""Difficulty calibration: how far apart are the reactive baseline (C0) and the
privileged planner (C4) for a given thrust limit and vortex strength?

For every setting the reactive controller is first tuned (grid over its gains
on the training suite), so that the gap is not an artefact of a badly tuned
baseline.  Both controllers are then scored on the same held-out episodes.

    python scripts/calibrate.py --f-max 0.8 1.0 1.5 --strength 1 2 3 --workers 12
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np                                               # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim.benchmark import evaluate, summarise                 # noqa: E402
from fsi_sim.controllers import DOBController, MPCController      # noqa: E402

GAINS = [dict(kp=kp, kd=kd, alpha=al)
         for kp in (2.0, 4.0, 8.0, 16.0) for kd in (3.0, 6.0, 12.0) for al in (0.5, 1.0)]


def _env_kwargs(cfg):
    kw = dict(f_max=cfg["f_max"], strength=cfg["strength"], noise_acc=cfg["noise_acc"],
              noise_p=cfg["noise_p"])
    if cfg.get("n_sub"):
        kw["n_sub"] = cfg["n_sub"]
        kw["max_steps"] = int(round(50.0 / (0.05 * cfg["n_sub"])))
    return kw


def _tune(job):
    cfg, gains, n = job
    m = evaluate(DOBController(**gains), "train", n_episodes=n, **_env_kwargs(cfg))
    return float(m["rms"].mean())


def _score(job):
    cfg, suite, kind, params, n = job
    ctrl = DOBController(**params) if kind == "C0" else MPCController(**params)
    t0 = time.time()
    m = summarise(evaluate(ctrl, suite, n_episodes=n, **_env_kwargs(cfg)))
    return dict(cfg=cfg, suite=suite, controller=kind, params=params, metrics=m,
                seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f-max", type=float, nargs="+", default=[1.5])
    ap.add_argument("--strength", type=float, nargs="+", default=[1.5],
                    help="multiple of the base circulation ranges in fsi_sim/benchmark.py")
    ap.add_argument("--noise-acc", type=float, nargs="+", default=[0.0])
    ap.add_argument("--noise-p", type=float, default=0.0)
    ap.add_argument("--n-sub", type=int, nargs="+", default=[5],
                    help="physics substeps per control step (control period = 0.05 * n_sub)")
    ap.add_argument("--suites", nargs="+", default=["L1"])
    ap.add_argument("--tune-episodes", type=int, default=32)
    ap.add_argument("--episodes", type=int, default=32, help="episodes for C0")
    ap.add_argument("--mpc-episodes", type=int, default=8, help="episodes for C4 (0 = skip C4)")
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="runs/calibration/sweep.json")
    args = ap.parse_args()

    cfgs = [dict(f_max=f, strength=s, noise_acc=na, noise_p=args.noise_p, n_sub=ns)
            for f, s, na, ns in itertools.product(args.f_max, args.strength, args.noise_acc,
                                                  args.n_sub)]
    with Pool(args.workers) as pool:
        # 1. tune the reactive controller for each setting
        jobs = [(c, g, args.tune_episodes) for c in cfgs for g in GAINS]
        rms = np.array(pool.map(_tune, jobs, chunksize=1)).reshape(len(cfgs), len(GAINS))
        best = [GAINS[i] for i in rms.argmin(1)]
        # 2. score both controllers on the same held-out episodes
        jobs = []
        for c, g in zip(cfgs, best):
            for suite in args.suites:
                # C0 again on exactly the episodes the planner gets (same seed, same batch size)
                jobs.append((c, suite, "C0", g, args.episodes))
                if args.mpc_episodes:
                    jobs.append((c, suite, "C0", g, args.mpc_episodes))
                    jobs.append((c, suite, "C4", dict(horizon=args.horizon, n_samples=args.samples,
                                                      kp=g["kp"], kd=g["kd"]), args.mpc_episodes))
        results = pool.map(_score, jobs, chunksize=1)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(args=vars(args), results=results), f, indent=1)

    print(f"{'f_max':>5} {'str':>4} {'acc.noise':>9} {'n_sub':>5} {'suite':>10} {'ctrl':>4} {'n':>3} "
          f"{'rms':>14} {'peak':>6} {'outside':>7} {'effort':>6} {'sat':>5} {'lost':>5}  gains")
    for r, job in zip(results, jobs):
        c, m = r["cfg"], r["metrics"]
        gains = " ".join(f"{k}={v:g}" for k, v in r["params"].items()) if r["controller"] == "C0" else ""
        print(f"{c['f_max']:5.2f} {c['strength']:4.1f} {c['noise_acc']:9.2f} {c['n_sub']:5d} "
              f"{r['suite']:>10} {r['controller']:>4} {job[4]:3d} "
              f"{m['rms'][0]:6.3f} ±{m['rms'][1]:6.3f} {m['peak'][0]:6.2f} {m['outside'][0]:7.3f} "
              f"{m['effort'][0]:6.2f} {m['saturated'][0]:5.2f} {m['lost'][0]:5.2f}  {gains}")


if __name__ == "__main__":
    main()
