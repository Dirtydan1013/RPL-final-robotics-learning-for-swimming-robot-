"""Stage II scoring: every trained policy in ``runs/policy`` and the reactive baseline
C0, on the same episodes of every test level.

    python scripts/evaluate_policies.py --workers 16      # writes runs/policy/evaluation.json

Two episode sets per level, both fixed by the benchmark seed: a large one for the
comparison between learned policies and C0, and the 16 episodes on which the
privileged planner C4 was scored by ``scripts/calibrate.py`` (C4 is too slow to rerun
on the large set; an episode set is fixed by its seed *and* its size).
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim.benchmark import evaluate                            # noqa: E402
from fsi_sim.controllers import DOBController                     # noqa: E402

LEVELS = ["L1", "L2", "L3-gas", "L3-dipoles"]
C0_GAINS = dict(kp=8.0, kd=3.0, alpha=1.0)        # tuned on the training suite by scripts/calibrate.py


def _controller(run):
    if run is None:
        return DOBController(**C0_GAINS)
    import torch
    from stable_baselines3 import PPO
    from fsi_sim.policy import PolicyController, make_features
    torch.set_num_threads(1)
    cfg = json.load(open(os.path.join(run, "config.json")))
    model = PPO.load(os.path.join(run, "policy.zip"), device="cpu")
    return PolicyController(model, make_features(cfg["features"], cfg["seed"]))


def _score(job):
    name, run, suite, n = job
    t0 = time.time()
    m = evaluate(_controller(run), suite, n_episodes=n)
    return dict(controller=name, suite=suite, episodes=n, seconds=time.time() - t0,
                metrics={k: v.tolist() for k, v in m.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/policy")
    ap.add_argument("--suites", nargs="+", default=LEVELS)
    ap.add_argument("--episodes", type=int, nargs="+", default=[256, 16])
    ap.add_argument("--match", default="*", help="score only the runs whose directory name matches")
    ap.add_argument("--no-c0", action="store_true", help="leave out the reactive baseline")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="runs/policy/evaluation.json")
    args = ap.parse_args()

    runs = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(args.runs, args.match, "policy.zip")))
    ctrls = ([] if args.no_c0 else [("C0", None)]) + [(os.path.basename(r), r) for r in runs]
    jobs = [(name, run, suite, n) for n in args.episodes for suite in args.suites for name, run in ctrls]
    with Pool(args.workers) as pool:
        results = pool.map(_score, jobs, chunksize=1)
    with open(args.out, "w") as f:
        json.dump(dict(args=vars(args), c0_gains=C0_GAINS, results=results), f)
    for r in results:
        m = r["metrics"]
        n = r["episodes"]
        print(f"{r['suite']:>10} {r['controller']:>14} n={n:3d}  rms {sum(m['rms']) / n:6.3f}  "
              f"lost {sum(m['lost']) / n:5.3f}  saturated {sum(m['saturated']) / n:5.3f}  "
              f"({r['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
