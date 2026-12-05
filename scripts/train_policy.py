"""Stage II: train a station-keeping policy with PPO on the training flows.

    python scripts/train_policy.py --features window --name C1 --seed 0
    python scripts/train_policy.py --features runs/predictor/blackbox-diverse_s0/model.pt --name C2-diverse
    python scripts/train_policy.py --features recurrent --name C1-recurrent

``--features`` selects what the policy sees (see ``fsi_sim/policy.py``): a window of
raw observations (C1), a frozen pretrained encoder (C2), ``random-encoder``, or
``recurrent``: the current observation only, to a policy with its own LSTM that PPO
trains from scratch (needs ``sb3-contrib``).
Writes ``runs/policy/<name>_s<seed>/`` with ``policy.zip``, ``progress.csv`` and ``config.json``.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim.benchmark import evaluate, make_env                  # noqa: E402
from fsi_sim.policy import PolicyController, make_features        # noqa: E402
from fsi_sim.sb3 import SB3VecEnv                                 # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="window")
    ap.add_argument("--name", default="C1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suite", default="train", help="flows the policy is trained on")
    ap.add_argument("--steps", type=float, default=3e6)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--bound", type=float, default=6.0, help="episodes end beyond this distance")
    ap.add_argument("--fail-penalty", type=float, default=0.0,
                    help="if set, going beyond --bound ends the episode as a failure at this cost "
                         "(0: it only cuts the episode short); bound / (1 - gamma) is the cost of "
                         "staying at the bound for ever")
    ap.add_argument("--eval-every", type=int, default=20, help="in policy updates")
    ap.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    ap.add_argument("--out", default="runs/policy")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

    out = os.path.join(args.out, f"{args.name}_s{args.seed}")
    os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)

    features = make_features(args.features, args.seed)
    env = make_env(args.suite, args.envs, seed=10_000 + args.seed, bound=args.bound,
                   fail_penalty=args.fail_penalty)
    venv = VecNormalize(VecMonitor(SB3VecEnv(env, features)), norm_obs=False, norm_reward=True,
                        gamma=args.gamma)
    common = dict(n_steps=args.rollout, batch_size=2048, n_epochs=5, learning_rate=args.lr,
                  gamma=args.gamma, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2, seed=args.seed,
                  device="cpu", verbose=0)
    heads = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-0.7)
    if args.features == "recurrent":
        # memory of the same size as the Stage I encoder, one for the actor and one for the critic
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO("MlpLstmPolicy", venv, **common,
                             policy_kwargs=dict(lstm_hidden_size=128, n_lstm_layers=1, **heads))
    else:
        model = PPO("MlpPolicy", venv, **common, policy_kwargs=heads)

    # validation uses its own feature pipeline and fixed L1 episodes, so curves are comparable
    val_suite = "ns-L1" if args.suite.startswith("ns-") else "L1"
    val_ctrl = PolicyController(model, make_features(args.features, args.seed))
    log = open(os.path.join(out, "progress.csv"), "w")
    log.write("steps,seconds,train_return,val_rms,val_lost\n")
    t0, updates, total = time.time(), 0, int(args.steps)
    per_update = args.envs * args.rollout
    while model.num_timesteps < total:
        model.learn(per_update * args.eval_every, reset_num_timesteps=False)
        updates += args.eval_every
        m = evaluate(val_ctrl, val_suite, n_episodes=32, seed=7)
        ret = np.mean([e["r"] for e in model.ep_info_buffer]) if model.ep_info_buffer else np.nan
        line = (f"{model.num_timesteps},{time.time() - t0:.0f},{ret:.2f},"
                f"{m['rms'].mean():.4f},{m['lost'].mean():.3f}")
        log.write(line + "\n")
        log.flush()
        print(line, flush=True)
        model.save(os.path.join(out, "policy"))
    model.save(os.path.join(out, "policy"))


if __name__ == "__main__":
    main()
