"""Stage II: train a station-keeping policy with PPO on the training flows.

    python scripts/train_policy.py --features window --name C1 --seed 0
    python scripts/train_policy.py --features runs/predictor/blackbox-diverse_s0/model.pt --name C2-diverse
    python scripts/train_policy.py --features recurrent --name C1-recurrent

``--features`` selects what the policy sees (see ``fsi_sim/policy.py``): a window of
raw observations (C1), a frozen pretrained encoder (C2), ``random-encoder``, or
``recurrent``: the current observation only, to a policy with its own LSTM that PPO
trains from scratch (needs ``sb3-contrib``).  With ``recurrent``, ``--init`` starts that
LSTM from a Stage I predictor (fine-tuning) and ``--aux`` keeps the force prediction as an
auxiliary task during training (see ``fsi_sim/aux.py``).
Writes ``runs/policy/<name>_s<seed>/`` with ``policy.zip``, ``state.pt``, ``progress.csv`` and
``config.json``.  A checkpoint is written at every validation; ``--resume`` continues from the
last one (and starts normally when there is none, so a job can be resubmitted unchanged).
Without ``--resume`` or ``--overwrite`` an existing run is never written over.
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


RESUME_FREE = ("steps", "resume", "overwrite", "threads", "eval_every", "out")   # may differ between the parts of one run


def save_checkpoint(model, venv, out):
    """``policy.zip`` (weights, optimiser, step count) and ``state.pt`` (what SB3 leaves out:
    the statistics of the reward normalisation, the head and the optimiser of the auxiliary
    task).  Each is written beside its target and moved into place, so a job that is killed
    while saving leaves the previous checkpoint whole."""
    tmp = os.path.join(out, "policy.new.zip")
    model.save(tmp)
    os.replace(tmp, os.path.join(out, "policy.zip"))
    rms = venv.ret_rms
    state = dict(steps=model.num_timesteps, ret_rms=dict(mean=rms.mean, var=rms.var, count=rms.count))
    if getattr(model, "aux_head", None) is not None:
        state.update(aux_head=model.aux_head.state_dict(), aux_opt=model.aux_opt.state_dict())
    tmp = os.path.join(out, "state.new")
    torch.save(state, tmp)
    os.replace(tmp, os.path.join(out, "state.pt"))


def load_state(model, venv, out):
    """The other half of :func:`save_checkpoint`.  Returns what could not be restored."""
    path = os.path.join(out, "state.pt")
    if not os.path.exists(path):
        return ["reward normalisation"] + (["auxiliary head"] if getattr(model, "aux_head", None) is not None else [])
    state = torch.load(path, weights_only=False)
    rms = state["ret_rms"]
    venv.ret_rms.mean, venv.ret_rms.var, venv.ret_rms.count = rms["mean"], rms["var"], rms["count"]
    missing = []
    if getattr(model, "aux_head", None) is not None:
        if "aux_head" in state:
            model.aux_head.load_state_dict(state["aux_head"])
            model.aux_opt.load_state_dict(state["aux_opt"])
        else:
            missing.append("auxiliary head")
    if state["steps"] != model.num_timesteps:
        print(f"# state.pt is from step {state['steps']}, policy.zip from step {model.num_timesteps}", flush=True)
    return missing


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
    ap.add_argument("--init", default=None,
                    help="recurrent only: model.pt of a predictor trained with --rnn lstm to start the LSTM from")
    ap.add_argument("--aux", action="store_true",
                    help="recurrent only: train the LSTM on the force prediction as well")
    ap.add_argument("--aux-epochs", type=int, default=2, help="passes over a rollout for the auxiliary task")
    ap.add_argument("--eval-every", type=int, default=20, help="in policy updates")
    ap.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    ap.add_argument("--out", default="runs/policy")
    ap.add_argument("--resume", action="store_true",
                    help="continue this run from its last checkpoint (starts normally if there is none)")
    ap.add_argument("--overwrite", action="store_true", help="start again over an existing run")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

    out = os.path.join(args.out, f"{args.name}_s{args.seed}")
    os.makedirs(out, exist_ok=True)
    ckpt, cfg, csv = (os.path.join(out, f) for f in ("policy.zip", "config.json", "progress.csv"))
    started = os.path.exists(ckpt) or (os.path.exists(csv) and len(open(csv).read().splitlines()) > 1)
    resume = args.resume and os.path.exists(ckpt)
    if started and not resume and not args.overwrite:
        ap.error(f"{out} already holds a run: --resume continues it, --overwrite starts again"
                 + ("" if os.path.exists(ckpt) else " (no policy.zip there, so it cannot be resumed)"))
    if resume and os.path.exists(cfg):
        old = json.load(open(cfg))
        diff = {k: (old[k], v) for k, v in vars(args).items() if k in old and k not in RESUME_FREE and old[k] != v}
        if diff:
            ap.error(f"{out} was started with other settings (then, now): {diff}")
    if not resume:
        for stale in (ckpt, os.path.join(out, "state.pt")):          # only reached with --overwrite
            if os.path.exists(stale):
                os.remove(stale)
        json.dump(vars(args), open(cfg, "w"), indent=1)

    features = make_features(args.features, args.seed)
    env = make_env(args.suite, args.envs, seed=10_000 + args.seed, bound=args.bound,
                   fail_penalty=args.fail_penalty)
    if (args.init or args.aux) and args.features != "recurrent":
        ap.error("--init and --aux go with --features recurrent")
    adapter = SB3VecEnv(env, features)
    venv = VecNormalize(VecMonitor(adapter), norm_obs=False, norm_reward=True, gamma=args.gamma)
    common = dict(n_steps=args.rollout, batch_size=2048, n_epochs=5, learning_rate=args.lr,
                  gamma=args.gamma, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2, seed=args.seed,
                  device="cpu", verbose=0)
    heads = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-0.7)
    if args.features == "recurrent":
        # memory of the same size as the Stage I encoder, one for the actor and one for the critic
        from sb3_contrib import RecurrentPPO
        from fsi_sim import aux as A
        from fsi_sim.models import load_predictor
        cls = A.AuxRecurrentPPO if args.aux else RecurrentPPO
        predictor = load_predictor(args.init) if args.init else None
        if resume:
            model = cls.load(ckpt, env=venv, device="cpu")
        else:
            model = cls("MlpLstmPolicy", venv, **common,
                        policy_kwargs=dict(lstm_hidden_size=128, n_lstm_layers=1, **heads))
            if predictor is not None:
                A.init_from_predictor(model.policy, predictor)
        if args.aux:
            head = A.ForceHead.from_predictor(predictor) if predictor is not None else A.ForceHead(128)
            model.setup_aux(adapter, head, epochs=args.aux_epochs)
    else:
        model = PPO.load(ckpt, env=venv, device="cpu") if resume else PPO("MlpPolicy", venv, **common, policy_kwargs=heads)

    # validation uses its own feature pipeline and fixed L1 episodes, so curves are comparable
    val_suite = "ns-L1" if args.suite.startswith("ns-") else "L1"
    val_ctrl = PolicyController(model, make_features(args.features, args.seed))
    before = 0.0                                             # seconds spent in the earlier parts of the run
    if resume:
        # the environments, the random streams and the returns of unfinished episodes start afresh
        missing = load_state(model, venv, out)
        rows = open(csv).read().splitlines()[1:] if os.path.exists(csv) else []
        before = float(rows[-1].split(",")[1]) if rows else 0.0
        print(f"# resumed at step {model.num_timesteps}" + (f"; starting afresh: {', '.join(missing)}" if missing else ""),
              flush=True)
        log = open(csv, "a")
    else:
        log = open(csv, "w")
        log.write("steps,seconds,train_return,val_rms,val_lost" + (",aux_loss" if args.aux else "") + "\n")
        log.flush()
    t0, total = time.time(), int(args.steps)
    per_update = args.envs * args.rollout
    while model.num_timesteps < total:
        model.learn(per_update * args.eval_every, reset_num_timesteps=False)
        m = evaluate(val_ctrl, val_suite, n_episodes=32, seed=7)
        ret = np.mean([e["r"] for e in model.ep_info_buffer]) if model.ep_info_buffer else np.nan
        line = (f"{model.num_timesteps},{before + time.time() - t0:.0f},{ret:.2f},"
                f"{m['rms'].mean():.4f},{m['lost'].mean():.3f}" + (f",{model.aux_loss:.4f}" if args.aux else ""))
        save_checkpoint(model, venv, out)                    # before the line: a logged step always has its checkpoint
        log.write(line + "\n")
        log.flush()
        print(line, flush=True)
    if not os.path.exists(ckpt):
        save_checkpoint(model, venv, out)


if __name__ == "__main__":
    main()
