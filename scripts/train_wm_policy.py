"""Station keeping in viscous flow, trained through a learned differentiable world model.

The loop of SuperMimic (arXiv 2610.28480) with the control-oriented model of FSI-WM
(arXiv 2611.39513): a world model of the body and its pressure readings is fitted on k-step
windows of real transitions, and a deterministic policy is improved by backpropagation through
short imagined rollouts of that model, with a critic for the return beyond the horizon.

    collect   the policy (plus noise) steps the solver; transitions go into a buffer
    fit       the world model of ``scripts/offline_world_model.py`` on windows from the buffer
    improve   policy and critic on rollouts of ``--horizon`` steps imagined from buffer states

What reads what.  The policy reads only what the robot can feel: the last ``--window``
observations (pressures, acceleration, target vector, last action), as controller C1 does.  The
world model and the critic are training devices and read privileged state (position, velocity
over ground, heading), as the world model of SuperMimic reads the simulator state.

The task is that of ``scripts/train_policy.py`` (same flows, 256 copies, reward, failure cost,
discount) and validation is the same 32 wake episodes, so ``progress.csv`` can be set against
the PPO runs step for step.

    python scripts/train_wm_policy.py --name WM --seed 0                         # from scratch
    python scripts/train_wm_policy.py --name WM-offline --offline data/ns/ns-train.npz --steps 0 \
        --wm-init runs/ns/world_model_offline/full_s0.model.pt --device cpu --no-validate
    python scripts/train_wm_policy.py --score runs/ns/wm_policy/WM_s0            # the five test levels

``--offline`` adds recorded exploration episodes to the buffer (the data the Stage I predictors
were trained on); with ``--steps 0`` nothing else is used and the solver is never stepped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from offline_world_model import WorldModel                       # noqa: E402

OBS_SCALE = [3.0] * 8 + [1.0] * 7                                 # as fsi_sim.policy.OBS_SCALE
LEVELS = ["ns-L1", "ns-L2", "ns-L3-gusts", "ns-L3-flap", "ns-L3-pairs"]
BOUND = 3.0


def mlp(n_in, hidden, n_out):
    layers, n = [], n_in
    for h in hidden:
        layers += [nn.Linear(n, h), nn.SiLU()]
        n = h
    return nn.Sequential(*layers, nn.Linear(n, n_out))


def rotate(v, angle):
    """Turn the vectors ``v (..., 2)`` by ``angle (...)``."""
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def clip_disc(a):
    """The thrust limit, as the environment applies it."""
    return a / a.norm(dim=-1, keepdim=True).clamp_min(1.0)


class Replay:
    """Trajectories, time first: ``x[t, i]`` is copy ``i`` before ``act[t, i]`` is applied.
    ``age`` counts the steps since the start of the episode, so a jump in it marks a restart;
    ``ok`` is False where a recorded state must not be used (out of bounds in the offline data)."""

    def __init__(self, T, N, device):
        z = lambda *s, dtype=torch.float32: torch.zeros((T, N) + s, dtype=dtype, device=device)
        self.pos, self.vel, self.psi, self.p, self.obs, self.act = z(2), z(2), z(), z(8), z(15), z(3)
        self.age, self.ok = z(dtype=torch.long), z(dtype=torch.bool)
        self.n, self.N, self.dev = 0, N, device
        self._cache = {}

    @classmethod
    def from_npz(cls, path, device):
        d = np.load(path)
        E, T1 = d["valid"].shape
        self = cls(T1, E, device)
        t = lambda a: torch.as_tensor(np.swapaxes(a, 0, 1).copy(), dtype=torch.float32, device=device)
        self.pos, self.psi, self.obs = t(d["pos"]), t(d["heading"]), t(d["obs"])
        self.vel = rotate(t(d["vel"]), self.psi)                 # stored in the body frame
        self.p = self.obs[..., :8].clone()
        self.act[:-1] = t(d["action"])
        self.age[:] = torch.arange(T1, device=device)[:, None]
        self.ok = torch.as_tensor(d["valid"].T.copy(), device=device)
        self.n = T1
        const = {k: float(d[k]) for k in ("step_time", "f_max", "mass_total", "yaw_max")}
        return self, const

    def add(self, pos, vel, psi, p, obs, age):
        i = self.n
        for dst, src in ((self.pos, pos), (self.vel, vel), (self.psi, psi), (self.p, p), (self.obs, obs)):
            dst[i] = torch.as_tensor(src, dtype=torch.float32, device=self.dev)
        self.age[i] = torch.as_tensor(age, device=self.dev)
        self.ok[i] = True
        self.n += 1

    def starts(self, k):
        """All ``(t, i)`` from which ``k`` further steps of the same episode are stored."""
        if self._cache.get("key") != (self.n, k):
            n = self.n
            good = (self.age[k:n] - self.age[:n - k] == k) & self.ok[k:n] & self.ok[:n - k]
            self._cache = {"key": (self.n, k), "idx": good.nonzero()}
        return self._cache["idx"]

    def sample(self, B, k, L, K, gen):
        """``B`` windows: the ``L`` entries before the start (state and action; before the start of
        an episode the body rests where it was released, with no thrust), the ``K`` latest
        observations, and the states and actions of the next ``k`` steps."""
        idx = self.starts(k)
        pick = idx[torch.randint(len(idx), (B,), generator=gen, device=idx.device)]
        t, i = pick[:, 0], pick[:, 1]
        age = self.age[t, i]
        lag = torch.arange(L, 0, -1, device=self.dev)[None]                       # (1, L): oldest first
        real = lag <= age[:, None]
        tt = t[:, None] - torch.minimum(lag, age[:, None])
        ii = i[:, None]
        act = self.act[tt, ii] * real[..., None]
        past = dict(pos=self.pos[tt, ii], vel=self.vel[tt, ii], psi=self.psi[tt, ii], p=self.p[tt, ii],
                    thrust=rotate(act[..., :2], self.psi[tt, ii]), yaw=act[..., 2])
        lag = torch.arange(K - 1, -1, -1, device=self.dev)[None]
        win = self.obs[t[:, None] - torch.minimum(lag, age[:, None]), ii]
        ts = t[:, None] + torch.arange(k + 1, device=self.dev)[None]
        seq = dict(pos=self.pos[ts, ii], vel=self.vel[ts, ii], psi=self.psi[ts, ii], p=self.p[ts, ii],
                   act=self.act[ts[:, :-1], ii])
        return past, win, seq


def history(model, past):
    """The world model's normalised history entries, (B, L, n_entry)."""
    if not model.history:
        return None
    return model.entry(past["pos"], past["vel"], past["psi"], past["p"], past["thrust"], past["yaw"])


def set_statistics(model, source, gen, const, L, K):
    """Input and output scales of the world model from a large sample of one-step windows."""
    parts = [source.sample(4096, 1, L, K, gen) for _ in range(16)]
    seq = {k: torch.cat([q[2][k] for q in parts]) for k in parts[0][2]}
    model.const = dict(const)
    thrust = rotate(seq["act"][:, 0, :2], seq["psi"][:, 0])
    model.mu, model.sd = torch.zeros_like(model.mu), torch.ones_like(model.sd)
    e = model.entry(seq["pos"][:, 0], seq["vel"][:, 0], seq["psi"][:, 0], seq["p"][:, 0], thrust, seq["act"][:, 0, 2])
    model.mu, model.sd = e.mean(0), e.std(0).clamp_min(1e-6)
    dp = (seq["p"][:, 1] - seq["p"][:, 0]).std(0)
    dv = seq["vel"][:, 1] - seq["vel"][:, 0]
    if model.structure == "force":
        head = (const["mass_total"] * dv / const["step_time"] - const["f_max"] * thrust).std(0)
    else:
        head = torch.cat([(seq["pos"][:, 1] - seq["pos"][:, 0]).std(0), dv.std(0)])
    model.out_sd = torch.cat([head, dp])
    model.sig = torch.cat([seq["pos"][:, 0].std(0), seq["vel"][:, 0].std(0), seq["p"][:, 0].std(0)]).clamp_min(1e-3)


def model_loss(model, past, seq, huber=0.0):
    """k-step autoregressive fit on the logged actions (the model consumes its own predictions).
    ``huber``: errors beyond this many standard deviations count linearly, not squared, so
    readings no model could have predicted (the pressure pulse of a jet that has just fired) do
    not set the direction of every update.  Smaller errors count exactly as without it."""
    def err(x, y, sig):
        r = (x - y) / sig
        if not huber:
            return (r ** 2).mean()
        return 2.0 * nn.functional.huber_loss(r, torch.zeros_like(r), delta=huber)
    hist = history(model, past)
    pos, vel, psi, p = (seq[k][:, 0] for k in ("pos", "vel", "psi", "p"))
    k, loss = seq["act"].shape[1], 0.0
    for j in range(k):
        a = seq["act"][:, j]
        pos, vel, psi, p, cur, _ = model.step(hist, pos, vel, psi, p, rotate(a[:, :2], psi), a[:, 2])
        if hist is not None:
            hist = torch.cat([hist[:, 1:], cur[:, None]], 1)
        loss = loss + err(pos, seq["pos"][:, j + 1], model.sig[:2]) + err(vel, seq["vel"][:, j + 1], model.sig[2:4]) \
            + err(p, seq["p"][:, j + 1], model.sig[4:])
    return loss / k


class Agent(nn.Module):
    """Deterministic policy on the last ``window`` observations, and a critic that also reads the
    privileged state.  Values are in units of 1 / (1 - gamma) rewards, so they are of order one."""

    def __init__(self, window=8, hidden=(256, 256)):
        super().__init__()
        self.window = window
        self.actor = mlp(15 * window, hidden, 3)
        self.critic = mlp(15 * window + 6, hidden, 1)
        self.register_buffer("scale", torch.tensor(OBS_SCALE))

    def act(self, win):
        """``win``: (B, window, 15) raw observations, oldest first.  Returns the action as the
        environment will apply it: thrust inside the unit disc, yaw in [-1, 1]."""
        a = torch.tanh(self.actor((win / self.scale).flatten(1)))
        return torch.cat([clip_disc(a[:, :2]), a[:, 2:]], -1)

    def value(self, win, pos, vel, psi):
        x = torch.cat([(win / self.scale).flatten(1), pos / BOUND, vel, torch.sin(psi)[:, None], torch.cos(psi)[:, None]], -1)
        return self.critic(x)[:, 0]


def imagine(agent, model, past, win, seq, H, gamma, fail_penalty, width, const):
    """Roll the policy out for ``H`` steps in the world model from the real states ``seq[:, 0]``.
    Returns per-step rewards, soft terminations and the values of the visited states."""
    hist = history(model, past)
    pos, vel, psi, p = (seq[k][:, 0] for k in ("pos", "vel", "psi", "p"))
    unit = 1.0 - gamma
    R, D, V, S = [], [], [], []
    for h in range(H):
        S.append((win, pos, vel, psi))
        a = agent.act(win)
        pos2, vel2, psi2, p2, cur, _ = model.step(hist, pos, vel, psi, p, rotate(a[:, :2], psi), a[:, 2])
        dist = pos2.norm(dim=-1)
        d = torch.sigmoid((dist - BOUND) / width)                  # leaving the bounds, made smooth
        R.append(unit * (-dist - 0.01 * (a ** 2).sum(-1) - fail_penalty * d))
        D.append(d)
        obs = torch.cat([p2, rotate((vel2 - vel) / const["step_time"], -psi2), rotate(-pos2, -psi2), a], -1)
        win = torch.cat([win[:, 1:], obs[:, None]], 1)
        if hist is not None:
            hist = torch.cat([hist[:, 1:], cur[:, None]], 1)
        pos, vel, psi, p = pos2, vel2, psi2, p2
    S.append((win, pos, vel, psi))
    return torch.stack(R, 1), torch.stack(D, 1), S


def improve(agent, model, opt_a, opt_c, batch, args, const):
    past, win, seq = batch
    R, D, S = imagine(agent, model, past, win, seq, args.horizon, args.gamma, args.fail_penalty, args.width, const)
    H, g = args.horizon, args.gamma
    V = torch.stack([agent.value(*s) for s in S], 1)                # (B, H + 1), with gradient to the actor via S
    if args.value_bound:
        # No reward is positive and none is below -(distance at the bounds + penalty), so no value
        # is outside this range.  The critic's own output stays free (it is pulled back by the
        # bounded targets); the actor and the targets never see a value that cannot occur.
        V = V.clamp(-(BOUND + 0.03 + args.fail_penalty), 0.0)
    surv = torch.cat([torch.ones_like(D[:, :1]), torch.cumprod(1.0 - D, 1)], 1)
    disc = g ** torch.arange(H + 1, device=R.device)
    J = (disc[:H] * surv[:, :H] * R).sum(1) + disc[H] * surv[:, H] * V[:, H]
    opt_a.zero_grad()
    (-J.mean()).backward()
    nn.utils.clip_grad_norm_(agent.actor.parameters(), args.clip)
    opt_a.step()

    with torch.no_grad():                                           # lambda-returns over the imagined steps
        Vd, Rd, Dd = V.detach(), R.detach(), D.detach()
        ret, target = Vd[:, H], []
        for h in range(H - 1, -1, -1):
            ret = Rd[:, h] + g * (1.0 - Dd[:, h]) * ((1.0 - args.lam) * Vd[:, h + 1] + args.lam * ret)
            target.append(ret)
        target = torch.stack(target[::-1], 1)
    states = [tuple(x.detach() for x in s) for s in S[:H]]
    value = torch.stack([agent.value(*s) for s in states], 1)
    loss_c = ((value - target) ** 2).mean()
    opt_c.zero_grad()
    loss_c.backward()
    nn.utils.clip_grad_norm_(agent.critic.parameters(), args.clip)
    opt_c.step()
    return J.mean().item() / (1.0 - g), loss_c.item(), D.max(1).values.mean().item()


class Controller:
    """The trained policy with the interface of the controllers in ``fsi_sim/controllers.py``."""
    privileged = False

    def __init__(self, agent, noise=0.0, seed=0):
        self.agent, self.noise = agent, noise
        self.gen = np.random.default_rng(seed)

    def reset(self, env):
        self.win = None

    def reset_rows(self, rows, obs):
        self.win[rows] = obs[rows, None]

    @torch.no_grad()
    def act(self, obs, env=None):
        obs = np.asarray(obs, dtype=np.float32)
        if self.win is None:
            self.win = np.repeat(obs[:, None], self.agent.window, 1)     # before the start: the first reading
        else:
            self.win = np.concatenate([self.win[:, 1:], obs[:, None]], 1)
        dev = self.agent.scale.device
        a = self.agent.act(torch.as_tensor(self.win, device=dev)).cpu().numpy()
        if self.noise:
            a = a + self.noise * self.gen.standard_normal(a.shape).astype(np.float32)
        return a.astype(np.float32)


def save(out, agent, model, args, steps):
    tmp = os.path.join(out, "policy.new.pt")
    torch.save(dict(agent=agent.state_dict(), model=model.state_dict(), const=model.const, steps=steps,
                    args=vars(args)), tmp)
    os.replace(tmp, os.path.join(out, "policy.pt"))


def load_controller(run, device="cpu"):
    ck = torch.load(os.path.join(run, "policy.pt"), map_location=device, weights_only=False)
    a = ck["args"]
    agent = Agent(a["window"], tuple(a["hidden"])).to(device)
    agent.load_state_dict(ck["agent"])
    return Controller(agent.eval()), ck


def score(args):
    """The trained policy on the five test levels, in the format of ``scripts/evaluate_ns.py``."""
    from fsi_sim.benchmark import evaluate
    ctrl, ck = load_controller(args.score)
    sim = {"device": args.sim_device} if args.sim_device else {}
    name, results = os.path.basename(os.path.normpath(args.score)), []
    out = args.score_out or os.path.join(os.path.dirname(os.path.normpath(args.score)), f"evaluation_{name}.json")
    for suite in args.levels or LEVELS:
        t0 = time.time()
        m = evaluate(ctrl, suite, n_episodes=args.episodes, **sim)
        results.append(dict(controller=name, suite=suite, episodes=args.episodes, seconds=time.time() - t0,
                            metrics={k: v.tolist() for k, v in m.items()}))
        kept = m["lost"] == 0
        print(f"{suite:>12} {name:>20}  swept away {m['lost'].mean():5.1%}  held error "
              f"{m['rms'][kept].mean() if kept.any() else float('nan'):.3f}  ({time.time() - t0:.0f} s)", flush=True)
        json.dump(dict(args=dict(steps=ck["steps"], run=args.score), results=results), open(out, "w"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="WM")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suite", default="ns-train")
    ap.add_argument("--steps", type=float, default=5e5, help="solver transitions; 0: train on --offline only")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--rollout", type=int, default=8, help="solver steps per copy between updates")
    ap.add_argument("--noise", type=float, default=0.2, help="exploration noise on the actions while collecting")
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--fail-penalty", type=float, default=150.0)
    ap.add_argument("--width", type=float, default=0.05, help="width of the smooth out-of-bounds indicator")
    ap.add_argument("--horizon", type=int, default=8, help="imagined steps")
    ap.add_argument("--window", type=int, default=8, help="observations the policy reads")
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--structure", choices=["force", "generic"], default="force")
    ap.add_argument("--history", type=int, default=8, help="earlier states and actions the world model reads")
    ap.add_argument("--k", type=int, default=8, help="length of the windows the world model is fitted on")
    ap.add_argument("--wm-updates", type=int, default=32, help="per collection phase")
    ap.add_argument("--pi-updates", type=int, default=32, help="per collection phase")
    ap.add_argument("--wm-warmup", type=int, default=500, help="world-model updates before the policy is first improved")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr-wm", type=float, default=5e-4)
    ap.add_argument("--lr-pi", type=float, default=3e-4)
    ap.add_argument("--lr-v", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=10.0)
    ap.add_argument("--huber", type=float, default=0.0,
                    help="world-model errors beyond this many standard deviations count linearly (0: all squared)")
    ap.add_argument("--value-bound", action="store_true",
                    help="keep the values the actor and the critic's targets use inside the range returns can take")
    ap.add_argument("--offline", default=None, help="recorded episodes (.npz of data/ns) to add to the buffer")
    ap.add_argument("--offline-frac", type=float, default=0.5, help="share of every batch drawn from them while collecting")
    ap.add_argument("--offline-updates", type=int, default=5000, help="policy updates with --steps 0")
    ap.add_argument("--wm-init", default=None, help="a world model of scripts/offline_world_model.py to start from")
    ap.add_argument("--wm-frozen", action="store_true", help="do not fit the world model any further")
    ap.add_argument("--resume", default=None, help="a run directory of this script: continue from its policy, "
                    "critic and world model (in another --suite: adaptation to a new flow)")
    ap.add_argument("--val-suite", default="ns-L1", help="the level of the validation episodes")
    ap.add_argument("--eval-every", type=int, default=20, help="in collection phases (or in 100 offline updates)")
    ap.add_argument("--no-validate", action="store_true", help="never step the solver for validation")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="for the networks")
    ap.add_argument("--sim-device", default=None, help="for the solver (default: the GPU if there is one)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="runs/ns/wm_policy")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--score", default=None, help="score the run in this directory on the test levels and stop")
    ap.add_argument("--score-out", default=None)
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--levels", nargs="+", default=None, help="with --score: these levels only")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.score:
        return score(args)

    out = os.path.join(args.out, f"{args.name}_s{args.seed}")
    csv = os.path.join(out, "progress.csv")
    if os.path.exists(csv) and not args.overwrite:
        ap.error(f"{out} already holds a run: --overwrite starts again")
    os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    total, online = int(args.steps), int(args.steps) > 0
    sim = {"device": args.sim_device} if args.sim_device else {}

    offline = const = None
    if args.offline:
        offline, const = Replay.from_npz(args.offline, dev)
    env = None
    if online:
        from fsi_sim.benchmark import make_env
        env = make_env(args.suite, args.envs, seed=10_000 + args.seed, bound=6.0, fail_penalty=args.fail_penalty, **sim)
        const = dict(step_time=env.step_time, f_max=env.f_max, mass_total=env.mass_total, yaw_max=env.yaw_max)
        buf = Replay(math.ceil(total / args.envs) + args.rollout + 2, args.envs, dev)
    elif offline is None:
        ap.error("--steps 0 needs --offline")

    model = WorldModel(args.structure, True, args.history, (512, 512, 512)).to(dev)
    model.const = dict(const)
    if args.wm_init:
        model.load_state_dict(torch.load(args.wm_init, map_location=dev))
    agent = Agent(args.window, tuple(args.hidden)).to(dev)
    if args.resume:
        ck = torch.load(os.path.join(args.resume, "policy.pt"), map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        agent.load_state_dict(ck["agent"])
    opt_m = torch.optim.AdamW(model.parameters(), lr=args.lr_wm, weight_decay=1e-5)
    opt_a = torch.optim.Adam(agent.actor.parameters(), lr=args.lr_pi)
    opt_c = torch.optim.Adam(agent.critic.parameters(), lr=args.lr_v)
    L, K = args.history, args.window

    def batch(k):
        """A batch of windows: from the recorded episodes, from the run's own data, or both."""
        if not online or buf.n <= k + 1 or len(buf.starts(k)) == 0:
            return offline.sample(args.batch, k, L, K, gen)
        if offline is None:
            return buf.sample(args.batch, k, L, K, gen)
        n_off = int(args.batch * args.offline_frac)
        a, b = offline.sample(n_off, k, L, K, gen), buf.sample(args.batch - n_off, k, L, K, gen)
        return ({key: torch.cat([a[0][key], b[0][key]]) for key in a[0]}, torch.cat([a[1], b[1]]),
                {key: torch.cat([a[2][key], b[2][key]]) for key in a[2]})

    def fit(n):
        last = float("nan")
        for _ in range(0 if args.wm_frozen else n):
            past, _, seq = batch(args.k)
            loss = model_loss(model, past, seq, args.huber)
            opt_m.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt_m.step()
            last = loss.item()
        return last

    def better(n):
        stats = []
        for p in model.parameters():
            p.requires_grad_(False)
        for _ in range(n):
            stats.append(improve(agent, model, opt_a, opt_c, batch(1), args, const))
        for p in model.parameters():
            p.requires_grad_(True)
        return np.mean(stats, 0) if stats else np.full(3, np.nan)

    def validate():
        if args.no_validate:
            return float("nan"), float("nan")
        from fsi_sim.benchmark import evaluate
        m = evaluate(Controller(agent), args.val_suite, n_episodes=32, seed=7, **sim)
        return m["rms"].mean(), m["lost"].mean()

    log = open(csv, "w")
    log.write("steps,seconds,train_return,val_rms,val_lost,wm_loss,imagined_return,critic_loss,imagined_lost\n")
    t0 = time.time()

    def report(steps, ret, wm, stats):
        rms, lost = validate()
        save(out, agent, model, args, steps)
        line = (f"{steps},{time.time() - t0:.0f},{ret:.2f},{rms:.4f},{lost:.3f},{wm:.5f},"
                f"{stats[0]:.3f},{stats[1]:.5f},{stats[2]:.3f}")
        log.write(line + "\n")
        log.flush()
        print(line, flush=True)

    if not online:                                                  # the recorded episodes only
        if not args.wm_init:
            set_statistics(model, offline, gen, const, L, K)
        wm = fit(args.wm_warmup)
        for u in range(0, args.offline_updates, 100 * args.eval_every):
            n = min(100 * args.eval_every, args.offline_updates - u)
            stats = np.zeros(3)
            for _ in range(n // 100):
                wm = fit(args.wm_updates) if not args.wm_frozen else wm
                stats = better(100)
            report(0, float("nan"), wm, stats)
            print(f"# {u + n} policy updates", flush=True)
        return

    ctrl = Controller(agent, noise=args.noise, seed=args.seed)
    obs = env.reset()
    ctrl.reset(env)
    age = np.zeros(args.envs, dtype=np.int64)
    ep_ret, finished = np.zeros(args.envs), []

    def store(obs):
        info = env.privileged()
        z = lambda c: np.stack([c.real, c.imag], -1)
        buf.add(z(info["pos_ground"] - info["target"]), z(info["vel_ground"]), env.psi, obs[:, :8], obs, age)

    store(obs)
    steps, phase, ready = 0, 0, bool(args.wm_init or args.resume)
    wm, stats = float("nan"), np.full(3, np.nan)
    if args.resume:
        report(0, float("nan"), wm, stats)                          # before any step in the new flow
    while steps < total:
        for _ in range(args.rollout):
            obs, reward, terminated, truncated, info = env.step(ctrl.act(obs))
            buf.act[buf.n - 1] = torch.as_tensor(env.prev_action, device=dev)
            done = terminated | truncated
            ep_ret += reward
            age = np.where(done, 0, age + 1)
            if done.any():
                finished += ep_ret[done].tolist()
                ep_ret[done] = 0.0
                # ``obs`` of these rows opens a new episode.  Their last transition has no
                # successor in the buffer and is never part of a window (``age`` restarts).
                ctrl.reset_rows(np.flatnonzero(done), obs)
            store(obs)
            steps += args.envs
        phase += 1
        if offline is None and len(buf.starts(args.k)) < 4 * args.batch:
            continue                                                # too little data to draw windows from
        if not ready:                                               # scales of the model from the first data
            set_statistics(model, offline or buf, gen, const, L, K)
            wm, ready = fit(args.wm_warmup), True
        wm_new = fit(args.wm_updates)
        wm = wm if math.isnan(wm_new) else wm_new
        stats = better(args.pi_updates)
        if phase % args.eval_every == 0 or steps >= total:
            report(steps, np.mean(finished[-256:]) if finished else float("nan"), wm, stats)


if __name__ == "__main__":
    main()
