"""Does the offline world model rank nearby action sequences as the solver does?  (needs the GPU)

For a number of flow states, 16 copies of the environment are started from the same stored
snapshot and driven identically for ``--warmup`` steps.  Then one copy goes on with its
controller while the other 15 apply the same actions shifted along 15 fixed directions, for
``--horizon`` steps.  The world models of ``scripts/offline_world_model.py`` are rolled out from
the same real state and history on the same 16 action sequences.  Both sets of rollouts are scored
with the reward of the task, and the two rankings are compared (Spearman; 1: same order).

The copies also give what cannot be had from recorded data: how the water force really answers
a change of thrust, to set against what the models say.

    python scripts/world_model_ranking.py --collect          # solver, writes ranking_data.npz
    python scripts/world_model_ranking.py                    # models on that file (CPU)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from offline_world_model import WorldModel                       # noqa: E402

C = 16                                                            # candidates per state, the first is the controller's own


def shifts(horizon, size):
    """15 fixed shifts of an action sequence, (15, horizon, 3): thrust (body frame) and yaw."""
    d = np.zeros((15, horizon, 3), dtype=np.float32)
    for i in range(8):                                            # constant thrust shifts around the compass
        d[i, :, 0], d[i, :, 1] = size * np.cos(i * np.pi / 4), size * np.sin(i * np.pi / 4)
    d[8, :, 2], d[9, :, 2] = 0.5, -0.5                            # constant yaw
    half = horizon // 2
    d[10, :half, 0], d[11, :half, 0], d[12, :half, 1], d[13, :half, 1] = size, -size, size, -size
    d[14, half:, 0] = -size                                       # late only
    return d


class Grouped:
    """Stands in for the environment's random generator: every group of ``C`` copies draws the same."""

    def __init__(self, rng):
        self.rng = rng

    def integers(self, n, size):
        return np.repeat(self.rng.integers(n, size=size // C), C)

    def uniform(self, lo, hi, size):
        return np.repeat(self.rng.uniform(lo, hi, size // C), C)


def collect(args):
    from fsi_sim.benchmark import make_env
    from fsi_sim.controllers import DOBController
    from fsi_sim.data import ExplorationPolicy
    G, W, H = args.groups, args.warmup, args.horizon
    dz = shifts(H, args.shift)
    chunks = []
    for b in range(args.batches):
        kind = "exploration" if b % 2 else "C0"
        env = make_env(args.suite, G * C, seed=7000 + b, auto_reset=False)
        env.rng = Grouped(np.random.default_rng(123_000 + b))
        obs = env.reset()
        shim = SimpleNamespace(n_envs=G, n_sensors=env.n_sensors, f_max=env.f_max, step_time=env.step_time,
                               yaw_max=env.yaw_max, sim=env.sim)
        ctrl = ExplorationPolicy(seed=500 + b) if kind == "exploration" else DOBController()
        ctrl.reset(shim)
        rec = {k: [] for k in ("pos", "vel", "psi", "p", "action", "f")}

        def log(obs):
            info = env.privileged()
            rec["pos"].append(np.stack([info["pos_ground"].real, info["pos_ground"].imag], -1))
            rec["vel"].append(np.stack([info["vel_ground"].real, info["vel_ground"].imag], -1))
            rec["psi"].append(env.psi.copy())
            rec["p"].append(obs[:, :8].astype(np.float64))
            return info

        log(obs)
        spread = 0.0
        for step in range(W + H):
            a = np.repeat(ctrl.act(obs[::C]), C, axis=0)          # the first copy of each group decides
            if step == W:
                spread = float(np.abs(obs.reshape(G, C, -1) - obs.reshape(G, C, -1)[:, :1]).max())
            if step >= W:
                a = a.reshape(G, C, 3)
                a[:, 1:] += dz[None, :, step - W]
                a = a.reshape(G * C, 3)
            obs, *_ = env.step(a)
            rec["action"].append(env.prev_action.copy())
            info = log(obs)
            rec["f"].append(np.stack([info["F_vortex"].real, info["F_vortex"].imag], -1))
        out = {k: np.stack(v, 1).reshape((G, C, len(v)) + np.shape(v[0])[1:]) for k, v in rec.items()}
        out["kind"] = np.full(G, kind == "exploration")
        out["spread"] = np.full(G, spread)
        chunks.append(out)
        const = dict(step_time=env.step_time, f_max=env.f_max, mass_total=env.mass_total, yaw_max=env.yaw_max)
        print(f"batch {b} ({kind}): copies differ by at most {spread:.2e} at the branch; "
              f"distance at the branch {np.linalg.norm(out['pos'][:, 0, W], axis=-1).round(2).tolist()}; "
              f"GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB; blown {env.blown}", flush=True)
        del env
        torch.cuda.empty_cache()
    data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    np.savez_compressed(args.file, warmup=W, horizon=H, shift=args.shift, **const, **data)
    print("wrote", args.file)


def spearman(a, b):
    """Rank correlation along the last axis."""
    ra, rb = a.argsort(-1).argsort(-1).astype(float), b.argsort(-1).argsort(-1).astype(float)
    ra, rb = ra - ra.mean(-1, keepdims=True), rb - rb.mean(-1, keepdims=True)
    return (ra * rb).sum(-1) / np.sqrt((ra ** 2).sum(-1) * (rb ** 2).sum(-1))


def reward(pos, action):
    """The task's reward per step, (..., H): minus the distance, minus the effort."""
    return -np.linalg.norm(pos, axis=-1) - 0.01 * (action ** 2).sum(-1)


def response(d_force, d_thrust):
    """Least-squares answer of a change of water force to a change of thrust, as complex numbers:
    real part along the change of thrust (-1 cancels it), imaginary part across."""
    z = lambda v: v[..., 0] + 1j * v[..., 1]
    f, t = z(d_force), z(d_thrust)
    return complex((f * t.conj()).sum() / (np.abs(t) ** 2).sum())


def analyse(args):
    d = np.load(args.file)
    W, H = int(d["warmup"]), int(d["horizon"])
    const = {k: float(d[k]) for k in ("step_time", "f_max", "mass_total", "yaw_max")}
    G = d["pos"].shape[0]
    near = np.linalg.norm(d["pos"][:, 0, W], axis=-1) < args.near
    inside = np.linalg.norm(d["pos"][:, :, W:], axis=-1).max((1, 2)) < 3.0
    keep = near & inside
    print(f"{G} states, {keep.sum()} within {args.near} of the target at the branch and in bounds throughout "
          f"({(keep & ~d['kind']).sum()} from C0, {(keep & d['kind']).sum()} from the exploration policy)")
    rot = np.exp(1j * d["psi"][:, :, :-1])
    thr = (d["action"][..., 0] + 1j * d["action"][..., 1]) * rot                       # ground frame, units of f_max
    flat = lambda a: torch.as_tensor(a.reshape((G * C,) + a.shape[2:]), dtype=torch.float32)
    data = {"pos": flat(d["pos"]), "vel": flat(d["vel"]), "psi": flat(d["psi"]), "p": flat(d["p"]),
            "thrust": flat(np.stack([thr.real, thr.imag], -1)), "yaw": flat(d["action"][..., 2]), "f": flat(d["f"])}
    e, t = torch.arange(G * C), torch.full((G * C,), W)
    act = d["action"][:, :, W:]
    r_sim = reward(d["pos"][:, :, W + 1:], act)                                       # (G, C, H)
    horizons = [h for h in (4, 8, 16, 32) if h <= H]

    # what the solver says about thrust and water force: copies against the first one, constant thrust shifts
    d_thr = const["f_max"] * (thr[:, 1:9, W:] - thr[:, :1, W:])
    d_thr = np.stack([d_thr.real, d_thr.imag], -1)                                    # (G, 8, H, 2)
    d_f = d["f"][:, 1:9, W:] - d["f"][:, :1, W:]
    d_v = d["vel"][:, 1:9, W + 1:] - d["vel"][:, :1, W + 1:]
    moved = np.abs(d_thr[:, :, 0]).sum(-1) > 1e-3                                     # a saturated thrust may not change
    k = keep[:, None] & moved
    free = const["step_time"] / const["mass_total"] * np.cumsum(d_thr, 2)             # change of velocity without water
    eff = lambda dv, n: response(dv[k][:, n - 1], free[k][:, n - 1]).real

    print("\nsolver: change of water force over the first step per change of thrust "
          f"(along / across): {response(d_f[k][:, 0], d_thr[k][:, 0]).real:+.3f} / {response(d_f[k][:, 0], d_thr[k][:, 0]).imag:+.3f}")
    print("solver: share of the thrust change that has become velocity after "
          + ", ".join(f"{n} steps {eff(d_v, n):.2f}" for n in horizons))

    rows = {}
    for path in sorted(glob.glob(os.path.join(args.models, "*.model.pt"))):
        meta = json.load(open(path.replace(".model.pt", ".json")))
        m = WorldModel(meta["structure"], not meta["no_pressure"], meta["history"], tuple(meta["hidden"]))
        m.load_state_dict(torch.load(path))
        m.const = const
        m.eval()
        with torch.no_grad():
            pos, vel, _, f = (x.numpy().reshape((G, C, H) + x.shape[2:]) for x in m.rollout(data, e, t, H))
        r_mod = reward(pos, act)
        row = {}
        for h in horizons:
            rho = spearman(r_sim[..., :h].sum(-1), r_mod[..., :h].sum(-1))
            row[f"rho{h}"] = rho[keep].mean()
            row[f"rho{h}_C0"], row[f"rho{h}_ex"] = rho[keep & ~d["kind"]].mean(), rho[keep & d["kind"]].mean()
            row[f"pos{h}"] = np.sqrt(((pos[keep, 0, h - 1] - d["pos"][keep, 0, W + h]) ** 2).sum(-1).mean())
            row[f"eff{h}"] = eff(vel[:, 1:9] - vel[:, :1], h)
        row["along"] = response((f[:, 1:9] - f[:, :1])[k][:, 0], d_thr[k][:, 0]).real
        rows.setdefault(meta["name"], []).append(row)

    mean = lambda name, key: np.mean([r[key] for r in rows[name]])
    print("\n| model | seeds | " + " | ".join(f"rank corr. {h} steps" for h in horizons)
          + " | on C0 / exploration states, 8 steps | position error of the base rollout, "
          + " / ".join(map(str, horizons)) + " | answer to thrust, first step | share become velocity, "
          + " / ".join(map(str, horizons)) + " |")
    print("|" + " --- |" * (6 + len(horizons)))
    for name in rows:
        print(f"| {name} | {len(rows[name])} | " + " | ".join(f"{mean(name, f'rho{h}'):.2f}" for h in horizons)
              + f" | {mean(name, 'rho8_C0'):.2f} / {mean(name, 'rho8_ex'):.2f} | "
              + " / ".join(f"{mean(name, f'pos{h}'):.3f}" for h in horizons)
              + f" | {mean(name, 'along'):+.3f} | " + " / ".join(f"{mean(name, f'eff{h}'):.2f}" for h in horizons) + " |")
    spread = r_sim.sum(-1)[keep].std(-1).mean()
    print(f"\nspread of the solver's scores between the 16 candidates over {H} steps: {spread:.3f} "
          f"(mean score {r_sim.sum(-1)[keep].mean():.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect", action="store_true", help="run the solver and write --file")
    ap.add_argument("--suite", default="ns-L1")
    ap.add_argument("--groups", type=int, default=8, help="flow states per batch (16 copies each)")
    ap.add_argument("--batches", type=int, default=8, help="alternately C0 and the exploration policy")
    ap.add_argument("--warmup", type=int, default=24)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--shift", type=float, default=0.3)
    ap.add_argument("--near", type=float, default=1.0)
    ap.add_argument("--models", default="runs/ns/world_model_offline")
    ap.add_argument("--file", default="runs/ns/world_model_offline/ranking_data.npz")
    args = ap.parse_args()
    collect(args) if args.collect else analyse(args)


if __name__ == "__main__":
    main()
