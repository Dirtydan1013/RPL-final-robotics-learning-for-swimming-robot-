"""Offline check of a control-oriented world model for the viscous simulator (no solver needed).

Question: from what the robot can feel, can the motion of the body and its pressure readings be
predicted a few dozen control steps ahead, on the actions that will be taken?  That is what a
differentiable world model in the manner of SuperMimic / FSI-WM would have to do before a policy
can be trained through it.  This script only fits such a model on the existing exploration data
(``data/ns``) and measures open-loop prediction error; it trains no policy.

The model predicts the body (position, velocity; the heading follows from the yaw command) and
the 8 surface pressures, and treats the water as a hidden cause.  Two forms:

    force     the network predicts the water force over the next step and the change of the
              pressures; velocity and position follow from the known point-mass update
              (exact for the velocity, trapezoid for the position)
    generic   the network predicts the change of position, velocity and pressures directly

Inputs are the current state and action, and optionally the last ``--history`` states and actions.
``--no-pressure`` removes the pressures from input and output.  The fit is on ``--k``-step
autoregressive windows (the model consumes its own predictions), as in the two papers.

    python scripts/offline_world_model.py --name full --seed 0
    python scripts/offline_world_model.py --summarise
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from torch import nn

LEVELS = ["ns-L1", "ns-L2", "ns-L3-gusts", "ns-L3-flap", "ns-L3-pairs"]
HORIZONS = [1, 2, 4, 8, 12, 16, 24, 32]
NEAR = 0.5                       # "near the target": where a station-keeping policy spends its time


def load(path, device="cpu"):
    """One dataset in the ground frame.  Index t is the instant before action[t]."""
    d = np.load(path)
    c = lambda a: a[..., 0].astype(np.float64) + 1j * a[..., 1].astype(np.float64)
    psi = d["heading"].astype(np.float64)
    rot = np.exp(1j * psi)
    xy = lambda z: np.stack([z.real, z.imag], -1)
    vel, fw = c(d["vel"]) * rot, c(d["f_water"]) * rot
    thrust = c(d["action"][..., :2]) * rot[:, :-1]                    # in units of f_max
    out = {"pos": d["pos"].astype(np.float64), "vel": xy(vel), "psi": psi, "p": d["obs"][..., :8].astype(np.float64),
           "thrust": xy(thrust), "yaw": d["action"][..., 2].astype(np.float64),
           "f": xy(fw)[:, 1:]}                                        # f[t]: mean water force over step t
    out = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in out.items()}
    out["valid"] = torch.as_tensor(d["valid"], device=device)
    out["const"] = {k: float(d[k]) for k in ("step_time", "f_max", "mass_total", "yaw_max")}
    return out


def starts(data, before, after, stride=1, near=None):
    """(episode, t) pairs whose window [t - before, t + after] lies inside the episode and is valid."""
    v = data["valid"].float()
    E, T1 = v.shape
    c = torch.cat([torch.zeros(E, 1), v.cumsum(1)], 1)
    t = torch.arange(before, T1 - after, stride)
    ok = (c[:, t + after + 1] - c[:, t - before]) == before + after + 1
    if near is not None:
        ok &= data["pos"][:, t].norm(dim=-1) < near
    e, i = ok.nonzero(as_tuple=True)
    return e, t[i]


class WorldModel(nn.Module):
    def __init__(self, structure="force", pressure=True, history=8, hidden=(512, 512, 512)):
        super().__init__()
        self.structure, self.pressure, self.history = structure, pressure, history
        self.n_entry = 2 + 2 + 2 + (8 if pressure else 0) + 3          # pos, vel, sin/cos heading, [p], thrust, yaw
        self.n_out = (2 if structure == "force" else 4) + (8 if pressure else 0)
        layers, n = [], self.n_entry * (history + 1)
        for h in hidden:
            layers += [nn.Linear(n, h), nn.SiLU()]
            n = h
        self.net = nn.Sequential(*layers, nn.Linear(n, self.n_out))
        for name, size in (("mu", self.n_entry), ("sd", self.n_entry), ("out_sd", self.n_out), ("sig", 4 + 8)):
            self.register_buffer(name, torch.ones(size) if name != "mu" else torch.zeros(size))
        self.const = {}

    def entry(self, pos, vel, psi, p, thrust, yaw):
        parts = [pos, vel, torch.sin(psi)[..., None], torch.cos(psi)[..., None]]
        if self.pressure:
            parts.append(p)
        return (torch.cat(parts + [thrust, yaw[..., None]], -1) - self.mu) / self.sd

    def fit_statistics(self, data, e, t):
        """Input statistics, the scale of the one-step outputs, and the scale of each state component."""
        c, P = data["const"], self.pressure
        x = self.entry(data["pos"][e, t], data["vel"][e, t], data["psi"][e, t], data["p"][e, t],
                       data["thrust"][e, t], data["yaw"][e, t])
        self.mu, self.sd = x.mean(0), x.std(0).clamp_min(1e-6)
        dp = (data["p"][e, t + 1] - data["p"][e, t]).std(0)
        if self.structure == "force":
            head = data["f"][e, t].std(0)
        else:
            head = torch.cat([(data["pos"][e, t + 1] - data["pos"][e, t]).std(0),
                              (data["vel"][e, t + 1] - data["vel"][e, t]).std(0)])
        self.out_sd = torch.cat([head, dp]) if P else head
        self.sig = torch.cat([data["pos"][e, t].std(0), data["vel"][e, t].std(0), data["p"][e, t].std(0)])
        self.const = dict(c)

    def step(self, hist, pos, vel, psi, p, thrust, yaw):
        """One control step.  ``hist``: (B, history, n_entry) of earlier entries.  Returns the next
        state, the entry of this step (to append to the history) and the predicted water force."""
        c = self.const
        cur = self.entry(pos, vel, psi, p, thrust, yaw)
        x = torch.cat([hist.flatten(1), cur], -1) if self.history else cur
        out = self.net(x) * self.out_sd
        if self.structure == "force":
            f = out[:, :2]
            vel2 = vel + c["step_time"] * (c["f_max"] * thrust + f) / c["mass_total"]
            pos2 = pos + 0.5 * c["step_time"] * (vel + vel2)
            rest = out[:, 2:]
        else:
            pos2, vel2 = pos + out[:, :2], vel + out[:, 2:4]
            f = (vel2 - vel) * c["mass_total"] / c["step_time"] - c["f_max"] * thrust
            rest = out[:, 4:]
        p2 = p + rest if self.pressure else p                          # without pressures: keep the last real one
        psi2 = psi + c["yaw_max"] * yaw * c["step_time"]               # not wrapped: only sin and cos are read
        return pos2, vel2, psi2, p2, cur, f

    def rollout(self, data, e, t, steps):
        """Open loop on the logged actions from the real state at ``t`` (and the real history before it)."""
        L = self.history
        hist = torch.stack([self.entry(data["pos"][e, t - j], data["vel"][e, t - j], data["psi"][e, t - j],
                                       data["p"][e, t - j], data["thrust"][e, t - j], data["yaw"][e, t - j])
                            for j in range(L, 0, -1)], 1) if L else None
        pos, vel, psi, p = data["pos"][e, t], data["vel"][e, t], data["psi"][e, t], data["p"][e, t]
        P, V, Pr, F = [], [], [], []
        for j in range(steps):
            pos, vel, psi, p, cur, f = self.step(hist, pos, vel, psi, p, data["thrust"][e, t + j], data["yaw"][e, t + j])
            if L:
                hist = torch.cat([hist[:, 1:], cur[:, None]], 1)
            P.append(pos), V.append(vel), Pr.append(p), F.append(f)
        return torch.stack(P, 1), torch.stack(V, 1), torch.stack(Pr, 1), torch.stack(F, 1)

    def loss(self, data, e, t, k):
        pos, vel, p, _ = self.rollout(data, e, t, k)
        j = t[:, None] + 1 + torch.arange(k)
        ee = e[:, None]
        terms = [(((pos - data["pos"][ee, j]) / self.sig[:2]) ** 2).mean(),
                 (((vel - data["vel"][ee, j]) / self.sig[2:4]) ** 2).mean()]
        if self.pressure:
            terms.append((((p - data["p"][ee, j]) / self.sig[4:]) ** 2).mean())
        return sum(terms)


class Baseline:
    """No learning: the point mass with a guess for the water force, on the logged thrust."""
    history = 1

    def __init__(self, kind, const):
        self.kind, self.const = kind, const

    def rollout(self, data, e, t, steps):
        c = self.const
        pos, vel, p = data["pos"][e, t], data["vel"][e, t], data["p"][e, t]
        f_last = data["f"][e, t - 1]                                   # the force felt over the step just finished
        P, V, Pr, F = [], [], [], []
        for j in range(steps):
            if self.kind == "constant velocity":
                f = -c["f_max"] * data["thrust"][e, t + j]
            else:
                f = {"force stays the same": f_last, "true force": data["f"][e, t + j]}[self.kind]
            vel2 = vel + c["step_time"] * (c["f_max"] * data["thrust"][e, t + j] + f) / c["mass_total"]
            pos, vel = pos + 0.5 * c["step_time"] * (vel + vel2), vel2
            P.append(pos), V.append(vel), Pr.append(p), F.append(f)
        return torch.stack(P, 1), torch.stack(V, 1), torch.stack(Pr, 1), torch.stack(F, 1)


@torch.no_grad()
def score(model, data, steps=32, stride=8, near=None, batch=8192):
    """Root-mean-square open-loop error at each horizon, over all valid starts of a dataset."""
    e, t = starts(data, max(model.history, 1), steps, stride, near)
    if len(e) == 0:
        return None
    acc = {k: torch.zeros(steps, dtype=torch.float64) for k in ("pos", "vel", "p", "f", "moved", "f_ref", "p_ref")}
    for i in range(0, len(e), batch):
        ee, tt = e[i:i + batch], t[i:i + batch]
        pos, vel, p, f = model.rollout(data, ee, tt, steps)
        j = tt[:, None] + 1 + torch.arange(steps)
        E = ee[:, None]
        acc["pos"] += ((pos - data["pos"][E, j]) ** 2).sum(-1).sum(0).double()
        acc["vel"] += ((vel - data["vel"][E, j]) ** 2).sum(-1).sum(0).double()
        acc["p"] += ((p - data["p"][E, j]) ** 2).mean(-1).sum(0).double()
        acc["f"] += ((f - data["f"][E, j - 1]) ** 2).sum(-1).sum(0).double()
        acc["moved"] += ((data["pos"][E, j] - data["pos"][ee, tt][:, None]) ** 2).sum(-1).sum(0).double()
        acc["f_ref"] += (data["f"][E, j - 1] ** 2).sum(-1).sum(0).double()
        acc["p_ref"] += ((data["p"][E, j] - data["p"][E, j].mean(-1, keepdim=True)) ** 2).mean(-1).sum(0).double()
    n = len(e)
    r = {k: (v / n).sqrt() for k, v in acc.items()}
    pick = [h - 1 for h in HORIZONS if h <= steps]
    return {"n": n, "horizons": [h for h in HORIZONS if h <= steps],
            "pos": r["pos"][pick].tolist(), "vel": r["vel"][pick].tolist(),
            "moved": r["moved"][pick].tolist(),                        # how far the body really went by then
            "p_rel": (r["p"] / r["p_ref"])[pick].tolist(),             # pressure error / spread between the sensors
            "f_rel": (r["f"] / r["f_ref"])[pick].tolist()}             # error of the force at that step / its size


def thrust_response(model, data, n=4096):
    """How the predicted water force over one step answers the thrust of that step: mean of
    d f / d (f_max * thrust).  The body's velocity then changes by step_time / mass * (1 + this)."""
    e, t = starts(data, max(model.history, 1), 1, 7, NEAR)
    e, t = e[:n], t[:n]
    thrust = data["thrust"][e, t].clone().requires_grad_(True)
    L = model.history
    hist = torch.stack([model.entry(data["pos"][e, t - j], data["vel"][e, t - j], data["psi"][e, t - j], data["p"][e, t - j],
                                    data["thrust"][e, t - j], data["yaw"][e, t - j]) for j in range(L, 0, -1)], 1) if L else None
    f = model.step(hist, data["pos"][e, t], data["vel"][e, t], data["psi"][e, t], data["p"][e, t], thrust, data["yaw"][e, t])[-1]
    J = torch.stack([torch.autograd.grad(f[:, i].sum(), thrust, retain_graph=True)[0] for i in range(2)], 1)
    J = J / model.const["f_max"]                                       # (n, 2, 2)
    return {"along": float((J[:, 0, 0] + J[:, 1, 1]).mean() / 2), "across": float((J[:, 0, 1] - J[:, 1, 0]).mean() / 2),
            "along_sd": float(((J[:, 0, 0] + J[:, 1, 1]) / 2).std())}


def summarise(out):
    runs = {}
    for f in sorted(glob.glob(os.path.join(out, "*.json"))):
        r = json.load(open(f))
        runs.setdefault(r["name"], []).append(r)
    for which in ("near", "all"):
        for quantity, title in (("pos", "position error"), ("f_rel", "relative force error"), ("p_rel", "relative pressure error")):
            print(f"\n{title}, starts {'near the target' if which == 'near' else 'anywhere'}: mean over seeds at 4 / 8 / 16 / 32 steps")
            print("| model | seeds | " + " | ".join(LEVELS) + " |\n|" + " --- |" * (2 + len(LEVELS)))
            for name, rs in runs.items():
                cells = []
                for lv in LEVELS:
                    s = [r["scores"][lv][which] for r in rs if r["scores"].get(lv, {}).get(which)]
                    if not s:
                        cells.append("-")
                        continue
                    idx = [s[0]["horizons"].index(h) for h in (4, 8, 16, 32)]
                    cells.append(" / ".join(f"{np.mean([x[quantity][i] for x in s]):.3f}" for i in idx))
                print(f"| {name} | {len(rs)} | " + " | ".join(cells) + " |")
        s = [r["scores"]["ns-L1"][which] for rs in runs.values() for r in rs][:1]
        if s:
            print("distance really travelled on ns-L1 by 4 / 8 / 16 / 32 steps: "
                  + " / ".join(f"{s[0]['moved'][s[0]['horizons'].index(h)]:.3f}" for h in (4, 8, 16, 32)))
    print("\nanswer of the predicted water force to the thrust of the same step (0: none, -1: cancels it):")
    for name, rs in runs.items():
        t = [r["thrust_response"] for r in rs if r.get("thrust_response")]
        if t:
            print(f"  {name}: along {np.mean([x['along'] for x in t]):+.3f} (spread over states {np.mean([x['along_sd'] for x in t]):.3f}), "
                  f"across {np.mean([x['across'] for x in t]):+.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", nargs="+", default=["ns-train"], help="datasets in --data to fit on")
    ap.add_argument("--structure", choices=["force", "generic"], default="force")
    ap.add_argument("--no-pressure", action="store_true")
    ap.add_argument("--history", type=int, default=8)
    ap.add_argument("--k", type=int, default=8, help="length of the autoregressive training windows")
    ap.add_argument("--updates", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 512, 512])
    ap.add_argument("--baseline", choices=["force stays the same", "true force", "constant velocity"], default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--data", default="data/ns")
    ap.add_argument("--out", default="runs/ns/world_model_offline")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    if args.summarise:
        return summarise(args.out)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    result = {k: v for k, v in vars(args).items() if k != "summarise"}
    t0 = time.time()

    if args.baseline:
        model = Baseline(args.baseline, load(os.path.join(args.data, "ns-L1.npz"))["const"])
    else:
        parts = [load(os.path.join(args.data, n + ".npz")) for n in args.train]
        train = {k: torch.cat([p[k] for p in parts]) for k in parts[0] if k != "const"}
        train["const"] = parts[0]["const"]
        model = WorldModel(args.structure, not args.no_pressure, args.history, tuple(args.hidden))
        e, t = starts(train, args.history, args.k)
        model.fit_statistics(train, e, t)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.updates, pct_start=0.05)
        gen = torch.Generator().manual_seed(args.seed)
        curve = []
        for u in range(args.updates):
            i = torch.randint(len(e), (args.batch,), generator=gen)
            loss = model.loss(train, e[i], t[i], args.k)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
            if u % 500 == 0 or u == args.updates - 1:
                curve.append([u, loss.item(), round(time.time() - t0)])
                print(f"{u:6d}  loss {loss.item():.5f}  {time.time() - t0:6.0f} s", flush=True)
        result.update(curve=curve, windows=len(e), train_seconds=round(time.time() - t0))
        model.eval()
        sub = {k: (v[:512] if k != "const" else v) for k, v in train.items()}
        result["train_scores"] = {"all": score(model, sub), "near": score(model, sub, near=NEAR)}

    result["scores"] = {}
    for lv in LEVELS:
        data = load(os.path.join(args.data, lv + ".npz"))
        result["scores"][lv] = {"all": score(model, data), "near": score(model, data, near=NEAR)}
        s = result["scores"][lv]["near"]
        print(lv, "near: pos", " ".join(f"{x:.3f}" for x in s["pos"]), "| f_rel", " ".join(f"{x:.2f}" for x in s["f_rel"]), flush=True)
    if not args.baseline:
        result["thrust_response"] = thrust_response(model, load(os.path.join(args.data, "ns-L1.npz")))
        print("thrust response", result["thrust_response"])
        torch.save(model.state_dict(), os.path.join(args.out, f"{args.name}_s{args.seed}.model.pt"))
    with open(os.path.join(args.out, f"{args.name}_s{args.seed}.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
