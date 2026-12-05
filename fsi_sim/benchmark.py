"""Benchmark definition: flow suites for training and the three levels of unseen
flow, plus a common evaluation routine so that every controller is scored on
exactly the same episodes.

Levels
------
``train``  Karman street, the range used for pretraining and RL
``L1``     same family, same parameter range, new random draws
``L2``     same family, parameters outside the training range
``L3``     another flow family (random vortices in a stream; self-propelled pairs)
``calib``  no vortices, streams of several speeds: the "still-water tank" in which the
           robot can learn what its own motion does to its pressure sensors

One episode lasts ``max_steps * dt * n_sub`` = 50 time units; every suite is
sized so that vortices keep arriving for about that long.

Difficulty
----------
``STRENGTH`` multiplies every circulation range below and ``ENV_DEFAULTS`` sets
the thrust limit.  They were chosen with ``scripts/calibrate.py`` (results in
``runs/calibration``): at strength 1.0 the reactive baseline C0 already holds
station to 3 % of a body radius, so nothing could improve on it; at 1.5 it is
swept away in roughly a quarter to a half of the episodes while the privileged
planner C4 never is and uses the thrust limit only 5 % of the time.
"""
from __future__ import annotations

import inspect

import numpy as np

from .flows import FLOWS
from .vec_env import BatchedFSIEnv

KARMAN_TRAIN = dict(gamma=(1.5, 2.5), spacing=(3.5, 4.5))

SUITES = {
    "train": [("karman", KARMAN_TRAIN)],
    "L1": [("karman", KARMAN_TRAIN)],
    "L2": [("karman", dict(gamma=(2.5, 3.25), spacing=(3.5, 4.5))),      # stronger
           ("karman", dict(gamma=(1.5, 2.5), spacing=(2.75, 3.5))),      # tighter
           ("karman", dict(gamma=(1.5, 2.5), spacing=(4.5, 5.5), n_pairs=10))],  # wider
    "L3-gas": [("gas", dict(n=32, box=(-46.0, 6.0, -4.0, 4.0)))],
    "L3-dipoles": [("dipoles", dict(n_dipoles=8, dist=(4.0, 24.0)))],
    "calib": [("calm", dict(u_inf=u)) for u in (0.0, 0.5, 1.0, 1.5)],
    # alternative training flows, for asking what the training distribution does to transfer:
    # random vortices only (the same family as L3-gas, other episodes)
    "train-gas": [("gas", dict(n=32, box=(-46.0, 6.0, -4.0, 4.0)))],
    # random vortices in streams of several speeds, still water included
    "train-gas-speeds": [("gas", dict(n=32, box=(-46.0, 6.0, -4.0, 4.0), u_inf=u))
                         for u in (0.0, 0.5, 1.0, 1.5)],
}
# the training street and the multi-speed random vortices in equal shares (a flow is drawn
# uniformly from the list, so the street is listed four times): the flows of the "diverse"
# pretraining set, here for training the policy itself
# the family of L3-dipoles with other episodes: not for pretraining, but for measuring how well
# vortex pairs can be predicted at all by a model that has seen them
SUITES["train-dipoles"] = SUITES["L3-dipoles"]
SUITES["train-mix"] = SUITES["train"] * 4 + SUITES["train-gas-speeds"]
# every family at once, a third of the episodes each: street, random vortices, vortex pairs
SUITES["train-all"] = SUITES["train-mix"] + SUITES["train-dipoles"] * 4

# ---------------------------------------------------------------------------------------------
# The same levels in viscous flow (``fsi_sim/ns_env.py``).  The families now differ in how the
# vortices are made, not only in where they are put: shed by an obstacle, or pushed by jets.
NS_SUITES = {
    "ns-train": [("wake", {})],
    "ns-L1": [("wake", {})],
    "ns-L2": [("wake", dict(radius=(0.8, 1.0))),                          # larger obstacle
              ("wake", dict(radius=(0.25, 0.35)))],                       # smaller obstacle
    "ns-L3-gusts": [("gusts", {})],
    "ns-L3-flap": [("flap", {})],
    "ns-L3-pairs": [("pairs", {})],
    "ns-calib": [("calm", dict(u_inf=u)) for u in (0.0, 0.5, 0.9)],
    "ns-train-gusts": [("gusts", dict(u_inf=u)) for u in (0.5, 0.7, 0.9)],
    "ns-train-flap": [("flap", {})],
    "ns-train-pairs": [("pairs", {})],
}
NS_SUITES["ns-train-diverse"] = NS_SUITES["ns-train"] * 3 + NS_SUITES["ns-train-gusts"]
NS_SUITES["ns-train-all"] = (NS_SUITES["ns-train-diverse"] + NS_SUITES["ns-train-flap"] * 3
                             + NS_SUITES["ns-train-pairs"] * 3)
# Difficulty, from ``scripts/calibrate_ns.py`` (results in ``runs/ns``).  With the thrust limit
# of the point-vortex benchmark (1.5) the reactive baseline C0 holds station to 0.02 in every
# viscous flow and nothing could improve on it.  At 1.1 the mean drag in a stream (about 0.9)
# leaves little to spare: the best C0 errs by 0.15 in the wake, a planner that is told the
# coming force by 0.06.  Still water has no mean drag and stays easy for every controller.
NS_ENV_DEFAULTS = dict(max_steps=200, f_max=1.1)
NS_BANK_SIZE = {"train": (128, 4), "test": (64, 4)}       # (draws of the flow settings, snapshots of each)
BANK_DIR = "data/ns_bank"
_banks = {}


def ns_bank(suite, directory=None):
    """The snapshots the episodes of a viscous-flow suite start from (built once by
    ``scripts/make_ns_bank.py``, then read from disk and kept in memory)."""
    import os
    from .ns_env import load_bank
    path = os.path.join(directory or BANK_DIR, suite + ".pt")
    if path not in _banks:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing: run  scripts/make_ns_bank.py --suites {suite}")
        _banks[path] = load_bank(path)
    return _banks[path]


# seeds are disjoint between suites so that L1 never repeats a training episode
SUITE_SEED = {"train": 0, "L1": 1_000_000, "L2": 2_000_000, "L3-gas": 3_000_000,
              "L3-dipoles": 4_000_000, "calib": 5_000_000, "train-gas": 6_000_000,
              "train-gas-speeds": 7_000_000, "train-mix": 8_000_000, "train-dipoles": 9_000_000,
              "train-all": 10_000_000}
SUITE_SEED.update({name: 20_000_000 + 1_000_000 * i for i, name in enumerate(NS_SUITES)})

STRENGTH = 1.5
ENV_DEFAULTS = dict(task="station", dt=0.05, n_sub=5, max_steps=200, f_max=1.5)


def scaled(flows, strength=STRENGTH):
    """Multiply every circulation range in a suite by ``strength``."""
    out = []
    for name, kw in flows:
        kw = dict(kw)
        if name != "calm":
            g = kw.get("gamma", inspect.signature(FLOWS[name]).parameters["gamma"].default)
            kw["gamma"] = (g[0] * strength, g[1] * strength)
        out.append((name, kw))
    return out


def make_env(suite, n_envs, seed=0, strength=STRENGTH, **overrides):
    if suite in NS_SUITES:
        from .ns_env import NSFSIEnv
        bank = overrides.pop("bank", None) or ns_bank(suite)
        flows = overrides.pop("flows", None) or NS_SUITES[suite]        # other settings on the same snapshots
        return NSFSIEnv(n_envs, flows, bank=bank, seed=SUITE_SEED[suite] + seed,
                        **{**NS_ENV_DEFAULTS, **overrides})
    kwargs = {**ENV_DEFAULTS, **overrides}
    return BatchedFSIEnv(n_envs, flows=scaled(SUITES[suite], strength),
                         seed=SUITE_SEED[suite] + seed, **kwargs)


def evaluate(controller, suite="L1", n_episodes=32, seed=0, strength=STRENGTH, lost_radius=3.0,
             return_traces=False, **overrides):
    """Run ``n_episodes`` synchronised episodes and return per-episode metrics.

    The episodes are fixed by ``(suite, seed, strength)`` and the flow settings,
    not by the controller, so different controllers face identical flows.

    Metrics (one value per episode)
        rms       root-mean-square distance from the target
        peak      largest distance from the target
        outside   fraction of time further than one body radius from the target
        effort    mean thrust magnitude, in units of the thrust limit
        saturated fraction of time at the thrust limit
        lost      1 if the body ever got further than ``lost_radius`` from the target
    """
    env = make_env(suite, n_episodes, seed=seed, strength=strength, auto_reset=False, **overrides)
    obs = env.reset()
    controller.reset(env)
    T = env.max_steps
    dist = np.empty((T, n_episodes))
    thrust = np.empty((T, n_episodes))
    f_water = np.empty((T, n_episodes), dtype=complex)
    for k in range(T):
        obs, _, _, _, info = env.step(controller.act(obs, env))
        dist[k] = info["distance"]
        thrust[k] = np.abs(info["F_thrust"]) / env.f_max
        f_water[k] = info["F_vortex"] + info["F_drag"]
    radius = env.sim.p.a
    metrics = {
        "rms": np.sqrt((dist ** 2).mean(0)),
        "peak": dist.max(0),
        "outside": (dist > radius).mean(0),
        "effort": thrust.mean(0),
        "saturated": (thrust > 0.999).mean(0),
        "lost": (dist.max(0) > lost_radius).astype(float),
    }
    dead = getattr(env, "dead", None)
    if dead is not None and dead.any():
        # viscous flow: the solver blew up in these episodes (rare); they are left out
        metrics = {k: v[~dead] for k, v in metrics.items()}
    if return_traces:
        metrics["traces"] = {"dist": dist, "thrust": thrust, "f_water": f_water}     # every episode
    return metrics


def summarise(metrics):
    """Mean and standard error over episodes of every metric."""
    out = {}
    for k, v in metrics.items():
        if k == "traces":
            continue
        out[k] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0)
    return out
