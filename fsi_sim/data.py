"""Reward-free trajectories for pretraining the prediction model (Stage I).

Behaviour
---------
:class:`ExplorationPolicy` is the reactive controller C0 with gains drawn at
random for every episode, plus smooth random thrust and (in half of the
episodes) random yaw.  One episode in ten has no position feedback at all and
drifts, so that the data also covers a body moving through the water at other
speeds than the stream.  No reward and no privileged signal enters the policy.

Layout of a dataset (``.npz``), ``E`` episodes of ``T`` steps
----------------------------------------------------------
Index ``t`` along the time axis is the instant *before* ``action[t]`` is applied;
index ``T`` is the final state.  Vectors are in the body frame at that instant.

Available on board
    obs       (E, T+1, n_obs)  observation, see ``fsi_sim/vec_env.py``
    action    (E, T, 3)        thrust (after the thrust limit) and yaw command
    f_water   (E, T+1, 2)      force of the water on the body, vortex + drag, which
                               the robot can compute as  mass_total * acceleration - thrust
Privileged (for analysis and for the upper-bound models only)
    p_self    (E, T+1, n_sensors)  part of the pressure caused by the body's own motion, / p_ref
    f_vortex, f_drag  (E, T+1, 2)  the two parts of ``f_water``
    vel       (E, T+1, 2)      velocity over ground
    vel_fluid (E, T+1, 2)      velocity through the water (= vel - stream)
    pos       (E, T+1, 2)      position over ground, ground frame (target at the origin)
    heading   (E, T+1)
    u_inf     (E, 2)           stream velocity, ground frame
    flow_id   (E,)             index into the suite's list of flows
    valid     (E, T+1)         False from the moment the body is out of bounds (or, rarely, the
                               viscous solver blew up in that episode).  In viscous flow
                               the box ends not far beyond, and what the body meets there is
                               not part of the task; training and scores skip those steps.
    [vortex_pos (E, T+1, N, 2), gamma (E, N)]   only with ``vortices=True``
Scalars
    step_time, f_max, p_ref, mass_total, radius, yaw_max, strength, suite
"""
from __future__ import annotations

import numpy as np

from .benchmark import STRENGTH, make_env
from .controllers import DOBController, _action
from .vec_env import clip_disc

DATA_SEED = 100_000        # keeps data episodes apart from the evaluation episodes (seeds 0, 1, ...)


class ExplorationPolicy:
    privileged = False

    def __init__(self, seed=0, p_drift=0.1, p_quiet=0.2, p_yaw=0.5):
        self.rng = np.random.default_rng(seed)
        self.p_drift, self.p_quiet, self.p_yaw = p_drift, p_quiet, p_yaw
        self.base = DOBController()

    def reset(self, env):
        rng, B = self.rng, env.n_envs
        drift = rng.random(B) < self.p_drift
        self.base.kp = np.where(drift, 0.0, np.exp(rng.uniform(np.log(1.0), np.log(16.0), B)))
        self.base.kd = np.where(drift, 0.0, np.exp(rng.uniform(np.log(2.0), np.log(12.0), B)))
        self.base.alpha = np.where(drift, 1.0, rng.choice([0.0, 0.5, 1.0], B))
        self.base.reset(env)
        self.sigma = np.where(rng.random(B) < self.p_quiet, 0.0, rng.uniform(0.0, 0.8, B))
        self.sigma = np.where(drift, rng.uniform(0.2, 0.8, B), self.sigma)
        self.sigma_yaw = np.where(rng.random(B) < self.p_yaw, rng.uniform(0.0, 1.0, B), 0.0)
        tau = rng.uniform(0.5, 4.0, B)                       # correlation time of the random thrust
        self.decay = np.exp(-env.step_time / tau)
        self.noise = np.zeros(B, dtype=complex)
        self.noise_yaw = np.zeros(B)

    def act(self, obs, env=None):
        rng, B = self.rng, obs.shape[0]
        kick = np.sqrt(1.0 - self.decay ** 2)
        self.noise = self.decay * self.noise + kick * self.sigma * (
            rng.standard_normal(B) + 1j * rng.standard_normal(B))
        self.noise_yaw = self.decay * self.noise_yaw + kick * self.sigma_yaw * rng.standard_normal(B)
        thrust = clip_disc(self.base.force(obs) / self.base.f_max + self.noise)
        return _action(thrust, np.clip(self.noise_yaw, -1.0, 1.0))


def _xy(z):
    return np.stack([z.real, z.imag], axis=-1).astype(np.float32)


def collect(suite="train", n_episodes=64, seed=0, strength=STRENGTH, vortices=False, sensing=0,
            **overrides):
    """Roll out :class:`ExplorationPolicy` for ``n_episodes`` synchronised episodes.

    ``sensing = n`` also records what ``n`` evenly spaced surface sensors would read:
    ``p_hi`` (pressure) and ``q_hi`` (tangential flow velocity), each ``(E, T+1, n)``.  The
    trajectories do not depend on it, so sensor layouts can be compared on the same episodes."""
    env = make_env(suite, n_episodes, seed=DATA_SEED + seed, strength=strength, auto_reset=False,
                   **overrides)
    policy = ExplorationPolicy(seed=DATA_SEED + seed)
    obs = env.reset()
    policy.reset(env)
    T = env.max_steps
    keys = ["obs", "f_water", "f_vortex", "f_drag", "p_self", "vel", "vel_fluid", "pos", "heading", "valid"]
    inside = np.ones(n_episodes, dtype=bool)
    if vortices:
        keys.append("vortex_pos")
    if sensing:
        keys += ["p_hi", "q_hi"]
    rec = {k: [] for k in keys}
    actions = []

    def log(obs):
        nonlocal inside
        info = env.privileged()
        inside = inside & (info["distance"] <= env.bound) & ~np.asarray(getattr(env, "dead", False))
        rec["valid"].append(inside.copy())
        rot = np.exp(-1j * env.psi)
        rec["obs"].append(obs)
        rec["f_vortex"].append(_xy(info["F_vortex"] * rot))
        rec["f_drag"].append(_xy(info["F_drag"] * rot))
        rec["f_water"].append(rec["f_vortex"][-1] + rec["f_drag"][-1])
        rec["p_self"].append((info["p_self"] / env.p_ref).astype(np.float32))
        rec["vel"].append(_xy(info["vel_ground"] * rot))
        rec["vel_fluid"].append(_xy(env.sim.U * rot))
        rec["pos"].append(_xy(info["pos_ground"]))
        rec["heading"].append(env.psi.astype(np.float32))
        if vortices:
            rec["vortex_pos"].append(_xy(info["vortex_ground"]))
        if sensing:
            p, q = env.surface_sensors(sensing)
            rec["p_hi"].append(p.astype(np.float32))
            rec["q_hi"].append(q.astype(np.float32))

    log(obs)
    for _ in range(T):
        obs, *_ = env.step(policy.act(obs, env))
        actions.append(env.prev_action.copy())
        log(obs)
    out = {k: np.stack(v, axis=1) for k, v in rec.items()}          # (E, T+1, ...)
    out["action"] = np.stack(actions, axis=1)                        # (E, T, 3)
    out["u_inf"] = _xy(env.u_inf)
    out["flow_id"] = env.flow_id.astype(np.int16)
    if vortices:
        out["gamma"] = env.sim.gamma.astype(np.float32)
    out.update(step_time=env.step_time, f_max=env.f_max, p_ref=env.p_ref, yaw_max=env.yaw_max,
               mass_total=env.sim.p.mass + env.sim.p.added_mass, radius=env.sim.p.a,
               strength=strength, suite=suite)
    return out


def concatenate(chunks):
    """Join the outputs of several :func:`collect` calls along the episode axis."""
    out = {}
    for k, v in chunks[0].items():
        out[k] = np.concatenate([c[k] for c in chunks], axis=0) if np.ndim(v) > 0 else v
    return out
