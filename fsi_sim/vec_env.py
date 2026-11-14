"""Batched environment: ``B`` sensorised cylinders stepped together in NumPy.

This is the single implementation of the task (frames, observation, reward,
termination).  :class:`fsi_sim.env.CylinderFSIEnv` is a thin Gymnasium wrapper
around a batch of one.

Frames
------
The physics runs in the fluid frame (fluid at rest at infinity).  The task is
posed in the ground frame, which moves at ``-u_inf`` relative to the fluid:
``x_ground = x_fluid + u_inf * t``.  Observations are in the body frame, which
is the ground frame rotated by the heading ``psi``.

Observation, shape ``(B, n_obs)``, float32
    pressure at ``n_sensors`` surface points, in units of ``p_ref``
    body acceleration in the body frame (2)        -- what an IMU measures
    vector to the target in the body frame (2)
    previous action (3)
    [optional] velocity over ground in the body frame (2)

Action, shape ``(B, 3)``, float32 in [-1, 1]
    surge and sway thrust in units of ``f_max`` (the thrust vector is limited to
    magnitude ``f_max``, whatever its direction), yaw rate in units of ``yaw_max``

``info`` carries privileged quantities (vortex positions, force decomposition,
self-induced part of the pressure) for training targets and evaluation only.
"""
from __future__ import annotations

import numpy as np

from .core import BodyParams, CylinderVortexSim
from .flows import FLOWS


def clip_disc(a_xy):
    """Scale complex vectors of magnitude above 1 back onto the unit circle."""
    return a_xy / np.maximum(1.0, np.abs(a_xy))


def _flow_specs(flows):
    """Normalise ``"karman"`` / ``("karman", {...})`` / a list of those."""
    if isinstance(flows, str) or (isinstance(flows, tuple) and len(flows) == 2
                                  and isinstance(flows[1], dict)):
        flows = [flows]
    specs = []
    for f in flows:
        name, kwargs = (f, {}) if isinstance(f, str) else f
        if name not in FLOWS:
            raise ValueError(f"unknown flow {name!r}; choose from {sorted(FLOWS)}")
        specs.append((name, dict(kwargs or {})))
    return specs


class BatchedFSIEnv:
    render_mode = None          # drawing is done through the single-environment wrapper

    def __init__(self, n_envs=1, flows="karman", task="station", n_sensors=8, dt=0.05, n_sub=5,
                 max_steps=200, f_max=1.5, yaw_max=1.0, p_ref=0.5, p_clip=20.0,
                 target_dist=(5.0, 8.0), success_radius=0.5, bound=14.0, fail_penalty=0.0,
                 differential_pressure=False, obs_ground_velocity=False,
                 noise_p=0.0, noise_acc=0.0, random_heading=True,
                 body=None, seed=None, auto_reset=True):
        if task not in ("station", "navigate"):
            raise ValueError("task must be 'station' or 'navigate'")
        self.n_envs, self.task = n_envs, task
        self.flow_specs = _flow_specs(flows)
        self.sim = CylinderVortexSim(body or BodyParams())
        self.n_sensors, self.dt, self.n_sub, self.max_steps = n_sensors, dt, n_sub, max_steps
        self.f_max, self.yaw_max, self.p_ref, self.p_clip = f_max, yaw_max, p_ref, p_clip
        self.target_dist, self.success_radius, self.bound = target_dist, success_radius, bound
        self.fail_penalty = fail_penalty
        self.differential_pressure = differential_pressure
        self.obs_ground_velocity = obs_ground_velocity
        self.noise_p, self.noise_acc = noise_p, noise_acc
        self.random_heading, self.auto_reset = random_heading, auto_reset
        self.sensor_angles = np.linspace(0.0, 2 * np.pi, n_sensors, endpoint=False)
        self.n_obs = n_sensors + 2 + 2 + 3 + (2 if obs_ground_velocity else 0)
        self.n_act = 3
        self.rng = np.random.default_rng(seed)
        # every flow is padded to the same number of vortex slots
        probe = np.random.default_rng(0)
        self.n_vortices = max(FLOWS[n](probe, B=1, **kw)[0].shape[1] for n, kw in self.flow_specs)
        self._started = False

    # ---------------------------------------------------------------- helpers
    @property
    def step_time(self) -> float:
        """Duration of one control step."""
        return self.dt * self.n_sub

    @property
    def pos_ground(self):
        return self.sim.c + self.u_inf * self.t

    @property
    def vel_ground(self):
        return self.sim.U + self.u_inf

    @property
    def distance(self):
        return np.abs(self.target - self.pos_ground)

    def sensor_pressure(self):
        """Noise-free pressure at the sensors, shape ``(B, n_sensors)``."""
        return self.sim.surface_pressure(self.sensor_angles[None, :] + self.psi[:, None])

    def surface_sensors(self, n):
        """Readings at ``n`` evenly spaced points fixed to the body (the first one on the
        heading): pressure in units of ``p_ref``, clipped like the observation, and the
        tangential velocity of the water along the surface.  With ``n = n_sensors`` the
        pressures are those of the observation (before noise and mean removal)."""
        ang = np.linspace(0.0, 2 * np.pi, n, endpoint=False)[None, :] + self.psi[:, None]
        p = np.clip(self.sim.surface_pressure(ang) / self.p_ref, -self.p_clip, self.p_clip)
        return p, self.sim.surface_slip(ang)

    def _obs(self):
        p = self.sensor_pressure() / self.p_ref
        acc = self.sim.Udot * np.exp(-1j * self.psi)
        if self.noise_p > 0:
            p = p + self.noise_p / self.p_ref * self.rng.standard_normal(p.shape)
        if self.noise_acc > 0:
            acc = acc + self.noise_acc * (self.rng.standard_normal(acc.shape)
                                          + 1j * self.rng.standard_normal(acc.shape))
        if self.differential_pressure:
            p = p - p.mean(-1, keepdims=True)
        p = np.clip(p, -self.p_clip, self.p_clip)
        rot = np.exp(-1j * self.psi)
        tgt = (self.target - self.pos_ground) * rot
        parts = [p, acc.real[:, None], acc.imag[:, None], tgt.real[:, None], tgt.imag[:, None],
                 self.prev_action]
        if self.obs_ground_velocity:
            v = self.vel_ground * rot
            parts += [v.real[:, None], v.imag[:, None]]
        return np.concatenate(parts, axis=1).astype(np.float32)

    def privileged(self):
        """Quantities a real robot could not measure; all arrays have leading dim ``B``."""
        s = self.sim
        return {
            "t": self.t.copy(),
            "pos_ground": self.pos_ground,
            "vel_ground": self.vel_ground,
            "heading": self.psi.copy(),
            "target": self.target.copy(),
            "u_inf": self.u_inf.copy(),
            "flow_id": self.flow_id.copy(),
            "vortex_ground": s.z + (self.u_inf * self.t)[:, None],
            "gamma": s.gamma.copy(),
            "F_thrust": s.F_ext.copy(),
            "F_hydro": s.F_hydro,
            "F_added_mass": s.F_added_mass,
            "F_vortex": s.F_vortex.copy(),
            "F_drag": s.F_drag.copy(),
            "p_sensors": self.sensor_pressure(),
            "p_self": s.self_pressure(self.sensor_angles[None, :] + self.psi[:, None]),
            "distance": self.distance,
        }

    # ------------------------------------------------------------------ reset
    def _draw(self, k):
        """Initial conditions for ``k`` fresh episodes."""
        N = self.n_vortices
        z = np.empty((k, N), dtype=complex)
        gamma = np.empty((k, N))
        u_inf = np.empty(k, dtype=complex)
        flow_id = self.rng.integers(len(self.flow_specs), size=k)
        for i, (name, kwargs) in enumerate(self.flow_specs):
            m = np.flatnonzero(flow_id == i)
            if m.size:
                z[m], gamma[m], u_inf[m] = FLOWS[name](self.rng, B=m.size, n_max=N, **kwargs)
        if self.random_heading:
            psi = self.rng.uniform(-np.pi, np.pi, k)
        else:
            psi = np.zeros(k)
        if self.task == "station":
            target = np.zeros(k, dtype=complex)
        else:
            target = (self.rng.uniform(*self.target_dist, k)
                      * np.exp(1j * self.rng.uniform(-np.pi, np.pi, k)))
        return z, gamma, u_inf, flow_id, psi, target

    def reset(self, seed=None):
        """Restart every environment and return the observations."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        B = self.n_envs
        z, gamma, self.u_inf, self.flow_id, self.psi, self.target = self._draw(B)
        # start at rest over the ground: velocity -u_inf in the fluid frame
        self.sim.reset(np.zeros(B), -self.u_inf, z, gamma)
        self.t = np.zeros(B)
        self.steps = np.zeros(B, dtype=int)
        self.prev_action = np.zeros((B, 3), dtype=np.float32)
        self._started = True
        return self._obs()

    def reset_envs(self, idx):
        """Restart only the environments ``idx`` (integer indices)."""
        idx = np.atleast_1d(idx)
        z, gamma, u_inf, flow_id, psi, target = self._draw(idx.size)
        self.u_inf[idx], self.flow_id[idx], self.psi[idx], self.target[idx] = (
            u_inf, flow_id, psi, target)
        self.sim.set_rows(idx, 0.0, -u_inf, z, gamma)
        self.t[idx] = 0.0
        self.steps[idx] = 0
        self.prev_action[idx] = 0.0

    # ------------------------------------------------------------------- step
    def step(self, actions):
        """Returns ``obs, reward, terminated, truncated, info``.

        ``info`` holds the privileged quantities of the state reached by this
        step (before any automatic restart).  With ``auto_reset`` the rows of
        ``obs`` whose episode ended already belong to the next episode, and
        ``info["final_obs"]`` holds the last observation of the ended one."""
        if not self._started:
            raise RuntimeError("call reset() before step()")
        actions = np.clip(np.asarray(actions, dtype=np.float32).reshape(self.n_envs, 3), -1.0, 1.0)
        d_prev = self.distance
        # thrust is fixed in the ground frame over the step, set by the heading at its start
        a_xy = clip_disc(actions[:, 0] + 1j * actions[:, 1])
        self.sim.step(self.f_max * a_xy * np.exp(1j * self.psi), self.dt, self.n_sub)
        self.t = self.t + self.step_time
        self.psi = np.angle(np.exp(1j * (self.psi + self.yaw_max * actions[:, 2] * self.step_time)))
        self.prev_action = np.stack([a_xy.real, a_xy.imag, actions[:, 2]], axis=1).astype(np.float32)
        self.steps = self.steps + 1

        d = self.distance
        effort = 0.01 * (np.abs(a_xy) ** 2 + actions[:, 2] ** 2)
        terminated = np.zeros(self.n_envs, dtype=bool)
        if self.task == "station":
            reward = -d - effort
        else:
            reward = (d_prev - d) - effort
            terminated = d < self.success_radius
            reward = reward + 10.0 * terminated
        out = d > self.bound
        if self.fail_penalty:
            # leaving the bound is a failure: the episode truly ends there, at a one-off cost
            terminated = terminated | out
            reward = reward - self.fail_penalty * out
            truncated = (self.steps >= self.max_steps) & ~terminated
        else:
            # default: leaving the bound only cuts the episode short, like running out of time
            truncated = (self.steps >= self.max_steps) | out
        info = self.privileged()
        info["is_success"] = d < self.success_radius
        info["out_of_bounds"] = out
        obs = self._obs()
        done = terminated | truncated
        if self.auto_reset and done.any():
            info["final_obs"] = obs.copy()
            self.reset_envs(np.flatnonzero(done))
            obs = self._obs()
        return obs, reward.astype(np.float32), terminated, truncated, info
