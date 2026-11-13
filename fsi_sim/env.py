"""Gymnasium environment for a single sensorised cylinder.

A thin wrapper around :class:`fsi_sim.vec_env.BatchedFSIEnv` with a batch of
one; see that module for the frames, the observation and the action.  Use this
class for rendering and for libraries that expect one ``gym.Env``; use the
batched class directly for data generation and training.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .vec_env import BatchedFSIEnv


class CylinderFSIEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, flow="karman", task="station", flow_kwargs=None, render_mode=None,
                 view=None, **kwargs):
        self.flow, self.task = flow, task
        self.core = BatchedFSIEnv(1, flows=(flow, dict(flow_kwargs or {})), task=task,
                                  auto_reset=False, **kwargs)
        self.render_mode, self.view = render_mode, view
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.core.n_obs,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self._renderer = None

    # ------------------------------------------------- scalar views of the core
    def __getattr__(self, name):
        # configuration (dt, n_sub, f_max, sensor_angles, sim, ...) lives on the core
        if name in ("core", "np_random", "_np_random"):
            raise AttributeError(name)
        return getattr(self.core, name)

    @property
    def time(self) -> float:
        return float(self.core.t[0])

    @property
    def u_inf(self) -> complex:
        return complex(self.core.u_inf[0])

    @property
    def psi(self) -> float:
        return float(self.core.psi[0])

    @property
    def target(self) -> complex:
        return complex(self.core.target[0])

    @property
    def pos_ground(self) -> complex:
        return complex(self.core.pos_ground[0])

    @property
    def vel_ground(self) -> complex:
        return complex(self.core.vel_ground[0])

    def sensor_pressure(self):
        return self.core.sensor_pressure()[0]

    def _info(self):
        info = {k: (v[0].item() if np.ndim(v[0]) == 0 else v[0])
                for k, v in self.core.privileged().items()}
        for key in ("t", "pos_ground", "F_hydro", "F_thrust"):
            self.history[key].append(info[key])
        self.history["p"].append(info["p_sensors"])
        return info

    # -------------------------------------------------------------------- API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.core.rng = self.np_random
        obs = self.core.reset()
        self.history = {k: [] for k in ("t", "pos_ground", "p", "F_hydro", "F_thrust")}
        return obs[0], self._info()

    def step(self, action):
        obs, reward, terminated, truncated, extra = self.core.step(np.asarray(action)[None])
        info = self._info()
        info["is_success"] = bool(extra["is_success"][0])
        return obs[0], float(reward[0]), bool(terminated[0]), bool(truncated[0]), info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            from .render import Renderer
            self._renderer = Renderer(view=self.view)
        return self._renderer.draw(self)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
