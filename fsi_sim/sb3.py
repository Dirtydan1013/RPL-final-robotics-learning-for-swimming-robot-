"""Adapter that exposes :class:`fsi_sim.vec_env.BatchedFSIEnv` as a
Stable-Baselines3 ``VecEnv``, so PPO/SAC step all environments in one NumPy
call instead of one Python environment at a time.

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor
    from fsi_sim.benchmark import make_env
    from fsi_sim.sb3 import SB3VecEnv

    venv = VecMonitor(SB3VecEnv(make_env("train", 64)))
    PPO("MlpPolicy", venv).learn(100_000)
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from .vec_env import BatchedFSIEnv


class SB3VecEnv(VecEnv):
    def __init__(self, env: BatchedFSIEnv):
        if not env.auto_reset:
            raise ValueError("Stable-Baselines3 expects environments that restart themselves")
        self.env = env
        super().__init__(env.n_envs,
                         spaces.Box(-np.inf, np.inf, (env.n_obs,), np.float32),
                         spaces.Box(-1.0, 1.0, (env.n_act,), np.float32))
        self._actions = None

    def reset(self):
        seed = self._seeds[0] if getattr(self, "_seeds", None) else None
        self._reset_seeds()
        return self.env.reset(seed=seed)

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        obs, reward, terminated, truncated, info = self.env.step(self._actions)
        done = terminated | truncated
        infos = [{"distance": float(d)} for d in info["distance"]]
        for i in np.flatnonzero(done):
            infos[i]["terminal_observation"] = info["final_obs"][i]
            infos[i]["TimeLimit.truncated"] = bool(truncated[i] and not terminated[i])
        return obs, reward, done, infos

    def close(self):
        pass

    # the batch is one object, so "per-environment" attributes are attributes of that object
    def _n(self, indices):
        return len(self._get_indices(indices))

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.env, attr_name)] * self._n(indices)

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.env, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self.env, method_name)(*args, **kwargs)] * self._n(indices)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self._n(indices)
