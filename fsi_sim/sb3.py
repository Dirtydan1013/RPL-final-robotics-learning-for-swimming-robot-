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
    """``features`` is an optional pipeline from ``fsi_sim/policy.py`` that turns the
    observations into the policy input (a window of past observations, or the
    latent state of a frozen predictor)."""

    def __init__(self, env: BatchedFSIEnv, features=None):
        if not env.auto_reset:
            raise ValueError("Stable-Baselines3 expects environments that restart themselves")
        self.env, self.features = env, features
        n = env.n_obs if features is None else features.size(env.n_obs)
        super().__init__(env.n_envs,
                         spaces.Box(-np.inf, np.inf, (n,), np.float32),
                         spaces.Box(-1.0, 1.0, (env.n_act,), np.float32))
        self._actions = None

    def reset(self):
        seed = self._seeds[0] if getattr(self, "_seeds", None) else None
        self._reset_seeds()
        obs = self.env.reset(seed=seed)
        if self.features is None:
            return obs
        self.features.reset(self.env.n_envs, self.env.n_obs)
        return self.features.step(obs)

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        obs, reward, terminated, truncated, info = self.env.step(self._actions)
        done = terminated | truncated
        rows = np.flatnonzero(done)
        infos = [{"distance": float(d)} for d in info["distance"]]
        if self.features is None:
            out, final = obs, info.get("final_obs")
        else:
            # ended episodes: features of their last observation first, then start afresh
            last = obs.copy()
            if rows.size:
                last[rows] = info["final_obs"][rows]
            out = final = self.features.step(last)
            if rows.size:
                out = out.copy()
                self.features.reset_rows(rows)
                out[rows] = self.features.step(obs[rows], rows)
        for i in rows:
            infos[i]["terminal_observation"] = final[i]
            infos[i]["TimeLimit.truncated"] = bool(truncated[i] and not terminated[i])
        return out, reward, done, infos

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
