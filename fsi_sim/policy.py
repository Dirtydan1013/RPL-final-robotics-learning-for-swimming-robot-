"""Stage II: what a learned policy sees, and how a trained policy is run.

A policy never reads the raw environment observation directly.  A *feature
pipeline* turns the stream of observations into the policy input; it is the
only place where the controllers C1 and C2 differ:

``WindowFeatures``   C1: the last ``k`` observations side by side (no pretraining)
``EncoderFeatures``  C2: the current observation plus the latent state of a frozen
                     Stage I force predictor that has read the whole episode so far

A third kind of policy has a memory of its own: ``"recurrent"`` feeds only the current
observation to a policy with an LSTM that PPO trains from scratch together with the
policy (model-free, nothing pretrained, nothing frozen).

The same pipeline object is used inside the Stable-Baselines3 environment
(``fsi_sim/sb3.py``) during training and inside :class:`PolicyController` during
evaluation, so a policy is always fed exactly what it was trained on.
"""
from __future__ import annotations

import numpy as np
import torch

from . import models as M

# rough magnitudes of [pressure x8, acceleration x2, target x2, last action x3]
OBS_SCALE = np.array([3.0] * 8 + [1.0] * 2 + [1.0] * 2 + [1.0] * 3, dtype=np.float32)


class WindowFeatures:
    def __init__(self, k=8):
        self.k = k

    def size(self, n_obs):
        return self.k * n_obs

    def reset(self, n_envs, n_obs):
        self.buf = np.zeros((n_envs, self.k, n_obs), dtype=np.float32)

    def reset_rows(self, rows):
        self.buf[rows] = 0.0

    def step(self, obs, rows=slice(None)):
        """Feed the newest observation of the environments ``rows``; returns their features."""
        self.buf[rows] = np.roll(self.buf[rows], -1, axis=1)
        self.buf[rows, -1] = obs / OBS_SCALE
        return self.buf[rows].reshape(obs.shape[0], -1).copy()     # never hand out the buffer itself


class EncoderFeatures:
    """Current observation + latent state of a frozen force predictor.

    ``predictor`` is a trained :class:`fsi_sim.models.ForcePredictor` of kind
    ``blackbox``, or ``None`` for an untrained one of the same size (a control:
    does any recurrent summary of the past help, or only a pretrained one?)."""

    def __init__(self, predictor=None, hidden=128, seed=0):
        if predictor is None:
            torch.manual_seed(seed)
            predictor = M.ForcePredictor("blackbox", hidden)
            predictor.in_scale.copy_(torch.as_tensor(np.r_[OBS_SCALE[:10], OBS_SCALE[12:]]))
        if predictor.kind != "blackbox" or predictor.rnn != "gru":
            raise ValueError("EncoderFeatures expects a black-box predictor with a GRU encoder")
        self.net = predictor.eval().cpu()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.hidden = self.net.hidden

    def size(self, n_obs):
        return n_obs + self.hidden

    def reset(self, n_envs, n_obs):
        self.h = torch.zeros(1, n_envs, self.hidden)

    def reset_rows(self, rows):
        self.h[:, rows] = 0.0

    @torch.no_grad()
    def step(self, obs, rows=slice(None)):
        o = torch.as_tensor(obs)
        x = torch.cat([o[:, :10], o[:, 12:15]], -1) / self.net.in_scale     # no target vector
        _, h = self.net.enc(x[:, None], self.h[:, rows].contiguous())
        self.h[:, rows] = h
        return np.concatenate([obs / OBS_SCALE, h[0].numpy()], axis=1)


def make_features(spec, seed=0):
    """``"window"``, ``"recurrent"``, ``"random-encoder"`` or the path of a predictor's ``model.pt``."""
    if spec == "window":
        return WindowFeatures()
    if spec == "recurrent":
        return WindowFeatures(k=1)            # the scaled current observation; the policy remembers
    if spec == "random-encoder":
        return EncoderFeatures(None, seed=seed)
    return EncoderFeatures(M.load_predictor(spec))


class PolicyController:
    """Runs a trained Stable-Baselines3 policy through its feature pipeline, with the
    interface of the hand-written controllers in ``fsi_sim/controllers.py``."""
    privileged = False

    def __init__(self, model, features):
        self.model, self.features = model, features

    def reset(self, env):
        self.features.reset(env.n_envs, env.n_obs)
        self.state, self.start = None, np.ones(env.n_envs, dtype=bool)     # memory of a recurrent policy

    def act(self, obs, env=None):
        action, self.state = self.model.predict(self.features.step(obs), state=self.state,
                                                episode_start=self.start, deterministic=True)
        self.start = np.zeros_like(self.start)
        return action


def load_policy(run):
    """The trained policy in the directory ``run`` (written by ``scripts/train_policy.py``)
    as a :class:`PolicyController`."""
    import json
    import os
    cfg = json.load(open(os.path.join(run, "config.json")))
    if cfg["features"] == "recurrent":
        from sb3_contrib import RecurrentPPO as Algo
    else:
        from stable_baselines3 import PPO as Algo
    model = Algo.load(os.path.join(run, "policy.zip"), device="cpu")
    return PolicyController(model, make_features(cfg["features"], cfg["seed"]))
