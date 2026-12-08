"""Stage II with the prediction task inside the policy.

The frozen encoder of C2 keeps what a force predictor needed, whether or not the controller
needs it.  Two other ways to use the same prediction task with a recurrent policy
(``features="recurrent"``: the policy's own LSTM reads the current observation):

fine-tuning   :func:`init_from_predictor` starts the LSTM of the policy (actor and critic)
              from the encoder of a Stage I predictor trained with ``--rnn lstm``; PPO then
              trains everything.
auxiliary     :class:`AuxRecurrentPPO` adds, after every PPO update, gradient steps on the
              Stage I loss through the actor's LSTM: from its state at step ``t`` and the
              actions that were then applied, predict the force of the water over the next
              ``horizon`` steps of the same rollout.  The head (:class:`ForceHead`) is the
              decoder of the Stage I model, fresh or taken from a pretrained one.

Both can be combined.  The policy network is unchanged, so a trained policy loads and runs
like any other recurrent one.
"""
from __future__ import annotations

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from torch import nn

from .policy import OBS_SCALE

ONBOARD = list(range(10)) + [12, 13, 14]     # observation entries the Stage I models read (no target vector)


class ForceHead(nn.Module):
    """Decoder of :class:`fsi_sim.models.ForcePredictor`: latent state and future actions
    ``(N, H, 3)`` -> force ``(N, H, 2)``."""

    def __init__(self, hidden=128, f_scale=0.5):
        super().__init__()
        self.bridge = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh())
        self.dec = nn.GRUCell(3, hidden)
        self.out = nn.Linear(hidden, 2)
        self.register_buffer("f_scale", torch.tensor(float(f_scale)))

    @classmethod
    def from_predictor(cls, predictor):
        head = cls(predictor.hidden, float(predictor.f_scale))
        for name in ("bridge", "dec", "out"):
            getattr(head, name).load_state_dict(getattr(predictor, name).state_dict())
        return head

    def forward(self, z, actions):
        h = self.bridge(z)
        out = []
        for k in range(actions.shape[1]):
            h = self.dec(actions[:, k], h)
            out.append(self.out(h))
        return torch.stack(out, 1) * self.f_scale


def init_from_predictor(policy, predictor):
    """Start the LSTMs of a recurrent policy from the encoder of ``predictor``.

    The policy is fed ``obs / OBS_SCALE``, the predictor was fed its 13 onboard entries
    divided by its own scales; the input weights are rescaled so that the policy's memory
    starts as exactly the predictor's.  The two weights for the target vector, which the
    predictor never saw, keep their fresh values."""
    if predictor.rnn != "lstm" or predictor.kind != "blackbox" or predictor.sensing != "p8":
        raise ValueError("needs a black-box predictor trained with --rnn lstm on the standard sensors")
    enc = predictor.enc
    scale = torch.as_tensor(OBS_SCALE[ONBOARD]) / predictor.in_scale.cpu()
    for lstm in (policy.lstm_actor, policy.lstm_critic):
        if lstm is None:
            continue
        if lstm.hidden_size != enc.hidden_size or lstm.num_layers != 1:
            raise ValueError("the policy's LSTM and the predictor's differ in size")
        with torch.no_grad():
            lstm.weight_ih_l0[:, ONBOARD] = (enc.weight_ih_l0.cpu() * scale[None]).to(lstm.weight_ih_l0)
            for name in ("weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
                getattr(lstm, name).copy_(getattr(enc, name))


class AuxRecurrentPPO(RecurrentPPO):
    """RecurrentPPO with the force prediction of Stage I as an auxiliary task (see module text)."""

    def setup_aux(self, recorder, head, horizon=12, epochs=2, batch_envs=32, lr=3e-4):
        """``recorder``: the :class:`fsi_sim.sb3.SB3VecEnv` the model trains on."""
        recorder.start_recording()
        self.aux_recorder, self.aux_head = recorder, head.to(self.device)
        self.aux_horizon, self.aux_epochs, self.aux_batch = horizon, epochs, batch_envs
        self.aux_params = list(self.policy.lstm_actor.parameters()) + list(self.aux_head.parameters())
        self.aux_opt = torch.optim.Adam(self.aux_params, lr=lr)
        self.aux_loss = float("nan")

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["aux_recorder", "aux_head", "aux_params", "aux_opt"]  # noqa: RUF005

    def train(self):
        buf, dev = self.rollout_buffer, self.device
        # taken now: the PPO update flattens the buffer in place
        rollout = (torch.as_tensor(buf.observations, device=dev),              # (T, B, n_obs)
                   1.0 - torch.as_tensor(buf.episode_starts, device=dev),      # (T, B): 0 where an episode starts
                   torch.as_tensor(buf.hidden_states_pi[0], device=dev),       # state before the first step
                   torch.as_tensor(buf.cell_states_pi[0], device=dev))
        super().train()
        self.aux_loss = self._aux_update(*rollout)

    def _aux_update(self, obs, keep, h0, c0):
        rec, H, dev = self.aux_recorder.record, self.aux_horizon, self.device
        T, B = obs.shape[:2]
        if len(rec["done"]) != T:
            raise RuntimeError(f"recorded {len(rec['done'])} steps for a rollout of {T}")
        act = torch.as_tensor(np.stack(rec["action"]), device=dev)             # (T, B, 3), as applied
        force = torch.as_tensor(np.stack(rec["force"]), device=dev)            # (T, B, 2), after each step
        done = torch.as_tensor(np.stack(rec["done"]), device=dev).float()
        for v in rec.values():
            v.clear()
        S = T - H + 1                                                          # window starts 0 .. T-H
        ended = torch.cat([torch.zeros(1, B, device=dev), done.cumsum(0)])
        ok = (ended[H:] - ended[:S]) == 0                                      # no episode ends inside the window
        act_w = act.unfold(0, H, 1).permute(0, 1, 3, 2)                        # (S, B, H, 3)
        force_w = force.unfold(0, H, 1).permute(0, 1, 3, 2)
        lstm, total, n = self.policy.lstm_actor, 0.0, 0
        self.policy.set_training_mode(True)
        for _ in range(self.aux_epochs):
            for idx in torch.randperm(B, device=dev).split(self.aux_batch):
                if not ok[:, idx].any():
                    continue
                h, c, zs = h0[:, idx], c0[:, idx], []
                for t in range(S):
                    m = keep[t, idx][None, :, None]
                    out, (h, c) = lstm(obs[t, idx][None], (h * m, c * m))
                    zs.append(out[0])
                z = torch.stack(zs)                                            # (S, b, hidden)
                pred = self.aux_head(z.flatten(0, 1), act_w[:, idx].flatten(0, 1)).unflatten(0, (S, len(idx)))
                err = ((pred - force_w[:, idx]) / self.aux_head.f_scale).pow(2)
                loss = err[ok[:, idx]].mean()
                self.aux_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.aux_params, 0.5)
                self.aux_opt.step()
                total, n = total + loss.item(), n + 1
        return total / max(n, 1)
