"""Stage I models: predict the force of the water on the body over the next
``H`` control steps from what the robot has sensed so far and the actions it
is about to take.

All models see the same onboard signals at each step ``t``: the 8 sensor
pressures, the acceleration and the action just applied (not the target vector,
so that the model cannot use position).  The target is ``f_water[t+1 .. t+H]``,
each in the body frame of its own instant (see ``fsi_sim/data.py``).

Learned
    ``blackbox``    GRU on the raw signals
    ``structured``  the same GRU, but a :class:`SelfPressure` module, fitted beforehand in
                    vortex-free water, first subtracts the pressure the body causes itself
    ``oracle``      as ``structured`` with the true self-induced pressure and the true speed
                    through the water: the most that removing the self signal could give
    ``joint``       the split into self and flow pressure is itself learned: the self module also
                    reads the pressure and is trained together with the force loss, while
                    vortex-free episodes (where the flow part must vanish) keep it honest
    ``residual``    the split is made on the output: thrust-and-drag physics with learned
                    coefficients predicts the body's own part of the future force, the GRU adds
                    the flow part and says how uncertain that part is
Not learned
    :func:`persistence`       the force stays what it is now
    :func:`no_vortex_physics` thrust and drag only, started from the true velocity through
                              the water: what is predictable without sensing the flow
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

N_SENSORS = 8
KINDS = ("blackbox", "structured", "oracle", "joint", "residual")


# --------------------------------------------------------------------- data
def load(path, device="cpu"):
    """Dataset file -> dict of float32 tensors (scalars stay Python numbers; ``valid`` stays
    boolean and is all True for datasets written before it existed)."""
    raw = np.load(path)
    out = {}
    for k in raw.files:
        v = raw[k]
        if v.ndim == 0:
            out[k] = v.item()
        elif k == "valid":
            out[k] = torch.as_tensor(v, dtype=torch.bool, device=device)
        elif k != "flow_id":
            out[k] = torch.as_tensor(v, dtype=torch.float32, device=device)
    if "valid" not in out:
        out["valid"] = torch.ones(out["obs"].shape[:2], dtype=torch.bool, device=device)
    return out


def in_bounds(d, horizon, burn=10):
    """Mask ``(E, S)`` of the windows during which the body never left the bounds."""
    S = d["action"].shape[1] - horizon + 1 - burn
    if "valid" not in d:
        return torch.ones(d["action"].shape[0], S, dtype=torch.bool, device=d["action"].device)
    return d["valid"][:, burn + horizon:burn + horizon + S].bool()


def sensors(d, spec="p8"):
    """Surface-sensor channels selected by ``spec``, as a list of tensors ``(..., n)``.

    ``spec`` joins tokens with ``+``: ``p<n>`` pressure at ``n`` points, ``dp<n>`` pressure
    difference between neighbouring points (a pressure gradient along the surface), ``q<n>``
    tangential flow velocity at ``n`` points.  ``p8`` alone is the standard observation; the
    others need a dataset written with ``--sensing`` (fields ``p_hi``, ``q_hi``)."""
    out = []
    for tok in spec.split("+"):
        name, n = tok.rstrip("0123456789"), int(tok[len(tok.rstrip("0123456789")):])
        if name not in ("p", "dp", "q"):
            raise ValueError(f"unknown sensor {tok!r}")
        if name == "p" and n == N_SENSORS and "p_hi" not in d:
            x = d["obs"][..., :N_SENSORS]
        else:
            hi = d["q_hi" if name == "q" else "p_hi"]
            if hi.shape[-1] % n:
                raise ValueError(f"{tok}: the dataset has {hi.shape[-1]} surface points")
            x = hi[..., ::hi.shape[-1] // n]
        out.append(torch.roll(x, -1, -1) - x if name == "dp" else x)
    return out


def onboard(d):
    """Signals every model may use: pressure (8), acceleration (2), last action (3)."""
    obs = d["obs"]
    return obs[..., :N_SENSORS], obs[..., N_SENSORS:N_SENSORS + 2], obs[..., -3:]


# ------------------------------------------------------- self-motion removal
class SelfPressure(nn.Module):
    """Pressure the body induces on its own sensors.

    In potential flow that pressure has only three angular harmonics around the
    body, fixed by the acceleration ``A`` and the velocity through the water ``U``:

        p_self(theta) = c1 Re(A e^{-i theta}) + c2 Re(U^2 e^{-2 i theta}) - c3 |U|^2 .

    ``A`` is measured by the IMU.  ``U`` is not measured, so a small GRU estimates
    it from the history of acceleration and action (thrust against drag reveals
    the speed).  The coefficients and the GRU are fitted in vortex-free water,
    where the sensors read exactly ``p_self``; no privileged label is needed.
    """

    def __init__(self, hidden=32, use_pressure=False):
        super().__init__()
        self.use_pressure = use_pressure       # also read the sensors (for the jointly trained split)
        self.gru = nn.GRU(5 + (N_SENSORS if use_pressure else 0), hidden, batch_first=True)
        self.vel = nn.Linear(hidden, 2)
        self.coef = nn.Parameter(torch.ones(3))
        theta = torch.arange(N_SENSORS) * (2 * np.pi / N_SENSORS)
        self.register_buffer("cos1", torch.cos(theta))
        self.register_buffer("sin1", torch.sin(theta))
        self.register_buffer("cos2", torch.cos(2 * theta))
        self.register_buffer("sin2", torch.sin(2 * theta))

    def forward(self, acc, prev_action, pressure=None):
        """``acc (B, T, 2)``, ``prev_action (B, T, 3)`` -> ``p_self (B, T, 8)``, ``U (B, T, 2)``."""
        x = [acc, prev_action] + ([pressure / 3.0] if self.use_pressure else [])
        h, _ = self.gru(torch.cat(x, -1))
        u = self.vel(h)
        ux, uy = u[..., :1], u[..., 1:]
        c1, c2, c3 = self.coef
        p = (c1 * (acc[..., :1] * self.cos1 + acc[..., 1:] * self.sin1)
             + c2 * ((ux ** 2 - uy ** 2) * self.cos2 + 2 * ux * uy * self.sin2)
             - c3 * (ux ** 2 + uy ** 2))
        return p, u


# ------------------------------------------------------------- force model
class ForcePredictor(nn.Module):
    def __init__(self, kind="blackbox", hidden=128, self_model=None, sensing="p8", rnn="gru"):
        """``rnn``: ``"gru"`` or ``"lstm"`` for the encoder.  The LSTM version exists so that its
        weights can start the memory of a recurrent policy (``fsi_sim/aux.py``)."""
        super().__init__()
        if rnn not in ("gru", "lstm"):
            raise ValueError("rnn must be 'gru' or 'lstm'")
        self.rnn = rnn
        if sensing != "p8" and kind != "blackbox":
            raise ValueError("other sensor layouts are implemented for the black-box model only")
        self.sensing = sensing
        self.groups = [int(t[len(t.rstrip("0123456789")):]) for t in sensing.split("+")]
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if kind == "structured" and self_model is None:
            raise ValueError("the structured model needs a fitted SelfPressure module")
        self.kind, self.hidden = kind, hidden
        self.self_model = self_model
        if self_model is not None:
            for p in self_model.parameters():
                p.requires_grad_(False)
        if kind == "joint":
            self.self_model = SelfPressure(use_pressure=True)       # trained with the predictor
        if kind == "residual":
            self.vel = nn.Linear(hidden, 2)                 # estimate of the velocity through the water
            self.log_drag = nn.Parameter(torch.zeros(()))   # drag coefficient, learned
            self.logvar = nn.Linear(hidden, 1)              # uncertainty of the flow part
        n_in = sum(self.groups) + 5 if kind in ("blackbox", "residual") else 15
        self.register_buffer("in_scale", torch.ones(n_in))
        self.register_buffer("f_scale", torch.ones(()))
        self.enc = (nn.GRU if rnn == "gru" else nn.LSTM)(n_in, hidden, batch_first=True)
        self.bridge = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh())
        self.dec = nn.GRUCell(3, hidden)
        self.out = nn.Linear(hidden, 2)

    # inputs ---------------------------------------------------------------
    def features(self, d):
        p, acc, prev = onboard(d)
        if self.kind in ("blackbox", "residual"):
            return torch.cat([*sensors(d, self.sensing), acc, prev], -1)
        if self.kind == "oracle":
            return torch.cat([p - d["p_self"], acc, prev, d["vel_fluid"]], -1)
        p_self, u = self.self_model(acc, prev, p)
        return torch.cat([p - p_self, acc, prev, u], -1)

    def fit_scales(self, d):
        x = self.features(d)
        s = x.reshape(-1, x.shape[-1]).std(0)
        i = 0
        for n in (self.groups if self.kind in ("blackbox", "residual") else [N_SENSORS]):
            s[i:i + n] = s[i:i + n].mean()            # one scale for all sensors of a kind
            i += n
        self.in_scale.copy_(s.clamp_min(1e-3))
        self.f_scale.copy_(d["f_water"].std())

    # network --------------------------------------------------------------
    def encode(self, d):
        """Latent state ``z (E, T+1, hidden)``; ``z[:, t]`` has seen the signals up to ``t``."""
        z, _ = self.enc(self.features(d) / self.in_scale)
        return z

    def decode(self, z, actions):
        """``z (N, hidden)``, future actions ``(N, H, 3)`` -> predicted force ``(N, H, 2)``."""
        h = self.bridge(z)
        out, logvar = [], []
        for k in range(actions.shape[1]):
            h = self.dec(actions[:, k], h)
            out.append(self.out(h))
            if self.kind == "residual":
                logvar.append(self.logvar(h))
        self.last_logvar = torch.cat(logvar, 1) if logvar else None     # (N, H), of error / f_scale
        return torch.stack(out, 1) * self.f_scale

    def own_force(self, z, actions, d, n_sub=5):
        """Future force from the body's own motion alone: start from the estimated velocity
        through the water and integrate thrust against quadratic drag.  Everything is in the
        body frame of each instant, which turns by the commanded yaw."""
        u = self.vel(z)
        drag = 0.5 * torch.exp(self.log_drag)
        dt = d["step_time"] / n_sub
        out = []
        for k in range(actions.shape[1]):
            thrust = d["f_max"] * actions[:, k, :2]
            for _ in range(n_sub):
                u = u + dt * (thrust - drag * u.norm(dim=-1, keepdim=True) * u) / d["mass_total"]
            u = _rot(u, -d["yaw_max"] * actions[:, k, 2] * d["step_time"])
            out.append(-drag * u.norm(dim=-1, keepdim=True) * u)
        return torch.stack(out, 1)

    def forward(self, d, horizon, burn=10):
        """Predictions for every start ``t`` in ``[burn, T - horizon]``:
        ``(E, n_starts, H, 2)`` together with the matching targets."""
        z = self.encode(d)
        acts, target = windows(d, horizon, burn)
        E, S = acts.shape[:2]
        z0, a = z[:, burn:burn + S].reshape(E * S, -1), acts.reshape(E * S, horizon, 3)
        pred = self.decode(z0, a)
        if self.kind == "residual":
            self.last_flow = pred.reshape(E, S, horizon, 2)          # the learned flow part alone
            pred = pred + self.own_force(z0, a, d)
            self.last_logvar = self.last_logvar.reshape(E, S, horizon)
        return pred.reshape(E, S, horizon, 2), target


def load_predictor(path, device="cpu"):
    """Rebuild a predictor saved by ``scripts/train_predictor.py`` (kinds without a
    separately fitted self-pressure module)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = ForcePredictor(ckpt["kind"], ckpt["hidden"], sensing=ckpt.get("sensing", "p8"),
                           rnn=ckpt.get("rnn", "gru"))
    model.load_state_dict(ckpt["state"])
    return model.to(device).eval()


def windows(d, horizon, burn=10):
    """Future actions ``(E, S, H, 3)`` and target forces ``(E, S, H, 2)`` for every start
    ``t = burn .. T - horizon``: actions ``t .. t+H-1`` and forces ``t+1 .. t+H``."""
    acts = d["action"].unfold(1, horizon, 1).permute(0, 1, 3, 2)[:, burn:]
    target = d["f_water"][:, 1:].unfold(1, horizon, 1).permute(0, 1, 3, 2)[:, burn:]
    return acts, target


# ---------------------------------------------------------------- baselines
def _rot(v, angle):
    """Rotate 2-vectors ``v (..., 2)`` by ``angle (...)``."""
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def _headings(d, horizon, burn):
    """Heading at the start of each window ``(E, S, 1)`` and at each target instant ``(E, S, H)``."""
    psi = d["heading"]
    S = d["action"].shape[1] - horizon + 1 - burn
    return psi[:, burn:burn + S, None], psi[:, 1:].unfold(1, horizon, 1)[:, burn:]


def persistence(d, horizon, burn=10):
    """The force keeps its current value in the ground frame."""
    psi0, psi = _headings(d, horizon, burn)
    f0 = d["f_water"][:, burn:burn + psi.shape[1], None, :]
    return _rot(f0.expand(-1, -1, horizon, -1), psi0 - psi)


def no_vortex_physics(d, horizon, burn=10, drag=0.5, n_sub=5):
    """Roll the body forward with thrust and drag only (no vortices), from its
    true velocity through the water.  ``drag`` is 0.5 rho cd (2a) of the simulator."""
    psi0, psi = _headings(d, horizon, burn)
    S = psi.shape[1]
    acts, _ = windows(d, horizon, burn)
    psi_prev = torch.cat([psi0, psi[..., :-1]], -1)              # heading when each action starts
    u = _rot(d["vel_fluid"][:, burn:burn + S], psi0[..., 0])     # ground frame
    dt = d["step_time"] / n_sub
    out = []
    for k in range(horizon):
        thrust = _rot(d["f_max"] * acts[:, :, k, :2], psi_prev[..., k])
        for _ in range(n_sub):
            f_drag = -drag * u.norm(dim=-1, keepdim=True) * u
            u = u + dt * (f_drag + thrust) / d["mass_total"]
        out.append(_rot(-drag * u.norm(dim=-1, keepdim=True) * u, -psi[..., k]))
    return torch.stack(out, 2)


# ------------------------------------------------------------------ metrics
def on_station(d, horizon, burn=10, radius=1.0):
    """Mask ``(E, S)`` of the windows that start within ``radius`` of the target: the
    situations a station-keeping controller is actually in.  Bodies that were
    already swept away carry most of the force variance but are of little interest."""
    S = d["action"].shape[1] - horizon + 1 - burn
    return (d["pos"][:, burn:burn + S].norm(dim=-1) < radius) & in_bounds(d, horizon, burn)


def horizon_errors(pred, target, d, burn=10, mask=None):
    """Error as a function of how far ahead the prediction looks.

    ``force``  RMS error of the predicted force divided by the RMS of the true force
    ``drift``  RMS error in predicted position (same units as the body radius, 0.5)
               that this force error alone would cause, by Newton's law
    ``mask``   optional ``(E, S)`` selection of windows
    """
    H = pred.shape[2]
    err = pred - target
    psi0, psi = _headings(d, H, burn)
    e_ground = _rot(err, psi - psi0)                       # all in the frame of the window start
    dv = e_ground.cumsum(2) * d["step_time"] / d["mass_total"]
    dx = dv.cumsum(2) * d["step_time"]
    if mask is None:
        mask = in_bounds(d, H, burn)
    err, dx, target = err[mask], dx[mask], target[mask]    # (n_windows, H, 2)
    scale = target.pow(2).sum(-1).mean().sqrt()
    force = err.pow(2).sum(-1).mean(0).sqrt() / scale
    drift = dx.pow(2).sum(-1).mean(0).sqrt()
    return {"force": force.tolist(), "drift": drift.tolist(), "force_rms": float(scale),
            "windows": int(mask.sum())}
