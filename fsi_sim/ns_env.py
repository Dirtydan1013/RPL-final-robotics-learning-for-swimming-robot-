"""The station-keeping task in viscous flow: :class:`fsi_sim.ns.PenalisedNS` behind the
interface of :class:`fsi_sim.vec_env.BatchedFSIEnv`.

Observation, action, reward and termination are those of ``fsi_sim/vec_env.py``, so the
data pipeline, the prediction models, the policies and the evaluation run unchanged.  What
differs is the water: a Navier-Stokes solver instead of point vortices.  The robot sheds its
own wake, vortices diffuse and merge, and drag and added mass are not modelled but come out
of the flow.

Geometry.  The ground frame is the frame of the box, with the origin at the target.  The
stream, if any, runs along ``+x``.  Obstacles sit upstream of the target, the fringe that
recycles the flow far downstream.

Flow families (``FAMILIES``)
    wake    one fixed cylinder upstream of the target sheds a vortex street onto the robot
    flap    that cylinder swings across the stream and sheds at the pace it is moved
    gusts   no obstacle; jets upstream push fluid sideways at random times, and the vortex
            pairs they form are carried past the robot by the stream (a little slower than
            the stream of ``wake``, so that the mean drag on the robot is about the same)
    pairs   still water; jets around the robot fire vortex pairs at it from random directions
    calm    a stream (or still water) and nothing else

Episodes start from stored snapshots of developed flow (a "bank", see :func:`build_bank`):
running the flow in until an obstacle sheds takes longer than an episode.  In a snapshot
the robot was held at the target; an episode releases it there, at rest.

Differences from the point-vortex environment, all forced by the physics
    * pressure is read two grid cells off the surface, relative to the pressure far upstream;
    * the acceleration in the observation is the mean over the last control step;
    * turning the robot turns its sensors and thrusters but does not spin the water;
    * ``f_water`` is defined as it is computed on board, ``(mass + nominal added mass) *
      acceleration - thrust``; there is no split into a vortex part and a drag part;
    * the episode ends when the robot is ``BOUND`` = 3 from the target (the distance at which
      it counts as swept away), because the obstacles and the fringe are not far beyond.
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace

import numpy as np
import torch

from .ns import PenalisedNS
from .vec_env import clip_disc

TARGET_X = 9.5            # distance of the target from the inflow edge of the box
BOUND = 3.0               # the robot is lost beyond this distance; obstacles and fringe start further out
N_OBSTACLES, N_JETS = 1, 16
SETUP = ("u_inf", "still", "obs_c", "obs_r", "obs_amp", "obs_w", "obs_ph")      # what is fixed for an episode
JET_SIZE = 0.6            # radius of the patch of fluid a jet pushes


# --------------------------------------------------------------------- families
def _uniform(rng, lo_hi, k):
    return rng.uniform(lo_hi[0], lo_hi[1], k)


def _no_jets(rng, k, t0, t1):
    return None


def wake(rng, k, radius=(0.4, 0.7), dist=(4.5, 6.5), offset=(-0.8, 0.8), u_inf=1.0):
    """One fixed cylinder ``dist`` upstream of the target, ``offset`` to the side."""
    c = np.zeros((k, N_OBSTACLES, 2))
    r = np.zeros((k, N_OBSTACLES))
    c[:, 0, 0], c[:, 0, 1], r[:, 0] = -_uniform(rng, dist, k), _uniform(rng, offset, k), _uniform(rng, radius, k)
    zero = np.zeros((k, N_OBSTACLES))
    return dict(u_inf=np.full(k, u_inf), still=np.zeros(k, bool), obs_c=c, obs_r=r,
                obs_amp=zero, obs_w=zero.copy(), obs_ph=zero.copy())


def flap(rng, k, period=(3.0, 8.0), speed=(0.3, 0.8), **kw):
    """The cylinder of :func:`wake`, swinging across the stream: ``period`` of the swing and
    its largest ``speed``.  It sheds at the pace it is moved, not at its own."""
    out = wake(rng, k, **kw)
    out["obs_w"][:, 0] = 2 * math.pi / _uniform(rng, period, k)
    out["obs_amp"][:, 0] = _uniform(rng, speed, k) / out["obs_w"][:, 0]
    out["obs_ph"][:, 0] = rng.uniform(0, 2 * math.pi, k)
    return out


def calm(rng, k, u_inf=0.9):
    zero = np.zeros((k, N_OBSTACLES))
    return dict(u_inf=np.full(k, u_inf), still=np.full(k, u_inf == 0.0), obs_c=np.zeros((k, N_OBSTACLES, 2)),
                obs_r=zero, obs_amp=zero.copy(), obs_w=zero.copy(), obs_ph=zero.copy())


def _schedule(rng, k, t0, t1, every, dur):
    """Start times of up to ``N_JETS`` jets per episode between ``t0`` and ``t1``, on average
    one per ``every``, never two at once.  Unused slots are parked in the far past."""
    gaps = dur + rng.exponential(every - dur, (k, N_JETS))
    t = t0 + np.cumsum(gaps, 1) - gaps[:, :1] * rng.random((k, 1))
    return np.where(t < t1, t, -1e9)


def gust_jets(rng, k, t0, t1, every=2.0, impulse=(2.5, 5.0), ahead=(3.0, 7.0), side=(-2.5, 2.5),
              tilt=0.6, dur=0.6, size=JET_SIZE):
    """Jets upstream of the target that push across the stream (``tilt``: spread of their
    direction around the cross-stream axis, radians)."""
    shape = (k, N_JETS)
    c = np.stack([-rng.uniform(*ahead, shape), rng.uniform(*side, shape)], -1)
    ang = rng.choice([-1.0, 1.0], shape) * math.pi / 2 + rng.uniform(-tilt, tilt, shape)
    return _jets(rng, c, ang, impulse, dur, size, _schedule(rng, k, t0, t1, every, dur))


def pair_jets(rng, k, t0, t1, every=4.0, impulse=(8.0, 14.0), dist=(3.0, 4.2), aim=0.25, dur=0.6, size=0.9):
    """Jets on a ring around the target that fire at it (``aim``: spread of their aim, radians)."""
    shape = (k, N_JETS)
    where = rng.uniform(-math.pi, math.pi, shape)
    c = rng.uniform(*dist, shape)[..., None] * np.stack([np.cos(where), np.sin(where)], -1)
    ang = where + math.pi + rng.uniform(-aim, aim, shape)
    return _jets(rng, c, ang, impulse, dur, size, _schedule(rng, k, t0, t1, every, dur))


def _jets(rng, c, ang, impulse, dur, size, t0):
    # a jet of peak force density f on a Gaussian patch, on for ``dur`` with a sin^2 envelope,
    # gives the fluid the impulse  f * (2 pi size^2) * dur / 2
    f = rng.uniform(*impulse, ang.shape) / (math.pi * size ** 2 * dur)
    return dict(jet_c=c, jet_f=f[..., None] * np.stack([np.cos(ang), np.sin(ang)], -1), jet_t0=t0,
                jet_dur=np.full(ang.shape, dur), jet_s=np.full(ang.shape, size))


def gusts(rng, k, u_inf=0.9):
    return calm(rng, k, u_inf)


def pairs(rng, k):
    return calm(rng, k, 0.0)


# name -> (what is fixed for an episode, the jets fired during it)
FAMILIES = {"wake": (wake, _no_jets), "flap": (flap, _no_jets), "calm": (calm, _no_jets), "gusts": (gusts, gust_jets),
            "pairs": (pairs, pair_jets)}


def _split(kwargs, fn):
    """The entries of ``kwargs`` that ``fn`` takes (a flow's settings go to two functions)."""
    names = fn.__code__.co_varnames[:fn.__code__.co_argcount]
    if fn is flap:
        names += wake.__code__.co_varnames[:wake.__code__.co_argcount]
    return {k: v for k, v in kwargs.items() if k in names}


# -------------------------------------------------------------------------- env
class NSFSIEnv:
    render_mode = None

    def __init__(self, n_envs=1, flows="wake", bank=None, n_sensors=8, n_sub=16, max_steps=200, f_max=1.5,
                 yaw_max=1.0, p_ref=0.5, p_clip=20.0, bound=BOUND, fail_penalty=0.0, random_heading=True,
                 standoff=2.0, seed=None, auto_reset=True, device=None, **solver):
        """``flows``: a family name, ``(name, kwargs)`` or a list of those.  ``bank``: the
        snapshots episodes start from, as returned by :func:`build_bank` (``None``: uniform
        flow, for tests and for building a bank).  ``solver``: arguments of ``PenalisedNS``."""
        if isinstance(flows, str) or (isinstance(flows, tuple) and len(flows) == 2 and isinstance(flows[1], dict)):
            flows = [flows]
        self.flow_specs = [(f, {}) if isinstance(f, str) else (f[0], dict(f[1])) for f in flows]
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        solver = {"dt": 0.25 / n_sub, **solver}                             # a control step is 0.25 time units
        self.sim_ns = PenalisedNS(n_envs, n_obstacles=N_OBSTACLES, n_jets=N_JETS, device=device, **solver)
        s = self.sim_ns
        self.dev = s.dev
        self.n_envs, self.task, self.n_sensors, self.n_sub, self.max_steps = n_envs, "station", n_sensors, n_sub, max_steps
        self.dt = s.dt
        self.f_max, self.yaw_max, self.p_ref, self.p_clip = f_max, yaw_max, p_ref, p_clip
        self.bound, self.fail_penalty = min(bound, BOUND), fail_penalty
        self.random_heading, self.auto_reset, self.standoff = random_heading, auto_reset, standoff
        self.sensor_angles = np.linspace(0.0, 2 * np.pi, n_sensors, endpoint=False)
        self.n_obs, self.n_act = n_sensors + 2 + 2 + 3, 3
        self.rng = np.random.default_rng(seed)
        self.origin = torch.tensor([TARGET_X, s.Ly / 2], device=self.dev)        # the target, in box coordinates
        self.bank = bank
        # what the rest of the code reads from ``env.sim`` of the point-vortex environment
        self.sim = SimpleNamespace(p=SimpleNamespace(a=s.a, mass=s.mass, added_mass=s.rho * math.pi * s.a ** 2,
                                                     rho=s.rho), U=np.zeros(n_envs, complex))
        self.mass_total = self.sim.p.mass + self.sim.p.added_mass
        self.blown = 0                                      # copies restarted because the solver blew up
        self.dead = np.zeros(n_envs, dtype=bool)            # without auto_reset: copies lost to a blow-up
        self._started = False

    # ---------------------------------------------------------------- helpers
    @property
    def step_time(self):
        return self.dt * self.n_sub

    def _np(self, v):
        v = v.detach().cpu().numpy().astype(np.float64)
        return v[..., 0] + 1j * v[..., 1]

    @property
    def pos_ground(self):
        return self._np(self.sim_ns.c - self.origin)

    @property
    def vel_ground(self):
        return self._np(self.sim_ns.U)

    @property
    def distance(self):
        return np.abs(self.target - self.pos_ground)

    def _readings(self, n):
        """Pressure relative to far upstream and tangential water speed relative to the body,
        at ``n`` points around the body starting on the heading."""
        s = self.sim_ns
        if self._p is None:                               # one pressure solve per control step
            p = s.pressure()
            self._p, self._u = p - p[:, :, 0].mean(1)[:, None, None], s.u_now
        ang = torch.as_tensor(np.linspace(0.0, 2 * np.pi, n, endpoint=False)[None, :] + self.psi[:, None],
                              dtype=torch.float32, device=self.dev)
        pts = s.ring(ang, self.standoff)
        ux, uy = s.sample(self._u[:, 0], pts) - s.U[:, :1], s.sample(self._u[:, 1], pts) - s.U[:, 1:]
        q = -ux * torch.sin(ang) + uy * torch.cos(ang)
        return s.sample(self._p, pts).cpu().numpy().astype(np.float64), q.cpu().numpy().astype(np.float64)

    def sensor_pressure(self):
        return self._readings(self.n_sensors)[0]

    def surface_sensors(self, n):
        p, q = self._readings(n)
        return np.clip(p / self.p_ref, -self.p_clip, self.p_clip), q

    def _obs(self):
        p = np.clip(self.sensor_pressure() / self.p_ref, -self.p_clip, self.p_clip)
        rot = np.exp(-1j * self.psi)
        acc, tgt = self.acc * rot, (self.target - self.pos_ground) * rot
        return np.concatenate([p, acc.real[:, None], acc.imag[:, None], tgt.real[:, None], tgt.imag[:, None],
                               self.prev_action], axis=1).astype(np.float32)

    def privileged(self):
        f_water = self.mass_total * self.acc - self.F_thrust
        return {"t": self.t.copy(), "pos_ground": self.pos_ground, "vel_ground": self.vel_ground,
                "heading": self.psi.copy(), "target": self.target.copy(), "u_inf": self.u_inf.copy(),
                "flow_id": self.flow_id.copy(), "F_thrust": self.F_thrust.copy(), "F_vortex": f_water,
                "F_drag": np.zeros_like(f_water), "p_sensors": self.sensor_pressure(),
                "p_self": np.zeros((self.n_envs, self.n_sensors)), "distance": self.distance}

    # ------------------------------------------------------------------ reset
    def configure(self, rows, flow_id, setup, jets):
        """Write the per-episode settings of copies ``rows`` into the solver."""
        s, dev = self.sim_ns, self.dev

        def put(dst, src):
            dst[rows] = torch.as_tensor(src, dtype=dst.dtype, device=dev)
        self.flow_id[rows.cpu().numpy()] = flow_id
        self.u_inf[rows.cpu().numpy()] = setup["u_inf"]
        put(s.u_inf, np.stack([setup["u_inf"], np.zeros_like(setup["u_inf"])], -1))
        put(s.sponge_y, setup["still"])
        put(s.obs_c, setup["obs_c"] + self.origin.cpu().numpy())
        put(s.obs_r, setup["obs_r"])
        for name in ("obs_amp", "obs_w", "obs_ph"):
            put(getattr(s, name), setup[name])
        put(s.jet_t0, jets["jet_t0"])
        put(s.jet_c, jets["jet_c"] + self.origin.cpu().numpy())
        put(s.jet_f, jets["jet_f"])
        put(s.jet_dur, jets["jet_dur"])
        put(s.jet_s, jets["jet_s"])
        s._static = None

    def draw(self, k, flow_id=None):
        """Per-episode settings of ``k`` episodes, without the jets (see :meth:`draw_jets`)."""
        if flow_id is None:
            flow_id = self.rng.integers(len(self.flow_specs), size=k)
        setup = None
        for i, (name, kw) in enumerate(self.flow_specs):
            m = np.flatnonzero(flow_id == i)
            if m.size:
                part = FAMILIES[name][0](self.rng, m.size, **_split(kw, FAMILIES[name][0]))
                if setup is None:
                    setup = {key: np.zeros((k,) + v.shape[1:], v.dtype) for key, v in part.items()}
                for key, v in part.items():
                    setup[key][m] = v
        return flow_id, setup

    def draw_jets(self, flow_id, t0, duration):
        """Jets of ``len(flow_id)`` episodes, firing between solver times ``t0 (k,)`` and
        ``t0 + duration``."""
        k = len(flow_id)
        jets = dict(jet_c=np.zeros((k, N_JETS, 2)), jet_f=np.zeros((k, N_JETS, 2)),
                    jet_t0=np.full((k, N_JETS), -1e9), jet_dur=np.ones((k, N_JETS)),
                    jet_s=np.full((k, N_JETS), JET_SIZE))
        for i, (name, kw) in enumerate(self.flow_specs):
            m = np.flatnonzero(flow_id == i)
            fn = FAMILIES[name][1]
            part = fn(self.rng, m.size, 0.0, duration, **_split(kw, fn)) if m.size else None
            if part is not None:
                part["jet_t0"] = np.where(part["jet_t0"] > -1e8, part["jet_t0"] + t0[m, None], -1e9)
                for key, v in part.items():
                    jets[key][m] = v
        return jets

    def reset_envs(self, idx):
        """Restart the copies ``idx``: a stored flow, the robot at rest on the target."""
        idx = np.atleast_1d(idx)
        rows = torch.as_tensor(idx, device=self.dev)
        s, k = self.sim_ns, idx.size
        if self.bank is None:
            flow_id, setup = self.draw(k)
            t0 = np.zeros(k)
            u = torch.zeros(k, 2, s.ny, s.nx, device=self.dev) + torch.as_tensor(
                np.stack([setup["u_inf"], np.zeros(k)], -1), dtype=torch.float32, device=self.dev)[:, :, None, None]
            s.load(rows, u, torch.zeros_like(u), torch.zeros(k))
        else:
            j = torch.as_tensor(self.rng.integers(len(self.bank["t"]), size=k))
            jn = j.numpy()
            flow_id, t0 = self.bank["flow_id"][jn], self.bank["t"][jn]
            setup = {key: self.bank[key][jn] for key in SETUP}
            s.load(rows, self.bank["u"][j], self.bank["f_pen"][j], torch.as_tensor(t0))
        self.configure(rows, flow_id, setup, self.draw_jets(flow_id, t0, self.max_steps * self.step_time))
        s.c[rows], s.U[rows], s.held[rows] = self.origin, 0.0, False
        self.psi[idx] = self.rng.uniform(-np.pi, np.pi, k) if self.random_heading else 0.0
        self.t[idx], self.steps[idx] = 0.0, 0
        self.prev_action[idx], self.acc[idx], self.F_thrust[idx] = 0.0, 0.0, 0.0
        self._p = None

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        B = self.n_envs
        self.psi, self.t, self.steps = np.zeros(B), np.zeros(B), np.zeros(B, dtype=int)
        self.target, self.u_inf = np.zeros(B, complex), np.zeros(B)
        self.flow_id = np.zeros(B, dtype=int)
        self.prev_action = np.zeros((B, 3), dtype=np.float32)
        self.acc, self.F_thrust = np.zeros(B, complex), np.zeros(B, complex)
        self.dead[:] = False
        self.reset_envs(np.arange(B))
        self._started = True
        return self._obs()

    # ------------------------------------------------------------------- step
    def step(self, actions):
        if not self._started:
            raise RuntimeError("call reset() before step()")
        s = self.sim_ns
        if self.dead.any():
            actions = np.where(self.dead[:, None], 0.0, np.asarray(actions, dtype=np.float32).reshape(-1, 3))
        actions = np.clip(np.asarray(actions, dtype=np.float32).reshape(self.n_envs, 3), -1.0, 1.0)
        a_xy = clip_disc(actions[:, 0] + 1j * actions[:, 1])
        self.F_thrust = self.f_max * a_xy * np.exp(1j * self.psi)          # fixed in the ground frame over the step
        thrust = torch.as_tensor(np.stack([self.F_thrust.real, self.F_thrust.imag], -1), dtype=torch.float32,
                                 device=self.dev)
        U0 = s.U.clone()
        for _ in range(self.n_sub):
            s.step(thrust)
        self._p = None
        blown = ~torch.isfinite(s.U).all(1).cpu().numpy()
        if blown.any():
            # the water somewhere moved faster than the time step can carry.  Rare; the copy is
            # restarted and its episode counted as cut short.
            self.blown += int(blown.sum())
            rows = np.flatnonzero(blown)
            self.reset_envs(rows)
            s.U[torch.as_tensor(rows, device=self.dev)] = 0.0
            U0[torch.as_tensor(rows, device=self.dev)] = 0.0
            if not self.auto_reset:
                # nobody restarts it: the copy sits out the rest of the run, held in a fresh
                # flow, and is marked ``dead`` so that data and scores can leave it out
                s.held[torch.as_tensor(rows, device=self.dev)] = True
                self.dead[rows] = True
        self.acc = self._np(s.U - U0) / self.step_time
        self.sim.U = self.vel_ground - self.u_inf
        self.t = self.t + self.step_time
        self.psi = np.angle(np.exp(1j * (self.psi + self.yaw_max * actions[:, 2] * self.step_time)))
        self.prev_action = np.stack([a_xy.real, a_xy.imag, actions[:, 2]], axis=1).astype(np.float32)
        self.steps = self.steps + 1

        d = self.distance
        reward = -d - 0.01 * (np.abs(a_xy) ** 2 + actions[:, 2] ** 2)
        terminated = np.zeros(self.n_envs, dtype=bool)
        out = d > self.bound
        if self.fail_penalty:
            terminated = out
            reward = reward - self.fail_penalty * out
            truncated = (self.steps >= self.max_steps) & ~terminated
        else:
            truncated = (self.steps >= self.max_steps) | out
        if out.any() and not self.auto_reset:
            # nobody restarts it: park the body where it is (a fixed cylinder from here on), so
            # that it does not wander into the obstacle or the fringe.  It stays out of bounds.
            rows = torch.as_tensor(np.flatnonzero(out), device=self.dev)
            s.U[rows], s.held[rows] = 0.0, True
        info = self.privileged()
        info["is_success"] = d < 0.5
        info["out_of_bounds"] = out
        obs = self._obs()
        truncated = truncated | blown
        done = (terminated | truncated) & ~blown           # blown copies have been restarted already
        if self.auto_reset and (done.any() or blown.any()):
            info["final_obs"] = obs.copy()                 # for blown copies: the restarted state
            if done.any():
                self.reset_envs(np.flatnonzero(done))
                obs = self._obs()
        return obs, reward.astype(np.float32), terminated, truncated, info


# ------------------------------------------------------------------------- bank
def build_bank(flows, n_flows=64, n_phases=4, spin=60.0, gap=6.0, seed=0, device=None, progress=None, **solver):
    """Snapshots of developed flow to start episodes from: ``n_flows`` draws of the flow
    settings, each run for ``spin`` time units with the robot held at the target and then
    stored ``n_phases`` times, ``gap`` apart.  Fields are kept in half precision on the CPU."""
    env = NSFSIEnv(n_flows, flows, seed=seed, device=device, auto_reset=False, **solver)
    s = env.sim_ns
    env.reset()
    s.held[:] = True
    total = spin + gap * (n_phases - 1)
    setup, jets = _redraw(env, total)
    env.configure(torch.arange(n_flows, device=env.dev), env.flow_id, setup, jets)
    s.perturb(torch.arange(n_flows, device=env.dev), seed=seed)
    out = {k: [] for k in ("u", "f_pen", "t", "flow_id") + SETUP}
    for phase in range(n_phases):
        for i in range(round((spin if phase == 0 else gap) / s.dt)):
            s.step()
            if progress and i % 200 == 0:
                progress(phase, float(s.t[0]))
        out["u"].append(s.velocity().to(torch.float16).cpu())
        out["f_pen"].append(s.f_pen.to(torch.float16).cpu())
        out["t"].append(s.t.cpu().numpy().copy())
        out["flow_id"].append(env.flow_id.copy())
        for k in SETUP:
            out[k].append(env._setup[k].copy())
    bad = ~torch.isfinite(s.uh.real).flatten(1).all(1).cpu().numpy()
    if bad.any():
        raise FloatingPointError(f"the flow blew up while building the bank, in {bad.sum()} of {n_flows} copies; "
                                 f"their flows: {np.bincount(env.flow_id[bad], minlength=len(env.flow_specs)).tolist()}")
    return {k: (torch.cat(v) if torch.is_tensor(v[0]) else np.concatenate(v)) for k, v in out.items()}


def _redraw(env, duration):
    """Fresh settings for every copy of ``env`` with jets over ``duration`` from now."""
    flow_id, setup = env.draw(env.n_envs)
    env.flow_id, env._setup = flow_id, setup
    return setup, env.draw_jets(flow_id, env.sim_ns.t.cpu().numpy(), duration)


def save_bank(bank, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(bank, path)


def load_bank(path):
    return torch.load(path, weights_only=False)
