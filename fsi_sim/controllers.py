"""Hand-written controllers for :class:`fsi_sim.vec_env.BatchedFSIEnv`.

They bracket what a learned policy can achieve on the station-keeping task:

* :class:`PDController` and :class:`DOBController` (C0) are reactive and use
  only what the robot has on board: the observation vector and constants of
  its own body.
* :class:`MPCController` (C4) is privileged: it plans with a copy of the true
  simulator state, so it knows where every vortex is and where it will go.

All of them are batched: ``act(obs, env)`` maps observations ``(B, n_obs)`` to
actions ``(B, 3)``.  Onboard controllers read ``env`` only in ``reset`` (for
constants such as the thrust limit); the planner also reads its state.
"""
from __future__ import annotations

import numpy as np

from .core import CylinderVortexSim
from .vec_env import clip_disc


def _unpack(obs, n_sensors):
    """Split an observation batch into complex body-frame vectors."""
    k = n_sensors
    acc = obs[:, k] + 1j * obs[:, k + 1]
    tgt = obs[:, k + 2] + 1j * obs[:, k + 3]
    prev = obs[:, k + 4] + 1j * obs[:, k + 5]
    return obs[:, :k], acc.astype(complex), tgt.astype(complex), prev.astype(complex)


def _action(a_body, yaw=0.0):
    """Assemble ``(B, 3)`` actions from complex body-frame thrust and a yaw command."""
    out = np.empty((a_body.shape[0], 3), dtype=np.float32)
    out[:, 0], out[:, 1], out[:, 2] = a_body.real, a_body.imag, yaw
    return out


class ZeroController:
    """No thrust: how far the flow carries a passive body."""
    privileged = False

    def reset(self, env):
        pass

    def act(self, obs, env=None):
        return np.zeros((obs.shape[0], 3), dtype=np.float32)


class DOBController:
    """C0: PD on the target vector plus a disturbance observer.

    The observer uses Newton's law on board.  The IMU gives the acceleration
    and the robot knows the thrust it applied, so the force of the water is

        d = (m + m_added) * acceleration - thrust,

    which it low-pass filters (``alpha`` = weight of the newest sample) and
    cancels.  The estimate is always one control step old; the controller
    cannot know what the water will do next.  ``alpha = 0`` gives plain PD.

    Velocity over ground is not observed, so it is taken from the change of the
    target vector between steps (the target is fixed while station keeping).
    The controller itself never turns, but it stays correct if something else
    adds a yaw command: it reads the yaw it was given from the observation and
    rotates last step's vectors into the current body frame.

    ``kp``, ``kd`` and ``alpha`` may be arrays with one value per environment.
    """
    privileged = False

    def __init__(self, kp=4.0, kd=5.0, alpha=1.0):
        self.kp, self.kd, self.alpha = kp, kd, alpha

    def reset(self, env):
        self.n_sensors, self.f_max, self.step_time = env.n_sensors, env.f_max, env.step_time
        self.yaw_max = env.yaw_max
        self.m_total = env.sim.p.mass + env.sim.p.added_mass
        self.prev_tgt = None
        self.d_hat = np.zeros(env.n_envs, dtype=complex)

    def force(self, obs):
        """Commanded thrust in the body frame, before the thrust limit."""
        _, acc, tgt, prev = _unpack(obs, self.n_sensors)
        # the body frame turned by this angle during the last step
        turn = np.exp(-1j * self.yaw_max * obs[:, self.n_sensors + 6] * self.step_time)
        if self.prev_tgt is None:
            vel = np.zeros_like(tgt)
        else:
            vel = -(tgt - self.prev_tgt * turn) / self.step_time
            d_meas = self.m_total * acc - self.f_max * prev * turn
            self.d_hat = (1.0 - self.alpha) * self.d_hat * turn + self.alpha * d_meas
        self.prev_tgt = tgt
        return self.kp * tgt - self.kd * vel - self.d_hat

    def act(self, obs, env=None):
        return _action(clip_disc(self.force(obs) / self.f_max))


class PDController(DOBController):
    """PD only: no estimate of the force of the water (not even its mean)."""

    def __init__(self, kp=4.0, kd=5.0):
        super().__init__(kp, kd, alpha=0.0)


class MPCController:
    """C4: sampling-based planner on the true simulator (privileged upper bound).

    Each control step it copies the true state ``n_samples`` times, rolls every
    copy ``horizon`` steps ahead with a different thrust sequence, and keeps a
    cost-weighted average of the sequences (MPPI).  A sequence is a correction
    added to a PD law evaluated along the rollout, so the search only has to
    find the anticipatory part of the thrust.

    cost = sum over the horizon of |position error|^2 + w_effort |a|^2,
           plus w_vel |velocity over ground|^2 at the end.
    """
    privileged = True

    def __init__(self, horizon=8, n_samples=64, sigma=0.5, rho=0.7, temperature=0.1,
                 kp=4.0, kd=5.0, w_effort=0.0, w_vel=1.0, n_iter=1, plan_dt=None,
                 plan_n_sub=None, seed=0):
        self.H, self.K, self.sigma, self.rho, self.temp = horizon, n_samples, sigma, rho, temperature
        self.kp, self.kd, self.w_effort, self.w_vel, self.n_iter = kp, kd, w_effort, w_vel, n_iter
        self.plan_dt, self.plan_n_sub = plan_dt, plan_n_sub
        self.rng = np.random.default_rng(seed)

    def reset(self, env):
        self.sim = CylinderVortexSim(env.sim.p)
        self.v = np.zeros((env.n_envs, self.H), dtype=complex)
        self.dt = env.dt if self.plan_dt is None else self.plan_dt
        self.n_sub = env.n_sub if self.plan_n_sub is None else self.plan_n_sub
        if abs(self.dt * self.n_sub - env.step_time) > 1e-12:
            raise ValueError("planner step must equal the control step of the environment")

    def _noise(self, B):
        xi = self.rng.standard_normal((B, self.K, self.H)) + 1j * self.rng.standard_normal(
            (B, self.K, self.H))
        eps = np.empty_like(xi)
        eps[:, :, 0] = xi[:, :, 0]
        for h in range(1, self.H):
            eps[:, :, h] = self.rho * eps[:, :, h - 1] + np.sqrt(1 - self.rho ** 2) * xi[:, :, h]
        eps *= self.sigma
        eps[:, 0, :] = 0.0                      # first sample: the current plan itself
        return eps

    def _rollout(self, env, cand):
        """Cost of every candidate; ``cand`` has shape ``(B, K, H)``."""
        B, K, H = cand.shape
        c, U, z, gamma = env.sim.copy_state(repeat=K)
        u_inf, t0, target = (np.repeat(x, K) for x in (env.u_inf, env.t, env.target))
        cand = cand.reshape(B * K, H)
        sim, step = self.sim, env.step_time
        sim.reset(c, U, z, gamma)
        cost = np.zeros(B * K)
        for h in range(H):
            err = target - (sim.c + u_inf * (t0 + h * step))
            a = clip_disc((self.kp * err - self.kd * (sim.U + u_inf)) / env.f_max + cand[:, h])
            sim.step(env.f_max * a, self.dt, self.n_sub)
            err = target - (sim.c + u_inf * (t0 + (h + 1) * step))
            cost += np.abs(err) ** 2 + self.w_effort * np.abs(a) ** 2
        cost += self.w_vel * np.abs(sim.U + u_inf) ** 2
        return cost.reshape(B, K)

    def act(self, obs, env):
        B = env.n_envs
        self.v = np.concatenate([self.v[:, 1:], self.v[:, -1:]], axis=1)   # shift the plan
        for _ in range(self.n_iter):
            cand = self.v[:, None, :] + self._noise(B)
            cost = self._rollout(env, cand)
            spread = cost.max(1, keepdims=True) - cost.min(1, keepdims=True) + 1e-12
            w = np.exp(-(cost - cost.min(1, keepdims=True)) / (self.temp * spread))
            w /= w.sum(1, keepdims=True)
            self.v = (w[:, :, None] * cand).sum(1)
        err = env.target - env.pos_ground
        a = clip_disc((self.kp * err - self.kd * env.vel_ground) / env.f_max + self.v[:, 0])
        return _action(a * np.exp(-1j * env.psi))


class ForesightController:
    """Upper bracket where planning in the simulator is too costly (viscous flow): a planner
    that is told the force the water is going to apply.

    ``force`` ``(T, B)`` complex, ground frame: the force of the water in every control step
    of the same episodes, recorded in an earlier pass (with any controller that held
    station, so that the water met the body in about the same place).  By the definition
    of that force, ``(mass + added mass) * acceleration = thrust + force`` exactly, so the
    plan is made on a point mass: the thrust sequence over ``horizon`` steps, each within
    the thrust limit, that keeps the squared distance from the target smallest (projected
    gradient, warm-started from the last plan).

    It is not a true upper bound: the recorded force changes a little when the body moves
    differently.  Feeding a pass its own predecessor's record closes that gap.
    """
    privileged = True

    def __init__(self, force, horizon=16, w_vel=0.5, n_iter=60):
        self.force, self.H, self.w_vel, self.n_iter = np.asarray(force), horizon, w_vel, n_iter

    def reset(self, env):
        H, T = self.H, env.step_time
        self.m, self.f_max = env.sim.p.mass + env.sim.p.added_mass, env.f_max
        h, j = np.arange(1, H + 1)[:, None], np.arange(H)[None, :]
        C = np.where(j < h, T ** 2 * (h - j - 0.5), 0.0) / self.m          # position after h steps <- thrust in step j
        self.A = np.vstack([C, np.sqrt(self.w_vel) * np.full((1, H), T / self.m)])   # last row: final velocity
        self.lip = 2 * np.linalg.eigvalsh(self.A.T @ self.A).max()
        self.lead = np.arange(1, H + 1) * T
        self.u = np.zeros((env.n_envs, H), dtype=complex)

    def act(self, obs, env):
        H, k = self.H, int(env.steps[0])
        f = np.zeros((env.n_envs, H), dtype=complex)
        n = max(0, min(H, self.force.shape[0] - k))
        f[:, :n] = self.force[k:k + n].T
        x0, v0 = env.pos_ground - env.target, env.vel_ground
        # what happens with no thrust at all
        free = np.concatenate([x0[:, None] + v0[:, None] * self.lead, np.sqrt(self.w_vel) * v0[:, None]], 1) \
            + f @ self.A.T
        u = np.concatenate([self.u[:, 1:], self.u[:, -1:]], 1)             # warm start: last plan, shifted
        y, t = u.copy(), 1.0
        for _ in range(self.n_iter):                                       # accelerated projected gradient
            g = 2 * (free + y @ self.A.T) @ self.A
            new = y - g / self.lip
            new = self.f_max * new / np.maximum(self.f_max, np.abs(new))
            t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            y, u, t = new + (t - 1) / t_new * (new - u), new, t_new
        self.u = u
        return _action(u[:, 0] / self.f_max * np.exp(-1j * env.psi))
