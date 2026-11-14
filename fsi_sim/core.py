"""Batched potential-flow FSI core: a free circular cylinder among point vortices.

Model
-----
2D inviscid, incompressible fluid of density ``rho`` that is at rest at infinity.
A rigid circular cylinder (radius ``a``, mass ``mass``) translates freely with
velocity ``U``.  ``N`` free point vortices of circulation ``gamma_k`` sit outside
it.  The no-penetration condition is enforced exactly with the circle theorem:
each vortex has an image ``-gamma_k`` at the inverse point and ``+gamma_k`` at
the centre, so the circulation around the cylinder stays zero.

All 2-vectors are stored as complex numbers ``x + 1j*y``.  Arrays are batched:
``c, U`` have shape ``(B,)``; ``z, gamma`` have shape ``(B, N)``.

With ``zeta = z - c`` the complex velocity ``w = u - 1j*v`` at a field point is

    w = U a^2/zeta^2
        + sum_k gamma_k/(2 pi i) [ 1/(zeta-zeta_k) - 1/(zeta-zeta_k*) + 1/zeta ],
    zeta_k* = a^2 / conj(zeta_k).

Surface pressure comes from the unsteady Bernoulli equation in the lab frame,
``p - p_inf = -rho (dphi/dt + |u|^2/2)``.  Integrating it over the surface gives
the hydrodynamic force in closed form (checked against numerical quadrature in
``tests/test_physics.py``):

    F_hydro = -M_a dU/dt + F_v,      M_a = rho pi a^2,
    F_v = i rho sum_k gamma_k [ u_k^body + a^2 conj(zdot_k - U)/conj(zeta_k)^2 ],

where ``u_k^body`` is the velocity induced at vortex ``k`` by the cylinder (its
dipole and all image vortices) and ``zdot_k`` is the velocity the vortex is
actually advected with.  ``F_v`` does not depend on ``dU/dt``, so the body
acceleration is obtained explicitly.

A constant background stream needs no extra physics: by Galilean invariance it
is the same problem seen from a frame moving with the stream.  The environment
layer does that change of frame; this module always works in the fluid frame.

Not part of potential flow, added as models:
* a quadratic drag ``-0.5 rho cd (2a) |V| V`` on the velocity ``V`` of the body
  relative to the ambient flow at its centre (set ``cd=0`` to switch it off);
* a small core ``delta`` that regularises vortex-vortex advection only;
* vortices that get closer than ``eps_wall * a`` to the wall are pushed back out.
The cylinder sheds no vorticity of its own.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TWO_PI_I = 2j * np.pi


@dataclass
class BodyParams:
    a: float = 0.5            # cylinder radius
    rho: float = 1.0          # fluid density
    mass: float | None = None  # body mass per unit span; None -> neutrally buoyant
    cd: float = 1.0           # quadratic drag coefficient (model, not potential flow)
    delta: float = 0.05       # vortex core radius for vortex-vortex advection
    eps_wall: float = 0.05    # minimum vortex clearance from the wall, in units of a

    def __post_init__(self):
        if self.mass is None:
            self.mass = self.rho * np.pi * self.a ** 2

    @property
    def added_mass(self) -> float:
        return self.rho * np.pi * self.a ** 2


class CylinderVortexSim:
    """State and dynamics of ``B`` independent cylinder + vortex systems."""

    def __init__(self, params: BodyParams | None = None):
        self.p = params or BodyParams()
        self.c = self.U = self.z = self.gamma = None
        self.t = 0.0
        # diagnostics of the latest state (filled by reset/step)
        self.Udot = self.zdot = self.F_vortex = self.F_drag = self.F_ext = None

    # ------------------------------------------------------------------ state
    def reset(self, c, U, z, gamma):
        self.c = np.atleast_1d(np.asarray(c, dtype=complex)).copy()
        self.U = np.atleast_1d(np.asarray(U, dtype=complex)).copy()
        self.z = np.atleast_2d(np.asarray(z, dtype=complex)).copy()
        self.gamma = np.atleast_2d(np.asarray(gamma, dtype=float)).copy()
        self.t = 0.0
        self._push_out()
        self._refresh(np.zeros_like(self.c))

    @property
    def batch(self) -> int:
        return self.c.shape[0]

    def set_rows(self, idx, c, U, z, gamma):
        """Overwrite the state of the batch rows ``idx`` (e.g. to restart only
        the episodes that ended).  The external force of those rows is zeroed."""
        self.c[idx], self.U[idx] = c, U
        self.z[idx], self.gamma[idx] = z, gamma
        f_ext = self.F_ext.copy()
        f_ext[idx] = 0.0
        self._push_out()
        self._refresh(f_ext)

    def copy_state(self, idx=slice(None), repeat=1):
        """``(c, U, z, gamma)`` of rows ``idx``, each repeated ``repeat`` times in
        a row (for planners that branch several futures from one state)."""
        return tuple(np.repeat(x[idx], repeat, axis=0)
                     for x in (self.c, self.U, self.z, self.gamma))

    # --------------------------------------------------------------- dynamics
    def _vortex_velocity(self, c, U, z):
        """Advection velocity of every vortex and the body-induced part of it."""
        a2 = self.p.a ** 2
        zeta = z - c[:, None]
        k = self.gamma / TWO_PI_I
        z_img = a2 / np.conj(zeta)
        d_img = zeta[:, :, None] - z_img[:, None, :]
        w_body = (U[:, None] * a2 / zeta ** 2
                  - (k[:, None, :] / d_img).sum(-1)
                  + k.sum(-1, keepdims=True) / zeta)
        d = zeta[:, :, None] - zeta[:, None, :]
        w_vv = (k[:, None, :] * np.conj(d) / (np.abs(d) ** 2 + self.p.delta ** 2)).sum(-1)
        return np.conj(w_body + w_vv), np.conj(w_body)

    def _forces(self, c, U, z, zdot, u_body):
        p = self.p
        zeta = z - c[:, None]
        F_v = 1j * p.rho * (self.gamma * (
            u_body + p.a ** 2 * np.conj(zdot - U[:, None]) / np.conj(zeta) ** 2)).sum(-1)
        u_amb = np.conj((self.gamma / TWO_PI_I / (-zeta)).sum(-1))
        v_rel = U - u_amb
        F_d = -0.5 * p.rho * p.cd * (2 * p.a) * np.abs(v_rel) * v_rel
        return F_v, F_d

    def _deriv(self, c, U, z, f_ext):
        zdot, u_body = self._vortex_velocity(c, U, z)
        F_v, F_d = self._forces(c, U, z, zdot, u_body)
        Udot = (F_v + F_d + f_ext) / (self.p.mass + self.p.added_mass)
        return U, Udot, zdot

    def _push_out(self):
        r_min = self.p.a * (1.0 + self.p.eps_wall)
        zeta = self.z - self.c[:, None]
        r = np.abs(zeta)
        inside = r < r_min
        if inside.any():
            safe = np.where(r > 0, r, 1.0)
            unit = np.where(r > 0, zeta / safe, 1.0)
            self.z = np.where(inside, self.c[:, None] + unit * r_min, self.z)

    def _refresh(self, f_ext):
        zdot, u_body = self._vortex_velocity(self.c, self.U, self.z)
        F_v, F_d = self._forces(self.c, self.U, self.z, zdot, u_body)
        self.zdot, self.F_vortex, self.F_drag, self.F_ext = zdot, F_v, F_d, f_ext
        self.Udot = (F_v + F_d + f_ext) / (self.p.mass + self.p.added_mass)

    def step(self, f_ext, dt: float, n_sub: int = 1):
        """Advance by ``dt * n_sub`` with RK4, holding the external force fixed."""
        f_ext = np.broadcast_to(np.asarray(f_ext, dtype=complex), self.c.shape).copy()
        for _ in range(n_sub):
            c, U, z = self.c, self.U, self.z
            k1 = self._deriv(c, U, z, f_ext)
            k2 = self._deriv(c + 0.5 * dt * k1[0], U + 0.5 * dt * k1[1], z + 0.5 * dt * k1[2], f_ext)
            k3 = self._deriv(c + 0.5 * dt * k2[0], U + 0.5 * dt * k2[1], z + 0.5 * dt * k2[2], f_ext)
            k4 = self._deriv(c + dt * k3[0], U + dt * k3[1], z + dt * k3[2], f_ext)
            self.c = c + dt / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            self.U = U + dt / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            self.z = z + dt / 6.0 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            self._push_out()
            self.t += dt
        self._refresh(f_ext)

    # ------------------------------------------------------------ observables
    @property
    def F_added_mass(self):
        return -self.p.added_mass * self.Udot

    @property
    def F_hydro(self):
        """Pressure force on the body (potential flow part, drag model excluded)."""
        return self.F_added_mass + self.F_vortex

    def field(self, zeta_pts, Udot=None, zdot=None):
        """Lab-frame velocity ``u + 1j*v`` and pressure ``p - p_inf`` at points
        given relative to the cylinder centre, shape ``(B, S)``."""
        p = self.p
        a2 = p.a ** 2
        Udot = self.Udot if Udot is None else Udot
        zdot = self.zdot if zdot is None else zdot
        U = self.U[:, None]
        zs = np.asarray(zeta_pts, dtype=complex)
        zeta = self.z - self.c[:, None]
        k = (self.gamma / TWO_PI_I)[:, None, :]
        z_img = a2 / np.conj(zeta)
        z_img_dot = self.U[:, None] - a2 * np.conj(zdot - self.U[:, None]) / np.conj(zeta) ** 2
        dk = zs[:, :, None] - zeta[:, None, :]
        di = zs[:, :, None] - z_img[:, None, :]
        inv_s = 1.0 / zs
        w = U * a2 * inv_s ** 2 + (k * (1.0 / dk - 1.0 / di)).sum(-1) + k.sum(-1) * inv_s
        F_t = (-Udot[:, None] * a2 * inv_s - U ** 2 * a2 * inv_s ** 2
               + (k * (-zdot[:, None, :] / dk + z_img_dot[:, None, :] / di)).sum(-1)
               - k.sum(-1) * U * inv_s)
        pressure = -p.rho * (F_t.real + 0.5 * np.abs(w) ** 2)
        return np.conj(w), pressure

    def surface_pressure(self, theta):
        """``p - p_inf`` at surface angles ``theta`` (lab-frame angles), shape ``(B, S)``."""
        theta = np.broadcast_to(np.asarray(theta, dtype=float), (self.batch, np.shape(theta)[-1]))
        return self.field(self.p.a * np.exp(1j * theta))[1]

    def surface_slip(self, theta):
        """Tangential velocity of the fluid relative to the body at surface angles ``theta``
        (counter-clockwise positive), shape ``(B, S)``: what a surface flow sensor responds
        to (the normal component vanishes on the surface)."""
        theta = np.broadcast_to(np.asarray(theta, dtype=float), (self.batch, np.shape(theta)[-1]))
        e = np.exp(1j * theta)
        u_rel = self.field(self.p.a * e)[0] - self.U[:, None]
        return (u_rel * np.conj(1j * e)).real

    def self_pressure(self, theta):
        """Part of the surface pressure fixed by the body's own ``U`` and ``dU/dt``
        alone, i.e. what the sensors would read with no vortices present."""
        theta = np.broadcast_to(np.asarray(theta, dtype=float), (self.batch, np.shape(theta)[-1]))
        s = np.exp(-1j * theta)
        U, Udot = self.U[:, None], self.Udot[:, None]
        phi_t = (-Udot * self.p.a * s - U ** 2 * s ** 2).real
        return -self.p.rho * (phi_t + 0.5 * np.abs(U) ** 2)

    def momentum(self):
        """Linear momentum of body plus fluid; conserved when no external force acts."""
        p = self.p
        zeta = self.z - self.c[:, None]
        impulse = -1j * p.rho * (self.gamma * (
            self.c[:, None] + zeta - p.a ** 2 / np.conj(zeta))).sum(-1)
        return (p.mass + p.added_mass) * self.U + impulse
