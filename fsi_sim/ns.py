"""Batched 2D incompressible Navier-Stokes solver with a free rigid cylinder (PyTorch, GPU).

Model
-----
Viscous fluid of density ``rho`` and kinematic viscosity ``nu`` in a periodic box
``Lx x Ly``, solved for ``B`` independent copies at once::

    du/dt + (u . grad) u = -grad p + nu lap u + f,      div u = 0.

Solids are not meshed.  Inside a solid the fluid velocity is forced to the velocity of the
solid (volume penalisation), which makes the no-slip wall and lets a body shed its own
vortices.  Three kinds of forcing ``f``:

* the robot, a cylinder of radius ``a`` that moves freely (two-way coupled);
* obstacles, cylinders whose motion is prescribed (fixed, or oscillating sideways);
* a fringe: a band at the downstream end of the box where the flow is relaxed to a target
  inflow.  Since the box is periodic, what leaves the band re-enters as clean inflow.
  Copies with ``sponge_y`` set also have such a band along the top and bottom edge, which
  makes the box absorbing on all sides (for still water);
* jets: short pushes on a small patch of fluid, each of which rolls up into a vortex pair.

Numerics
--------
Fourier pseudo-spectral in space (2/3 dealiasing), classical Runge-Kutta in time with the
viscous term integrated exactly (integrating factor).  The nonlinear term is written as
``omega x u`` so that the scalar removed by the projection is the total pressure
``p + |u|^2 / 2``.  After every fluid step the solids are imposed and the field is projected
again (first-order splitting).

Free body, after Gazzola et al., J. Comput. Phys. 230 (2011): the fluid is first advanced
as if the body were fluid; the momentum found inside the body, plus the impulse of the
thrust, gives the new body velocity; the field inside the body is then replaced by it.
For a neutrally buoyant body this conserves momentum exactly and is stable for any time
step; added mass and drag are not modelled, they come out of the flow.

All tensors are float32 on ``device``.  Vectors are ``(..., 2)`` in the box frame, fields
are ``(B, [2,] ny, nx)``.
"""
from __future__ import annotations

import math

import torch


class PenalisedNS:
    def __init__(self, n_envs, nx=512, ny=256, cells=24, re=200.0, dt=0.025, radius=0.5, rho=1.0,
                 n_obstacles=1, n_jets=0, fringe_width=2.5, fringe_rate=4.0, edge=1.0, shrink=1.0,
                 jet_size=0.3, device="cuda"):
        """``cells`` grid cells per body diameter; ``re`` Reynolds number of the body
        diameter at unit speed (``nu = 2 radius / re``); ``edge`` half-width of the smoothed
        solid boundary in cells."""
        self.B, self.nx, self.ny, self.dev = n_envs, nx, ny, torch.device(device)
        self.a, self.rho, self.dt = radius, rho, dt
        self.dx = 2.0 * radius / cells
        self.Lx, self.Ly = nx * self.dx, ny * self.dx
        self.nu = 2.0 * radius / re
        self.eps = edge * self.dx
        self.shrink = shrink * self.dx        # the smoothed wall acts further out than its midline
        self.mass = rho * math.pi * radius ** 2                  # neutrally buoyant
        dev = self.dev
        self.x = (torch.arange(nx, device=dev) * self.dx)[None, None, :]         # (1, 1, nx)
        self.y = (torch.arange(ny, device=dev) * self.dx)[None, :, None]         # (1, ny, 1)
        kx = 2 * math.pi * torch.fft.rfftfreq(nx, self.dx, device=dev)
        ky = 2 * math.pi * torch.fft.fftfreq(ny, self.dx, device=dev)
        self.kx, self.ky = kx[None, None, :], ky[None, :, None]
        k2 = self.kx ** 2 + self.ky ** 2
        self.ik2 = torch.where(k2 > 0, 1.0 / k2.clamp(min=1e-12), torch.zeros_like(k2))
        keep = (kx.abs()[None, :] <= kx.abs().max() * 2 / 3) & (ky.abs()[:, None] <= ky.abs().max() * 2 / 3)
        self.dealias = keep[None].to(torch.float32)
        # projection onto divergence-free fields, with the dealiasing folded in
        self.Pxx = (1.0 - self.kx ** 2 * self.ik2) * self.dealias
        self.Pxy = -self.kx * self.ky * self.ik2 * self.dealias
        self.Pyy = (1.0 - self.ky ** 2 * self.ik2) * self.dealias
        self.E = torch.exp(-self.nu * k2 * dt / 2)               # viscous decay over half a step
        self.E2 = self.E ** 2
        # fringe: relaxation rate, a smooth bump over the last ``fringe_width`` of the box
        s = ((self.x - (self.Lx - fringe_width)) / fringe_width).clamp(0, 1)
        self.lam = fringe_rate * torch.sin(math.pi * s) ** 2     # (1, 1, nx)
        self.band = int(torch.nonzero(self.lam[0, 0] > 0)[0]) if fringe_rate > 0 else nx    # first column of the fringe
        s = ((self.y - (self.Ly - fringe_width / 2)) / (fringe_width / 2)).clamp(0, 1) \
            + ((fringe_width / 2 - self.y) / (fringe_width / 2)).clamp(0, 1)
        self.lam_y = fringe_rate * torch.sin(math.pi / 2 * s) ** 2          # (1, ny, 1)
        self.K, self.J, self.jet_size = n_obstacles, n_jets, jet_size
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, u_inf=1.0, noise=0.02, seed=0):
        """Uniform stream ``u_inf`` (number, or ``(B, 2)``) plus weak random eddies that break
        the symmetry; the body at rest in the middle of the box, no obstacles."""
        B, dev = self.B, self.dev
        if isinstance(u_inf, (int, float)):
            u_inf = [float(u_inf), 0.0]
        self.u_inf = torch.as_tensor(u_inf, dtype=torch.float32, device=dev).expand(B, 2).clone()
        self.uh = torch.fft.rfft2(self.u_inf[:, :, None, None].expand(B, 2, self.ny, self.nx).contiguous())
        self.perturb(torch.arange(B, device=dev), noise, seed)
        self.c = torch.tensor([self.Lx / 2, self.Ly / 2], device=dev).repeat(B, 1)   # body centre
        self.U = torch.zeros(B, 2, device=dev)                                       # body velocity
        self.held = torch.ones(B, dtype=torch.bool, device=dev)     # held bodies follow ``U`` as prescribed
        self.obs_c = torch.zeros(B, self.K, 2, device=dev)
        self.obs_r = torch.zeros(B, self.K, device=dev)             # radius 0: absent
        self.obs_amp = torch.zeros(B, self.K, device=dev)           # sideways oscillation  y0 + amp sin(w t + ph)
        self.obs_w = torch.zeros(B, self.K, device=dev)
        self.obs_ph = torch.zeros(B, self.K, device=dev)
        self.sponge_y = torch.zeros(B, dtype=torch.bool, device=dev)
        # jets: force per unit area ``jet_f`` at its peak, on a Gaussian patch of radius ``jet_s`` at ``jet_c``,
        # switched on smoothly from ``jet_t0`` for ``jet_dur``
        self.jet_c = torch.zeros(B, self.J, 2, device=dev)
        self.jet_f = torch.zeros(B, self.J, 2, device=dev)
        self.jet_t0 = torch.full((B, self.J), -1e9, device=dev)
        self.jet_dur = torch.ones(B, self.J, device=dev)
        self.jet_s = torch.full((B, self.J), self.jet_size, device=dev)       # radius of the patch
        self.t = torch.zeros(B, device=dev)
        self.f_pen = torch.zeros(B, 2, self.ny, self.nx, device=dev)
        self.F_body = torch.zeros(B, 2, device=dev)                 # force of the fluid on the body, last step
        self.F_obs = torch.zeros(B, self.K, 2, device=dev)
        self._static, self._jet = None, None

    def perturb(self, rows, amplitude=0.02, seed=0):
        """Add weak random eddies (rms speed ``amplitude``, about two body diameters across)
        to copies ``rows``.  Without them a symmetric flow takes very long to start shedding."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        psi = torch.randn(len(rows), self.ny, self.nx, generator=g).to(self.dev)
        psih = torch.fft.rfft2(psi) * torch.exp(-(self.kx ** 2 + self.ky ** 2) / (2 * (2 * math.pi / 2.0) ** 2))
        uh = torch.stack([1j * self.ky * psih, -1j * self.kx * psih], 1)
        rms = torch.fft.irfft2(uh, s=(self.ny, self.nx)).pow(2).mean((1, 2, 3), keepdim=True).sqrt()
        self.uh[rows] = self.uh[rows] + amplitude * uh / rms.clamp(min=1e-12)

    def set_obstacles(self, centre, radius, amp=None, omega=None, phase=None):
        self.obs_c, self.obs_r = centre.to(self.dev).float(), radius.to(self.dev).float()
        for name, v in (("obs_amp", amp), ("obs_w", omega), ("obs_ph", phase)):
            setattr(self, name, torch.zeros_like(self.obs_r) if v is None else v.to(self.dev).float())
        self._static = None

    # ---------------------------------------------------------------- solids
    def disc(self, centre, radius):
        """Smoothed indicator of discs: ``centre (B, 2)``, ``radius (B,)`` -> ``(B, ny, nx)``."""
        ddx = torch.remainder(self.x - centre[:, 0, None, None] + self.Lx / 2, self.Lx) - self.Lx / 2
        ddy = torch.remainder(self.y - centre[:, 1, None, None] + self.Ly / 2, self.Ly) - self.Ly / 2
        r = torch.sqrt(ddx ** 2 + ddy ** 2)
        return 0.5 * (1.0 - torch.tanh((r - (radius[:, None, None] - self.shrink)) / self.eps))

    def _obstacles(self):
        """Indicator of each obstacle ``(B, K, ny, nx)`` and its velocity ``(B, K, 2)`` now."""
        if self.K == 0:
            return torch.zeros(self.B, 0, self.ny, self.nx, device=self.dev), self.obs_c
        moving = bool((self.obs_amp != 0).any())
        if not moving and self._static is not None:
            return self._static
        ph = self.obs_w * self.t[:, None] + self.obs_ph
        c = self.obs_c.clone()
        c[..., 1] += self.obs_amp * torch.sin(ph)
        v = torch.zeros_like(c)
        v[..., 1] = self.obs_amp * self.obs_w * torch.cos(ph)
        chi = torch.stack([self.disc(c[:, k], self.obs_r[:, k]) * (self.obs_r[:, k] > 0)[:, None, None]
                           for k in range(self.K)], 1)
        out = (chi, v)
        if not moving:
            self._static = out
        return out

    def _jets(self):
        """Force field of the jets that are on now, ``(B, 2, ny, nx)``, or ``None``.  At most
        one jet per copy acts at a time (the first one in the list that is on)."""
        if self.J == 0:
            return None
        s = (self.t[:, None] - self.jet_t0) / self.jet_dur
        on = (s > 0) & (s < 1)
        if not bool(on.any()):
            return None
        b = torch.arange(self.B, device=self.dev)
        j = on.float().argmax(1)
        amp = torch.sin(math.pi * s[b, j].clamp(0, 1)) ** 2 * on.any(1)
        c, f = self.jet_c[b, j], self.jet_f[b, j] * amp[:, None]
        ddx = torch.remainder(self.x - c[:, 0, None, None] + self.Lx / 2, self.Lx) - self.Lx / 2
        ddy = torch.remainder(self.y - c[:, 1, None, None] + self.Ly / 2, self.Ly) - self.Ly / 2
        g = torch.exp(-(ddx ** 2 + ddy ** 2) / (2 * self.jet_s[b, j, None, None] ** 2))
        return g[:, None] * f[:, :, None, None]

    # ------------------------------------------------------------------ fluid
    def _project(self, fh):
        """Divergence-free part of a field given in Fourier space, dealiased."""
        return torch.stack([self.Pxx * fh[:, 0] + self.Pxy * fh[:, 1],
                            self.Pxy * fh[:, 0] + self.Pyy * fh[:, 1]], 1)

    def _forcing(self, uh, extra=None):
        """Everything on the right-hand side except viscosity and the pressure gradient,
        in physical space, and the velocity field itself."""
        s = (self.ny, self.nx)
        u = torch.fft.irfft2(uh, s=s)
        w = torch.fft.irfft2(1j * (self.kx * uh[:, 1] - self.ky * uh[:, 0]), s=s)
        f = torch.stack([u[:, 1] * w, -u[:, 0] * w], 1)
        if self.sponge_y.any():
            lam = self.lam + self.lam_y * self.sponge_y[:, None, None]
            f = f + lam[:, None] * (self.u_inf[:, :, None, None] - u)
        elif self.band < self.nx:                             # the fringe only covers the last columns
            b = self.band
            f[..., b:] += self.lam[:, None, :, b:] * (self.u_inf[:, :, None, None] - u[..., b:])
        if self._jet is not None:
            f = f + self._jet
        if extra is not None:
            f = f + extra
        return f, u

    def _rhs(self, uh):
        f, _ = self._forcing(uh)
        return self._project(torch.fft.rfft2(f))

    def step(self, thrust=None):
        """Advance every copy by ``dt``.  ``thrust (B, 2)`` is the force on the free bodies."""
        dt, E, E2 = self.dt, self.E, self.E2
        uh = self.uh
        self._jet = self._jets()
        k1 = dt * self._rhs(uh)
        k2 = dt * self._rhs(E * (uh + k1 / 2))
        k3 = dt * self._rhs(E * uh + k2 / 2)
        k4 = dt * self._rhs(E2 * uh + E * k3)
        uh = E2 * uh + (E2 * k1 + 2 * E * (k2 + k3) + k4) / 6
        self.t = self.t + dt

        # solids: momentum of the fluid inside the body gives the body its new velocity
        u = torch.fft.irfft2(uh, s=(self.ny, self.nx))
        cell = self.rho * self.dx ** 2
        chi = self.disc(self.c, torch.full((self.B,), self.a, device=self.dev))
        m = chi.sum((1, 2))
        mom = (chi[:, None] * u).sum((2, 3))                       # (B, 2), in cells
        U_free = mom / m[:, None]
        if thrust is not None:
            U_free = U_free + dt * thrust / self.mass
        U_new = torch.where(self.held[:, None], self.U, U_free)
        # force of the fluid on the body: the momentum the fluid inside the body gained in
        # this step, relative to the body it replaces.  Free body: mass * dU/dt - thrust.
        self.F_body = cell * (mom - m[:, None] * self.U) / dt
        du = chi[:, None] * (U_new[:, :, None, None] - u)
        chi_o, v_o = self._obstacles()
        for k in range(self.K):
            d_k = chi_o[:, k, None] * (v_o[:, k, :, None, None] - u)
            self.F_obs[:, k] = -cell * d_k.sum((2, 3)) / dt
            du = du + d_k
        self.f_pen = du / dt
        self.uh = self._project(torch.fft.rfft2(u + du))
        self.c = self.c + dt * 0.5 * (self.U + U_new)      # not wrapped: the box is periodic, the path is not
        self.U = U_new

    def load(self, rows, u, f_pen, t):
        """Put stored flow fields ``u, f_pen (k, 2, ny, nx)`` and clock ``t (k,)`` into copies ``rows``."""
        self.uh[rows] = torch.fft.rfft2(u.to(self.dev).float())
        self.f_pen[rows] = f_pen.to(self.dev).float()
        self.t[rows] = t.to(self.dev).float()
        self._static = None

    # ------------------------------------------------------------ diagnostics
    def velocity(self):
        return torch.fft.irfft2(self.uh, s=(self.ny, self.nx))

    def vorticity(self):
        return torch.fft.irfft2(1j * (self.kx * self.uh[:, 1] - self.ky * self.uh[:, 0]), s=(self.ny, self.nx))

    def pressure(self):
        """Static pressure ``(B, ny, nx)`` with zero mean over the box, from the forces
        acting now (the solids enter through the force that kept them rigid in the last step)."""
        self._jet = self._jets()
        f, u = self._forcing(self.uh, self.f_pen)
        fh = torch.fft.rfft2(f) * self.dealias
        total = torch.fft.irfft2(-1j * (self.kx * fh[:, 0] + self.ky * fh[:, 1]) * self.ik2, s=(self.ny, self.nx))
        p = total - 0.5 * (u ** 2).sum(1)
        self.u_now = u                                   # the velocity field this pressure belongs to
        return self.rho * (p - p.mean((1, 2), keepdim=True))

    def sample(self, field, pts):
        """Bilinear interpolation of ``field (B, ny, nx)`` at ``pts (B, n, 2)`` (periodic)."""
        gx, gy = pts[..., 0] / self.dx, pts[..., 1] / self.dx
        i0, j0 = torch.floor(gx).long(), torch.floor(gy).long()
        fx, fy = gx - i0, gy - j0
        b = torch.arange(self.B, device=self.dev)[:, None]

        def at(j, i):
            return field[b, torch.remainder(j, self.ny), torch.remainder(i, self.nx)]
        return ((1 - fx) * (1 - fy) * at(j0, i0) + fx * (1 - fy) * at(j0, i0 + 1)
                + (1 - fx) * fy * at(j0 + 1, i0) + fx * fy * at(j0 + 1, i0 + 1))

    def ring(self, angles, standoff=2.0):
        """Points at ``angles (B, n)`` around the body, ``standoff`` cells off its surface."""
        r = self.a + standoff * self.dx
        return self.c[:, None, :] + r * torch.stack([torch.cos(angles), torch.sin(angles)], -1)

    def surface_pressure(self, angles, standoff=2.0):
        return self.sample(self.pressure(), self.ring(angles, standoff))
