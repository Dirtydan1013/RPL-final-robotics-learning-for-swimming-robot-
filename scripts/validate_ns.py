"""Compare the viscous-flow solver with what is known about a cylinder (needs a GPU, 3 minutes).

    python scripts/validate_ns.py

* A fixed cylinder in a stream: drag coefficient and shedding frequency (Strouhal number).
  Published values for an unbounded stream: Cd 1.33 to 1.38 and St 0.164 to 0.166 at
  Re = 100; Cd 1.33 to 1.36 and St 0.195 to 0.20 at Re = 200.  Our box repeats sideways
  every 10.7 diameters, which speeds the flow past the cylinder up and adds roughly 8 % to
  the drag and 5 % to the frequency.
* A free cylinder pushed from rest in still water: its first acceleration against
  ``thrust / (mass + added mass)`` of potential flow.
* A cylinder towed through still water: the force and the pressure must not jitter as the
  body crosses grid cells.
"""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim.ns import PenalisedNS                                 # noqa: E402


def frequency(t, y):
    y = y - y.mean()
    i = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    tc = t[i] - y[i] * (t[i + 1] - t[i]) / (y[i + 1] - y[i])
    return 1.0 / np.diff(tc).mean() if len(tc) > 2 else float("nan")


def fixed(re, T=160.0, **kw):
    s = PenalisedNS(1, re=re, n_obstacles=0, **kw)
    s.reset(u_inf=1.0, noise=0.05)
    n = int(T / s.dt)
    F = np.zeros((n, 2))
    t0 = time.time()
    for i in range(n):
        s.step()
        F[i] = s.F_body[0].cpu().numpy()
    t = np.arange(n) * s.dt
    late = t > 0.6 * T
    cd, cl = 2 * F[late, 0], 2 * F[late, 1]
    print(f"fixed cylinder, Re = {re:.0f}, {round(1 / s.dx)} cells per diameter, box {s.Lx:.1f} x {s.Ly:.1f}: "
          f"Cd {cd.mean():.3f}, lift rms {cl.std():.3f}, St {frequency(t[late], cl):.3f}  ({time.time() - t0:.0f} s)",
          flush=True)


def pushed():
    s = PenalisedNS(1, nx=256, ny=256, n_obstacles=0, fringe_rate=0.0)
    s.reset(u_inf=0.0, noise=0.0)
    s.held[:] = False
    thrust = torch.tensor([[0.5, 0.0]], device=s.dev)
    U = []
    for _ in range(3):
        s.step(thrust)
        U.append(s.U[0, 0].item())
    print(f"pushed from rest: acceleration {(U[1] - U[0]) / s.dt:.3f}, potential flow {0.5 / (2 * s.mass):.3f}, "
          f"without added mass it would be {0.5 / s.mass:.3f}", flush=True)


def towed(speed=0.6):
    s = PenalisedNS(1, n_obstacles=0, fringe_rate=0.0)
    s.reset(u_inf=0.0, noise=0.0)
    s.c[:, 0], s.U[:, 0] = 4.0, speed
    ang = torch.tensor([[0.0, math.pi / 2, math.pi]], device=s.dev)
    F, P = [], []
    for _ in range(400):
        s.step()
        F.append(s.F_body[0, 0].item())
        P.append(s.surface_pressure(ang)[0].cpu().numpy())
    F, P = np.array(F)[200:], np.array(P)[200:]
    jitter = lambda y: np.abs(np.diff(y, 2, axis=0)).mean(0) / 4        # noqa: E731
    print(f"towed at {speed}: drag {-F.mean():.3f}, step-to-step jitter {jitter(F):.5f}; pressure front/side/back "
          f"{np.round(P.mean(0), 3)}, jitter {np.round(jitter(P), 5)}", flush=True)


if __name__ == "__main__":
    torch.backends.cudnn.enabled = False
    pushed()
    towed()
    for re in (100.0, 200.0):
        fixed(re)
    fixed(100.0, nx=768, ny=384, cells=32, dt=0.02)
