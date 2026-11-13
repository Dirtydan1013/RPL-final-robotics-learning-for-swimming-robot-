"""Flow families: initial vortex configurations around a body at the origin.

Every generator returns ``(z, gamma, u_inf)``: vortex positions and circulations
with shape ``(B, N)`` and the background stream velocity (complex scalar) seen
from the ground frame.  Positions are valid at ``t = 0``, when the fluid frame
and the ground frame coincide.  Unused vortex slots have ``gamma = 0`` and are
parked far away.
"""
from __future__ import annotations

import numpy as np

FAR = 1.0e6


def _pad(z, gamma, n_max):
    B, n = z.shape
    if n_max is None or n_max == n:
        return z, gamma
    if n > n_max:
        raise ValueError(f"flow has {n} vortices but n_max={n_max}")
    extra = n_max - n
    park = FAR * (1.0 + np.arange(1, extra + 1))[None, :] * np.ones((B, 1))
    return (np.concatenate([z, park.astype(complex)], axis=1),
            np.concatenate([gamma, np.zeros((B, extra))], axis=1))


def street_speed(gamma, spacing, width):
    """Speed at which an infinite Karman street moves upstream through the fluid."""
    return gamma / (2.0 * spacing) * np.tanh(np.pi * width / spacing)


def karman_street(rng, B=1, n_pairs=12, gamma=(1.5, 2.5), spacing=(3.5, 4.5),
                  aspect=0.281, offset=(-0.8, 0.8), lead=3.0, u_inf=1.0, jitter=0.05,
                  n_max=None):
    """Staggered double row of alternating vortices carried past the body by a
    stream in +x: clockwise vortices on top, counter-clockwise below, as in the
    wake of a bluff body upstream.  ``lead`` is the distance from the body to
    the nearest vortex at ``t = 0``; ``offset`` shifts the street sideways."""
    g = rng.uniform(*gamma, (B, 1))
    ell = rng.uniform(*spacing, (B, 1))
    h = aspect * ell
    y0 = rng.uniform(*offset, (B, 1))
    j = np.arange(n_pairs)[None, :]
    x_top = -lead - j * ell
    x_bot = -lead - (j + 0.5) * ell
    z = np.concatenate([x_top + 1j * (y0 + 0.5 * h), x_bot + 1j * (y0 - 0.5 * h)], axis=1)
    z = z + jitter * ell * (rng.normal(size=z.shape) + 1j * rng.normal(size=z.shape))
    gam = np.concatenate([-g * np.ones((B, n_pairs)), g * np.ones((B, n_pairs))], axis=1)
    z, gam = _pad(z, gam, n_max)
    return z, gam, complex(u_inf)


def vortex_gas(rng, B=1, n=36, gamma=(0.5, 2.5), box=(-34.0, 6.0, -6.0, 6.0),
               r_excl=1.5, u_inf=1.0, n_max=None):
    """Randomly placed vortices of random sign, carried past the body by the
    stream: a crude stand-in for a patch of 2D turbulence.  The box extends
    upstream so that vortices keep arriving during an episode."""
    x0, x1, y0, y1 = box
    z = np.empty((B, n), dtype=complex)
    for b in range(B):
        k = 0
        while k < n:
            cand = rng.uniform(x0, x1) + 1j * rng.uniform(y0, y1)
            if abs(cand) > r_excl:
                z[b, k] = cand
                k += 1
    gam = rng.uniform(*gamma, (B, n)) * rng.choice([-1.0, 1.0], (B, n))
    z, gam = _pad(z, gam, n_max)
    return z, gam, complex(u_inf)


def dipole_gusts(rng, B=1, n_dipoles=4, gamma=(1.5, 3.0), sep=(0.5, 1.0),
                 dist=(4.0, 9.0), aim=0.5, u_inf=0.0, n_max=None):
    """Counter-rotating pairs that propel themselves towards the body from random
    directions.  ``aim`` is the spread (radians) of their heading error."""
    ang = rng.uniform(0, 2 * np.pi, (B, n_dipoles))
    centre = rng.uniform(*dist, (B, n_dipoles)) * np.exp(1j * ang)
    heading = np.exp(1j * (ang + np.pi + rng.normal(scale=aim, size=(B, n_dipoles))))
    d = rng.uniform(*sep, (B, n_dipoles))
    g = rng.uniform(*gamma, (B, n_dipoles))
    left = centre + 0.5j * heading * d     # +Gamma on the left of the direction of travel
    right = centre - 0.5j * heading * d
    z = np.concatenate([left, right], axis=1)
    gam = np.concatenate([g, -g], axis=1)
    z, gam = _pad(z, gam, n_max)
    return z, gam, complex(u_inf)


def calm(rng, B=1, u_inf=0.0, n_max=None):
    """No vortices: the sensors read only the body's own motion."""
    z, gam = _pad(np.full((B, 1), FAR, dtype=complex), np.zeros((B, 1)), n_max)
    return z, gam, complex(u_inf)


FLOWS = {
    "karman": karman_street,
    "gas": vortex_gas,
    "dipoles": dipole_gusts,
    "calm": calm,
}
