"""Physics validation of the cylinder + point-vortex core.

Each test compares the simulator with an independent analytic result or with a
direct numerical evaluation of the defining equations.
"""
import numpy as np
import pytest

from fsi_sim import BodyParams, CylinderVortexSim


def make(B=1, N=1, **kw):
    kw.setdefault("cd", 0.0)
    kw.setdefault("delta", 1e-6)
    return CylinderVortexSim(BodyParams(**kw))


def quad_force(sim, n=4096):
    """Force on the body by integrating surface pressure, F = -a * int p n dtheta."""
    th = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    p = sim.surface_pressure(th)
    return -sim.p.a * (p * np.exp(1j * th)).sum(-1) * (2 * np.pi / n)


def random_config(rng, B=4, N=6, a=0.5, rmin=1.6, rmax=5.0):
    r = a * rng.uniform(rmin, rmax, (B, N))
    ang = rng.uniform(0, 2 * np.pi, (B, N))
    c = rng.normal(size=B) + 1j * rng.normal(size=B)
    z = c[:, None] + r * np.exp(1j * ang)
    gamma = rng.uniform(-3, 3, (B, N))
    U = rng.normal(size=B) + 1j * rng.normal(size=B)
    return c, U, z, gamma


def test_steady_translation_pressure_coefficient():
    """Cylinder moving steadily through still fluid: Cp = 1 - 4 sin^2(theta)."""
    sim = make()
    sim.reset(0, 1.3, [[1e6]], [[0.0]])
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    cp = sim.surface_pressure(th)[0] / (0.5 * sim.p.rho * 1.3 ** 2)
    assert np.allclose(cp, 1 - 4 * np.sin(th) ** 2, atol=1e-12)
    assert abs(quad_force(sim)[0]) < 1e-12  # d'Alembert


def test_added_mass_force():
    """With no vortices the pressure force is -rho*pi*a^2 * dU/dt."""
    sim = make()
    sim.reset(0, 0.4 - 0.2j, [[1e6]], [[0.0]])
    f = 0.7 + 0.3j
    sim._refresh(np.array([f]))
    assert np.allclose(sim.Udot, f / (sim.p.mass + sim.p.added_mass))
    assert np.allclose(quad_force(sim), -sim.p.added_mass * sim.Udot, atol=1e-12)


def test_no_penetration():
    """Fluid velocity relative to the wall has no normal component."""
    rng = np.random.default_rng(0)
    sim = make()
    sim.reset(*random_config(rng))
    th = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    u, _ = sim.field(np.broadcast_to(sim.p.a * np.exp(1j * th), (sim.batch, 200)))
    normal = ((u - sim.U[:, None]) * np.exp(-1j * th)).real
    assert np.abs(normal).max() < 1e-12


def test_pressure_integral_matches_closed_form_force():
    """Closed-form force equals the surface integral of Bernoulli pressure."""
    rng = np.random.default_rng(1)
    sim = make()
    sim.reset(*random_config(rng))
    f_ext = rng.normal(size=sim.batch) + 1j * rng.normal(size=sim.batch)
    sim._refresh(f_ext)
    assert np.allclose(quad_force(sim), sim.F_hydro, rtol=1e-9, atol=1e-10)


def test_force_formula_with_regularised_advection():
    """The force stays exact when vortices are advected with a regularised
    (non-material) velocity, as happens with a finite vortex core."""
    rng = np.random.default_rng(2)
    sim = make(delta=0.4)
    sim.reset(*random_config(rng, N=8))
    sim._refresh(np.zeros(sim.batch, dtype=complex))
    assert np.allclose(quad_force(sim), sim.F_hydro, rtol=1e-9, atol=1e-10)


def test_bernoulli_time_derivative_by_finite_difference():
    """dphi/dt used in the pressure matches a finite difference of the potential
    along the simulated trajectory (checks the pressure field off the surface)."""
    rng = np.random.default_rng(3)
    sim = make()
    c, U, z, gamma = random_config(rng, B=1, N=5)
    sim.reset(c, U, z, gamma)
    x_lab = c[0] + 0.5 * 2.2 * np.exp(1j * np.linspace(0.3, 5.9, 7))  # fixed lab points

    def potential(s):
        zeta = x_lab - s.c[0]
        zk = s.z[0] - s.c[0]
        zi = s.p.a ** 2 / np.conj(zk)
        kk = s.gamma[0] / (2j * np.pi)
        F = -s.U[0] * s.p.a ** 2 / zeta
        logs = (np.log(zeta[:, None] - zk) - np.log(zeta[:, None] - zi) + np.log(zeta[:, None]))
        return F + (kk * logs).sum(-1)

    u, p0 = sim.field((x_lab - sim.c[0])[None])
    h = 1e-4
    f0 = potential(sim)
    sim.step(0.0, h, 1)
    f1 = potential(sim)
    dphi = ((f1 - f0) / h).real
    # compare at the midpoint in time: average the analytic value at both ends
    u1, p1 = sim.field((x_lab - sim.c[0])[None])
    expected = 0.5 * ((-p0[0] / sim.p.rho - 0.5 * np.abs(u[0]) ** 2)
                      + (-p1[0] / sim.p.rho - 0.5 * np.abs(u1[0]) ** 2))
    assert np.allclose(dphi, expected, rtol=1e-5, atol=1e-6)


def test_vortex_orbit_around_fixed_cylinder():
    """A lone vortex circles a fixed cylinder at Omega = -Gamma a^2 / (2 pi r^2 (r^2 - a^2))."""
    a, r0, g = 0.5, 1.2, 2.0
    sim = make(a=a, mass=1e12)
    sim.reset(0, 0, [[r0]], [[g]])
    T, dt = 3.0, 0.002
    sim.step(0.0, dt, int(T / dt))
    omega = -g * a ** 2 / (2 * np.pi * r0 ** 2 * (r0 ** 2 - a ** 2))
    assert np.allclose(sim.z[0, 0], r0 * np.exp(1j * omega * T), atol=1e-8)
    # force on the fixed cylinder rotates with the vortex and has constant size
    assert np.allclose(quad_force(sim), sim.F_hydro, rtol=1e-9)


def test_vortex_pair_translation_far_from_body():
    """A counter-rotating pair translates at Gamma / (2 pi d)."""
    g, d = 1.5, 0.8
    sim = make()
    sim.reset(1e5, 0, [[0.5j * d, -0.5j * d]], [[g, -g]])
    z0 = sim.z.copy()
    T = 2.0
    sim.step(0.0, 0.01, 200)
    speed = g / (2 * np.pi * d)
    # +Gamma above, -Gamma below: each is carried in +x by the other
    assert np.allclose(sim.z - z0, speed * T, atol=1e-6)


def test_momentum_conservation_free_body():
    """Body + fluid momentum is conserved with no external force and no drag."""
    rng = np.random.default_rng(4)
    sim = make()
    sim.reset(*random_config(rng, B=6, N=5, rmin=2.0))
    p0 = sim.momentum()
    sim.step(0.0, 0.002, 1500)
    assert np.abs(sim.momentum() - p0).max() < 1e-7


def test_momentum_changes_by_external_impulse():
    rng = np.random.default_rng(5)
    sim = make()
    sim.reset(*random_config(rng, B=3, N=4, rmin=2.0))
    p0 = sim.momentum()
    f = np.array([0.3 + 0.1j, -0.2j, 0.5])
    sim.step(f, 0.002, 500)
    assert np.allclose(sim.momentum() - p0, f * 1.0, atol=1e-7)


@pytest.mark.parametrize("dt", [0.02])
def test_rk4_convergence(dt):
    """Halving the step reduces the error ~16x (4th order)."""
    rng = np.random.default_rng(6)
    cfg = random_config(rng, B=1, N=4, rmin=2.5)

    def run(h):
        sim = make()
        sim.reset(*cfg)
        sim.step(0.2 + 0.1j, h, int(round(1.0 / h)))
        return np.concatenate([sim.c, sim.U, sim.z.ravel()])

    ref = run(dt / 8)
    e1 = np.abs(run(dt) - ref).max()
    e2 = np.abs(run(dt / 2) - ref).max()
    assert e1 / e2 > 10.0


def test_self_pressure_equals_pressure_without_vortices():
    sim = make()
    sim.reset(0.2, 0.6 + 0.3j, [[1e6]], [[0.0]])
    sim._refresh(np.array([0.4 - 0.9j]))
    th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    assert np.allclose(sim.self_pressure(th), sim.surface_pressure(th), atol=1e-10)


def test_surface_slip_is_tangential_and_matches_the_cylinder_solution():
    """Fluid velocity relative to the body on the surface: no normal component, and for a
    body moving at U through still water the textbook value 2 |U| sin(theta - arg U)."""
    sim = CylinderVortexSim(BodyParams())
    rng = np.random.default_rng(0)
    theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    z = 2.0 * np.exp(1j * rng.uniform(0, 2 * np.pi, (3, 5))) * rng.uniform(1.0, 3.0, (3, 5))
    U = rng.normal(size=3) + 1j * rng.normal(size=3)
    sim.reset(np.zeros(3, complex), U, z, rng.normal(size=(3, 5)))
    e = np.exp(1j * theta)[None, :]
    u_rel = sim.field(sim.p.a * e)[0] - sim.U[:, None]
    assert np.abs((u_rel * np.conj(e)).real).max() < 1e-12
    assert np.allclose(sim.surface_slip(theta), (u_rel * np.conj(1j * e)).real)
    sim.reset(np.zeros(1, complex), np.array([0.7 * np.exp(0.4j)]), np.full((1, 1), 50.0 + 0j),
              np.zeros((1, 1)))
    assert np.allclose(sim.surface_slip(theta), 2 * 0.7 * np.sin(theta - 0.4))
