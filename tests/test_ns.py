"""Checks of the viscous-flow solver and its environment, on grids small enough for a CPU.
The comparison with published drag and shedding frequency needs a GPU: scripts/validate_ns.py."""
import math

import numpy as np
import torch

from fsi_sim.ns import PenalisedNS
from fsi_sim.ns_env import NSFSIEnv, build_bank

SMALL = dict(nx=128, ny=64, cells=12, dt=0.04, device="cpu")


def test_flow_stays_divergence_free_and_keeps_its_momentum():
    s = PenalisedNS(2, n_obstacles=0, fringe_rate=0.0, **SMALL)
    s.reset(u_inf=0.5, noise=0.1)
    s.held[:] = False
    before = s.velocity().mean((2, 3))
    for _ in range(20):
        s.step()
    div = torch.fft.irfft2(1j * (s.kx * s.uh[:, 0] + s.ky * s.uh[:, 1]), s=(s.ny, s.nx))
    assert div.abs().max() < 1e-3
    # a free, neutrally buoyant body exchanges momentum with the water but adds none
    assert torch.allclose(s.velocity().mean((2, 3)), before, atol=1e-4)


def test_thrust_meets_the_added_mass_of_a_cylinder():
    s = PenalisedNS(1, nx=128, ny=128, cells=16, dt=0.025, n_obstacles=0, fringe_rate=0.0, device="cpu")
    s.reset(u_inf=0.0, noise=0.0)
    s.held[:] = False
    thrust = torch.tensor([[0.5, 0.0]])
    s.step(thrust)
    u0 = s.U[0, 0].item()
    s.step(thrust)
    acc = (s.U[0, 0].item() - u0) / s.dt
    # potential flow: the water adds the mass of the fluid the cylinder displaces
    assert abs(acc - 0.5 / (2 * s.mass)) < 0.15 * 0.5 / (2 * s.mass)
    assert abs(s.U[0, 1].item()) < 1e-5


def test_same_physics_in_a_moving_frame():
    def run(u_inf, U0):
        s = PenalisedNS(1, n_obstacles=0, fringe_rate=0.0, **SMALL)
        s.reset(u_inf=u_inf, noise=0.0)
        s.U[:, 0] = U0
        for _ in range(25):
            s.step()                                   # towed
        s.held[:] = False
        for _ in range(25):
            s.step()                                   # released
        return s.U[0, 0].item() - u_inf
    assert abs(run(0.0, 0.8) - run(0.8, 1.6)) < 2e-3


def test_environment_speaks_the_interface_of_the_point_vortex_one():
    kw = dict(nx=128, ny=64, cells=12, device="cpu", n_sub=6)
    bank = build_bank([("wake", {}), ("pairs", {})], n_flows=3, n_phases=2, spin=1.0, gap=0.5, seed=0, **kw)
    assert bank["u"].shape == (6, 2, 64, 128) and set(bank["flow_id"]) <= {0, 1}
    env = NSFSIEnv(4, [("wake", {}), ("pairs", {})], bank=bank, seed=0, **kw)
    obs = env.reset()
    assert obs.shape == (4, 15) and obs.dtype == np.float32 and env.step_time == 0.25
    assert np.allclose(env.distance, 0.0) and np.allclose(obs[:, 8:10], 0.0)
    action = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (4, 1))
    for _ in range(3):
        obs, reward, terminated, truncated, info = env.step(action)
    assert np.isfinite(obs).all() and reward.shape == (4,) and not terminated.any()
    # what the robot can compute on board is what the dataset calls the force of the water
    f = env.mass_total * env.acc - info["F_thrust"]
    assert np.allclose(info["F_vortex"] + info["F_drag"], f)
    p, q = env.surface_sensors(32)
    assert p.shape == q.shape == (4, 32) and np.allclose(p[:, ::4], obs[:, :8], atol=1e-5)


def test_thrust_along_the_heading_moves_the_body_that_way():
    env = NSFSIEnv(4, ("calm", dict(u_inf=0.0)), seed=2, nx=128, ny=64, cells=12, device="cpu", n_sub=6)
    env.reset()
    action = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (4, 1))
    for _ in range(3):
        obs, _, _, _, info = env.step(action)
    moved = info["pos_ground"] * np.exp(-1j * env.psi)          # in the body frame
    assert (moved.real > 0.05).all() and np.allclose(moved.imag, 0.0, atol=2e-3)
    assert (obs[:, 8] > 0).all()                                 # the IMU feels the push
    assert (obs[:, 0] > obs[:, 4]).all()                         # pressure builds on the leading side


def test_restarting_one_copy_leaves_the_others_alone():
    kw = dict(nx=128, ny=64, cells=12, device="cpu", n_sub=6)
    env = NSFSIEnv(3, "calm", seed=1, auto_reset=False, **kw)
    env.reset()
    for _ in range(2):
        env.step(np.full((3, 3), 0.5, dtype=np.float32))
    before = env.sim_ns.uh.clone()
    env.reset_envs([1])
    assert torch.equal(env.sim_ns.uh[[0, 2]], before[[0, 2]]) and env.distance[1] == 0.0 and env.steps[1] == 0
    assert env.distance[0] > 0 and env.steps[0] == 2


def test_out_of_bounds_body_is_parked_and_swinging_obstacle_moves():
    """Without automatic restarts a body that leaves the bounds stops where it is; the
    obstacle of the ``flap`` family moves across the stream."""
    env = NSFSIEnv(2, [("flap", {})], nx=128, ny=64, cells=12, n_sub=6, bound=0.2, auto_reset=False,
                   device="cpu", seed=0)
    env.reset()
    out = np.zeros(2, dtype=bool)
    for _ in range(12):
        *_, info = env.step(np.zeros((2, 3), np.float32))
        out |= info["out_of_bounds"]
    assert out.all()                                   # the stream carried both away
    d = env.distance.copy()
    env.step(np.zeros((2, 3), np.float32))
    np.testing.assert_allclose(env.distance, d, atol=1e-6)
    assert float(env.sim_ns.U.abs().max()) == 0.0
    v = env.sim_ns._obstacles()[1]
    assert float(v[:, 0, 1].abs().max()) > 0.05 and float(v[:, 0, 0].abs().max()) == 0.0
