"""Checks of the batched environment and the controllers."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim.benchmark import SUITES, evaluate, make_env          # noqa: E402
from fsi_sim.controllers import DOBController, MPCController, PDController, ZeroController  # noqa: E402
from fsi_sim.env import CylinderFSIEnv                            # noqa: E402
from fsi_sim.vec_env import BatchedFSIEnv                         # noqa: E402


def test_gymnasium_api():
    from gymnasium.utils.env_checker import check_env
    check_env(CylinderFSIEnv(flow="karman"), skip_render_check=True)


def test_rows_are_independent():
    """A row of a batch evolves exactly as the same episode run alone."""
    rng = np.random.default_rng(0)
    big = BatchedFSIEnv(5, flows=["karman", "gas"], seed=3, auto_reset=False)
    big.reset()
    one = BatchedFSIEnv(1, flows=["karman", "gas"], seed=9, auto_reset=False)
    one.reset()
    row = 2
    c, U, z, g = big.sim.copy_state(idx=[row])
    one.sim.reset(c, U, z, g)
    one.u_inf, one.psi, one.target = big.u_inf[[row]], big.psi[[row]], big.target[[row]]
    for _ in range(25):
        a = rng.uniform(-1, 1, (5, 3))
        ob, rb, *_ = big.step(a)
        oo, ro, *_ = one.step(a[[row]])
        np.testing.assert_allclose(ob[row], oo[0], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(rb[row], ro[0], rtol=1e-5, atol=1e-6)


def test_partial_reset_leaves_other_rows_alone():
    env = BatchedFSIEnv(4, flows="karman", seed=0, auto_reset=False)
    env.reset()
    for _ in range(5):
        env.step(np.full((4, 3), 0.3))
    before = (env.sim.c.copy(), env.sim.U.copy(), env.sim.z.copy(), env.sim.Udot.copy(),
              env.t.copy(), env.psi.copy())
    env.reset_envs([1])
    after = (env.sim.c, env.sim.U, env.sim.z, env.sim.Udot, env.t, env.psi)
    keep = [0, 2, 3]
    for b, a in zip(before, after):
        np.testing.assert_array_equal(b[keep], a[keep])
    assert env.t[1] == 0 and env.steps[1] == 0 and env.sim.c[1] == 0
    assert np.all(env.prev_action[1] == 0)


def test_auto_reset_reports_final_observation():
    env = BatchedFSIEnv(3, flows="karman", seed=0, max_steps=4)
    env.reset()
    for k in range(4):
        obs, _, term, trunc, info = env.step(np.zeros((3, 3)))
    assert trunc.all() and not term.any()
    assert "final_obs" in info and info["final_obs"].shape == obs.shape
    assert np.all(env.steps == 0)                   # all rows restarted
    assert np.all(info["t"] > 0)                    # info describes the ended episode


def test_thrust_limit_is_a_disc():
    env = BatchedFSIEnv(2, flows="calm", seed=0, random_heading=False)
    env.reset()
    _, _, _, _, info = env.step(np.array([[1.0, 1.0, 0.0], [0.3, 0.4, 0.0]]))
    np.testing.assert_allclose(np.abs(info["F_thrust"]), [env.f_max, 0.5 * env.f_max], rtol=1e-6)
    np.testing.assert_allclose(np.hypot(*env.prev_action[0, :2]), 1.0, rtol=1e-6)


def test_every_suite_fits_its_vortex_slots():
    for name in SUITES:
        env = make_env(name, 6)
        obs = env.reset()
        assert obs.shape == (6, env.n_obs) and np.isfinite(obs).all()


def test_same_episodes_for_every_controller():
    """The flow an episode starts from depends on the seed, not on the controller."""
    a = make_env("L2", 8, seed=5)
    b = make_env("L2", 8, seed=5)
    a.reset(), b.reset()
    np.testing.assert_array_equal(a.sim.z, b.sim.z)
    np.testing.assert_array_equal(a.sim.gamma, b.sim.gamma)


def test_observer_recovers_the_force_of_the_water():
    """With no noise the onboard estimate equals the true vortex + drag force."""
    env = make_env("L1", 4, seed=0, auto_reset=False)
    obs = env.reset()
    ctrl = DOBController(alpha=1.0)
    ctrl.reset(env)
    for _ in range(30):
        obs, _, _, _, info = env.step(ctrl.act(obs, env))
    ctrl.act(obs, env)
    true_body = (info["F_vortex"] + info["F_drag"]) * np.exp(-1j * env.psi)
    np.testing.assert_allclose(ctrl.d_hat, true_body, atol=2e-5)


def test_controllers_hold_station_in_calm_water():
    for ctrl in (PDController(), DOBController()):
        env = BatchedFSIEnv(2, flows="calm", task="navigate", seed=0, max_steps=120,
                            success_radius=0.0, auto_reset=False)
        obs = env.reset()
        ctrl.reset(env)
        for _ in range(120):
            obs, *_ = env.step(ctrl.act(obs, env))
        assert np.all(env.distance < 0.05)


def test_planner_matches_reality_and_beats_drifting():
    env = make_env("L1", 2, seed=0, auto_reset=False)
    obs = env.reset()
    mpc = MPCController(horizon=4, n_samples=8)
    mpc.reset(env)
    # the planner's rollout of the zero-correction plan must reproduce the real future
    cost = mpc._rollout(env, np.zeros((2, 1, 4), dtype=complex))[:, 0]
    real, e = np.zeros(2), env
    for h in range(4):
        err = e.target - e.pos_ground
        a = (mpc.kp * err - mpc.kd * e.vel_ground) / e.f_max
        a = a / np.maximum(1, np.abs(a)) * np.exp(-1j * e.psi)
        e.step(np.stack([a.real, a.imag, np.zeros(2)], 1))
        real += e.distance ** 2
    real += mpc.w_vel * np.abs(e.vel_ground) ** 2
    np.testing.assert_allclose(cost, real, rtol=1e-5)   # actions pass through float32

    drift = evaluate(ZeroController(), "L1", n_episodes=2, max_steps=40)
    plan = evaluate(MPCController(horizon=4, n_samples=8), "L1", n_episodes=2, max_steps=40)
    assert plan["rms"].mean() < 0.2 * drift["rms"].mean()
