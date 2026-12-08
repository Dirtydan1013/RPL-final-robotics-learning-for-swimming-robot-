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
    """With no noise the onboard estimate equals the true vortex + drag force,
    also while the body is being turned by a yaw command."""
    rng = np.random.default_rng(0)
    env = make_env("L1", 4, seed=0, auto_reset=False)
    obs = env.reset()
    ctrl = DOBController(alpha=1.0)
    ctrl.reset(env)
    for _ in range(30):
        action = ctrl.act(obs, env)
        action[:, 2] = rng.uniform(-1, 1, 4)
        obs, _, _, _, info = env.step(action)
    ctrl.act(obs, env)
    true_body = (info["F_vortex"] + info["F_drag"]) * np.exp(-1j * env.psi)
    np.testing.assert_allclose(ctrl.d_hat, true_body, atol=2e-5)


def test_velocity_estimate_survives_yaw():
    rng = np.random.default_rng(1)
    env = make_env("L1", 4, seed=1, auto_reset=False)
    obs = env.reset()
    ctrl = DOBController(alpha=0.5)
    ctrl.reset(env)
    for _ in range(20):
        action = ctrl.act(obs, env)
        action[:, 2] = rng.uniform(-1, 1, 4)
        before = env.pos_ground
        obs, *_ = env.step(action)
        mean_vel_body = (env.pos_ground - before) / env.step_time * np.exp(-1j * env.psi)
        tgt = obs[:, 10] + 1j * obs[:, 11]
        turn = np.exp(-1j * env.yaw_max * obs[:, 14] * env.step_time)
        np.testing.assert_allclose(-(tgt - ctrl.prev_tgt * turn) / env.step_time, mean_vel_body,
                                   atol=1e-5)
        # (ctrl.prev_tgt is still last step's target here: act() has not been called yet)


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


def test_stable_baselines3_adapter():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor
    from fsi_sim.sb3 import SB3VecEnv
    venv = VecMonitor(SB3VecEnv(make_env("train", 4, max_steps=8)))
    obs = venv.reset()
    assert obs.shape == (4, venv.observation_space.shape[0])
    dones = np.zeros(4, dtype=bool)
    for _ in range(8):
        obs, rew, dones, infos = venv.step(np.zeros((4, 3), dtype=np.float32))
    assert dones.all()
    assert all("terminal_observation" in i and i["TimeLimit.truncated"] and "episode" in i
               for i in infos)
    PPO("MlpPolicy", venv, n_steps=8, batch_size=16, n_epochs=1, device="cpu").learn(64)


def test_dataset_is_consistent_with_onboard_physics():
    """The stored force label is what the robot can compute from its own IMU and
    thrust, and the stored self-pressure is the vortex-free part of the reading."""
    from fsi_sim.data import collect
    d = collect("train", n_episodes=6, seed=0, max_steps=30)
    E, T = d["action"].shape[:2]
    assert d["obs"].shape == (E, T + 1, 15) and d["f_water"].shape == (E, T + 1, 2)
    # the action stored at t is the "previous action" seen at t + 1
    np.testing.assert_array_equal(d["obs"][:, 1:, 12:15], d["action"])
    # Newton on board: f_water[t+1] = m * acc[t+1] - thrust[t], thrust turned into the new body frame
    acc = d["obs"][:, 1:, 8] + 1j * d["obs"][:, 1:, 9]
    thrust = d["f_max"] * (d["action"][..., 0] + 1j * d["action"][..., 1])
    turn = np.exp(-1j * d["yaw_max"] * d["action"][..., 2] * d["step_time"])
    f = d["mass_total"] * acc - thrust * turn
    np.testing.assert_allclose(np.stack([f.real, f.imag], -1), d["f_water"][:, 1:], atol=2e-4)
    # behaviour is varied: some episodes turn, some do not; thrust is not constant
    yaw_used = np.abs(d["action"][..., 2]).max(1) > 0
    assert d["action"][..., :2].std() > 0.05 and np.isfinite(d["obs"]).all()
    big = collect("train", n_episodes=64, seed=1, max_steps=5)
    yaw_used = np.abs(big["action"][..., 2]).max(1) > 0
    assert 0.2 < yaw_used.mean() < 0.8


def test_self_pressure_is_the_calm_water_reading():
    env = BatchedFSIEnv(3, flows="calm", seed=0, auto_reset=False)
    obs = env.reset()
    rng = np.random.default_rng(0)
    for _ in range(10):
        obs, _, _, _, info = env.step(rng.uniform(-1, 1, (3, 3)))
    np.testing.assert_allclose(info["p_self"], info["p_sensors"], atol=1e-9)


def test_prediction_baselines_and_windows():
    """In vortex-free water thrust-and-drag physics must reproduce the future force
    (this checks the frame bookkeeping under yaw); windows must line up with the data."""
    torch = pytest.importorskip("torch")
    from fsi_sim import models as M
    from fsi_sim.data import collect
    raw = collect("calib", n_episodes=8, seed=3, max_steps=40)
    d = {k: (torch.as_tensor(v, dtype=torch.float32) if np.ndim(v) > 0 and k != "flow_id" else v)
         for k, v in raw.items()}
    H, burn = 6, 4
    acts, target = M.windows(d, H, burn)
    np.testing.assert_array_equal(acts[2, 5].numpy(), raw["action"][2, burn + 5:burn + 5 + H])
    np.testing.assert_array_equal(target[2, 5].numpy(), raw["f_water"][2, burn + 6:burn + 6 + H])
    pred = M.no_vortex_physics(d, H, burn, n_sub=50)
    assert float((pred - target).abs().max()) < 0.02 * float(target.abs().max())
    err = M.horizon_errors(pred, target, d, burn, mask=M.on_station(d, H, burn))
    assert max(err["force"]) < 0.02
    # every learned variant produces predictions of the right shape
    for kind in M.KINDS:
        sm = M.SelfPressure() if kind == "structured" else None
        out, tgt = M.ForcePredictor(kind, hidden=16, self_model=sm)(d, H, burn)
        assert out.shape == tgt.shape == (8, 40 - H + 1 - burn, H, 2)


@pytest.mark.parametrize("spec", ["window", "recurrent", "random-encoder"])
def test_feature_pipelines_match_between_training_and_evaluation(spec):
    """The Stable-Baselines3 environment and PolicyController must feed a policy the same
    features for the same observations, also across the end of an episode."""
    pytest.importorskip("stable_baselines3")
    from fsi_sim.policy import make_features
    from fsi_sim.sb3 import SB3VecEnv
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, (12, 3, 3)).astype(np.float32)
    venv = SB3VecEnv(make_env("train", 3, seed=4, max_steps=5), make_features(spec))
    feats = [venv.reset()]
    terminal = None
    for a in actions:
        f, _, done, infos = venv.step(a)
        feats.append(f)
        if done.all() and terminal is None:
            terminal = np.stack([i["terminal_observation"] for i in infos])
    assert feats[0].shape == (3, venv.observation_space.shape[0]) and terminal.shape == feats[0].shape
    # replay the same raw observations through a fresh pipeline, episode by episode
    env = make_env("train", 3, seed=4, max_steps=5)
    pipe = make_features(spec)
    obs = env.reset()
    pipe.reset(3, env.n_obs)
    np.testing.assert_allclose(pipe.step(obs), feats[0], atol=1e-6)
    for k, a in enumerate(actions):
        obs, _, term, trunc, info = env.step(a)
        if (term | trunc).all():
            if k == 4:
                np.testing.assert_allclose(pipe.step(info["final_obs"]), terminal, atol=1e-6)
            pipe.reset(3, env.n_obs)
        np.testing.assert_allclose(pipe.step(obs), feats[k + 1], atol=1e-6)


def test_fail_penalty_turns_leaving_the_bound_into_a_failure():
    """Same episodes with and without the penalty: identical until a body leaves the bound;
    there the default cuts the episode short and the penalty variant ends it at a cost."""
    from fsi_sim.benchmark import make_env
    plain = make_env("train", 32, seed=3, bound=2.0, auto_reset=False)
    fail = make_env("train", 32, seed=3, bound=2.0, fail_penalty=50.0, auto_reset=False)
    plain.reset(), fail.reset()
    seen = np.zeros(32, dtype=bool)
    for _ in range(60):                                   # no thrust: the stream carries every body away
        _, r0, term0, trunc0, i0 = plain.step(np.zeros((32, 3)))
        _, r1, term1, trunc1, i1 = fail.step(np.zeros((32, 3)))
        out = i0["out_of_bounds"]
        assert not term0.any() and (trunc0 == out).all()
        assert (term1 == out).all() and not trunc1.any()
        assert np.allclose(r1, r0 - 50.0 * out, atol=1e-5)
        seen |= out
    assert seen.all()


def test_recurrent_policy_keeps_one_memory_per_environment():
    """A policy with its own memory, run through PolicyController: the action for an
    environment depends on that environment's history only, and the memory is used."""
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import RecurrentPPO
    from fsi_sim.policy import PolicyController, make_features
    from fsi_sim.sb3 import SB3VecEnv
    venv = SB3VecEnv(make_env("train", 2, seed=5), make_features("recurrent"))
    model = RecurrentPPO("MlpLstmPolicy", venv, n_steps=8, batch_size=16, seed=0, device="cpu",
                         policy_kwargs=dict(lstm_hidden_size=16))
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(6, 3, 15)).astype(np.float32)

    def run(rows):
        env = make_env("train", len(rows), seed=5)
        ctrl = PolicyController(model, make_features("recurrent"))
        ctrl.reset(env)
        return np.stack([ctrl.act(o[rows]) for o in obs])

    together = run([0, 1, 2])
    for i in range(3):
        np.testing.assert_allclose(run([i])[:, 0], together[:, i], atol=1e-5)
    # same observation at the last step, different history before it: a different action
    other = obs.copy()
    other[:-1] += 1.0
    ctrl = PolicyController(model, make_features("recurrent"))
    ctrl.reset(make_env("train", 3, seed=5))
    last = np.stack([ctrl.act(o) for o in other])[-1]
    assert np.abs(last - together[-1]).max() > 1e-4


def test_extra_surface_sensors_agree_with_the_observation():
    """A dataset with 32 surface points: every fourth pressure is the standard observation,
    the trajectories are unchanged, and the sensor layouts select what they say."""
    torch = pytest.importorskip("torch")
    from fsi_sim import models as M
    from fsi_sim.data import collect
    plain = collect("L3-dipoles", n_episodes=4, seed=2, max_steps=30)
    rich = collect("L3-dipoles", n_episodes=4, seed=2, max_steps=30, sensing=32)
    assert np.array_equal(plain["obs"], rich["obs"]) and rich["q_hi"].shape == (4, 31, 32)
    assert np.allclose(rich["p_hi"][..., ::4], rich["obs"][..., :8], atol=1e-6)
    d = {k: torch.as_tensor(v) for k, v in rich.items() if np.ndim(v) > 0}
    p8, = M.sensors(d, "p8")
    dp8, = M.sensors(d, "dp8")
    assert torch.allclose(p8, d["obs"][..., :8], atol=1e-6)
    assert torch.allclose(dp8[..., 0], p8[..., 1] - p8[..., 0]) and dp8.sum(-1).abs().max() < 1e-4
    assert [x.shape[-1] for x in M.sensors(d, "p32+q16")] == [32, 16]
    d.update({k: v for k, v in rich.items() if np.ndim(v) == 0})
    model = M.ForcePredictor("blackbox", hidden=16, sensing="p16+q8")
    model.fit_scales(d)
    pred, target = model(d, 6, 10)
    assert model.enc.input_size == 29 and pred.shape == target.shape


def test_recurrent_policy_started_from_a_predictor_and_auxiliary_task():
    """The memory of a policy started from a Stage I predictor is that predictor's encoder,
    and the auxiliary force prediction trains through it without disturbing a rollout."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("sb3_contrib")
    from stable_baselines3.common.vec_env import VecMonitor
    from fsi_sim import aux as A, models as M
    from fsi_sim.policy import OBS_SCALE, make_features
    from fsi_sim.sb3 import SB3VecEnv
    torch.manual_seed(0)
    predictor = M.ForcePredictor("blackbox", hidden=16, rnn="lstm")
    predictor.in_scale.copy_(torch.rand(13) + 0.5)
    adapter = SB3VecEnv(make_env("train", 8, seed=0, max_steps=20), make_features("recurrent"))
    model = A.AuxRecurrentPPO("MlpLstmPolicy", VecMonitor(adapter), n_steps=32, batch_size=64, n_epochs=1,
                              policy_kwargs=dict(lstm_hidden_size=16, n_lstm_layers=1), device="cpu", seed=0)
    A.init_from_predictor(model.policy, predictor)
    obs = torch.randn(5, 3, 15)
    obs[..., 10:12] = 0.0                                 # the predictor does not read the target vector
    want, _ = predictor.enc(obs[..., A.ONBOARD].transpose(0, 1) / predictor.in_scale)
    got, _ = model.policy.lstm_actor(obs / torch.as_tensor(OBS_SCALE))
    assert torch.allclose(got, want.transpose(0, 1), atol=1e-5)

    model.setup_aux(adapter, A.ForceHead.from_predictor(predictor), horizon=6, epochs=1, batch_envs=4)
    before = [p.detach().clone() for p in model.policy.lstm_actor.parameters()]
    model.learn(64)                                       # two rollouts; episodes end inside them
    assert np.isfinite(model.aux_loss)
    assert not adapter.record["done"]                     # emptied after every rollout
    assert any(not torch.equal(a, b) for a, b in zip(before, model.policy.lstm_actor.parameters()))
