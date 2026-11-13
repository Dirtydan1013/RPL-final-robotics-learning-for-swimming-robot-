"""Roll out a hand-written controller and save a GIF and a PNG snapshot.

    python scripts/demo.py --flow karman --task station --out results/karman_station
    python scripts/demo.py --controller c0 --strength 1.5 --f-max 1.0 --out results/c0
    python scripts/demo.py --controller c4 --strength 1.5 --f-max 1.0 --out results/c4

Controllers: ``demo`` (PD with privileged velocity, used for the slide figures),
``c0`` (onboard PD + disturbance observer), ``c4`` (privileged planner), ``zero``.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fsi_sim.benchmark import scaled             # noqa: E402
from fsi_sim.controllers import DOBController, MPCController, ZeroController  # noqa: E402
from fsi_sim.env import CylinderFSIEnv          # noqa: E402
from fsi_sim.render import save_gif             # noqa: E402


def pd_controller(env, kp=1.2, kd=2.0, yaw=0.1):
    """Reactive baseline: PD on ground-frame position error plus drag feed-forward.
    Uses privileged ground velocity; it is a demo driver, not a learned policy."""
    err = env.target - env.pos_ground
    vel = env.vel_ground
    # thrust that cancels the mean drag of the stream on a body at rest over the ground
    hold = -0.5 * env.sim.p.rho * env.sim.p.cd * 2 * env.sim.p.a * abs(env.u_inf) * env.u_inf
    force = kp * err - kd * vel + hold
    body = force * np.exp(-1j * env.psi) / env.f_max
    return np.array([body.real, body.imag, yaw], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", default="karman")
    ap.add_argument("--task", default="station")
    ap.add_argument("--controller", default="demo", choices=["demo", "c0", "c4", "zero"])
    ap.add_argument("--strength", type=float, default=1.0, help="scale of the vortex circulation")
    ap.add_argument("--f-max", type=float, default=1.5, help="thrust limit")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=2, help="render every k-th step")
    ap.add_argument("--snapshot", type=int, default=None, help="step to save as PNG")
    ap.add_argument("--out", default="results/demo")
    args = ap.parse_args()

    _, flow_kwargs = scaled([(args.flow, {})], args.strength)[0]
    env = CylinderFSIEnv(flow=args.flow, task=args.task, max_steps=args.steps, f_max=args.f_max,
                         n_sub=4, dt=0.05, flow_kwargs=flow_kwargs, render_mode="rgb_array")
    obs, _ = env.reset(seed=args.seed)
    ctrl = {"demo": None, "c0": DOBController(), "c4": MPCController(horizon=12),
            "zero": ZeroController()}[args.controller]
    if ctrl is not None:
        ctrl.reset(env.core)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    snap = args.steps * 2 // 3 if args.snapshot is None else args.snapshot
    frames, total = [], 0.0
    for k in range(args.steps):
        action = pd_controller(env) if ctrl is None else ctrl.act(obs[None], env.core)[0]
        obs, r, term, trunc, info = env.step(action)
        total += r
        if k % args.every == 0 or k == snap:
            frame = env.render()
            if k % args.every == 0:
                frames.append(frame)
            if k == snap:
                from PIL import Image
                Image.fromarray(frame).save(args.out + ".png")
        if term or trunc:
            break
    save_gif(frames, args.out + ".gif", fps=10)
    print(f"{args.flow}/{args.task}: {k + 1} steps, return {total:.2f}, "
          f"final distance {info['distance']:.2f}, frames {len(frames)} -> {args.out}.gif")


if __name__ == "__main__":
    main()
