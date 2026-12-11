"""Slide figures: one snapshot of each viscous flow family, the robot holding station with C0.

    .venv/bin/python beamer/final/figure/make_flows.py            # from the project root: simulate (CPU, about a minute) and draw
    .venv/bin/python beamer/final/figure/make_flows.py pairs      # simulate one family again
    .venv/bin/python beamer/final/figure/make_flows.py --draw     # redraw from figure/flows.npz
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
CACHE = os.path.join(HERE, "flows.npz")
# family, suite whose stored flows are used, seed, control steps before the picture is taken,
# colour limit of the vorticity (the vortex pairs in still water are weaker than a wake)
PANELS = [("wake", "ns-L1", 0, 40, 4.0), ("gusts", "ns-L3-gusts", 0, 40, 4.0), ("flap", "ns-L3-flap", 0, 40, 4.0),
          ("pairs", "ns-L3-pairs", 2, 40, 2.5)]
SURFACE, INK_2, MUTED = "#ffffff", "#52514e", "#898781"


def simulate():
    import torch
    torch.set_num_threads(4)
    from fsi_sim import benchmark as B
    from fsi_sim.controllers import DOBController
    out = dict(np.load(CACHE)) if os.path.exists(CACHE) else {}
    for name, suite, seed, steps, _ in PANELS:
        if ONLY and name not in ONLY:
            continue
        env = B.make_env(suite, 1, seed=seed, auto_reset=False, device="cpu")
        obs = env.reset()
        ctrl = DOBController(kp=4.0, kd=8.0, alpha=1.0)
        ctrl.reset(env)
        for _ in range(steps):
            obs, _, _, _, info = env.step(ctrl.act(obs, env))
        s = env.sim_ns
        c = s.obs_c.clone()
        c[..., 1] += s.obs_amp * torch.sin(s.obs_w * s.t[:, None] + s.obs_ph)
        out[name + "_w"] = s.vorticity()[0].numpy().astype(np.float16)
        out[name + "_body"] = s.c[0].numpy()
        out[name + "_obs"] = np.concatenate([c[0, 0].numpy(), s.obs_r[0, :1].numpy(), s.obs_amp[0, :1].numpy()])
        out[name + "_dist"] = np.float64(info["distance"][0])
        out["box"] = np.array([s.Lx, s.Ly, float(env.origin[0]), float(env.origin[1]), s.a, s.dx])
        print(name, "distance from target", float(info["distance"][0]), flush=True)
    np.savez_compressed(CACHE, **out)


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(CACHE)
    Lx, Ly, tx, ty, a, dx = d["box"]
    view = (tx - 8.0, tx + 5.0, ty - 3.6, ty + 3.6)
    for name, *_, vmax in PANELS:
        fig = plt.figure(figsize=(4.4, 4.4 * 7.2 / 13.0), dpi=300, facecolor=SURFACE)
        ax = fig.add_axes([0, 0, 1, 1])
        w = d[name + "_w"].astype(np.float32)
        ax.imshow(w, origin="lower", extent=(0, Lx, 0, Ly), cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="bilinear")
        ox, oy, r, amp = d[name + "_obs"]
        if r > 0:
            if amp != 0:
                ax.annotate("", (ox, oy + 1.35), (ox, oy - 1.35),
                            arrowprops=dict(arrowstyle="<->", color=INK_2, lw=1.0))
            ax.add_patch(plt.Circle((ox, oy), r, fc="#898781", ec=SURFACE, lw=0.8, zorder=3))
        bx, by = d[name + "_body"]
        ax.add_patch(plt.Circle((bx, by), a, fc="#0b0b0b", ec=SURFACE, lw=0.8, zorder=4))
        ax.plot([tx], [ty], "+", ms=7, mew=1.3, color="#f0c000", zorder=5)
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
        ax.axis("off")
        fig.savefig(os.path.join(HERE, f"ns_{name}.png"), facecolor=SURFACE)
        plt.close(fig)
        print("ns_" + name + ".png")


ONLY = [a for a in sys.argv[1:] if not a.startswith("--")]      # families to simulate again (default: all)

if __name__ == "__main__":
    if "--draw" not in sys.argv:
        simulate()
    draw()
