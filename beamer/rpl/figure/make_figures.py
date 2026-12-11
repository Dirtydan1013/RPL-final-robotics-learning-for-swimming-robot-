"""Slide figures: flow-panel snapshots from the simulator.

    ../../.venv/bin/python figure/make_figures.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from demo import pd_controller                  # noqa: E402
from fsi_sim.env import CylinderFSIEnv          # noqa: E402
from fsi_sim.render import Renderer             # noqa: E402


def snapshot(flow, step, seed, name, bare, dpi=220, view=None, figsize=(11.0, 5.6), cbar=False,
             cbar_bounds=(0.70, 1.03, 0.29, 0.024), force_scale=1.2):
    env = CylinderFSIEnv(flow=flow, task="station", max_steps=160, n_sub=4, dt=0.05,
                         render_mode="rgb_array")
    env._renderer = Renderer(dpi=dpi, view=view, figsize=figsize, cbar_bounds=cbar_bounds,
                             force_scale=force_scale)
    env.reset(seed=seed)
    for _ in range(step):
        env.step(pd_controller(env))
    env.render()
    r = env._renderer
    ax = r.ax
    ax.set_title("", loc="left")
    r.ax_p.set_visible(False)      # only the flow panel goes on the slides
    r.ax_f.set_visible(False)
    if bare:
        ax.get_legend().remove()
        r._cax.set_visible(cbar)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([])
        ax.set_yticks([])
    r.fig.canvas.draw()
    box = ax.get_tightbbox(r.fig.canvas.get_renderer())
    box = box.transformed(r.fig.dpi_scale_trans.inverted()).padded(0.02)
    out = os.path.join(HERE, name)
    r.fig.savefig(out, bbox_inches=box, dpi=dpi, facecolor="white")
    env.close()
    print(out)


if __name__ == "__main__":
    # wide strip for the first slide: no legend (the caption explains the marks), larger type
    snapshot("karman", 107, 0, "sim_strip.png", bare=True, cbar=True, dpi=220,
             view=(-8.0, 8.0, -3.1, 3.1), figsize=(10.0, 5.1),
             cbar_bounds=(0.66, 1.12, 0.33, 0.045), force_scale=2.4)   # longer arrows: the figure is small on the slide
    snapshot("karman", 107, 0, "flow_karman.png", bare=True, dpi=150)
    snapshot("gas", 107, 0, "flow_gas.png", bare=True, dpi=150)
    snapshot("dipoles", 70, 0, "flow_dipoles.png", bare=True, dpi=150)
