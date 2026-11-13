"""Figures for the control experiment.

    python scripts/plot_policies.py      # reads runs/policy, writes results/control.png
                                         # and results/control_training.png

``control.png``: every controller on every test level.  Top row, share of episodes in
which the body is swept more than 3 units from its target; bottom row, position error
over the episodes in which it was not.  One dot per training seed, a bar at their mean.
``control_training.png``: validation curve of every training run.
"""
import argparse
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from summarise_policies import LEVELS, load, planner, stats       # noqa: E402

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
HAND, PLAIN, PRE = INK_2, "#2a78d6", "#eb6834"
TITLES = {"L1": "L1: same flows, new draws", "L2": "L2: outside the training range",
          "L3-gas": "L3: random vortices", "L3-dipoles": "L3: vortex pairs"}
# controller, tick label, colour
CTRL = [("C0", "C0\nreactive", HAND), ("C1", "C1\nwindow", PLAIN), ("C2-random", "C2\nrandom\nencoder", PLAIN),
        ("C2-street", "C2\nstreet\nencoder", PRE), ("C2-diverse", "C2\ndiverse\nencoder", PRE),
        ("C4", "C4\nplanner", HAND)]
GROUPS = [(HAND, "hand-written (C4 sees the true flow)"),
          (PLAIN, "learned, no pretraining (random encoder: same network, never trained)"),
          (PRE, "learned on a pretrained encoder")]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def comparison(args):
    table, c4 = load(args.file), planner()
    n = max(k[0] for k in table)
    rows = [("lost", "episodes swept away (%)", 100.0), ("held", "position error while holding\n(body radius = 0.5)", 1.0)]
    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.6), dpi=160, sharey="row", facecolor=SURFACE)
    for i, (key, ylabel, scale) in enumerate(rows):
        for j, level in enumerate(LEVELS):
            ax = axes[i, j]
            style(ax)
            for x, (name, _, color) in enumerate(CTRL):
                if name == "C4":
                    m = c4[level]
                    v = np.array([m["lost"][0] if key == "lost" else m["rms"][0]]) * scale
                    ax.plot([x], v, "o", ms=7, mfc=SURFACE, mec=color, mew=1.6, zorder=3)   # hollow: 16 episodes
                else:
                    v = np.array([stats(r)[key] for r in table[(n, level, name)]]) * scale
                    ax.plot(np.full(len(v), x) + np.linspace(-0.14, 0.14, len(v)) * (len(v) > 1), v, "o",
                            ms=7, mfc=color, mec=SURFACE, mew=1.2, zorder=3)
                ax.plot([x - 0.3, x + 0.3], [v.mean()] * 2, color=color, lw=2.0, solid_capstyle="round", zorder=2)
                if key == "lost":
                    ax.annotate(f"{v.mean():.0f}" if v.mean() >= 9.5 else f"{v.mean():.1f}", (x, v.max()),
                                xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=INK_2)
            ax.set_xlim(-0.6, len(CTRL) - 0.4)
            ax.set_xticks(range(len(CTRL)))
            ax.set_xticklabels([c[1] for c in CTRL] if i == 1 else [], fontsize=7, color=INK_2)
            ax.tick_params(axis="x", length=0)
            if i == 0:
                ax.set_title(TITLES[level], loc="left", fontsize=10, color=INK)
        axes[i, 0].set_ylabel(ylabel, fontsize=9, color=INK_2)
        axes[i, 0].set_ylim(0, None)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=7, mfc=c, mec=SURFACE, mew=1.2) for c, _ in GROUPS]
    leg = fig.legend(handles, [g[1] for g in GROUPS], loc="upper left", ncol=3, frameon=False, fontsize=8.5,
                     columnspacing=2.0, handletextpad=0.3, bbox_to_anchor=(0.04, 1.0))
    for txt in leg.get_texts():
        txt.set_color(INK_2)
    fig.text(0.008, 0.012, f"Filled dots: one training seed each, {n} episodes per level, the same episodes for every "
             "controller. Bar: mean over seeds. Policies were trained on the training street only. "
             "Hollow dot: C4 on 16 episodes.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(args.out, facecolor=SURFACE)
    print(args.out)


def training(args):
    from fsi_sim.benchmark import evaluate
    from fsi_sim.controllers import DOBController
    from evaluate_policies import C0_GAINS
    c0 = 100.0 * evaluate(DOBController(**C0_GAINS), "L1", n_episodes=32, seed=7)["lost"].mean()
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.6), dpi=160, sharey=True, facecolor=SURFACE)
    for ax, (name, label, color) in zip(axes, CTRL[1:5]):
        style(ax)
        ax.axhline(c0, color=HAND, lw=1.2)
        for f in sorted(glob.glob(os.path.join(args.runs, f"{name}_s*", "progress.csv"))):
            a = np.loadtxt(f, delimiter=",", skiprows=1)
            ax.plot(a[:, 0] / 1e6, 100.0 * a[:, 4], color=color, lw=2.0, solid_capstyle="round")
        ax.set_title(label.replace("\n", " "), loc="left", fontsize=10, color=INK)
        ax.set_xlabel("environment steps (millions)", fontsize=9, color=INK_2)
        ax.set_xlim(0, None)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("validation episodes swept away (%)", fontsize=9, color=INK_2)
    axes[0].annotate("C0, same episodes", (axes[0].get_xlim()[1], c0), xytext=(-2, 4), textcoords="offset points",
                     ha="right", fontsize=8, color=INK_2)
    fig.text(0.008, 0.015, "One line per training seed. Validation: 32 fixed L1 episodes, the policy acting "
             "without exploration noise.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = args.out.replace(".png", "_training.png")
    fig.savefig(out, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="runs/policy/evaluation.json")
    ap.add_argument("--runs", default="runs/policy")
    ap.add_argument("--out", default="results/control.png")
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    comparison(args)
    training(args)
