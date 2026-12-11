"""Result figures for the slides, drawn at the size they have on a slide (16 cm wide).

    .venv/bin/python beamer/final/figure/make_figures.py        # from the project root

pv_prediction.png   point-vortex: force error against look-ahead time, four test levels
pv_control.png      point-vortex: share of episodes swept away, every controller
ns_control.png      viscous flow: position error while holding, every controller
ns_partial.png      viscous flow: validation curves of the unfinished fine-tuning and
                    auxiliary-loss runs next to the finished model-free runs
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from summarise_policies import load, planner, stats              # noqa: E402

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
FS = 6.5                      # points, on the slide
DPI = 300


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelsize=FS - 0.5, length=2, width=0.5, pad=2)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def legend(fig, handles, labels, ncol, x=0.045, **kw):
    kw = {"handlelength": 2.2, "columnspacing": 1.6, "handletextpad": 0.5, **kw}
    leg = fig.legend(handles, labels, loc="upper left", ncol=ncol, frameon=False, fontsize=FS, bbox_to_anchor=(x, 1.0),
                     borderaxespad=0.1, labelspacing=0.35, **kw)
    for txt in leg.get_texts():
        txt.set_color(INK_2)


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), facecolor=SURFACE, dpi=DPI)
    plt.close(fig)
    print(name)


# ------------------------------------------------------------------ point-vortex: prediction
def pv_prediction():
    runs = os.path.join(ROOT, "runs", "predictor")
    levels = [("L1", "L1: same family"), ("L2", "L2: outside the range"),
              ("L3-gas", "L3: random vortices"), ("L3-dipoles", "L3: vortex pairs")]
    learned = [("blackbox", "black-box GRU", BLUE), ("residual", "physics for own motion + learned flow part", ORANGE),
               ("oracle", "true self-pressure given (upper bound)", GREEN)]
    fixed = [("persistence", "force stays as it is", (0, (4, 2))),
             ("no_vortex_physics", "no flow sensing (thrust and drag only)", (0, (1, 1.6)))]
    base = json.load(open(os.path.join(runs, "baselines", "metrics.json")))["results"]
    fig, axes = plt.subplots(1, 4, figsize=(5.95, 1.6), sharey=True, facecolor=SURFACE)
    for ax, (level, title) in zip(axes, levels):
        style(ax)
        for key, label, dash in fixed:
            y = np.array(base[key][level]["station"]["force"])
            ax.plot(0.25 * np.arange(1, len(y) + 1), y, color=INK_2, lw=1.0, ls=dash, label=label)
        for kind, label, color in learned:
            ys = np.array([json.load(open(f))["results"][level]["station"]["force"]
                           for f in sorted(glob.glob(os.path.join(runs, f"{kind}_s*", "metrics.json")))])
            t = 0.25 * np.arange(1, ys.shape[1] + 1)
            ax.fill_between(t, ys.min(0), ys.max(0), color=color, alpha=0.18, lw=0)
            ax.plot(t, ys.mean(0), color=color, lw=1.4, label=label)
        ax.axhline(1.0, color=AXIS, lw=0.6)
        ax.set_title(title, loc="left", fontsize=FS + 0.5, color=INK, pad=3)
        ax.set_xlabel("look-ahead time", fontsize=FS, color=INK_2, labelpad=1.5)
        ax.set_xlim(0, 3.1)
        ax.set_xticks([0, 1, 2, 3])
    axes[0].set_ylim(0, 1.6)
    axes[0].set_ylabel("force error / typical force", fontsize=FS, color=INK_2, labelpad=2)
    h, lab = axes[0].get_legend_handles_labels()
    order = [2, 0, 3, 1, 4]                      # legends fill by column: learned on top, fixed below
    legend(fig, [h[i] for i in order], [lab[i] for i in order], ncol=3)
    fig.subplots_adjust(left=0.065, right=0.995, top=1 - 0.47 / 1.6, bottom=0.3 / 1.6, wspace=0.07)
    save(fig, "pv_prediction.png")


# ------------------------------------------------------------------ dot plots of controllers
def panels(ctrl, levels, values, xlabel, xmax, xticks, fmt, groups, name, left, height, hollow=()):
    """One row per controller (named once, on the left), one panel per test level.  A dot per
    training seed, a bar at their mean, the mean written beside them."""
    fig, axes = plt.subplots(1, len(levels), figsize=(5.95, height), sharex=True, sharey=True, facecolor=SURFACE)
    for ax, (level, title) in zip(axes, levels):
        style(ax)
        ax.grid(axis="y", lw=0)
        ax.grid(axis="x", color=GRID, lw=0.5)
        for y, (key, _, color) in enumerate(ctrl):
            v = np.atleast_1d(values(level, key))
            ax.plot([v.mean()] * 2, [y - 0.36, y + 0.36], color=color, lw=1.2, solid_capstyle="round", zorder=2)
            ys = np.full(len(v), float(y)) + np.linspace(-0.26, 0.26, len(v)) * (len(v) > 1)
            if key in hollow:
                ax.plot(v, ys, "o", ms=3.3, mfc=SURFACE, mec=color, mew=0.9, zorder=3)
            else:
                ax.plot(v, ys, "o", ms=3.3, mfc=color, mec=SURFACE, mew=0.5, zorder=3)
            ax.annotate(fmt(v.mean()), (v.max(), y), xytext=(4.5, 0), textcoords="offset points", va="center",
                        fontsize=FS - 1, color=INK_2)
        ax.set_title(title, loc="left", fontsize=FS + 0.5, color=INK, pad=3)
        ax.tick_params(axis="y", length=0, pad=3)
    axes[0].set_xlim(0, xmax)
    axes[0].set_xticks(xticks)
    axes[0].set_ylim(len(ctrl) - 0.45, -0.55)
    axes[0].set_yticks(range(len(ctrl)))
    axes[0].set_yticklabels([c[1] for c in ctrl], fontsize=FS, color=INK_2)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=3.8, mfc=SURFACE if h else c, mec=c if h else SURFACE,
                          mew=1.0 if h else 0.6) for c, h, _ in groups]
    legend(fig, handles, [g[2] for g in groups], ncol=len(groups), x=0.0, handlelength=1.0, columnspacing=1.3,
           handletextpad=0.2)
    top = 1.0 - 0.37 / height
    fig.subplots_adjust(left=left, right=0.995, top=top, bottom=0.34 / height, wspace=0.08)
    fig.text((left + 0.995) / 2, 0.012, xlabel, ha="center", va="bottom", fontsize=FS, color=INK_2)
    save(fig, name)


def pv_control():
    table = load([os.path.join(ROOT, "runs", "policy", f) for f in ("evaluation.json", "evaluation_recurrent.json")])
    c4 = planner(os.path.join(ROOT, "runs", "calibration"))
    levels = [("L1", "L1: same family"), ("L2", "L2: outside the range"),
              ("L3-gas", "L3: random vortices"), ("L3-dipoles", "L3: vortex pairs")]
    ctrl = [("C0", "C0  reactive", INK_2), ("C1", "C1  last 8 readings", BLUE),
            ("C1-recurrent", "C1  own memory (LSTM)", BLUE), ("C2-random", "C2  encoder never trained", BLUE),
            ("C2-street", "C2  encoder: street", ORANGE), ("C2-diverse", "C2  encoder: street + random", ORANGE),
            ("C4", "C4  planner, sees the flow", INK_2)]            # street + random = random vortices in a stream

    def values(level, key):
        if key == "C4":
            return 100.0 * np.array([c4[level]["lost"][0]])
        return 100.0 * np.array([stats(r)["lost"] for r in table[(256, level, key)]])

    panels(ctrl, levels, values, "episodes swept away (%)", 50, [0, 20, 40], lambda m: f"{m:.0f}" if m >= 9.5 else f"{m:.1f}",
           [(INK_2, False, "hand-written"), (INK_2, True, "scored on 16 episodes only"),
            (BLUE, False, "learned, no pretraining"), (ORANGE, False, "learned on a pretrained encoder")],
           "pv_control.png", left=0.25, height=1.7, hollow=("C4",))


def ns_control():
    table = load(sorted(glob.glob(os.path.join(ROOT, "runs", "ns", "policy", "evaluation*.json"))))
    levels = [("ns-L1", "wake, L1"), ("ns-L2", "wake, L2"), ("ns-L3-gusts", "gusts"),
              ("ns-L3-flap", "flap"), ("ns-L3-pairs", "pairs, still water")]
    ctrl = [("C0", "C0  reactive", INK_2), ("foresight", "planner, told the force", INK_2),
            ("C1-recurrent", "model-free, own memory", BLUE), ("C2-wake", "C2  encoder: wake", ORANGE),
            ("C2-diverse", "C2  encoder: wake + gusts", ORANGE), ("C2-all", "C2  encoder: all four", ORANGE)]

    def values(level, key):
        return np.array([stats(r)["held"] for r in table[(128, level, key)]])

    panels(ctrl, levels, values, "position error while holding (body radius = 0.5)", 0.44, [0, 0.1, 0.2, 0.3], lambda m: f"{m:.3f}",
           [(INK_2, False, "hand-written"), (INK_2, True, "told the future force"),
            (BLUE, False, "learned, no pretraining"), (ORANGE, False, "learned on a frozen pretrained encoder")],
           "ns_control.png", left=0.235, height=1.6, hollow=("foresight",))


# ------------------------------------------------------------------ viscous flow: unfinished runs
def ns_partial():
    runs = os.path.join(ROOT, "runs", "ns", "policy")
    kinds = [("C1-recurrent", "model-free (finished)", INK_2, 0.9), ("C1-ft", "fine-tuning", BLUE, 1.3),
             ("C1-aux", "auxiliary loss", ORANGE, 1.3), ("C1-ft-aux", "both", GREEN, 1.3)]
    fig, ax = plt.subplots(figsize=(3.05, 1.85), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", which="minor", color=GRID, lw=0.3)
    for name, label, color, lw in kinds:
        for i, f in enumerate(sorted(glob.glob(os.path.join(runs, f"{name}_s?", "progress.csv")))):
            a = np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2)
            ax.plot(a[:, 0] / 1e6, a[:, 3], color=color, lw=lw, solid_capstyle="round", zorder=3 if lw > 1 else 2,
                    label=label if i == 0 else None)
            if name != "C1-recurrent":                           # where the run was cut off
                ax.plot(a[-1:, 0] / 1e6, a[-1:, 3], "o", ms=3.4, mfc=color, mec=SURFACE, mew=0.6, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(0.055, 2.6)
    ax.set_yticks([0.1, 0.2, 0.5, 1.0, 2.0])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlim(0, 1.68)
    ax.set_xlabel("environment steps (millions)", fontsize=FS, color=INK_2, labelpad=1.5)
    ax.set_ylabel("validation position error, wake L1", fontsize=FS, color=INK_2, labelpad=2)
    ax.axvline(1.5, color=AXIS, lw=0.6, ls=(0, (3, 2)))
    ax.annotate("planned end\nof the new runs", (1.5, 2.3), xytext=(-3, 0), textcoords="offset points", ha="right",
                va="top", fontsize=FS - 1, color=MUTED, linespacing=1.0)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.36, 0.84), frameon=False, fontsize=FS, handlelength=1.8,
                    labelspacing=0.3, borderaxespad=0)
    for txt in leg.get_texts():
        txt.set_color(INK_2)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.97, bottom=0.17)
    save(fig, "ns_partial.png")


if __name__ == "__main__":
    pv_prediction()
    pv_control()
    ns_control()
    ns_partial()
