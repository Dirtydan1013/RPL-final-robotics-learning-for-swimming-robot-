"""Figure for experiment E1: force-prediction error against look-ahead time, one
panel per level of unseen flow.

    python scripts/plot_prediction.py                 # reads runs/predictor, writes results/prediction.png

Learned models are drawn in colour (mean over seeds, band from the worst to the
best seed); the two models that are not learned are drawn in grey.
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LEVELS = [("L1", "L1: same flows, new draws"), ("L2", "L2: outside the training range"),
          ("L3-gas", "L3: random vortices"), ("L3-dipoles", "L3: vortex pairs")]
# At most three learned models are drawn: three categorical hues that stay distinguishable in
# every pairing.  The other variants differ from the black box by less than a line width;
# scripts/summarise_prediction.py lists them all.  Baselines are grey and dashed.
LEARNED = [("blackbox", "black-box GRU", "#2a78d6"),
           ("residual", "physics for own motion + learned flow part", "#eb6834"),
           ("oracle", "true self-pressure given (upper bound)", "#1baf7a")]
FIXED = [("persistence", "force stays as it is", (0, (4, 2))),
         ("no_vortex_physics", "thrust and drag only, no flow sensing", (0, (1, 1.6)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/predictor")
    ap.add_argument("--subset", default="station", choices=["station", "all"])
    ap.add_argument("--metric", default="force", choices=["force", "drift"])
    ap.add_argument("--out", default="results/prediction.png")
    args = ap.parse_args()

    base = json.load(open(os.path.join(args.runs, "baselines", "metrics.json")))
    step = 0.25
    runs = {}
    for kind, _, _ in LEARNED:
        files = sorted(glob.glob(os.path.join(args.runs, f"{kind}_s*", "metrics.json")))
        runs[kind] = [json.load(open(f))["results"] for f in files]

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 4.3), dpi=160, sharey=True, facecolor=SURFACE)
    for ax, (level, title) in zip(axes, LEVELS):
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=8, length=3)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for key, label, dash in FIXED:
            y = np.array(base["results"][key][level][args.subset][args.metric])
            ax.plot(step * np.arange(1, len(y) + 1), y, color=INK_2, lw=1.6, ls=dash, label=label)
        for kind, label, color in LEARNED:
            if not runs[kind]:
                continue
            ys = np.array([r[level][args.subset][args.metric] for r in runs[kind]])
            t = step * np.arange(1, ys.shape[1] + 1)
            if len(ys) > 1:
                ax.fill_between(t, ys.min(0), ys.max(0), color=color, alpha=0.18, lw=0)
            ax.plot(t, ys.mean(0), color=color, lw=2.0, label=f"{label}" + (
                f"  ({len(ys)} seeds)" if len(ys) > 1 else ""))
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("look-ahead time", fontsize=9, color=INK_2)
        ax.set_xlim(0, None)
    top = max(line.get_ydata().max() for ax in axes for line in ax.get_lines())
    axes[0].set_ylim(0, 1.05 * top)
    if args.metric == "force":
        axes[0].set_ylabel("force error / typical force", fontsize=9, color=INK_2)
        if axes[0].get_ylim()[1] > 1.0:
            for ax in axes:
                ax.axhline(1.0, color=AXIS, lw=0.8)
    else:
        axes[0].set_ylabel("position error caused (body radius = 0.5)", fontsize=9, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper left", ncol=3, frameon=False, fontsize=8.5,
                     handlelength=2.6, columnspacing=2.0, bbox_to_anchor=(0.04, 1.0))
    for txt in leg.get_texts():
        txt.set_color(INK_2)
    where = "body near its target" if args.subset == "station" else "all situations"
    fig.text(0.008, 0.012, f"Windows: {where}. One control step = 0.25 time units; "
             "a vortex takes about 1 time unit to pass the body.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.88))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, facecolor=SURFACE)
    print(args.out)


if __name__ == "__main__":
    main()
