"""A moving version of the three-window result: each dot is one published signal.

    python3 10_decay_animation.py

Reads output/result1_windows.csv (written by 02_decay_panel.py) and saves output/anim_decay.gif.
Nothing is estimated here. A dot sits in the bin of the signal's mean monthly long-short return in the window
shown, and moves when the window changes: the publishing paper's own sample, the years between the end of that
sample and publication, and the years after publication. Returns outside the axis are put in the end bins.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

OUT = Path(__file__).resolve().parent / "output"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#d9d9d6"
LO, HI, WIDTH = -1.0, 2.5, 0.1
STAGES = [("in_sample", "Inside the publishing paper's own sample"),
          ("post_sample", "After that sample ends, before publication"),
          ("post_pub", "After publication")]

d = pd.read_csv(OUT / "result1_windows.csv")
n = len(d)


def positions(col):
    """Dot plot: x is the middle of the signal's bin, y is its place in the stack of that bin."""
    b = np.floor((d[col].clip(LO, HI - 1e-9) - LO) / WIDTH).astype(int)
    y = np.zeros(n)
    for k in np.unique(b):
        idx = np.flatnonzero(b.values == k)
        idx = idx[np.argsort(d[col].values[idx], kind="stable")]
        y[idx] = np.arange(len(idx)) + 0.5
    return LO + (b.values + 0.5) * WIDTH, y


P = [positions(c) for c, _ in STAGES]
means = [d[c].mean() for c, _ in STAGES]
below = [int((d[c] < 0).sum()) for c, _ in STAGES]
top = max(p[1].max() for p in P) + 5.5

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False})
fig, ax = plt.subplots(figsize=(9.2, 4.2))
fig.subplots_adjust(left=0.06, right=0.96, top=0.76, bottom=0.21)
head = fig.text(0.06, 0.925, "", fontsize=13, color=INK, weight="bold")
sub = fig.text(0.06, 0.865, "", fontsize=9.5, color=MUTED, va="top", linespacing=1.5)
ax.set_xlim(LO, HI); ax.set_ylim(0, top); ax.set_yticks([])
ax.set_xticks(np.arange(LO, HI + 0.01, 0.5))
ax.set_xticklabels(["-1.0\nor less"] + [f"{v:.1f}" for v in np.arange(LO + 0.5, HI - 0.01, 0.5)] + ["2.5\nor more"])
ax.set_xlabel("mean long-short return of the signal, % per month")
ax.axvline(0, color=GRID, lw=1.2, zorder=0)
ref = ax.axvline(means[0], color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
ref_lab = ax.text(means[0] + 0.03, top * 0.99, f"mean in the paper's sample {means[0]:.3f}", color=MUTED, fontsize=8.5, va="top")
mean_line = ax.axvline(means[0], color=ORANGE, lw=2.2, zorder=2)
mean_lab = ax.text(0, top * 0.99, "", color=INK, fontsize=10.5, weight="bold", va="top", ha="right")
dots = ax.scatter(P[0][0], P[0][1], s=34, color=BLUE, edgecolor="white", linewidth=0.7, zorder=3)

HOLD, MOVE = 26, 22
frames = [(0, 0.0)] * HOLD + [(0, k / MOVE) for k in range(1, MOVE + 1)] + [(1, 0.0)] * HOLD \
    + [(1, k / MOVE) for k in range(1, MOVE + 1)] + [(2, 0.0)] * (HOLD + 14)


def ease(u):
    return u * u * (3 - 2 * u)


def draw(f):
    s, u = f
    e, t = ease(u), min(s + 1, 2)
    x = (1 - e) * P[s][0] + e * P[t][0]
    y = (1 - e) * P[s][1] + e * P[t][1]
    dots.set_offsets(np.column_stack([x, y]))
    m = (1 - e) * means[s] + e * means[t]
    mean_line.set_xdata([m, m]); mean_lab.set_position((m - 0.03, top * 0.99))
    shown = t if u > 0.5 else s
    mean_lab.set_text(f"mean {m:.3f}")
    ref.set_visible(s > 0 or u > 0); ref_lab.set_visible(s > 0 or u > 0)
    head.set_text(f"{shown + 1}. {STAGES[shown][1]}")
    change = "" if shown == 0 else f" Mean return {100 * (means[shown] / means[0] - 1):+.0f}% against the paper's own sample."
    sub.set_text(f"{n} published stock-return signals, 1926 to 2024. Each dot is one signal.\n{below[shown]} of {n} are below zero." + change)
    return []


FuncAnimation(fig, draw, frames=frames, blit=False).save(OUT / "anim_decay.gif", writer=PillowWriter(fps=14), dpi=100)
print(f"wrote {OUT / 'anim_decay.gif'}")
