"""Figures for rung R6 (Kalman filter with a daily shape that keeps learning).

Usage (from the battery-rl folder, after 05_run_adaptive_kalman.py):
    python scripts/06_plot_adaptive_kalman.py

Writes figures/r6_daily_shape.png and figures/r6_daily_shape.gif
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/ladder"
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
C_LEARN, C_TRAIN, C_ACT = "#009E73", "#8a8a8a", "black"


def letter(ax, s, dx, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def load_shapes():
    d = pd.read_csv(RES / "r6_daily_shape_by_month.csv")
    months = list(dict.fromkeys(d.month))
    def mat(col):
        m = d.pivot(index="month", columns="hour", values=col).loc[months].values
        return np.exp(m - m.mean(1, keepdims=True))          # price at each hour relative to the day's (geometric) average
    return months, mat("train_shape_z"), mat("learned_shape_z"), mat("actual_mean_z")


def peak_hours(m, smooth=3):
    s = pd.DataFrame(m).rolling(smooth, min_periods=1, center=True).mean().values
    return s.argmax(1)


def shape_figure(titles):
    months, tr, le, ac = load_shapes()
    t = np.array([int(m[:4]) + (int(m[5:7]) - 0.5) / 12 for m in months])
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.6, wspace=0.35, left=0.09, right=0.93, top=0.93, bottom=0.09)
    axa = fig.add_subplot(gs[0, :]); axb = fig.add_subplot(gs[1, 0]); axc = fig.add_subplot(gs[1, 1])

    im = axa.imshow(le.T, aspect="auto", origin="lower", cmap="viridis", extent=[t[0] - 1 / 24, t[-1] + 1 / 24, -0.5, 23.5],
                    vmin=0.5, vmax=1.8)
    axa.plot(t, peak_hours(le, 1), color="white", lw=0.9)
    axa.set_yticks([0, 6, 12, 18, 23]); axa.set_ylabel("Hour of day")
    axa.set_xticks([2010, 2015, 2020, 2025])
    axa.set_title(titles["a"])
    cb = fig.colorbar(im, ax=axa, pad=0.01, fraction=0.04)
    cb.set_label("Learned price /\nday's average", fontsize=7); cb.ax.tick_params(labelsize=7)
    letter(axa, "a", -0.08)

    hours = np.arange(24)
    for ax, m_end, key in ((axb, "2020-08", "b"), (axc, "2024-08", "c")):
        i = months.index(m_end)
        ax.plot(hours, tr[i], color=C_TRAIN, lw=1.4, ls="--")
        ax.plot(hours, le[i], color=C_LEARN, lw=1.6)
        lo, hi = max(0, i - 2), i + 1
        ax.plot(hours, ac[lo:hi].mean(0), "o", color=C_ACT, ms=2.6)
        ax.set_xticks([0, 6, 12, 18, 23]); ax.set_xlim(-0.5, 23.5); ax.set_ylim(0.3, 2.45)
        ax.set_xlabel("Hour of day (local clock)")
        ax.set_title(titles[key])
        letter(ax, key, -0.2)
    axb.set_ylabel("Price / day's average")
    axb.text(0.3, 2.33, "training shape (fixed, R4/R5)", color=C_TRAIN, fontsize=7)
    axb.text(0.3, 2.17, "learned shape (R6)", color=C_LEARN, fontsize=7)
    axb.text(0.3, 2.01, "actual, June to August", color=C_ACT, fontsize=7)
    return fig


def shape_gif(path, title, fps=8):
    months, tr, le, ac = load_shapes()
    hours = np.arange(24)
    top = 1.05 * max(le.max(), ac.max(), tr.max())
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=100)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.84, bottom=0.15)

    def draw(i):
        ax.cla()
        ax.plot(hours, tr[i], color=C_TRAIN, lw=1.4, ls="--", label="training shape (fixed, R4/R5)")
        ax.plot(hours, le[i], color=C_LEARN, lw=2.0, label="learned shape (R6)")
        ax.plot(hours, ac[i], "o", color=C_ACT, ms=3, label="actual that month")
        ax.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 23]); ax.set_xlim(-0.5, 23.5); ax.set_ylim(0.3, top)
        ax.set_xlabel("Hour of day (local clock)"); ax.set_ylabel("Price / day's average")
        ax.set_title(title, fontsize=9)
        ax.text(0.98, 0.95, months[i], transform=ax.transAxes, ha="right", va="top", fontsize=12, fontweight="bold")
        ax.legend(loc="upper left", fontsize=7)

    frames = list(range(len(months))) + [len(months) - 1] * 16
    FuncAnimation(fig, draw, frames=frames).save(path, writer=PillowWriter(fps=fps), dpi=100,
                                                 savefig_kwargs={"facecolor": "white"})
    plt.close(fig)


if __name__ == "__main__":
    # titles were checked against results/ladder/r6_daily_shape_by_month.csv; re-check them if the numbers change
    TITLES = {"a": "The learned summer peak (white line) moved from early afternoon in 2010-14 to 8-9 p.m.\nin 2024-25; the winter peak stayed near 5 p.m.",
              "b": "August 2020: learned and training\nshapes agree",
              "c": "August 2024: the learned shape has\nfollowed the peak to 8 p.m.",
              "gif": "Daily price shape: fixed (R4/R5) vs learning (R6)"}
    fig = shape_figure(TITLES); fig.savefig(FIG / "r6_daily_shape.png"); plt.close(fig)
    shape_gif(FIG / "r6_daily_shape.gif", TITLES["gif"])
    print("wrote figures/r6_daily_shape.png, r6_daily_shape.gif")
