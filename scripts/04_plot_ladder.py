"""Figures and animation for the first rungs.

Usage (from the battery-rl folder, after 03_run_ladder.py):
    python scripts/04_plot_ladder.py

Writes figures/ladder_results.png, figures/week_in_action.png, figures/week_in_action.gif
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_rl.env import BatteryParams, simulate  # noqa: E402

RES = ROOT / "results/ladder"
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
P = BatteryParams()

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})

SPLIT_C = {"train": "#0072B2", "val": "#E69F00", "test": "#CC79A7"}
SPLIT_M = {"train": "o", "val": "s", "test": "D"}
RUNG_C = {"ceiling": "black", "R5": "#56B4E9", "R6b": "#009E73", "R2b": "#D55E00", "R1": "#8a8a8a"}
SHORT = {"R1 fixed schedule": "R1 fixed daily schedule",
         "R2a fixed thresholds": "R2a fixed price levels",
         "R2b moving thresholds": "R2b moving price levels",
         "R3 ridge forecast + thresholds": "R3 ridge forecast + levels",
         "R4 Kalman forecast + thresholds": "R4 Kalman forecast + levels",
         "R5 Kalman forecast + LP (MPC)": "R5 Kalman forecast + LP plan",
         "R6a adaptive Kalman + thresholds": "R6a learning-shape Kalman + levels",
         "R6b adaptive Kalman + LP (MPC)": "R6b learning-shape Kalman + LP plan"}


def letter(ax, s, dx, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def ladder_figure(titles):
    summ = pd.read_csv(RES / "summary.csv")
    prof = pd.read_csv(RES / "profit_by_year.csv", index_col="year")
    df = pd.read_csv(ROOT / "data/processed/pool_price_hourly.csv", usecols=["year"])
    hours = df[df.year >= 2010].groupby("year").size()

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.42})
    fig.subplots_adjust(left=0.255, right=0.865, bottom=0.14, top=0.86)
    rungs = list(SHORT)
    for i, r in enumerate(rungs):
        y = len(rungs) - 1 - i
        for s in ("train", "val", "test"):
            v = summ[(summ.rung == r) & (summ.split == s)].pct_of_ceiling
            if len(v):
                off = {"train": 0.18, "val": 0.0, "test": -0.18}[s]
                axa.plot(v.values[0], y + off, SPLIT_M[s], color=SPLIT_C[s], ms=5,
                         mfc="white" if s == "train" else SPLIT_C[s], mew=1.2)
    axa.set_yticks(range(len(rungs))); axa.set_yticklabels([SHORT[r] for r in rungs][::-1])
    axa.set_xlim(0, 100); axa.set_ylim(-0.6, len(rungs) - 0.4); axa.set_xticks([0, 20, 40, 60, 80, 100])
    axa.set_xlabel("Share of perfect-foresight profit (%)")
    axa.set_title(titles["a"])
    axa.legend(handles=[Line2D([], [], marker=SPLIT_M[s], ls="", color=SPLIT_C[s], mfc="white" if s == "train" else SPLIT_C[s],
                               label={"train": "train", "val": "validation", "test": "test"}[s])
                        for s in ("train", "val", "test")], loc="center left", bbox_to_anchor=(0.58, 0.5), handletextpad=0.2, borderaxespad=0.0, fontsize=7)
    letter(axa, "a", -0.86)

    per_year = prof.div(hours / 8760, axis=0) / 1000          # k$ per MW-year (2025 annualised)
    yrs = per_year.index.values
    for col, key, lab in [("ceiling (perfect foresight)", "ceiling", "ceiling"),
                          ("R6b adaptive Kalman + LP (MPC)", "R6b", "R6b learning shape"),
                          ("R5 Kalman forecast + LP (MPC)", "R5", "R5 fixed shape"),
                          ("R2b moving thresholds", "R2b", "R2b moving levels")]:
        axb.plot(yrs, per_year[col].values, color=RUNG_C[key], lw=1.4 if key != "ceiling" else 1.2,
                 ls="--" if key == "ceiling" else "-")
    axb.axvspan(2020.5, 2022.5, color=SPLIT_C["val"], alpha=0.15, lw=0)
    axb.axvspan(2022.5, 2025.5, color=SPLIT_C["test"], alpha=0.15, lw=0)
    axb.set_xticks([2010, 2015, 2020, 2025]); axb.set_xlim(2009.6, 2028.2)
    axb.set_ylabel("Profit (k$ per MW-year)")
    axb.set_title(titles["b"])
    last = per_year.loc[2025]
    labels = [("ceiling", last["ceiling (perfect foresight)"], "ceiling"),
              ("R6b", last["R6b adaptive Kalman + LP (MPC)"], "R6b learning shape"),
              ("R5", last["R5 Kalman forecast + LP (MPC)"], "R5 fixed shape"),
              ("R2b", last["R2b moving thresholds"], "R2b moving levels")]
    labels.sort(key=lambda t: t[1])                    # bottom to top, pushed up so they never touch
    prev = None
    for key, v, lab in labels:
        y = max(v, 12.0) if prev is None else max(v, prev + 22.0)
        prev = y
        axb.text(2025.4, y, lab, color=RUNG_C[key], va="center", fontsize=7)
    letter(axb, "b", -0.24)
    return fig


def week_data(start_gmt=None, keys=("ceiling", "R6b", "R5", "R2b"), extra_actions=None):
    """extra_actions: optional {name: hourly actions 2010-2025} for strategies not in the ladder file (e.g. a DQN)."""
    df = pd.read_csv(ROOT / "data/processed/pool_price_hourly.csv", usecols=["gmt", "local", "price", "year"], parse_dates=["local"])
    df = df[df.year >= 2010].reset_index(drop=True)
    acts = dict(np.load(RES / "actions_2010_2025.npz", allow_pickle=True))
    acts.update(extra_actions or {})
    test = np.where(df.year.values >= 2023)[0]
    ceil_r = simulate(df.price.values[test], acts["ceiling"][test], P)["reward"]
    if start_gmt is None:            # the 7-day test window where the ceiling earns most
        roll = np.convolve(ceil_r, np.ones(168), mode="valid")
        s = test[int(np.argmax(roll))]
    else:
        s = int(np.where(df.gmt.values == start_gmt)[0][0])
    w = slice(s, s + 168)
    # carry the charge level in from the start of that year, as the year-long episode does
    y0 = np.where(df.year.values == df.year.values[s])[0][0]
    out = {"local": df.local.values[w], "price": df.price.values[w]}
    for key in keys:
        sim = simulate(df.price.values[y0:s + 168], acts[key][y0:s + 168], P)
        out[key + "_soc"] = sim["soc"][s - y0:]
        out[key + "_cum"] = np.cumsum(sim["reward"][s - y0:])
        out[key + "_act"] = acts[key][w]
    return out


def week_axes(fig):
    gs = fig.add_gridspec(3, 1, height_ratios=[1.1, 1, 1], hspace=0.45, left=0.11, right=0.78, top=0.92, bottom=0.1)
    return [fig.add_subplot(gs[i]) for i in range(3)]


NAMES = {"ceiling": "ceiling (knows the future)", "R6b": "R6b learning-shape Kalman + LP", "R5": "R5 fixed-shape Kalman + LP",
         "R2b": "R2b moving price levels"}
WEEK_KEYS = ("ceiling", "R6b", "R5", "R2b")


def draw_week(axs, d, n, title):
    x = np.arange(168)
    a0, a1, a2 = axs
    for ax in axs:
        ax.cla()
    a0.plot(x[:n], d["price"][:n], color="black", lw=1.0)
    a0.set_xlim(0, 167); a0.set_ylim(0, max(d["price"].max() * 1.08, 50))
    a0.set_ylabel("Price\n($/MWh)"); a0.set_title(title)
    for k in WEEK_KEYS:
        c = RUNG_C[k]
        a1.plot(x[:n], d[k + "_soc"][:n], color=c, lw=1.3, ls="--" if k == "ceiling" else "-")
        a2.plot(x[:n], d[k + "_cum"][:n] / 1000, color=c, lw=1.3, ls="--" if k == "ceiling" else "-")
    a1.set_xlim(0, 167); a1.set_ylim(-0.1, P.e_max + 0.15); a1.set_ylabel("Charge\n(MWh)")
    lo = min(0, min(d[k + "_cum"].min() for k in WEEK_KEYS) / 1000)
    hi = max(d[k + "_cum"].max() for k in WEEK_KEYS) / 1000
    a2.set_xlim(0, 167); a2.set_ylim(lo - 0.05 * (hi - lo), hi * 1.08); a2.set_ylabel("Profit so far\n(k$)")
    days = pd.to_datetime(d["local"])
    ticks = [i for i in range(168) if days[i].hour == 0]
    for ax in axs:
        ax.set_xticks(ticks); ax.set_xticklabels([] if ax is not a2 else [days[i].strftime("%a %d %b") for i in ticks])
    if n > 0:
        a0.plot([n - 1], [d["price"][n - 1]], "o", color="black", ms=3)
    # labels ride at the end of each line; stacked upward so they never touch
    span = (a2.get_ylim()[1] - a2.get_ylim()[0])
    order = sorted(WEEK_KEYS, key=lambda k: d[k + "_cum"][max(n - 1, 0)])
    prev = None
    xl = min(max(n, 1), 167) + 2
    for k in order:
        v = d[k + "_cum"][max(n - 1, 0)] / 1000
        y = v if prev is None else max(v, prev + 0.11 * span)
        prev = y
        a2.text(xl, y, NAMES[k], color=RUNG_C[k], va="center", fontsize=7, clip_on=False)


def week_static(d, title):
    fig = plt.figure(figsize=(7.2, 4.8))
    axs = week_axes(fig)
    draw_week(axs, d, 168, title)
    return fig


def week_gif(d, title, path, step=2, fps=12):
    fig = plt.figure(figsize=(7.2, 4.8), dpi=100)
    axs = week_axes(fig)
    frames = list(range(step, 169, step)) + [168] * 12        # hold the last frame for one second
    anim = FuncAnimation(fig, lambda n: draw_week(axs, d, n, title), frames=frames)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100,
              savefig_kwargs={"facecolor": "white"})
    plt.close(fig)


if __name__ == "__main__":
    # titles were checked against results/ladder/*.csv (rerun 03 first; re-check them if the numbers change)
    TITLES = {"a": "R6b leads on every split,\ntest included",
              "b": "R6b out-earned R5 in 15 of 16 years,\nmost in 2024 and 2025",
              "week": "Best test week (2 to 9 March 2023): R6b earns 60% of what perfect\nforesight earns, R5 and R2b about half"}
    fig = ladder_figure(TITLES); fig.savefig(FIG / "ladder_results.png"); plt.close(fig)
    d = week_data()
    fig = week_static(d, TITLES["week"]); fig.savefig(FIG / "week_in_action.png"); plt.close(fig)
    week_gif(d, TITLES["week"], FIG / "week_in_action.gif")
    print("wrote figures/ladder_results.png, week_in_action.png, week_in_action.gif")
