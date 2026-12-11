"""Draw figures/price_overview.png from data/processed/pool_price_hourly.csv.

Usage (from the battery-rl folder):  python scripts/02_plot_overview.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
C = {"train": "#0072B2", "val": "#E69F00", "test": "#CC79A7"}

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "normal", "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})


def letter(ax, s, dx, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


df = pd.read_csv(ROOT / "data/processed/pool_price_hourly.csv", parse_dates=["local"])
df = df[df.year >= 2010].copy()

df["ym"] = df.local.dt.to_period("M")
m = df.groupby("ym").price.agg(med="median", p99=lambda x: x.quantile(.99))
mx = np.array([p.year + (p.month - 0.5) / 12 for p in m.index])

df["day"] = df.local.dt.floor("D")
def best_cycle(p):
    p = p.values
    return (p - np.minimum.accumulate(p)).max() if len(p) >= 23 else np.nan
daily = df.groupby("day").price.apply(best_cycle).dropna()
yr_cycle = daily.groupby(daily.index.year).mean()

per = pd.cut(df.year, [2009, 2020, 2023, 2025], labels=["2010-2020", "2021-2023", "2024-2025"])
prof = df.groupby([per, "local_hour"], observed=True).price.median().unstack(0)

fig = plt.figure(figsize=(7.2, 5.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.55, wspace=0.34,
                      left=0.1, right=0.985, top=0.94, bottom=0.095)
axa = fig.add_subplot(gs[0, :]); axb = fig.add_subplot(gs[1, 0]); axc = fig.add_subplot(gs[1, 1])

t_end = 2025 + 7 / 12
axa.axvspan(2021, 2023, color=C["val"], alpha=0.18, lw=0)
axa.axvspan(2023, t_end, color=C["test"], alpha=0.18, lw=0)
axa.plot(mx, m.p99.values, color="#8a8a8a", lw=1.0)
axa.plot(mx, m.med.values, color="black", lw=1.2)
axa.set_yscale("log"); axa.set_ylim(8, 2200)
axa.set_yticks([10, 100, 1000]); axa.set_yticklabels(["10", "100", "1k"])
axa.set_xlim(2010, 2029.6); axa.set_xticks([2010, 2015, 2020, 2025])
axa.set_ylabel("Monthly pool price ($/MWh)")
axa.set_title("Prices sit low most of the time, with rare spikes to the $1,000 cap")
for x0, x1, lab, k in [(2010, 2021, "train", "train"), (2021, 2023, "validation", "val"), (2023, t_end, "test", "test")]:
    axa.text((x0 + x1) / 2, 1500, lab, ha="center", va="center",
             color=C[k] if k != "val" else "#9a6a00", fontweight="bold")
axa.text(t_end + 0.2, m.p99.values[-1], "99th percentile", color="#6a6a6a", va="center")
axa.text(t_end + 0.2, m.med.values[-1] * 0.8, "median", color="black", va="center")
letter(axa, "a", -0.075)

yrs = yr_cycle.index.values
cols = [C["train"] if y <= 2020 else C["val"] if y <= 2022 else C["test"] for y in yrs]
bars = axb.bar(yrs, yr_cycle.values, color=cols, width=0.75)
bars[-1].set_hatch("////"); bars[-1].set_edgecolor("white")
axb.set_xticks(range(2010, 2026, 3)); axb.set_xlim(2009.3, 2025.7)
axb.set_ylabel("Daily buy-then-sell spread\n($/MWh, yearly mean)")
axb.set_title("The daily spread a battery can earn\nvaries over 20-fold across years")
i23, i16 = list(yrs).index(2023), list(yrs).index(2016)
axb.text(2023, yr_cycle.values[i23] + 6, f"{yr_cycle.values[i23]:.0f}", ha="center", va="bottom")
axb.text(2016, yr_cycle.values[i16] + 6, f"{yr_cycle.values[i16]:.0f}", ha="center", va="bottom")
axb.set_ylim(0, 430)
axb.legend(handles=[Patch(color=C["train"], label="train"), Patch(color=C["val"], label="validation"),
                    Patch(color=C["test"], label="test (2025: Jan to Jul)")],
           loc="upper left", handlelength=1.0)
letter(axb, "b", -0.27)

shades = {"2010-2020": "#b7ddcf", "2021-2023": "#4fb594", "2024-2025": "#00674b"}
for k, c in shades.items():
    axc.plot(prof.index, prof[k].values, color=c, lw=1.5)
axc.set_xticks([0, 6, 12, 18, 23]); axc.set_ylim(0, 100); axc.set_xlim(0, 30)
axc.set_xlabel("Hour of day (local clock)"); axc.set_ylabel("Median price ($/MWh)")
axc.set_title("Cheapest at 3 a.m., dearest\naround 5 to 7 p.m., in every period")
axc.text(23.6, prof["2021-2023"].values[-1] + 2, "2021-23", color="#2f8a6c", va="center")
axc.text(23.6, prof["2024-2025"].values[-1] + 5, "2024-25", color="#00674b", va="center")
axc.text(23.6, prof["2010-2020"].values[-1] - 6, "2010-20", color="#6aa592", va="center")
letter(axc, "c", -0.18)

out = ROOT / "figures"; out.mkdir(exist_ok=True)
fig.savefig(out / "price_overview.png")
print("wrote", out / "price_overview.png")
