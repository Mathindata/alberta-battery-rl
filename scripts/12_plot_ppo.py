"""PPO tables, figures and animations.

Usage (from the battery-rl folder, after the PPO runs):
    python scripts/12_plot_ppo.py summary     # results/ppo/runs.csv and summary.csv
    python scripts/12_plot_ppo.py plot        # figures/ppo_*.png and ppo_*.gif (titles from results/ppo/titles.json)
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = Path(os.environ.get("PPO_RES", ROOT / "results/ppo")); RUNS = RES / "runs"
DQN_RES = Path(os.environ.get("DQN_RES", ROOT / "results/dqn"))
FIG = Path(os.environ.get("FIG_DIR", ROOT / "figures")); FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
SPLIT_YEARS = {"train": list(range(2010, 2021)), "val": [2021, 2022], "test": [2023, 2024, 2025]}
SPLIT_C = {"train": "#0072B2", "val": "#E69F00", "test": "#CC79A7"}
SPLIT_M = {"train": "o", "val": "s", "test": "D"}
NAMES = {"P1_discrete": "P1 PPO, 5 levels", "P2_beta": "P2 PPO, continuous (Beta)",
         "P3_beta_forecast": "P3 PPO, Beta + R6 forecast", "P4_live": "P4 PPO that keeps learning",
         "E6_transformer_forecast": "best DQN (transformer + forecast)",
         "R2b moving thresholds": "R2b moving price levels", "R6b adaptive Kalman + LP (MPC)": "R6b learning-shape Kalman + LP"}


def letter(ax, s, dx, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def ceiling():
    return pd.read_csv(ROOT / "results/ladder/profit_by_year.csv", index_col="year")


def summary():
    ce = ceiling()["ceiling (perfect foresight)"]
    hours = pd.read_csv(ROOT / "data/processed/pool_price_hourly.csv", usecols=["year"]).year.value_counts()
    rows = []
    for d in sorted(RUNS.glob("*_s*")):
        if not (d / "years.json").exists():
            continue
        cfg = json.load(open(d / "config.json")); yr = json.load(open(d / "years.json"))
        prof = {int(k): v for k, v in yr["profit"].items()}; sold = {int(k): v for k, v in yr["sold"].items()}
        for s, ys in SPLIT_YEARS.items():
            if not all(y in prof for y in ys):
                continue
            h = sum(hours[y] for y in ys) / 8760
            rows.append({"name": cfg["name"], "seed": cfg["seed"], "split": s,
                         "pct_of_ceiling": 100 * sum(prof[y] for y in ys) / ce.loc[ys].sum(),
                         "kdollar_per_MW_year": sum(prof[y] for y in ys) / h / 1000,
                         "cycles_per_year": sum(sold[y] for y in ys) / 2.0 / h,
                         "start_run": cfg.get("start_run", "")})
    runs = pd.DataFrame(rows); runs.to_csv(RES / "runs.csv", index=False)
    summ = runs.groupby(["name", "split"]).agg(seeds=("seed", "nunique"), pct_mean=("pct_of_ceiling", "mean"),
                                               pct_min=("pct_of_ceiling", "min"), pct_max=("pct_of_ceiling", "max"),
                                               kdollar_mean=("kdollar_per_MW_year", "mean"),
                                               cycles_mean=("cycles_per_year", "mean")).reset_index()
    dq = pd.read_csv(DQN_RES / "summary.csv")
    dq = dq[dq.name.isin(["E6_transformer_forecast", "E6_transformer_quantile", "R2b moving thresholds",
                          "R5 Kalman forecast + LP (MPC)", "R6b adaptive Kalman + LP (MPC)"])]
    summ = pd.concat([summ, dq[summ.columns.intersection(dq.columns)]], ignore_index=True)
    summ.to_csv(RES / "summary.csv", index=False)
    print(summ.pivot_table(index="name", columns="split", values="pct_mean").round(1).reindex(columns=["train", "val", "test"]).to_string())


def year_shares(name):
    """Mean over seeds of the share of the ceiling, by year."""
    ce = ceiling()["ceiling (perfect foresight)"]
    base = RUNS if (RUNS / f"{name}_s0").exists() else DQN_RES / "runs"
    out = []
    for d in sorted(base.glob(f"{name}_s*")):
        p = json.load(open(d / "years.json"))["profit"]
        out.append(pd.Series({int(k): 100 * v / ce.loc[int(k)] for k, v in p.items()}))
    return pd.concat(out, axis=1).mean(1)


def fig_compare(T, live_start):
    summ = pd.read_csv(RES / "summary.csv")
    rows = ["P1_discrete", "P2_beta", "P3_beta_forecast", "P4_live", "E6_transformer_forecast",
            "R2b moving thresholds", "R6b adaptive Kalman + LP (MPC)"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.62})
    fig.subplots_adjust(left=0.27, right=0.94, bottom=0.14, top=0.86)
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        for s, off in (("train", 0.2), ("val", 0.0), ("test", -0.2)):
            v = summ[(summ.name == r) & (summ.split == s)]
            if not len(v):
                continue
            if pd.notna(v.pct_min.values[0]):
                a.plot([v.pct_min.values[0], v.pct_max.values[0]], [y + off] * 2, color=SPLIT_C[s], lw=1.0)
            a.plot(v.pct_mean.values[0], y + off, SPLIT_M[s], color=SPLIT_C[s], mfc="white" if s == "train" else SPLIT_C[s], ms=4.5, mew=1.1)
    a.axhline(2.5, color="#bbbbbb", lw=0.6)
    a.set_yticks(range(len(rows))); a.set_yticklabels([NAMES[r] for r in rows][::-1])
    a.set_xlim(0, 70); a.set_xlabel("Share of perfect-foresight profit (%)")
    a.legend(handles=[Line2D([], [], marker=SPLIT_M[s], ls="", color=SPLIT_C[s], mfc="white" if s == "train" else SPLIT_C[s],
                             label={"train": "train", "val": "validation", "test": "test"}[s]) for s in SPLIT_C],
             loc="upper right", handletextpad=0.2)
    a.set_title(T["a"]); letter(a, "a", -0.9)

    yrs = [2021, 2022, 2023, 2024, 2025]
    lad = ceiling(); ce = lad["ceiling (perfect foresight)"]
    lines = [("P4 keeps learning", year_shares("P4_live"), "#009E73", "-"),
             ("P4's start agent, frozen", year_shares(live_start), "#56B4E9", "--"),
             ("R2b", 100 * lad["R2b moving thresholds"] / ce, "#D55E00", "-"),
             ("R6b", 100 * lad["R6b adaptive Kalman + LP (MPC)"] / ce, "black", "-")]
    for lab, s, c, ls in lines:
        b.plot(yrs, s.loc[yrs].values, color=c, ls=ls, lw=1.5, marker="o", ms=3)
    ends = sorted([(s.loc[2025], lab, c) for lab, s, c, _ in lines])
    prev = None
    for v, lab, c in ends:
        y = v if prev is None else max(v, prev + 4.0)
        prev = y
        b.text(2025.25, y, lab, color=c, fontsize=7, va="center")
    b.axvspan(2020.6, 2022.5, color=SPLIT_C["val"], alpha=0.12, lw=0); b.axvspan(2022.5, 2025.4, color=SPLIT_C["test"], alpha=0.12, lw=0)
    b.set_xticks(yrs); b.set_xlim(2020.6, 2027.6); b.set_ylim(0, 65)
    b.set_ylabel("Share of perfect-foresight profit (%)")
    b.set_title(T["b"]); letter(b, "b", -0.22)
    return fig


def fig_curves(T):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    cols = {"P1_discrete": "#8a8a8a", "P2_beta": "#0072B2", "P3_beta_forecast": "#CC79A7"}
    ends = []
    for n, c in cols.items():
        cs = [pd.read_csv(d / "curve.csv") for d in sorted(RUNS.glob(f"{n}_s*"))]
        if not cs:
            continue
        x = cs[0]["steps"].values / 1e6
        v = pd.Series(np.mean([cc.val.values[:len(x)] for cc in cs], 0)).rolling(3, min_periods=1).mean()
        ax.plot(x, v, color=c, lw=1.5)
        ends.append((v.values[-1], n.split("_")[0], c, x[-1]))
    prev = None
    for v, lab, c, xe in sorted(ends):
        y = v if prev is None else max(v, prev + 0.9)
        prev = y
        ax.text(xe + 0.02, y, lab, color=c, fontsize=7, va="center")
    ax.set_xlabel("Environment steps (millions)"); ax.set_ylabel("Validation share of ceiling (%)")
    ax.set_title(T["curves"])
    return fig


def fig_policy(T, live_dir):
    d = np.load(live_dir / "policy_maps.npz", allow_pickle=True)
    maps, months = d["maps"], list(d["months"])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, gridspec_kw={"wspace": 0.12})
    fig.subplots_adjust(left=0.08, right=0.86, bottom=0.15, top=0.82)
    for ax, i, key in ((axs[0], 0, "p_start"), (axs[1], len(months) - 1, "p_end")):
        im = ax.imshow(maps[i], aspect="auto", origin="lower", cmap="RdBu", vmin=-1, vmax=1, extent=[-5, 105, -0.5, 23.5])
        ax.set_xlabel("Charge (% of capacity)"); ax.set_yticks([0, 6, 12, 18, 23])
        ax.set_title(T[key])
    axs[0].set_ylabel("Hour of day"); letter(axs[0], "a", -0.18); letter(axs[1], "b", -0.06)
    cax = fig.add_axes([0.88, 0.15, 0.018, 0.67])
    cb = fig.colorbar(im, cax=cax); cb.set_label("energy traded, share of 1 MW\n(- buy, + sell)", fontsize=7)
    return fig


def gif_live_policy(path, live_dir, title):
    d = np.load(live_dir / "policy_maps.npz", allow_pickle=True)
    maps, months = d["maps"], list(d["months"])
    fig, ax = plt.subplots(figsize=(5.4, 4.0), dpi=100)
    fig.subplots_adjust(left=0.12, right=0.84, top=0.84, bottom=0.13)
    im = ax.imshow(maps[0], aspect="auto", origin="lower", cmap="RdBu", vmin=-1, vmax=1, extent=[-5, 105, -0.5, 23.5])
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.set_label("energy traded (- buy, + sell)", fontsize=7)
    ax.set_xlabel("Charge (% of capacity)"); ax.set_ylabel("Hour of day"); ax.set_yticks([0, 6, 12, 18, 23])
    txt = ax.set_title("")

    def draw(i):
        im.set_data(maps[i])
        lab = "end of 2020 (before live learning)" if months[i] == "start" else months[i]
        txt.set_text(f"{title}\n{lab}")
        return im, txt
    frames = list(range(len(maps))) + [len(maps) - 1] * 6
    FuncAnimation(fig, draw, frames=frames).save(path, writer=PillowWriter(fps=4), dpi=100, savefig_kwargs={"facecolor": "white"})
    plt.close(fig)


def fig_beta(T, run_dir, week_start_local):
    """How sure the Beta head is: mean action and its 10-90 % band over one week, following its own charge path."""
    from scipy.stats import beta as beta_dist
    from battery_rl.env import BatteryParams
    from battery_rl.ppo import PPOAgent, PPOConfig
    from battery_rl.vec_env import ObsBuilder, step_batch
    from battery_rl.forecast import hour_of_week  # noqa: F401
    cfgd = json.load(open(run_dir / "config.json"))
    df = pd.read_csv(ROOT / "data/processed/pool_price_hourly.csv", parse_dates=["local"])
    price = df.price.values.astype(float)
    fc = np.load(ROOT / "data/processed/r6_forecast_z48.npy") if cfgd.get("use_forecast") else None
    ob = ObsBuilder(price, df.local.dt.hour.values, df.local.dt.dayofweek.values, H=168, forecast_z=fc)
    cfg = PPOConfig(encoder=cfgd["encoder"], action="beta", use_forecast=bool(fc is not None), seed=0)
    ag = PPOAgent(cfg, ob); ag.net.load_state_dict(torch.load(run_dir / "model.pt")); ag.net.eval()
    t0 = int(np.where(df.local.values == np.datetime64(week_start_local))[0][0])
    p = BatteryParams(); soc = np.zeros(1); rows = []
    with torch.no_grad():
        for k in range(168):
            t = np.array([t0 + k])
            dist, _ = ag.net(*ag._obs(t, soc))
            a_, b_ = float(dist.concentration1[0]), float(dist.concentration0[0])
            lo, hi = beta_dist.ppf([0.1, 0.9], a_, b_)
            m = a_ / (a_ + b_)
            rows.append((2 * m - 1, 2 * lo - 1, 2 * hi - 1, a_ + b_))
            soc, *_ = step_batch(soc, np.array([2 * m - 1]), price[t], p)
    r = np.array(rows); x = np.arange(168) / 24
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 3.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.3], "hspace": 0.32})
    a.plot(x, price[t0:t0 + 168], color="#444444", lw=1.0); a.set_ylabel("Pool price ($/MWh)")
    a.set_title(T["beta_a"]); letter(a, "a", -0.09)
    b.fill_between(x, r[:, 1], r[:, 2], color="#E69F00", alpha=0.3, lw=0, label="10-90 % of the policy's spread")
    b.plot(x, r[:, 0], color="#E69F00", lw=1.3, label="mean (the action used)")
    b.axhline(0, color="#bbbbbb", lw=0.6)
    b.set_ylim(-1.5, 1.05); b.set_yticks([-1, 0, 1]); b.set_yticklabels(["-1\nbuy", "0", "+1\nsell"])
    b.set_ylabel("Action (share of 1 MW)"); b.set_xlabel("Days from " + pd.Timestamp(week_start_local).strftime("%-I %p, %-d %B %Y").replace("AM", "a.m.").replace("PM", "p.m.") + " (local time)")
    b.legend(loc="lower left", ncol=2); b.set_title(T["beta_b"]); letter(b, "b", -0.09)
    b.set_xlim(0, 7)
    return fig, r


def week_data_ppo(best_ppo_actions, best_dqn_dir):
    import importlib.util
    spec = importlib.util.spec_from_file_location("p4", ROOT / "scripts/04_plot_ladder.py")
    P4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(P4)
    dq = np.load(Path(best_dqn_dir) / "actions.npz")
    extra = {"DQN": np.concatenate([dq[str(y)] for y in range(2010, 2026)])}
    # PPO actions only exist for the years it was run; fill the others with 0 (the week shown is in 2023)
    yrs = pd.read_csv(ROOT / "data/processed/pool_price_hourly.csv", usecols=["year"]).year.values
    yrs = yrs[yrs >= 2010]
    pp = np.zeros(len(yrs))
    for y, a in best_ppo_actions.items():
        pp[yrs == int(y)] = a
    extra["PPO"] = pp
    keys = ("ceiling", "R6b", "PPO", "DQN")
    P4.WEEK_KEYS = keys
    P4.NAMES = dict(P4.NAMES, PPO="live PPO (P4)", DQN="best DQN")
    P4.RUNG_C = dict(P4.RUNG_C, PPO="#E69F00", DQN="#CC79A7")
    return P4, P4.week_data(keys=keys, extra_actions=extra)


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summary()
    elif sys.argv[1:] == ["plot"]:
        T = json.load(open(RES / "titles.json"))
        live_dir = RUNS / T["live_run"]
        live_start = json.load(open(live_dir / "config.json"))["start_run"].rsplit("_s", 1)[0]
        fig = fig_compare(T, live_start); fig.savefig(FIG / "ppo_compare.png"); plt.close(fig)
        fig = fig_curves(T); fig.savefig(FIG / "ppo_curves.png"); plt.close(fig)
        fig = fig_policy(T, live_dir); fig.savefig(FIG / "ppo_policy.png"); plt.close(fig)
        gif_live_policy(FIG / "ppo_live_policy.gif", live_dir, T["live_gif"])
        fig, _ = fig_beta(T, RUNS / T["beta_run"], T["beta_week"]); fig.savefig(FIG / "ppo_beta_spread.png"); plt.close(fig)
        acts = np.load(RUNS / T["week_run"] / "actions.npz")
        P4, wd = week_data_ppo({k: acts[k] for k in acts.files}, DQN_RES / "runs" / T["week_dqn_run"])
        fig = P4.week_static(wd, T["week"]); fig.savefig(FIG / "ppo_week.png"); plt.close(fig)
        P4.week_gif(wd, T["week"], FIG / "ppo_week.gif")
        print("wrote figures/ppo_*.png and ppo_*.gif")
