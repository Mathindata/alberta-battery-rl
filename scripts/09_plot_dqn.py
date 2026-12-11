"""DQN analysis and figures.

Usage (from the battery-rl folder, after the sweeps and 08_eval_dqn.py):
    python scripts/09_plot_dqn.py analyse     # probes, PCA, policy maps -> results/dqn/*.csv / *.npz
    python scripts/09_plot_dqn.py plot        # figures/dqn_*.png and *.gif
"""
import json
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
from battery_rl.dqn_analysis import latents, load_net, pca2, policy_map, probe_targets, raw_inputs, ridge_r2  # noqa: E402
from battery_rl.forecast import hour_of_week  # noqa: E402
from battery_rl.vec_env import ObsBuilder  # noqa: E402

import os
RES = Path(os.environ.get("DQN_RES", ROOT / "results/dqn")); RUNS = RES / "runs"; FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
SPLIT_C = {"train": "#0072B2", "val": "#E69F00", "test": "#CC79A7"}
SPLIT_M = {"train": "o", "val": "s", "test": "D"}
ENC_NAMES = {"E1_mlp": "E1 plain MLP", "E2_resmlp": "E2 residual MLP", "E3_densemlp": "E3 dense MLP",
             "E4_tcn": "E4 dilated conv (TCN)", "E5_gru": "E5 GRU", "E6_transformer": "E6 transformer"}
ENC_C = {"E1_mlp": "#8a8a8a", "E2_resmlp": "#0072B2", "E3_densemlp": "#56B4E9", "E4_tcn": "#D55E00",
         "E5_gru": "#009E73", "E6_transformer": "#CC79A7"}
REF = {"R2b moving thresholds": "R2b moving price levels", "R5 Kalman forecast + LP (MPC)": "R5 Kalman + LP plan",
       "R6b adaptive Kalman + LP (MPC)": "R6b learning-shape Kalman + LP"}


def letter(ax, s, dx, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def load_data(forecast=False):
    df = pd.read_csv(ROOT / "data/processed/pool_price_hourly.csv", parse_dates=["local"])
    price = df.price.values.astype(float); hour = df.local.dt.hour.values
    fc = np.load(ROOT / "data/processed/r6_forecast_z48.npy") if forecast else None
    ob = ObsBuilder(price, hour, df.local.dt.dayofweek.values, H=168, forecast_z=fc)
    return df, price, hour, ob


def best_run(names, summ):
    """Among run names, the one with the best mean validation share; within it, the seed with the best validation."""
    s = summ[(summ.split == "val") & summ.name.isin(names)].sort_values("pct_mean", ascending=False)
    name = s.name.iloc[0]
    runs = pd.read_csv(RES / "runs.csv")
    r = runs[(runs.name == name) & (runs.split == "val")].sort_values("pct_of_ceiling", ascending=False).iloc[0]
    return name, RUNS / f"{name}_s{int(r.seed)}"


# ---------------------------------------------------------------- analysis
def analyse():
    df, price, hour, ob = load_data()
    summ = pd.read_csv(RES / "summary.csv")
    year = df.year.values
    rng = np.random.default_rng(0)
    fit_t = rng.choice(np.where((year >= 2010) & (year <= 2020))[0], 20000, replace=False)
    test_t = np.where((year >= 2023) & (np.arange(len(df)) < len(df) - 24))[0]
    tgt_fit = probe_targets(ob, fit_t, hour); tgt_te = probe_targets(ob, test_t, hour)

    rows = []
    Xr_fit, Xr_te = raw_inputs(ob, fit_t), raw_inputs(ob, test_t)
    for k in tgt_fit:
        rows.append(("raw input (168 h + time)", "-", k, ridge_r2(Xr_fit, tgt_fit[k], Xr_te, tgt_te[k])))
    for enc in ENC_NAMES:
        for d in sorted(RUNS.glob(f"{enc}_s*")):
            net, _ = load_net(d, ob)
            Hf, He = latents(net, ob, fit_t), latents(net, ob, test_t)
            for k in tgt_fit:
                rows.append((ENC_NAMES[enc], d.name[-1], k, ridge_r2(Hf, tgt_fit[k], He, tgt_te[k])))
    pd.DataFrame(rows, columns=["representation", "seed", "target", "test_R2"]).to_csv(RES / "probes.csv", index=False)

    a_names = [e for e in ENC_NAMES if (summ.name == e).any()]
    # the inside view uses the best agent that sees price history only: an agent fed the R6 forecast
    # could read the future straight from its input, which would make the probes say nothing
    own = [n for n in summ[summ.name.str.startswith("E")].name.unique() if "forecast" not in n]
    best_name, bdir = best_run(own, summ)
    net, cfg = load_net(bdir, ob)
    sub = test_t[::6]
    P, ev = pca2(latents(net, ob, sub))
    t24 = probe_targets(ob, sub, hour)
    soc_grid = np.linspace(0, 1, 11) * 2.0
    pm = policy_map(net, ob, test_t, soc_grid)
    last = (ob.z[test_t - 1] - ob.c[test_t]) / ob.s[test_t]
    np.savez_compressed(RES / "inside_best.npz", pca=P, explained=ev, max24=t24["max price, next 24 h"],
                        hour=hour[sub], policy=pm, soc_grid=soc_grid, hour_test=hour[test_t], last_norm=last,
                        best=str(bdir.name), best_name=best_name)
    # hidden space over training (snapshots of the best run)
    snaps = torch.load(bdir / "snapshots.pt")
    curve = pd.read_csv(bdir / "curve.csv")
    frames, ref = [], None
    for st in snaps:
        n2, _ = load_net(bdir, ob, state=st)
        Pk, _ = pca2(latents(n2, ob, sub), ref)
        frames.append(Pk); ref = Pk
    np.savez_compressed(RES / "latent_over_training.npz", frames=np.stack(frames), update=curve["update"].values,
                        val=curve.val.values, max24=t24["max price, next 24 h"])
    print("analysed; best run:", bdir.name, "encoders in stage A:", a_names)


# ---------------------------------------------------------------- figures
def dot_rows(ax, names, labels, summ, ref=True):
    rows = list(names) + (list(REF) if ref else [])
    labs = list(labels) + ([REF[r] for r in REF] if ref else [])
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        for s, off in (("train", 0.2), ("val", 0.0), ("test", -0.2)):
            v = summ[(summ.name == r) & (summ.split == s)]
            if not len(v):
                continue
            m = v.pct_mean.values[0]
            if v.pct_min.notna().values[0]:
                ax.plot([v.pct_min.values[0], v.pct_max.values[0]], [y + off] * 2, color=SPLIT_C[s], lw=1.0)
            ax.plot(m, y + off, SPLIT_M[s], color=SPLIT_C[s], mfc="white" if s == "train" else SPLIT_C[s], ms=4.5, mew=1.1)
    if ref:
        ax.axhline(len(REF) - 0.5, color="#bbbbbb", lw=0.6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(labs[::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_xlim(0, 70)
    ax.set_xlabel("Share of perfect-foresight profit (%)")
    ax.legend(handles=[Line2D([], [], marker=SPLIT_M[s], ls="", color=SPLIT_C[s], mfc="white" if s == "train" else SPLIT_C[s],
                              label={"train": "train", "val": "validation", "test": "test"}[s]) for s in SPLIT_C],
              loc="upper right", handletextpad=0.2)


def fig_encoders(titles):
    summ = pd.read_csv(RES / "summary.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.42})
    fig.subplots_adjust(left=0.27, right=0.94, bottom=0.14, top=0.86)
    names = [e for e in ENC_NAMES if (summ.name == e).any()]
    dot_rows(a, names, [ENC_NAMES[e] for e in names], summ)
    a.set_title(titles["a"]); letter(a, "a", -0.9)
    for e in names:
        cs = [pd.read_csv(d / "curve.csv") for d in sorted(RUNS.glob(f"{e}_s*"))]
        upd = cs[0]["update"].values
        v = np.mean([c.val.values[:len(upd)] for c in cs], 0)
        b.plot(upd / 1000, pd.Series(v).rolling(3, min_periods=1).mean(), color=ENC_C[e], lw=1.4)
        b.text(upd[-1] / 1000 + 0.8, pd.Series(v).rolling(3, min_periods=1).mean().values[-1], e.split("_")[0], color=ENC_C[e], fontsize=7, va="center")
    b.set_xlabel("Gradient updates (thousands)"); b.set_ylabel("Validation share of ceiling (%)")
    b.set_title(titles["b"]); letter(b, "b", -0.2)
    return fig


def fig_variants(titles, best):
    summ = pd.read_csv(RES / "summary.csv")
    order = [f"{best}_vanilla", f"{best}_double", f"{best}_dueling", best, f"{best}_quantile", f"{best}_forecast"]
    labels = ["vanilla DQN", "+ double", "+ dueling", "+ 12-step returns", "+ quantile critic", "+ R6 forecast as input"]
    keep = [(o, l) for o, l in zip(order, labels) if (summ.name == o).any()]
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    dot_rows(ax, [k[0] for k in keep], [k[1] for k in keep], summ)
    ax.set_title(titles["variants"])
    return fig


def fig_inside(titles):
    pr = pd.read_csv(RES / "probes.csv"); d = np.load(RES / "inside_best.npz", allow_pickle=True)
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.42, left=0.1, right=0.97, top=0.93, bottom=0.08)
    a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1])
    targets = ["next hour price", "hour of day (sin)"]   # the next-24 h peak targets are not linearly predictable on test even from the raw input (see probes.csv)
    reps = ["raw input (168 h + time)"] + [r for r in ENC_NAMES.values() if (pr.representation == r).any()]
    w = 0.8 / len(reps)
    cols = ["#bbbbbb"] + [ENC_C[k] for k, v in ENC_NAMES.items() if v in reps]
    for i, r in enumerate(reps):
        m = pr[pr.representation == r].groupby("target").test_R2.mean().reindex(targets).values
        a.bar(np.arange(len(targets)) + (i - (len(reps) - 1) / 2) * w, np.clip(m, -0.05, 1), w, color=cols[i], label=r)
    a.set_xticks(range(len(targets))); a.set_xticklabels(["next-hour price (not in the input)", "hour of day (in the input)"])
    a.set_ylabel("Linear probe R²\non test years"); a.set_ylim(-0.05, 1.35); a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a.legend(ncol=4, loc="upper center", fontsize=7, columnspacing=1.0, handlelength=1.2)
    a.set_title(titles["a"]); letter(a, "a", -0.08)

    sc = b.scatter(d["pca"][:, 0], d["pca"][:, 1], c=np.clip(d["max24"], -2, 6), s=2, cmap="viridis", alpha=0.7, lw=0)
    cb = fig.colorbar(sc, ax=b, fraction=0.05, pad=0.02); cb.set_label("max price in next 24 h\n(week-normalized)", fontsize=7)
    ev = d["explained"]
    b.set_xlabel(f"PC 1 ({100*ev[0]:.0f}% of variance)"); b.set_ylabel(f"PC 2 ({100*ev[1]:.0f}%)")
    b.set_title(titles["b"]); letter(b, "b", -0.25)

    pol, sg, ht = d["policy"], d["soc_grid"], d["hour_test"]
    M = np.array([pol[ht == h].mean(0) for h in range(24)])
    im = c.imshow(M, aspect="auto", origin="lower", cmap="RdBu", vmin=-0.5, vmax=0.5, extent=[-5, 105, -0.5, 23.5])
    cb = fig.colorbar(im, ax=c, fraction=0.05, pad=0.02); cb.set_label("mean energy traded\n(share of 1 MW; - buy, + sell)", fontsize=7)
    c.set_xlabel("Charge (% of capacity)"); c.set_ylabel("Hour of day"); c.set_yticks([0, 6, 12, 18, 23])
    c.set_title(titles["c"]); letter(c, "c", -0.25)
    return fig


def gif_latent(path, title):
    d = np.load(RES / "latent_over_training.npz")
    F = d["frames"]; lim = np.abs(F).max(axis=(0, 1)) * 1.05
    fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=100)
    fig.subplots_adjust(left=0.12, right=0.86, top=0.86, bottom=0.12)
    col = np.clip(d["max24"], -2, 6)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(-2, 6))
    cb = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.02); cb.set_label("max price in next 24 h (week-normalized)", fontsize=7)

    def draw(i):
        ax.cla()
        ax.scatter(F[i][:, 0], F[i][:, 1], c=col, s=2, cmap="viridis", vmin=-2, vmax=6, alpha=0.7, lw=0)
        ax.set_xlim(-lim[0], lim[0]); ax.set_ylim(-lim[1], lim[1]); ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
        ax.set_title(f"{title}\nupdate {int(d['update'][i]):,}   validation {d['val'][i]:.1f}% of ceiling", fontsize=8.5)
    frames = list(range(len(F))) + [len(F) - 1] * 4
    FuncAnimation(fig, draw, frames=frames).save(path, writer=PillowWriter(fps=2), dpi=100, savefig_kwargs={"facecolor": "white"})
    plt.close(fig)


def load_p4():
    import importlib.util
    spec = importlib.util.spec_from_file_location("p4", ROOT / "scripts/04_plot_ladder.py")
    P4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(P4)
    return P4


def dqn_week_data(P4, best_dir):
    """Same week as figures/week_in_action, with the best DQN beside R6b and R2b."""
    dqa = np.load(Path(best_dir) / "actions.npz")
    keys = ("ceiling", "R6b", "DQN", "R2b")
    P4.WEEK_KEYS = keys
    P4.NAMES = dict(P4.NAMES, DQN="best DQN (" + Path(best_dir).name.replace("E6_transformer_", "transformer + ").rsplit("_s", 1)[0] + ")")
    P4.RUNG_C = dict(P4.RUNG_C, DQN="#CC79A7")
    return P4.week_data(keys=keys, extra_actions={"DQN": np.concatenate([dqa[str(y)] for y in range(2010, 2026)])})


if __name__ == "__main__":
    if sys.argv[1:] == ["analyse"]:
        analyse()
    elif sys.argv[1:] == ["plot"]:
        T = json.load(open(RES / "titles.json"))     # titles are checked against the result files before they are written there
        summ = pd.read_csv(RES / "summary.csv")
        fig = fig_encoders({"a": T["a_enc"], "b": T["b_enc"]}); fig.savefig(FIG / "dqn_encoders.png"); plt.close(fig)
        best_enc = T["best_encoder"]
        if (summ.name == f"{best_enc}_vanilla").any():
            fig = fig_variants(T, best_enc); fig.savefig(FIG / "dqn_variants.png"); plt.close(fig)
        fig = fig_inside(T); fig.savefig(FIG / "dqn_inside.png"); plt.close(fig)
        gif_latent(FIG / "dqn_latent.gif", T["latent_gif"])
        d = np.load(RES / "inside_best.npz", allow_pickle=True)
        overall = [n for n in summ[summ.name.str.startswith("E")].name.unique()]
        _, week_dir = best_run(overall, summ)            # the overall best DQN by validation
        P4 = load_p4(); wd = dqn_week_data(P4, week_dir)
        fig = P4.week_static(wd, T["week"]); fig.savefig(FIG / "dqn_week.png"); plt.close(fig)
        P4.week_gif(wd, T["week"], FIG / "dqn_week.gif")
        print("wrote figures/dqn_*.png and dqn_*.gif")
