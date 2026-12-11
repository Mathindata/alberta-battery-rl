"""Run the first rungs of the ladder and score them against the perfect-foresight ceiling.

Usage (from the battery-rl folder):
    python scripts/03_run_ladder.py                 # everything (MPC takes several minutes)
    python scripts/03_run_ladder.py --mpc-splits val,test

Writes to results/ladder/:
    summary.csv            share of ceiling, k$/MW-year, cycles/year, per rung and split
    profit_by_year.csv     profit ($) per rung and calendar year, with the ceiling
    tuned_params.json      everything chosen on the training years
    forecast_accuracy_*.csv
    actions_2010_2025.npz  hourly actions of every rung (for plots and the animation)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_rl import policies as POL  # noqa: E402
from battery_rl.env import BatteryParams, simulate  # noqa: E402
from battery_rl.forecast import (RidgeForecaster, SeasonalKalman, hour_of_week,  # noqa: E402
                                 price_from_z, ridge_features)
from battery_rl.mpc import mpc_actions  # noqa: E402
from battery_rl.oracle import ceiling_by_year  # noqa: E402

YEARS = np.arange(2010, 2026)
SPLIT_YEARS = {"train": list(range(2010, 2021)), "val": [2021, 2022], "test": [2023, 2024, 2025]}
QL = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
QH = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99]
PAIRS = [(a, b) for a in QL for b in QH if a < b]
W = 168          # hours in the moving window
H = 48           # MPC look-ahead (hours)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed/pool_price_hourly.csv"))
    ap.add_argument("--out", default=str(ROOT / "results/ladder"))
    ap.add_argument("--mpc-splits", default="train,val,test")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    P = BatteryParams()

    df = pd.read_csv(args.data, parse_dates=["local"])
    price = df.price.values.astype(float); z = np.log1p(price); ail = df.ail.values.astype(float)
    hour = df.local.dt.hour.values; dow = df.local.dt.dayofweek.values; how = hour_of_week(df.local)
    year = df.year.values; tr = df.split.values == "train"
    idx = {y: np.where(year == y)[0] for y in YEARS}

    def run_years(actions, years=YEARS):
        prof, sold = {}, {}
        for y in years:
            o = simulate(price[idx[y]], actions[idx[y]], P)
            prof[y], sold[y] = o["reward"].sum(), o["d"].sum()
        return pd.Series(prof), pd.Series(sold)

    def train_profit(a):
        return run_years(a, SPLIT_YEARS["train"])[0].sum()

    def tune(signal, lo_fn, hi_fn):
        best = None
        for ql, qh in PAIRS:
            a = POL.threshold_rule(signal, lo_fn(ql), hi_fn(qh)); v = train_profit(a)
            if best is None or v > best[0]:
                best = (v, ql, qh, a)
        return best

    # ceiling
    m10 = year >= 2010
    ceil = ceiling_by_year(price[m10], year[m10], P)
    ceil_y = pd.Series({y: ceil[y]["profit"] for y in YEARS})
    print(f"ceiling done {time.time()-t0:.0f}s")

    # forecasters (fit on train years only)
    X = ridge_features(z, ail, hour, dow)
    z_ridge = RidgeForecaster(alpha=10.0).fit(X[tr], z[tr]).predict(X)
    kf = SeasonalKalman().fit(z[tr], how[tr]).filter(z, how)
    zk_mean, zk_var = kf.forecast_z(how, H)
    z_kal = zk_mean[:, 0]
    print(f"forecasters done {time.time()-t0:.0f}s", kf.params())

    A, tuned = {"R0 do nothing": np.zeros(len(price))}, {"kalman": kf.params()}
    best = None
    for k in [1, 2, 3, 4]:
        C, D = POL.best_schedule(hour[tr], price[tr], k)
        a = POL.fixed_schedule(hour, C, D); v = train_profit(a)
        if best is None or v > best[0]:
            best = (v, k, C, D, a)
    A["R1 fixed schedule"] = best[4]
    tuned["R1 fixed schedule"] = {"k": best[1], "charge_hours": sorted(map(int, best[2])), "sell_hours": sorted(map(int, best[3]))}

    p_lag = np.concatenate([[np.nan], price[:-1]])
    qs = sorted(set(QL + QH))
    rq_p = {q: POL.rolling_quantile(price, W, q) for q in qs}
    rq_zr = {q: POL.rolling_quantile(z_ridge, W, q) for q in qs}
    rq_zk = {q: POL.rolling_quantile(z_kal, W, q) for q in qs}
    trq = {q: np.quantile(price[tr], q) for q in qs}
    specs = {
        "R2a fixed thresholds": (p_lag, trq, "training prices"),
        "R2b moving thresholds": (p_lag, rq_p, "last 168 h of prices"),
        "R3 ridge forecast + thresholds": (z_ridge, rq_zr, "last 168 h of ridge forecasts"),
        "R4 Kalman forecast + thresholds": (z_kal, rq_zk, "last 168 h of Kalman forecasts"),
    }
    for name, (sig, lv, src) in specs.items():
        b = tune(sig, lambda q: lv[q], lambda q: lv[q])
        A[name] = b[3]
        tuned[name] = {"q_low": b[1], "q_high": b[2], "levels_from": src}
        print(f"{name} tuned {time.time()-t0:.0f}s")

    # MPC: Kalman expected prices + 48 h LP, re-planned every hour (no tuning)
    p_fc = price_from_z(zk_mean, zk_var)
    a_mpc = np.zeros(len(price))
    mpc_years = [y for s in args.mpc_splits.split(",") for y in SPLIT_YEARS[s]]
    for y in mpc_years:
        a_mpc[idx[y]] = mpc_actions(p_fc[idx[y]], P)
        print(f"MPC {y} done {time.time()-t0:.0f}s")
    A["R5 Kalman forecast + LP (MPC)"] = a_mpc
    tuned["R5 Kalman forecast + LP (MPC)"] = {"horizon_h": H, "price_forecast": "exp(z_hat + var/2) - 1",
                                             "years_run": mpc_years}

    # score
    prof, sold = {}, {}
    for name, a in A.items():
        prof[name], sold[name] = run_years(a)
    prof = pd.DataFrame(prof); sold = pd.DataFrame(sold)
    prof.loc[[y for y in YEARS if y not in mpc_years], "R5 Kalman forecast + LP (MPC)"] = np.nan
    rows = []
    for name in prof.columns:
        for s, ys in SPLIT_YEARS.items():
            if prof.loc[ys, name].isna().any():
                continue
            hrs = sum(len(idx[y]) for y in ys)
            pr = prof.loc[ys, name].sum()
            rows.append((name, s, 100 * pr / ceil_y.loc[ys].sum(), pr / (hrs / 8760) / 1000,
                         sold.loc[ys, name].sum() / P.e_max / (hrs / 8760)))
    for s, ys in SPLIT_YEARS.items():
        hrs = sum(len(idx[y]) for y in ys)
        cs = sum(ceil[y]["d"].sum() for y in ys)
        rows.append(("ceiling (perfect foresight)", s, 100.0, ceil_y.loc[ys].sum() / (hrs / 8760) / 1000, cs / P.e_max / (hrs / 8760)))
    summ = pd.DataFrame(rows, columns=["rung", "split", "pct_of_ceiling", "kdollar_per_MW_year", "cycles_per_year"])
    summ.to_csv(out / "summary.csv", index=False)
    prof.insert(0, "ceiling (perfect foresight)", ceil_y)
    prof.index.name = "year"; prof.to_csv(out / "profit_by_year.csv")
    json.dump(tuned, open(out / "tuned_params.json", "w"), indent=2, default=float)
    m = year >= 2010
    np.savez_compressed(out / "actions_2010_2025.npz", gmt=df.gmt.values[m].astype(str),
                        ceiling=np.concatenate([ceil[y]["action"] for y in YEARS]),
                        **{k.split()[0]: v[m] for k, v in A.items()})
    print(summ.pivot(index="rung", columns="split", values="pct_of_ceiling").round(1).to_string())
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
