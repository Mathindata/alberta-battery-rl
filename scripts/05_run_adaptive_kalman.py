"""Rung R6: Kalman filter whose daily price shape keeps learning, used two ways
(R6a: thresholds on its forecast, like R4;  R6b: 48 h LP plan on its forecast, like R5).

Usage (from the battery-rl folder, after 03_run_ladder.py):
    python scripts/05_run_adaptive_kalman.py        # about 10 minutes

Adds R6 rows/columns to results/ladder/summary.csv, profit_by_year.csv, tuned_params.json,
actions_2010_2025.npz, and writes results/ladder/r6_daily_shape_by_month.csv and forecast_accuracy_r6.csv.
"""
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
from battery_rl.forecast import AdaptiveShapeKalman, SeasonalKalman, hour_of_week, price_from_z  # noqa: E402
from battery_rl.mpc import mpc_actions  # noqa: E402

YEARS = np.arange(2010, 2026)
SPLIT_YEARS = {"train": list(range(2010, 2021)), "val": [2021, 2022], "test": [2023, 2024, 2025]}
QL = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
QH = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99]
PAIRS = [(a, b) for a in QL for b in QH if a < b]
W, H = 168, 48
NAME_A = "R6a adaptive Kalman + thresholds"
NAME_B = "R6b adaptive Kalman + LP (MPC)"


def main():
    t0 = time.time()
    P = BatteryParams()
    out = ROOT / "results/ladder"
    df = pd.read_csv(ROOT / "data/processed/pool_price_hourly.csv", parse_dates=["local"])
    price = df.price.values.astype(float); z = np.log1p(price)
    hour = df.local.dt.hour.values; how = hour_of_week(df.local)
    year = df.year.values; tr = df.split.values == "train"
    idx = {y: np.where(year == y)[0] for y in YEARS}

    def run_years(actions, years=YEARS):
        prof, sold = {}, {}
        for y in years:
            o = simulate(price[idx[y]], actions[idx[y]], P)
            prof[y], sold[y] = o["reward"].sum(), o["d"].sum()
        return pd.Series(prof), pd.Series(sold)

    # fit on train years only, then filter the whole series (each forecast uses data up to the hour before)
    ak = AdaptiveShapeKalman(3).fit(z[tr], how[tr], hour[tr]).filter(z, how, hour)
    zm, zv = ak.forecast_z(how, H)
    print(f"fit + filter {time.time()-t0:.0f}s", ak.params())

    # forecast accuracy against the R5 forecaster
    kf = SeasonalKalman().fit(z[tr], how[tr]).filter(z, how)
    km, _ = kf.forecast_z(how, H)
    rows = []
    for k in (0, 5, 23, 47):
        tgt = np.full(len(z), np.nan); tgt[:len(z) - k] = z[k:]
        for s in ("train", "val", "test"):
            ok = (df.split.values == s) & np.isfinite(tgt)
            for name, fz in (("Kalman (R4/R5)", km[:, k]), ("adaptive Kalman (R6)", zm[:, k])):
                rows.append((k + 1, name, s, float(np.sqrt(np.mean((tgt[ok] - fz[ok]) ** 2)))))
    pd.DataFrame(rows, columns=["hours_ahead", "forecaster", "split", "rmse_z"]).to_csv(out / "forecast_accuracy_r6.csv", index=False)

    # learned daily shape, month by month (state at the last hour of each month) vs what happened that month
    dev = ak.shape_deviation()
    base = np.array([ak.mu[[d * 24 + h for d in range(7)]].mean() for h in range(24)])
    ym = df.local.dt.to_period("M")
    m10 = year >= 2010
    shp = []
    for p, g in df[m10].groupby(ym[m10]):
        last = g.index[-1]
        actual = g.groupby(g.local.dt.hour).price.apply(lambda x: np.log1p(x).mean()).reindex(range(24)).values
        for h in range(24):
            shp.append((str(p), h, base[h], base[h] + dev[last, h], actual[h]))
    pd.DataFrame(shp, columns=["month", "hour", "train_shape_z", "learned_shape_z", "actual_mean_z"]).to_csv(
        out / "r6_daily_shape_by_month.csv", index=False)

    # R6a: thresholds on the adaptive forecast (levels from its own last 168 h), tuned on train profit
    zf = zm[:, 0]
    rq = {q: POL.rolling_quantile(zf, W, q) for q in sorted(set(QL + QH))}
    best = None
    for ql, qh in PAIRS:
        a = POL.threshold_rule(zf, rq[ql], rq[qh]); v = run_years(a, SPLIT_YEARS["train"])[0].sum()
        if best is None or v > best[0]:
            best = (v, ql, qh, a)
    a6a = best[3]
    print(f"R6a tuned {time.time()-t0:.0f}s")

    # R6b: the same 48 h LP plan as R5, on the adaptive forecast
    pf = price_from_z(zm, zv)
    a6b = np.zeros(len(price))
    for y in YEARS:
        a6b[idx[y]] = mpc_actions(pf[idx[y]], P)
        print(f"R6b {y} done {time.time()-t0:.0f}s")

    # merge into the ladder tables
    prof = pd.read_csv(out / "profit_by_year.csv", index_col="year")
    summ = pd.read_csv(out / "summary.csv")
    summ = summ[~summ.rung.isin([NAME_A, NAME_B])]
    ceil_y = prof["ceiling (perfect foresight)"]
    new = []
    for name, a in ((NAME_A, a6a), (NAME_B, a6b)):
        pr, so = run_years(a)
        prof[name] = pr
        for s, ys in SPLIT_YEARS.items():
            hrs = sum(len(idx[y]) for y in ys)
            new.append((name, s, 100 * pr.loc[ys].sum() / ceil_y.loc[ys].sum(), pr.loc[ys].sum() / (hrs / 8760) / 1000,
                        so.loc[ys].sum() / P.e_max / (hrs / 8760)))
    summ = pd.concat([summ, pd.DataFrame(new, columns=summ.columns)], ignore_index=True)
    summ.to_csv(out / "summary.csv", index=False); prof.to_csv(out / "profit_by_year.csv")
    tuned = json.load(open(out / "tuned_params.json"))
    tuned["adaptive_kalman"] = {k: float(v) for k, v in ak.params().items()}
    tuned[NAME_A] = {"q_low": best[1], "q_high": best[2], "levels_from": "last 168 h of adaptive Kalman forecasts"}
    tuned[NAME_B] = {"horizon_h": H, "price_forecast": "exp(z_hat + var/2) - 1"}
    json.dump(tuned, open(out / "tuned_params.json", "w"), indent=2, default=float)
    acts = dict(np.load(out / "actions_2010_2025.npz", allow_pickle=True))
    acts["R6a"] = a6a[year >= 2010]; acts["R6b"] = a6b[year >= 2010]
    np.savez_compressed(out / "actions_2010_2025.npz", **acts)
    print(summ.pivot(index="rung", columns="split", values="pct_of_ceiling").round(1)[["train", "val", "test"]].to_string())
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
