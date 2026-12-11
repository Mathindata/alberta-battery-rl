"""Collect finished DQN runs into tables.

Usage (from the battery-rl folder):  python scripts/08_eval_dqn.py [--runs results/dqn/runs]

Writes results/dqn/runs.csv (one row per run and split) and results/dqn/summary.csv
(mean and spread over seeds, with R2b, R5 and R6b from the ladder for comparison).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT_YEARS = {"train": list(range(2010, 2021)), "val": [2021, 2022], "test": [2023, 2024, 2025]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results/dqn/runs"))
    ap.add_argument("--out", default=str(ROOT / "results/dqn"))
    args = ap.parse_args()
    ceil = pd.read_csv(ROOT / "results/ladder/profit_by_year.csv", index_col="year")["ceiling (perfect foresight)"]
    hours = pd.read_csv(ROOT / "data/processed/pool_price_hourly.csv", usecols=["year"]).year.value_counts()
    rows = []
    for d in sorted(Path(args.runs).glob("*_s*")):
        if not (d / "years.json").exists():
            continue
        cfg = json.load(open(d / "config.json")); yr = json.load(open(d / "years.json"))
        prof = {int(k): v for k, v in yr["profit"].items()}; sold = {int(k): v for k, v in yr["sold"].items()}
        for s, ys in SPLIT_YEARS.items():
            h = sum(hours[y] for y in ys) / 8760
            rows.append({"name": cfg["name"], "seed": cfg["seed"], "encoder": cfg["encoder"], "double": cfg["double"],
                         "dueling": cfg["dueling"], "n_step": cfg["n_step"], "n_quantiles": cfg["n_quantiles"],
                         "forecast_input": cfg["use_forecast"], "n_params": cfg["n_params"],
                         "train_minutes": cfg["train_minutes"], "split": s,
                         "pct_of_ceiling": 100 * sum(prof[y] for y in ys) / ceil.loc[ys].sum(),
                         "kdollar_per_MW_year": sum(prof[y] for y in ys) / h / 1000,
                         "cycles_per_year": sum(sold[y] for y in ys) / 2.0 / h})
    runs = pd.DataFrame(rows)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    keys = ["name", "encoder", "double", "dueling", "n_step", "n_quantiles", "forecast_input", "n_params", "split"]
    g = runs.groupby(keys)
    summ = g.agg(seeds=("seed", "nunique"), pct_mean=("pct_of_ceiling", "mean"), pct_min=("pct_of_ceiling", "min"),
                 pct_max=("pct_of_ceiling", "max"), kdollar_mean=("kdollar_per_MW_year", "mean"),
                 cycles_mean=("cycles_per_year", "mean"), minutes_mean=("train_minutes", "mean")).reset_index()
    lad = pd.read_csv(ROOT / "results/ladder/summary.csv")
    ref = lad[lad.rung.isin(["R2b moving thresholds", "R5 Kalman forecast + LP (MPC)", "R6b adaptive Kalman + LP (MPC)"])]
    ref = ref.rename(columns={"rung": "name", "pct_of_ceiling": "pct_mean", "kdollar_per_MW_year": "kdollar_mean",
                              "cycles_per_year": "cycles_mean"})
    summ = pd.concat([summ, ref], ignore_index=True)
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.pivot_table(index="name", columns="split", values="pct_mean").round(1)[["train", "val", "test"]].to_string())


if __name__ == "__main__":
    main()
