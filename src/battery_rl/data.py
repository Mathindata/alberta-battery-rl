"""Load the clean Alberta pool price table and its fixed train / validation / test split.

Columns
    gmt         hour-beginning timestamp in UTC (index; unique, no gaps)
    local       hour-beginning timestamp on the Alberta clock (follows daylight saving)
    price       actual pool price, $/MWh (0 to 1000)
    ail         Alberta internal load (demand), MW
    fc_1h       AESO hour-ahead pool price forecast, $/MWh (18 missing values)
    split       'pre2010' | 'train' (2010-2020) | 'val' (2021-2022) | 'test' (2023-Jul 2025)
    local_hour  hour of day on the Alberta clock, 0 to 23
"""
from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "pool_price_hourly.csv"
SPLITS = ("train", "val", "test")


def load_prices(path=DEFAULT_PATH):
    df = pd.read_csv(path, parse_dates=["gmt", "local"])
    df["gmt"] = df["gmt"].dt.tz_convert("UTC") if df["gmt"].dt.tz is not None else df["gmt"].dt.tz_localize("UTC")
    return df.set_index("gmt")


def get_split(df, name):
    if name not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    return df[df["split"] == name]
