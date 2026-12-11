"""Build the clean hourly pool price table from the three raw AESO CSV files.

Usage (from the battery-rl folder):
    python scripts/01_prepare_data.py
    python scripts/01_prepare_data.py --raw data/raw --out data/processed/pool_price_hourly.csv

Raw files: AESO "Hourly Metered Volumes and Pool Price and AIL" (2001-2009, 2010-2019, 2020-Jul2025).
Timestamps in the raw files are hour-BEGINNING. 'gmt' is the unique, gap-free key.
'local' is the Alberta clock (it follows daylight saving time).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

KEEP = ["Date_Begin_GMT", "Date_Begin_Local", "ACTUAL_POOL_PRICE", "ACTUAL_AIL",
        "HOUR_AHEAD_POOL_PRICE_FORECAST"]
FLOWS = ["EXPORT_BC", "EXPORT_MT", "EXPORT_SK", "IMPORT_BC", "IMPORT_MT", "IMPORT_SK"]


def read_one(path):
    cols = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
    use = KEEP + [c for c in FLOWS if c in cols]
    df = pd.read_csv(path, usecols=use, encoding="utf-8-sig")
    first = df["Date_Begin_GMT"].astype(str)
    # the date format differs between files: 2001-01-01 7:00 versus 1/1/2010 7:00
    fmt = "%Y-%m-%d %H:%M" if first.str.match(r"^\d{4}-").all() else "%m/%d/%Y %H:%M"
    df["gmt"] = pd.to_datetime(df["Date_Begin_GMT"], format=fmt)
    df["local"] = pd.to_datetime(df["Date_Begin_Local"], format=fmt)
    return df


def split_name(local_year):
    return np.select([local_year < 2010, local_year <= 2020, local_year <= 2022],
                     ["pre2010", "train", "val"], "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/pool_price_hourly.csv")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.raw, "Hourly_Metered_Volumes_and_Pool_Price_and_AIL_*.csv")))
    if len(files) != 3:
        raise SystemExit(f"expected 3 raw files in {args.raw}, found {len(files)}")
    raw = pd.concat([read_one(f) for f in files], ignore_index=True).sort_values("gmt").reset_index(drop=True)

    # checks: no duplicate hours, no missing hours
    assert not raw.gmt.duplicated().any(), "duplicate hours"
    full = pd.date_range(raw.gmt.min(), raw.gmt.max(), freq="h")
    assert len(full) == len(raw), f"{len(full) - len(raw)} missing hours"

    df = raw.rename(columns={"ACTUAL_POOL_PRICE": "price", "ACTUAL_AIL": "ail",
                             "HOUR_AHEAD_POOL_PRICE_FORECAST": "fc_1h"}).drop(
        columns=["Date_Begin_GMT", "Date_Begin_Local"])
    df["year"] = df.local.dt.year
    df["split"] = split_name(df.year)
    df["local_hour"] = df.local.dt.hour
    df["gmt"] = df.gmt.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["local"] = df.local.dt.strftime("%Y-%m-%d %H:%M")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.4f")
    print(f"wrote {args.out}: {len(df)} hours, {df.gmt.iloc[0]} to {df.gmt.iloc[-1]}")
    print(df.groupby("split").size().to_string())


if __name__ == "__main__":
    main()
