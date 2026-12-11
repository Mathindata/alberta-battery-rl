"""Rule-based rungs. Each function returns an action array in [-1, 1] (one entry per hour)
that a rung would choose using only information available before that hour."""
import numpy as np
import pandas as pd


def rolling_quantile(x, window, q):
    """Quantile of x[t-window .. t-1] at each t (the current hour is not included)."""
    return pd.Series(x).rolling(window, min_periods=window).quantile(q).shift(1).values


def fixed_schedule(local_hour, charge_hours, discharge_hours):
    a = np.zeros(len(local_hour))
    a[np.isin(local_hour, list(charge_hours))] = -1.0
    a[np.isin(local_hour, list(discharge_hours))] = 1.0
    return a


def best_schedule(train_hour, train_price, k):
    """Charge in the k cheapest hours of the day on average, sell in the k dearest (averages from training years)."""
    mean_by_hour = np.array([train_price[train_hour == h].mean() for h in range(24)])
    order = np.argsort(mean_by_hour)
    return order[:k], order[::-1][:k]


def threshold_rule(signal, low, high):
    """-1 (charge) where signal <= low, +1 (sell) where signal >= high, else 0. low/high: numbers or arrays.
    Undefined (NaN) signal means do nothing."""
    a = np.zeros(len(signal))
    ok = np.isfinite(signal) & np.isfinite(low) & np.isfinite(high)
    a[ok & (signal <= low)] = -1.0
    a[ok & (signal >= high)] = 1.0
    return a
