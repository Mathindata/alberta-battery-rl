"""Vectorized battery physics and observations for deep RL.

Same physics as env.step_physics, applied to many batteries at once (numpy arrays).
The agent decides at the start of hour t with data up to hour t-1, as in every other rung.
"""
import numpy as np
import pandas as pd

from .env import BatteryParams

LEVELS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])     # discrete actions: charge full, half, idle, sell half, full


def step_batch(soc, a, price, p=BatteryParams()):
    """Vectorized env.step_physics. soc, a, price: arrays of the same shape. Returns new_soc, c, d, reward."""
    d = np.where(a > 0, np.minimum(np.maximum(a, 0) * p.p_max * p.dt, soc * p.eta_d), 0.0)
    c = np.where(a < 0, np.minimum(np.maximum(-a, 0) * p.p_max * p.dt, (p.e_max - soc) / p.eta_c), 0.0)
    new_soc = np.clip(soc + p.eta_c * c - d / p.eta_d, 0.0, p.e_max)
    return new_soc, c, d, price * (d - c) - p.c_deg * d


class ObsBuilder:
    """Builds observations for decision hour t from data up to t-1.

    history : last H log prices z = log(1 + price), centred by their median and scaled by their
              inter-quartile range (both over the same H hours), clipped to [-10, 10]
    aux     : hour-of-day waves (24 h and 12 h), weekday wave, and optionally a price forecast for
              hours t..t+47 put on the same scale as the history
    soc     : charge / capacity, given separately so the network can treat it apart
    The reward scale k_t is the spread (90th minus 10th percentile, at least $10) of the last H prices:
    the agent learns from reward / k_t, so a $1 gain counts more in a calm week than in a wild one.
    """

    def __init__(self, price, local_hour, dow, H=168, forecast_z=None):
        self.H = H
        z = np.log1p(np.asarray(price, dtype=float))
        s = pd.Series(z)
        self.c = s.rolling(H).median().shift(1).values
        self.s = (s.rolling(H).quantile(0.75) - s.rolling(H).quantile(0.25)).shift(1).clip(lower=0.05).values
        ps = pd.Series(np.asarray(price, dtype=float))
        self.k = (ps.rolling(H).quantile(0.9) - ps.rolling(H).quantile(0.1)).shift(1).clip(lower=10.0).values
        self.z = z.astype(np.float32)
        hr = np.asarray(local_hour); dw = np.asarray(dow)
        self.time = np.column_stack([np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24),
                                     np.sin(4 * np.pi * hr / 24), np.cos(4 * np.pi * hr / 24),
                                     np.sin(2 * np.pi * dw / 7), np.cos(2 * np.pi * dw / 7)]).astype(np.float32)
        self.fc = None if forecast_z is None else np.asarray(forecast_z, dtype=np.float32)
        self.offsets = np.arange(-H, 0)
        self.first_valid = H + 1

    @property
    def aux_dim(self):
        return self.time.shape[1] + (0 if self.fc is None else self.fc.shape[1])

    def obs(self, t, soc, e_max):
        t = np.asarray(t)
        c = self.c[t][:, None]; s = self.s[t][:, None]
        hist = np.clip((self.z[t[:, None] + self.offsets] - c) / s, -10, 10).astype(np.float32)
        aux = self.time[t]
        if self.fc is not None:
            aux = np.concatenate([aux, np.clip((self.fc[t] - c) / s, -10, 10).astype(np.float32)], 1)
        return hist, aux, (np.asarray(soc) / e_max).astype(np.float32)[:, None]


class VecBattery:
    """N batteries stepping through the price series in parallel."""

    def __init__(self, price, n, p=BatteryParams()):
        self.price = np.asarray(price, dtype=float); self.n = n; self.p = p
        self.t = np.zeros(n, dtype=np.int64); self.soc = np.zeros(n)

    def reset(self, starts, soc0):
        self.t = np.asarray(starts, dtype=np.int64).copy(); self.soc = np.asarray(soc0, dtype=float).copy()

    def step(self, action_idx):
        a = LEVELS[np.asarray(action_idx)]
        self.soc, c, d, r = step_batch(self.soc, a, self.price[self.t], self.p)
        self.t = self.t + 1
        return r, d
