"""Battery physics, a fast open-loop simulator, and a Gymnasium-style environment.

Model (one decision per hour, price taker):
    action a_t in [-1, 1]      a > 0 discharge at a*p_max, a < 0 charge at |a|*p_max
    c_t   energy bought from the grid (MWh), d_t energy sold to the grid (MWh)
    soc_{t+1} = soc_t + eta_c*c_t - d_t/eta_d,   0 <= soc <= e_max
    reward_t  = price_t * (d_t - c_t) - c_deg * d_t
An action that cannot be carried out (empty or full battery) is cut back to what is feasible.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BatteryParams:
    p_max: float = 1.0               # MW, power limit (both directions)
    e_max: float = 2.0               # MWh, energy capacity (a 2-hour battery)
    eta_c: float = 0.85 ** 0.5       # charging efficiency; round trip = eta_c * eta_d = 0.85
    eta_d: float = 0.85 ** 0.5       # discharging efficiency
    c_deg: float = 10.0              # wear cost, $ per MWh sold
    dt: float = 1.0                  # hours per decision


def step_physics(soc, a, price, p):
    """One hour. Returns (new_soc, c, d, reward). c, d in MWh at the grid side."""
    c = d = 0.0
    if a > 0.0:
        d = min(a * p.p_max * p.dt, soc * p.eta_d)
    elif a < 0.0:
        c = min(-a * p.p_max * p.dt, (p.e_max - soc) / p.eta_c)
    new_soc = soc + p.eta_c * c - d / p.eta_d
    new_soc = min(max(new_soc, 0.0), p.e_max)
    reward = price * (d - c) - p.c_deg * d
    return new_soc, c, d, reward


def simulate(prices, actions, p=BatteryParams(), soc0=0.0):
    """Run a whole action series. Returns dict of arrays: reward, soc (after each hour), c, d."""
    n = len(prices)
    reward = np.empty(n); soc_path = np.empty(n); cs = np.empty(n); ds = np.empty(n)
    soc = soc0
    for t in range(n):
        soc, c, d, r = step_physics(soc, float(actions[t]), float(prices[t]), p)
        reward[t] = r; soc_path[t] = soc; cs[t] = c; ds[t] = d
    return {"reward": reward, "soc": soc_path, "c": cs, "d": ds}


class BatteryEnv:
    """Gymnasium-style environment (no gymnasium import needed; a thin wrapper comes later).

    The agent decides at the start of hour t knowing only what was known before it:
    features[t] must be built from data up to hour t-1 (see features.py).
    The trade then settles at price[t].

    obs_t = concat(features[t], soc_t / e_max)
    """

    def __init__(self, prices, features, params=BatteryParams(), episode_len=None, seed=0):
        self.prices = np.asarray(prices, dtype=float)
        self.features = np.asarray(features, dtype=float)
        assert len(self.prices) == len(self.features)
        self.p = params
        self.episode_len = episode_len
        self.rng = np.random.default_rng(seed)
        self.n_features = self.features.shape[1] + 1
        self.t = 0; self.t0 = 0; self.soc = 0.0

    def _obs(self):
        return np.append(self.features[self.t], self.soc / self.p.e_max)

    def reset(self, start=None, soc0=0.0):
        n = len(self.prices)
        if start is None:
            if self.episode_len is None:
                start = 0
            else:
                start = int(self.rng.integers(0, n - self.episode_len))
        self.t0 = self.t = int(start); self.soc = float(soc0)
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(np.asarray(action).ravel()[0], -1.0, 1.0))
        self.soc, c, d, r = step_physics(self.soc, a, self.prices[self.t], self.p)
        info = {"c": c, "d": d, "price": self.prices[self.t], "soc": self.soc}
        self.t += 1
        end = len(self.prices) if self.episode_len is None else min(self.t0 + self.episode_len, len(self.prices))
        done = self.t >= end
        obs = self._obs() if not done else np.append(np.zeros(self.features.shape[1]), self.soc / self.p.e_max)
        return obs, r, False, done, info
