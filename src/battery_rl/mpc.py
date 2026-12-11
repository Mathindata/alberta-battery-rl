"""Forecast + linear program (model predictive control).

At every hour t: take forecast prices for hours t .. t+H-1, solve the battery LP from the current charge,
carry out only the first hour of that plan, then repeat next hour with fresh forecasts.
"""
import numpy as np
from scipy.optimize import linprog

from .env import BatteryParams, step_physics
from .oracle import _equality_matrix


def mpc_actions(price_fc, p=BatteryParams(), soc0=0.0):
    """price_fc: (n, H) forecast prices for each decision hour. Returns (n,) actions in [-1, 1].
    The charge level is tracked with the same physics as the environment."""
    n, H = price_fc.shape
    A = _equality_matrix(H, p)
    bounds = [(0, p.p_max * p.dt)] * (2 * H) + [(0, p.e_max)] * H
    acts = np.zeros(n)
    soc = soc0
    b = np.zeros(H)
    for t in range(n):
        pr = price_fc[t]
        b[0] = soc
        cost = np.concatenate([pr * p.dt, p.c_deg - pr * p.dt, np.zeros(H)])
        res = linprog(cost, A_eq=A, b_eq=b, bounds=bounds, method="highs")
        if res.status == 0:
            c0, d0 = res.x[0], res.x[H]
            a = (d0 - c0) / (p.p_max * p.dt)
        else:
            a = 0.0
        acts[t] = a
        soc, _, _, _ = step_physics(soc, a, 0.0, p)      # dynamics do not depend on price
    return acts
