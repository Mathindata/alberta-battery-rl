"""Perfect-foresight ceiling: the best any strategy can do if it knew every future price.

Linear program over a window of T hours (soc_0 given, final charge free):
    max  sum_t  p_t (d_t - c_t) - c_deg d_t
    s.t. soc_{t+1} = soc_t + eta_c c_t - d_t / eta_d
         0 <= c_t, d_t <= p_max dt ,   0 <= soc_t <= e_max
Because eta_c eta_d < 1, buying and selling in the same hour never pays, so no binary variables are needed.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .env import BatteryParams


def _equality_matrix(T, p):
    # variables x = [c_0..c_{T-1}, d_0..d_{T-1}, s_1..s_T];  row t:  s_{t+1} - s_t - eta_c c_t + d_t/eta_d = 0
    rows = np.arange(T)
    A_c = sp.csr_matrix((np.full(T, -p.eta_c * p.dt), (rows, rows)), shape=(T, T))
    A_d = sp.csr_matrix((np.full(T, p.dt / p.eta_d), (rows, rows)), shape=(T, T))
    main = sp.eye(T, format="csr")
    sub = sp.diags([np.full(T - 1, -1.0)], [-1], shape=(T, T), format="csr")
    return sp.hstack([A_c, A_d, main + sub], format="csr")


def solve_lp(prices, p=BatteryParams(), soc0=0.0, terminal_value=0.0, _A=None):
    """Return dict(profit, c, d, soc, action). terminal_value is $ per MWh of charge left at the end."""
    prices = np.asarray(prices, dtype=float)
    T = len(prices)
    A = _equality_matrix(T, p) if _A is None else _A
    b = np.zeros(T); b[0] = soc0
    cost = np.concatenate([prices * p.dt, p.c_deg - prices * p.dt, np.zeros(T)])
    cost[-1] = -terminal_value
    bounds = [(0, p.p_max * p.dt)] * (2 * T) + [(0, p.e_max)] * T
    res = linprog(cost, A_eq=A, b_eq=b, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    x = res.x
    c, d, s = x[:T], x[T:2 * T], x[2 * T:]
    return {"profit": -res.fun - 0.0, "c": c, "d": d, "soc": s, "action": (d - c) / (p.p_max * p.dt)}


def ceiling_by_year(prices, years, p=BatteryParams()):
    """Perfect-foresight LP for each calendar year separately (battery starts empty each January)."""
    out = {}
    for y in np.unique(years):
        m = years == y
        out[int(y)] = solve_lp(prices[m], p)
    return out
