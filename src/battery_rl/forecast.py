"""Price forecasters. Every forecast for hour t uses only data from hours <= t-1.

We work with z = log(1 + price): prices are heavy tailed, and the log makes errors comparable across years.

Naive          z_hat_t = z_{t-1}
Seasonal mean  z_hat_t = s[hour of week]
Ridge          z_hat_t = w . x_t   (x_t: lagged z, hour-of-day waves, weekend flag, lagged demand)
Kalman         z_t = s[how_t] + a_t + b_t + v_t,   a_t = phi1 a_{t-1} + u1_t (slow),  b_t = phi2 b_{t-1} + u2_t (fast)
"""
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize
from scipy.signal import lfilter, ss2tf


def hour_of_week(local):
    """local: pandas datetime Series on the Alberta clock -> 0..167 (Monday 00:00 = 0)."""
    return (local.dt.dayofweek.values * 24 + local.dt.hour.values).astype(int)


def shift(a, k):
    """a shifted down by k hours (value at t is a[t-k]); first k entries NaN."""
    out = np.full(len(a), np.nan)
    out[k:] = a[:-k] if k > 0 else a
    return out


# ---------------------------------------------------------------- ridge
def ridge_features(z, ail, hour, dow):
    cols = [shift(z, k) for k in list(range(1, 25)) + [48, 72, 168]]
    roll = np.convolve(z, np.ones(168) / 168, mode="full")[:len(z)]          # mean of z[t-167..t]
    cols.append(shift(roll, 1))                                              # mean of z[t-168..t-1]
    for k in (1, 2, 3):
        cols.append(np.sin(2 * np.pi * k * hour / 24)); cols.append(np.cos(2 * np.pi * k * hour / 24))
    cols.append((dow >= 5).astype(float))
    la = np.log(ail)
    cols.append(shift(la, 1)); cols.append(shift(la, 24))
    return np.column_stack(cols)


class RidgeForecaster:
    def __init__(self, alpha=10.0):
        self.alpha = alpha

    def fit(self, X, y):
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        self.mu, self.sd = X[ok].mean(0), X[ok].std(0) + 1e-9
        Xs = (X[ok] - self.mu) / self.sd
        self.b0 = y[ok].mean()
        A = Xs.T @ Xs + self.alpha * np.eye(Xs.shape[1])
        self.w = np.linalg.solve(A, Xs.T @ (y[ok] - self.b0))
        return self

    def predict(self, X):
        out = np.full(len(X), np.nan)
        ok = np.isfinite(X).all(1)
        out[ok] = ((X[ok] - self.mu) / self.sd) @ self.w + self.b0
        return out


# ---------------------------------------------------------------- Kalman (two hidden levels, steady-state filter)
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _unpack(th):
    phi1 = _sigmoid(th[0]); phi2 = phi1 * _sigmoid(th[1])        # slow level decays slower than the fast one
    return phi1, phi2, np.exp(th[2]), np.exp(th[3]), np.exp(th[4]) + 1e-6


def _steady_state(phi1, phi2, q1, q2, R):
    """Steady-state Kalman quantities for state (a, b), observation r = a + b + v.
    Returns F, H, K (gain on the filtered state), Ppred, Pfilt, S (innovation variance)."""
    F = np.diag([phi1, phi2]); Q = np.diag([q1, q2]); H = np.array([[1.0, 1.0]])
    Pp = solve_discrete_are(F.T, H.T, Q, np.array([[R]]))        # P_{t|t-1}
    S = float((H @ Pp @ H.T)[0, 0] + R)
    K = (Pp @ H.T / S)                                          # 2x1
    Pf = Pp - K @ H @ Pp                                        # P_{t|t}
    return F, H, K, Pp, Pf, S


def _innovations(r, F, H, K):
    """e_t = r_t - H F xhat_{t-1|t-1}, as a linear filter of r (vectorised)."""
    A = F @ (np.eye(2) - K @ H); B = F @ K
    num, den = ss2tf(A, B, -H, np.array([[1.0]]))
    return lfilter(num[0], den, r)


def _filtered_states(r, F, H, K):
    """xhat_{t|t} (two components) from r_0..r_t, steady-state gain."""
    M = (np.eye(2) - K @ H) @ F
    out = []
    for i in range(2):
        C = M[i:i + 1, :]; D = K[i:i + 1, :]
        num, den = ss2tf(M, K, C, D)
        out.append(lfilter(num[0], den, r))
    return out[0], out[1]


class SeasonalKalman:
    """Hour-of-week mean profile plus two hidden AR(1) levels (slow and fast), filtered online."""

    def fit(self, z, how):
        self.s = np.array([z[how == k].mean() for k in range(168)])
        r = z - self.s[how]

        def nll(th):
            phi1, phi2, q1, q2, R = _unpack(th)
            if phi1 > 0.99995:
                return 1e12
            F, H, K, Pp, Pf, S = _steady_state(phi1, phi2, q1, q2, R)
            e = _innovations(r, F, H, K)[200:]
            return 0.5 * float(np.sum(np.log(2 * np.pi * S) + e * e / S))

        v = r.var()
        best = None
        for th0 in ([4.5, 1.0, np.log(0.002 * v), np.log(0.05 * v), np.log(0.05 * v)],
                    [3.0, 0.5, np.log(0.01 * v), np.log(0.08 * v), np.log(0.02 * v)]):
            res = minimize(nll, np.array(th0), method="Nelder-Mead",
                           options={"maxiter": 1500, "xatol": 1e-4, "fatol": 1e-3})
            if best is None or res.fun < best.fun:
                best = res
        self.phi1, self.phi2, self.q1, self.q2, self.R = _unpack(best.x)
        self.nll = best.fun
        return self

    def params(self):
        return {"phi_slow": self.phi1, "phi_fast": self.phi2, "q_slow": self.q1, "q_fast": self.q2, "R": self.R}

    def filter(self, z, how):
        r = z - self.s[how]
        F, H, K, Pp, Pf, S = _steady_state(self.phi1, self.phi2, self.q1, self.q2, self.R)
        self.a, self.b = _filtered_states(r, F, H, K)
        self.Pf = Pf
        return self

    def forecast_z(self, how, horizon=1):
        """Forecast of z_{t+k}, k = 0..horizon-1, using data up to hour t-1.  Returns (mean, var), each (T, horizon)."""
        T = len(how)
        a_prev = np.concatenate([[0.0], self.a[:-1]])             # a_{t-1|t-1}
        b_prev = np.concatenate([[0.0], self.b[:-1]])
        mean = np.empty((T, horizon)); var = np.empty((T, horizon))
        P11, P12, P22 = self.Pf[0, 0], self.Pf[0, 1], self.Pf[1, 1]
        for k in range(horizon):
            m = k + 1
            p1, p2 = self.phi1 ** m, self.phi2 ** m
            mean[:, k] = self.s[(how + k) % 168] + p1 * a_prev + p2 * b_prev
            var[:, k] = (p1 * p1 * P11 + 2 * p1 * p2 * P12 + p2 * p2 * P22
                         + self.q1 * (1 - p1 * p1) / (1 - self.phi1 ** 2)
                         + self.q2 * (1 - p2 * p2) / (1 - self.phi2 ** 2) + self.R)
        return mean, var


def price_from_z(zmean, zvar=0.0):
    """Expected price if z ~ Normal(zmean, zvar):  E[exp(z)] - 1  (never below 0)."""
    return np.maximum(np.expm1(zmean + 0.5 * zvar), 0.0)
