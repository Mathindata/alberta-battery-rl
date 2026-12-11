import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from battery_rl.forecast import (SeasonalKalman, _filtered_states, _innovations,  # noqa: E402
                                 _steady_state)


def _simulate(n, phi1, phi2, q1, q2, R, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros(n); b = np.zeros(n)
    for t in range(1, n):
        a[t] = phi1 * a[t - 1] + rng.normal(0, q1 ** 0.5)
        b[t] = phi2 * b[t - 1] + rng.normal(0, q2 ** 0.5)
    return a + b + rng.normal(0, R ** 0.5, n)


def _loop_filter(r, phi1, phi2, q1, q2, R):
    F = np.diag([phi1, phi2]); Q = np.diag([q1, q2]); H = np.array([[1.0, 1.0]])
    x = np.zeros((2, 1)); P = np.eye(2)
    xs, es = [], []
    for t in range(len(r)):
        x = F @ x; P = F @ P @ F.T + Q
        e = r[t] - (H @ x)[0, 0]
        S = (H @ P @ H.T)[0, 0] + R
        K = P @ H.T / S
        x = x + K * e; P = P - K @ H @ P
        xs.append(x.ravel().copy()); es.append(e)
    return np.array(xs), np.array(es)


def test_steady_state_filter_matches_loop():
    pars = (0.995, 0.8, 0.002, 0.05, 0.01)
    r = _simulate(3000, *pars)
    F, H, K, Pp, Pf, S = _steady_state(*pars)
    a, b = _filtered_states(r, F, H, K)
    e = _innovations(r, F, H, K)
    xs, es = _loop_filter(r, *pars)
    assert np.max(np.abs(a[1000:] - xs[1000:, 0])) < 1e-6
    assert np.max(np.abs(b[1000:] - xs[1000:, 1])) < 1e-6
    assert np.max(np.abs(e[1000:] - es[1000:])) < 1e-6


def test_fit_recovers_two_speeds():
    pars = (0.995, 0.8, 0.002, 0.05, 0.01)
    r = _simulate(40000, *pars, seed=1)
    how = np.arange(len(r)) % 168
    m = SeasonalKalman().fit(r, how)
    assert abs(m.phi1 - 0.995) < 0.004
    assert abs(m.phi2 - 0.8) < 0.05


def _loop_filter_tv(r, hour, f, q, Hh, R):
    n = len(f); x = np.zeros(n)
    P = np.diag(np.r_[q[0] / (1 - f[0] ** 2), q[1] / (1 - f[1] ** 2), np.full(n - 2, 0.05)])
    xs = []
    for t in range(len(r)):
        x = f * x; P = P * np.outer(f, f) + np.diag(q)
        h = Hh[hour[t]]; Ph = P @ h; S = h @ Ph + R; K = Ph / S
        x = x + K * (r[t] - h @ x); P = P - np.outer(K, Ph)
        xs.append(x.copy())
    return np.array(xs)


def test_periodic_gain_filter_matches_full_loop():
    from battery_rl.forecast import AdaptiveShapeKalman
    m = AdaptiveShapeKalman(3)
    pars = (0.995, 0.8, 0.002, 0.05, 0.01, 1e-4)
    rng = np.random.default_rng(3)
    n = 24 * 400; hour = np.arange(n) % 24
    r = rng.normal(0, 0.3, n)
    f, q, Hh, Kg, S, Pf = m._periodic_gains(*pars)
    X, _ = m._run(r, hour, f, Hh, Kg)
    Xl = _loop_filter_tv(r, hour, f, q, Hh, pars[4])
    assert np.max(np.abs(X[-24 * 100:] - Xl[-24 * 100:])) < 1e-6


def test_shape_tracks_a_moved_peak():
    from battery_rl.forecast import AdaptiveShapeKalman
    m = AdaptiveShapeKalman(3)
    m.phi1, m.phi2, m.q1, m.q2, m.R, m.qs = 0.99, 0.8, 1e-3, 1e-2, 1e-2, 1e-5
    n = 24 * 200; hour = np.arange(n) % 24; how = np.arange(n) % 168
    peak = np.where(np.arange(n) < n // 2, 16, 19)                    # peak moves from 4 p.m. to 7 p.m.
    z = np.exp(-0.5 * ((hour - peak) / 1.5) ** 2) + np.random.default_rng(0).normal(0, 0.05, n)
    m.mu = np.array([z[: n // 2][how[: n // 2] == k].mean() for k in range(168)])
    m.filter(z, how, hour)
    learned = m.mu[:24] + m.shape_deviation()[-1]
    assert int(np.argmax(learned)) in (18, 19, 20)
