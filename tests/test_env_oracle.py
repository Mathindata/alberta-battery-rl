"""Run with:  python -m pytest tests   (from the battery-rl folder)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from battery_rl.env import BatteryEnv, BatteryParams, simulate  # noqa: E402
from battery_rl.oracle import solve_lp  # noqa: E402

P = BatteryParams()
rng = np.random.default_rng(0)
PRICES = np.abs(rng.lognormal(3.3, 0.9, 500))


def test_soc_stays_in_bounds_and_never_negative_reward_from_idling():
    acts = rng.uniform(-1, 1, 500)
    out = simulate(PRICES, acts, P)
    assert out["soc"].min() >= -1e-9 and out["soc"].max() <= P.e_max + 1e-9
    idle = simulate(PRICES, np.zeros(500), P)
    assert np.all(idle["reward"] == 0)


def test_energy_balance():
    acts = rng.uniform(-1, 1, 500)
    out = simulate(PRICES, acts, P)
    gained = P.eta_c * out["c"].sum() - out["d"].sum() / P.eta_d
    assert abs(gained - out["soc"][-1]) < 1e-8


def test_round_trip_loss():
    # buy for 1 hour at price 10, sell 1 hour at price 100: profit = 100*d - 10*c - wear
    out = simulate(np.array([10.0, 100.0]), np.array([-1.0, 1.0]), P)
    c = 1.0
    d = min(1.0, P.eta_c * c * P.eta_d)
    assert abs(out["reward"].sum() - (100 * d - 10 * c - P.c_deg * d)) < 1e-9


def test_env_matches_simulate():
    acts = rng.uniform(-1, 1, 200)
    env = BatteryEnv(PRICES[:200], np.zeros((200, 1)), P)
    env.reset()
    total = 0.0
    for a in acts:
        _, r, _, done, _ = env.step([a])
        total += r
    assert done
    assert abs(total - simulate(PRICES[:200], acts, P)["reward"].sum()) < 1e-9


def test_lp_profit_equals_simulated_profit_and_beats_random():
    res = solve_lp(PRICES, P)
    sim = simulate(PRICES, res["action"], P)
    assert abs(sim["reward"].sum() - res["profit"]) < 1e-5 * max(1.0, abs(res["profit"]))
    for _ in range(20):
        rand = simulate(PRICES, rng.uniform(-1, 1, 500), P)["reward"].sum()
        assert rand <= res["profit"] + 1e-9
