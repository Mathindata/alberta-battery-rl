import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from battery_rl.env import BatteryParams, simulate  # noqa: E402
from battery_rl.vec_env import LEVELS, ObsBuilder, VecBattery  # noqa: E402

P = BatteryParams()


def test_vec_env_matches_simulate():
    rng = np.random.default_rng(0)
    price = rng.lognormal(3.3, 0.9, 1000)
    n = 8
    starts = rng.integers(0, 600, n)
    soc0 = rng.uniform(0, P.e_max, n)
    acts = rng.integers(0, len(LEVELS), (300, n))
    env = VecBattery(price, n, P); env.reset(starts, soc0)
    tot = np.zeros(n)
    for k in range(300):
        r, _ = env.step(acts[k]); tot += r
    for i in range(n):
        ref = simulate(price[starts[i]:starts[i] + 300], LEVELS[acts[:, i]], P, soc0=soc0[i])
        assert abs(ref["reward"].sum() - tot[i]) < 1e-9
        assert abs(ref["soc"][-1] - env.soc[i]) < 1e-12


def test_obs_uses_only_the_past():
    rng = np.random.default_rng(1)
    price = rng.lognormal(3.3, 0.9, 600)
    hour = np.arange(600) % 24; dow = (np.arange(600) // 24) % 7
    ob = ObsBuilder(price, hour, dow, H=168)
    t = np.array([300])
    h1, a1, _ = ob.obs(t, [0.0], 2.0)
    price2 = price.copy(); price2[300:] *= 50                      # change the present and future only
    h2, a2, _ = ObsBuilder(price2, hour, dow, H=168).obs(t, [0.0], 2.0)
    assert np.array_equal(h1, h2) and np.array_equal(a1, a2)
