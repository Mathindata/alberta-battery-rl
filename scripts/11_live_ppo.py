"""P4: a PPO agent that keeps learning while it trades (2021 to July 2025).

Usage (from the battery-rl folder):
    python scripts/11_live_ppo.py --start results/ppo/runs/P2_beta_s0 --seed 0

Loop, one week (168 hours) at a time, starting 1 January 2021:
  1. learn: 2 PPO rollouts of 16 simulated batteries x 168 hours. Half start in the last 8 weeks of REAL past prices
     (each simulated week ends before the present hour), half in 2010-2020 so older patterns are not forgotten.
  2. trade: run the deterministic policy for the next 168 real hours, hour by hour.
Every hour's decision uses prices up to the hour before, as everywhere else. Each calendar year starts with an
empty battery (same scoring as every rung). Settings are fixed in advance, not tuned on test.

Writes results/ppo/runs/P4_live_s<seed>/: config.json, years.json, actions.npz, policy_maps.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_rl.forecast import hour_of_week  # noqa: E402
from battery_rl.ppo import PPOAgent, PPOConfig  # noqa: E402
from battery_rl.vec_env import ObsBuilder, step_batch  # noqa: E402

LIVE_YEARS = [2021, 2022, 2023, 2024, 2025]
WINDOW_WEEKS, ROLLOUTS_PER_WEEK, N_ENVS, EP_LEN, LR = 8, 2, 16, 168, 1e-4


@torch.no_grad()
def policy_map(agent, t, soc_grid, hour):
    """Energy actually traded (share of the power limit, - buy, + sell) by the deterministic policy over hours t,
    averaged by hour of day: (24, len(soc_grid))."""
    p = agent.p; out = np.empty((len(t), len(soc_grid)))
    for j, s in enumerate(soc_grid):
        lv = agent.act_det(t, np.full(len(t), s))
        _, c, d, _ = step_batch(np.full(len(t), s), lv, np.zeros(len(t)), p)
        out[:, j] = (d - c) / (p.p_max * p.dt)
    return np.array([out[hour[t] == h].mean(0) for h in range(24)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="run folder of the trained agent to start from")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--name", default="P4_live"); ap.add_argument("--out", default=str(ROOT / "results/ppo/runs"))
    ap.add_argument("--max-weeks", type=int, default=0, help="smoke test: stop each year after this many weeks (0 = no limit)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    start = Path(args.start)
    c0 = json.load(open(start / "config.json"))
    cfg = PPOConfig(**{k: c0[k] for k in PPOConfig.__dataclass_fields__ if k in c0})
    cfg.seed = args.seed; cfg.lr = LR
    out = Path(args.out) / f"{args.name}_s{args.seed}"; out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / "data/processed/pool_price_hourly.csv", parse_dates=["local"])
    price = df.price.values.astype(float); z = np.log1p(price)
    hour = df.local.dt.hour.values; how = hour_of_week(df.local); year = df.year.values
    fc = np.load(ROOT / "data/processed/r6_forecast_z48.npy") if cfg.use_forecast else None
    ob = ObsBuilder(price, hour, df.local.dt.dayofweek.values, H=168, forecast_z=fc)
    trn = np.where(df.split.values == "train")[0]

    agent = PPOAgent(cfg, ob)
    agent.net.load_state_dict(torch.load(start / "model.pt"))
    rng = np.random.default_rng(1000 + args.seed)
    soc_grid = np.linspace(0, 1, 11) * agent.p.e_max
    prof, sold, acts, maps, months = {}, {}, {}, [], []
    t0 = time.time()
    # policy map of the starting agent, on the last 4 weeks of 2020
    first = np.where(year == LIVE_YEARS[0])[0][0]
    maps.append(policy_map(agent, np.arange(first - 672, first), soc_grid, hour)); months.append("start")
    for y in LIVE_YEARS:
        idx = np.where(year == y)[0]; soc = 0.0; p_y = s_y = 0.0; a_y = np.zeros(len(idx)); last_month = None
        weeks = range(0, len(idx), 168)
        for w0 in (weeks[:args.max_weeks] if args.max_weeks else weeks):
            now = idx[w0]
            for _ in range(ROLLOUTS_PER_WEEK):
                half = N_ENVS // 2
                recent = rng.integers(now - WINDOW_WEEKS * 168, now - EP_LEN + 1, half)      # each episode ends before `now`
                old = rng.integers(trn[0], trn[-1] - EP_LEN, N_ENVS - half)
                ro = agent.rollout(price, np.concatenate([recent, old]), rng.uniform(0, agent.p.e_max, N_ENVS), EP_LEN, rng)
                agent.update(ro, rng)
            for k in range(w0, min(w0 + 168, len(idx))):
                t = idx[k]
                lv = float(agent.act_det(np.array([t]), np.array([soc]))[0])
                s_new, c, d, r = step_batch(np.array([soc]), np.array([lv]), np.array([price[t]]), agent.p)
                soc = float(s_new[0]); p_y += float(r[0]); s_y += float(d[0]); a_y[k] = lv
            m = df.local.iloc[idx[min(w0 + 167, len(idx) - 1)]].strftime("%Y-%m")
            if m != last_month and w0 > 0:
                end = idx[min(w0 + 167, len(idx) - 1)]
                maps.append(policy_map(agent, np.arange(end - 671, end + 1), soc_grid, hour)); months.append(m)
                last_month = m
        prof[y], sold[y], acts[str(y)] = p_y, s_y, a_y
        print(f"[{args.name} s{args.seed}] {y} done, profit ${p_y/1e3:.1f}k, {(time.time()-t0)/60:.1f} min", flush=True)

    json.dump({"name": args.name, "seed": args.seed, "start_run": start.name, "encoder": cfg.encoder, "action": cfg.action,
               "use_forecast": cfg.use_forecast, "window_weeks": WINDOW_WEEKS, "rollouts_per_week": ROLLOUTS_PER_WEEK,
               "n_envs": N_ENVS, "episode_hours": EP_LEN, "lr": LR, "minutes": (time.time() - t0) / 60},
              open(out / "config.json", "w"), indent=2)
    json.dump({"profit": prof, "sold": sold}, open(out / "years.json", "w"), indent=2)
    np.savez_compressed(out / "actions.npz", **acts)
    np.savez_compressed(out / "policy_maps.npz", maps=np.array(maps), months=np.array(months), soc_grid=soc_grid)
    torch.save(agent.net.state_dict(), out / "model_end.pt")


if __name__ == "__main__":
    main()
