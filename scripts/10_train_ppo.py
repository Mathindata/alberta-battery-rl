"""Train one PPO agent and score its selected checkpoint on every year.

Usage (from the battery-rl folder), for example:
    python scripts/10_train_ppo.py --action discrete --seed 0 --name P1_discrete
    python scripts/10_train_ppo.py --action beta --seed 0 --name P2_beta
    python scripts/10_train_ppo.py --action beta --forecast --seed 0 --name P3_beta_forecast

Writes results/ppo/runs/<name>_s<seed>/: config.json, curve.csv, years.json, model.pt, snapshots.pt, actions.npz
The checkpoint is chosen on validation (2021-22) only.
"""
import argparse
import importlib.util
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
from battery_rl.ppo import PPOConfig, run_policy_years, train  # noqa: E402
from battery_rl.vec_env import ObsBuilder  # noqa: E402

YEARS = list(range(2010, 2026)); TRAIN = list(range(2010, 2021)); VAL = [2021, 2022]


def r6_forecast(df, z, how, hour):
    spec = importlib.util.spec_from_file_location("t7", ROOT / "scripts/07_train_dqn.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.r6_forecast(df, z, how, hour)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="E6_transformer"); ap.add_argument("--action", default="beta")
    ap.add_argument("--forecast", action="store_true"); ap.add_argument("--act", default="mean", choices=["mean", "mode"]); ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--name", default=None); ap.add_argument("--out", default=str(ROOT / "results/ppo/runs"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = PPOConfig(encoder=args.encoder, action=args.action, use_forecast=args.forecast, act=args.act, total_steps=args.steps, seed=args.seed)
    name = args.name or f"{args.encoder}_{args.action}"
    out = Path(args.out) / f"{name}_s{args.seed}"; out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / "data/processed/pool_price_hourly.csv", parse_dates=["local"])
    price = df.price.values.astype(float); z = np.log1p(price)
    hour = df.local.dt.hour.values; how = hour_of_week(df.local); year = df.year.values
    fc = r6_forecast(df, z, how, hour) if args.forecast else None
    ob = ObsBuilder(price, hour, df.local.dt.dayofweek.values, H=168, forecast_z=fc)
    year_index = {y: np.where(year == y)[0] for y in YEARS}
    trn = np.where(df.split.values == "train")[0]
    ceiling = pd.read_csv(ROOT / "results/ladder/profit_by_year.csv", index_col="year")["ceiling (perfect foresight)"].to_dict()

    t0 = time.time()
    agent, curve, cfgd = train(cfg, ob, price, (trn[0], trn[-1] + 1), year_index, ceiling, TRAIN + VAL, VAL,
                               log=lambda s: print(f"[{name} s{args.seed}] {s}", flush=True))
    res = run_policy_years(agent.act_det, price, year_index, YEARS, agent.p, return_actions=True)
    json.dump(cfgd | {"name": name, "train_minutes": (time.time() - t0) / 60,
                      "n_params": sum(p.numel() for p in agent.net.parameters())}, open(out / "config.json", "w"), indent=2)
    pd.DataFrame(curve).to_csv(out / "curve.csv", index=False)
    json.dump({"profit": res["profit"], "sold": res["sold"]}, open(out / "years.json", "w"), indent=2)
    torch.save(agent.net.state_dict(), out / "model.pt"); torch.save(agent.snapshots, out / "snapshots.pt")
    np.savez_compressed(out / "actions.npz", **{str(y): a for y, a in res["actions"].items()})
    vp = 100 * sum(res["profit"][y] for y in VAL) / sum(ceiling[y] for y in VAL)
    print(f"[{name} s{args.seed}] done in {(time.time()-t0)/60:.1f} min; selected checkpoint: val {vp:.1f}% of ceiling", flush=True)


if __name__ == "__main__":
    main()
