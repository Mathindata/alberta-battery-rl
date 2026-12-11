"""Train one DQN agent and score its selected checkpoint on every year.

Usage (from the battery-rl folder), for example:
    python scripts/07_train_dqn.py --encoder E2_resmlp --seed 0
    python scripts/07_train_dqn.py --encoder E4_tcn --no-double --no-dueling --n-step 1 --seed 1
    python scripts/07_train_dqn.py --encoder E2_resmlp --quantiles 32 --forecast --name E2_qr_fc

Writes results/dqn/runs/<name>_s<seed>/: config.json, curve.csv, years.json, model.pt, actions.npz
The checkpoint is chosen on validation (2021-22) only.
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
from battery_rl.dqn import DQNConfig, run_years, train  # noqa: E402
from battery_rl.forecast import AdaptiveShapeKalman, hour_of_week  # noqa: E402
from battery_rl.vec_env import ObsBuilder  # noqa: E402

YEARS = list(range(2010, 2026))
TRAIN = list(range(2010, 2021)); VAL = [2021, 2022]


def r6_forecast(df, z, how, hour):
    """48-hour log-price forecasts of the R6 Kalman filter (parameters as fitted by 05_run_adaptive_kalman.py)."""
    cache = ROOT / "data/processed/r6_forecast_z48.npy"
    if cache.exists():
        return np.load(cache)
    pars = json.load(open(ROOT / "results/ladder/tuned_params.json"))["adaptive_kalman"]
    tr = (df.split == "train").values
    ak = AdaptiveShapeKalman(int(pars["n_harmonics"]))
    ak.mu = np.array([z[tr][how[tr] == k].mean() for k in range(168)])
    ak.phi1, ak.phi2, ak.q1, ak.q2, ak.R, ak.qs = (pars[k] for k in ("phi_slow", "phi_fast", "q_slow", "q_fast", "R", "q_shape"))
    ak.filter(z, how, hour)
    zm, _ = ak.forecast_z(how, 48)
    np.save(cache, zm.astype(np.float32))
    return zm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="E2_resmlp")
    ap.add_argument("--no-double", action="store_true"); ap.add_argument("--no-dueling", action="store_true")
    ap.add_argument("--n-step", type=int, default=12); ap.add_argument("--quantiles", type=int, default=1)
    ap.add_argument("--forecast", action="store_true")
    ap.add_argument("--updates", type=int, default=30000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--threads", type=int, default=1); ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=str(ROOT / "results/dqn/runs"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg = DQNConfig(encoder=args.encoder, double=not args.no_double, dueling=not args.no_dueling, n_step=args.n_step,
                    n_quantiles=args.quantiles, use_forecast=args.forecast, updates=args.updates, seed=args.seed,
                    lr=args.lr, batch=args.batch)
    name = args.name or args.encoder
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
    res = run_years(agent, price, year_index, YEARS, return_actions=True)
    json.dump(cfgd | {"name": name, "train_minutes": (time.time() - t0) / 60,
                      "n_params": sum(p.numel() for p in agent.net.parameters())}, open(out / "config.json", "w"), indent=2)
    pd.DataFrame(curve).to_csv(out / "curve.csv", index=False)
    json.dump({"profit": res["profit"], "sold": res["sold"]}, open(out / "years.json", "w"), indent=2)
    torch.save(agent.net.state_dict(), out / "model.pt")
    torch.save(agent.snapshots, out / "snapshots.pt")
    np.savez_compressed(out / "actions.npz", **{str(y): a for y, a in res["actions"].items()})
    vp = 100 * sum(res["profit"][y] for y in VAL) / sum(ceiling[y] for y in VAL)
    print(f"[{name} s{args.seed}] done in {(time.time()-t0)/60:.1f} min; selected checkpoint: val {vp:.1f}% of ceiling", flush=True)


if __name__ == "__main__":
    main()
