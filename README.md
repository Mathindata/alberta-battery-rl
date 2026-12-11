# battery-rl

Teaching a grid battery to trade on Alberta's power market, with a ladder of methods from simple rules to deep reinforcement learning (RL).

Status: data, environment, ceiling and rungs 0 to 5 done. Next: DQN and PPO.

## The question

A battery earns money by charging when electricity is cheap and selling when it is dear. Alberta's pool price changes every hour and spikes to a cap of $1,000 per MWh. At each hour the agent sees the price history, the time of day and its own charge level, then picks: charge, discharge or wait. The reward is money earned minus a wear cost per cycle.

## Results so far

Battery: 1 MW, 2 MWh, 85% round trip, $10 wear per MWh sold. Each calendar year is one episode. Everything is tuned on 2010 to 2020 only. The math for every rung is in [docs/01_formulation.md](docs/01_formulation.md).

| rung | train | validation | test | test k$/MW-yr | test cycles/yr |
|---|---|---|---|---|---|
| R0 do nothing | 0% | 0% | 0% | 0 | 0 |
| R1 fixed daily schedule (charge 3-4 a.m., sell 4-5 p.m.) | 41.6% | 38.7% | 22.6% | 41.5 | 310 |
| R2a fixed price levels | 45.2% | 26.0% | 36.4% | 66.8 | 185 |
| R2b moving price levels (last week) | 38.0% | 35.9% | **39.0%** | 71.6 | 201 |
| R3 ridge forecast + levels | 36.9% | 33.4% | 35.3% | 64.7 | 135 |
| R4 Kalman forecast + levels | 36.3% | 33.1% | 35.1% | 64.4 | 127 |
| R5 Kalman forecast + 48 h LP plan (MPC) | **49.6%** | **45.6%** | 38.4% | 70.6 | 294 |
| ceiling (perfect foresight) | 100% | 100% | 100% | 183.6 | 563 |

Score = share of the perfect-foresight profit over the same years.

What we learned:

- **Planning beats reacting, while the model of the day is right.** R5 earned more than R2b in every year from 2010 to 2023 (by 4 to 43 points of the ceiling).
- **The daily shape moved, and the learned models did not.** In 2024 and 2025 the four dearest hours (by mean price) moved from those starting 2 to 5 p.m. (training years) to those starting 5 to 8 p.m. R5 fell behind R2b in both years, and the fixed schedule dropped to 8% of the ceiling in 2025. R2b only compares prices with last week, so it adapts on its own. This is the case for agents that keep learning.
- **Fixed price levels age badly.** R2a falls from 45% on train to 26% in 2021-22, when all prices moved up.
- **A better forecast is not a better decision.** Ridge and Kalman forecast the next hour better than "last hour's price" (log-price error 0.525 against 0.549 on test), yet their threshold rules earn less than R2b. The forecast only pays once the LP plan uses it many hours ahead.
- **A fixed schedule can lose money.** In 2016 spreads were so small that R1 lost $4.1k per MW after losses and wear.

![ladder](figures/ladder_results.png)

![one week](figures/week_in_action.gif)

## Ladder (each rung gets its math, plots and an animation)

1. Rules: fixed daily schedule, price thresholds (done)
2. Ridge and Kalman forecasts feeding a rule (done)
3. Kalman forecast + LP plan, re-planned hourly (done)
4. Perfect-foresight linear program, the ceiling (done)
5. Kalman with a daily shape that updates online (next, quick)
6. DQN and variants (double, dueling, n-step, distributional)
7. PPO and variants (discrete vs continuous actions, recurrent)
8. Online learning that keeps adapting (the market is being redesigned in 2027)

```
python scripts/03_run_ladder.py     # about 6 minutes (MPC solves one small LP per hour)
python scripts/04_plot_ladder.py    # figures and the GIF
python -m pytest tests              # physics, ceiling and Kalman checks
```

## Data

Source: AESO, "Hourly Metered Volumes and Pool Price and AIL" (three CSV files, 2001 to July 2025). Put them in `data/raw/` (not committed).

```
python scripts/01_prepare_data.py     # builds data/processed/pool_price_hourly.csv
python scripts/02_plot_overview.py    # builds figures/price_overview.png
```

What the clean table holds (215,471 hourly rows, 2001-01-01 to 2025-07-31):

- No missing hours and no duplicate hours (checked by the script).
- Price runs from 0 to 1,000 $/MWh. 908 hours are exactly 0. The hour-ahead forecast column has 18 missing values.
- `gmt` is the key. `local` follows daylight saving time (offset to GMT is 7 or 6 hours).
- Timestamps are hour-BEGINNING, taken from the column name `Date_Begin_*` and the first row (2001-01-01 00:00 local = 07:00 GMT). AESO's own web reports number hours by hour-ENDING, so shift by one hour before joining with them.
- 2025 covers January to July only.
- Import and export columns for Montana (`*_MT`) are empty in the early years.

## Fixed split (decided before any model was fit)

| split | years | hours |
|---|---|---|
| train | 2010 to 2020 | 96,432 |
| validation | 2021 to 2022 | 17,520 |
| test | 2023 to July 2025 | 22,631 |

2001 to 2009 are kept in the table (`pre2010`) but not used by default. The test years are touched once, at the end.

Why this split: the market changes a lot by year. The best daily buy-then-sell spread averaged $16 per MWh in 2016 and $370 in 2023. From 2024, 4 to 6 percent of hours are priced at exactly 0, which the training years almost never show. A method that only works in the years it trained on will show up here.

![overview](figures/price_overview.png)

## Layout

```
data/raw/        AESO files (not committed)
data/processed/  pool_price_hourly.csv
src/battery_rl/  data.py, env.py (physics + environment), oracle.py (ceiling LP),
                 forecast.py (ridge, Kalman), policies.py (rules), mpc.py (forecast + LP)
scripts/         01_prepare_data.py, 02_plot_overview.py, 03_run_ladder.py, 04_plot_ladder.py
results/ladder/  summary.csv, profit_by_year.csv, tuned_params.json, forecast accuracy, actions
tests/           physics, ceiling and Kalman tests
docs/            01_formulation.md (the math)
figures/
```
