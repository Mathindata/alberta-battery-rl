# battery-rl

Teaching a grid battery to trade on Alberta's power market, with a ladder of methods from simple rules to deep reinforcement learning (RL).

Status: data, environment, ceiling, rungs 0 to 6, the DQN rungs and the PPO rungs (two rounds) done.

## The question

A battery earns money by charging when electricity is cheap and selling when it is dear. Alberta's pool price changes every hour and spikes to a cap of $1,000 per MWh. At each hour the agent sees the price history, the time of day and its own charge level, then picks: charge, discharge or wait. The reward is money earned minus a wear cost per cycle.

## Results so far

Battery: 1 MW, 2 MWh, 85% round trip, $10 wear per MWh sold. Each calendar year is one episode. Everything is tuned on 2010 to 2020 only. The math for every rung is in [docs/01_formulation.md](docs/01_formulation.md).

| rung | train | validation | test | test k$/MW-yr | test cycles/yr |
|---|---|---|---|---|---|
| R0 do nothing | 0% | 0% | 0% | 0 | 0 |
| R1 fixed daily schedule (charge 3-4 a.m., sell 4-5 p.m.) | 41.6% | 38.7% | 22.6% | 41.5 | 310 |
| R2a fixed price levels | 45.2% | 26.0% | 36.4% | 66.8 | 185 |
| R2b moving price levels (last week) | 38.0% | 35.9% | 39.0% | 71.6 | 201 |
| R3 ridge forecast + levels | 36.9% | 33.4% | 35.3% | 64.7 | 135 |
| R4 Kalman forecast + levels | 36.3% | 33.1% | 35.1% | 64.4 | 127 |
| R5 Kalman forecast + 48 h LP plan (MPC) | 49.6% | 45.6% | 38.4% | 70.6 | 294 |
| R6a learning-shape Kalman + levels | 36.9% | 32.7% | 35.6% | 65.4 | 135 |
| R6b learning-shape Kalman + 48 h LP plan | **57.6%** | **52.6%** | **49.2%** | 90.4 | 393 |
| ceiling (perfect foresight) | 100% | 100% | 100% | 183.6 | 563 |

Score = share of the perfect-foresight profit over the same years.

What we learned:

- **Let the daily shape learn, and the plan pays off (R6b).** R4 and R5 used one fixed daily shape from 2010-2020. R6 makes the shape part of the Kalman state, so it drifts hour by hour. The data asked for this: maximum likelihood on the training years picked a clearly non-zero drift rate (forcing it near zero cost about 2,650 in log-likelihood). With the same 48-hour LP plan, R6b beat R5 in 15 of 16 years and reached 49.2% of the ceiling on test, against 39.0% for the best earlier rung. The gain was largest in 2024 (+18 points) and 2025 (+21 points).
- **The summer peak moved, the winter peak did not.** From May to September the dearest hour moved from about 3 p.m. (2010-15) to 8 p.m. (2024-25); in winter it stayed at 5 p.m. The learned shape followed (figure below). A fixed shape cannot follow a peak that changes with the season and the year.

- **Planning beats reacting, while the model of the day is right.** R5 earned more than R2b in every year from 2010 to 2023 (by 4 to 43 points of the ceiling).
- **The daily shape moved, and the learned models did not.** In 2024 and 2025 the four dearest hours (by mean price) moved from those starting 2 to 5 p.m. (training years) to those starting 5 to 8 p.m. R5 fell behind R2b in both years, and the fixed schedule dropped to 8% of the ceiling in 2025. R2b only compares prices with last week, so it adapts on its own. This is the case for agents that keep learning.
- **Fixed price levels age badly.** R2a falls from 45% on train to 26% in 2021-22, when all prices moved up.
- **A better forecast is not a better decision.** Ridge and Kalman forecast the next hour better than "last hour's price" (log-price error 0.525 against 0.549 on test), yet their threshold rules earn less than R2b. The forecast only pays once the LP plan uses it many hours ahead.
- **A fixed schedule can lose money.** In 2016 spreads were so small that R1 lost $4.1k per MW after losses and wear.

![ladder](figures/ladder_results.png)

### DQN rungs (math in [docs/02_dqn.md](docs/02_dqn.md))

Six encoders (plain, residual and dense MLPs; dilated convolution; GRU; transformer), each with the battery's charge brought in through FiLM and a skip to the Q head, trained as double + dueling + 12-step DQN. Then, on the best encoder (the transformer), each DQN part added one at a time. 2 seeds each, 40,000 updates, checkpoint chosen on validation.

| agent | train | validation | test |
|---|---|---|---|
| best flat MLP (E2 residual) | 31.5% | 24.7% | 17.6% |
| E6 transformer, double + dueling + 12-step | 42.3% | 34.4% | 27.2% |
| + quantile critic | 47.2% | 36.7% | 25.7% |
| + R6 forecast as input (best DQN) | 46.1% | 37.7% | 34.1% |
| R2b moving price levels | 38.0% | 35.9% | 39.0% |
| R6b learning-shape Kalman + LP plan | 57.6% | 52.6% | 49.2% |

- Reading the week as a sequence beat depth and skips: TCN, GRU and transformer all beat every flat MLP, and probes show their hidden vectors keep the next-hour price and the clock, which the MLPs lose.
- No model-free DQN beat the simple moving-levels rule on test. The best one that sees only prices dropped from 36.7% (validation) to 25.7% (test): it was trained before the evening peak moved, and it cannot update itself afterwards.
- Given the R6 forecast, DQN reached 34.1% on test, still below the R6 plan itself (49.2%), which uses an exact battery model instead of learning one.

![DQN encoders](figures/dqn_encoders.png)

![DQN variants](figures/dqn_variants.png)

![inside the network](figures/dqn_inside.png)

![best DQN in the best test week](figures/dqn_week.gif)

### PPO rungs (math in [docs/03_ppo.md](docs/03_ppo.md))

Same transformer encoder and charge path as DQN, now with an actor and a critic. P1 picks one of the 5 levels; P2 picks any level in [-1, 1] from a Beta distribution; P3 adds the R6 forecast as input. P4 starts from P3 and keeps learning while it trades: every week it trains on simulated weeks from the last 8 weeks of real prices (never the future) plus older years, then trades the next week. 2 seeds each, 1 million steps for P1 to P3.

| agent | train | validation | test |
|---|---|---|---|
| P1 PPO, 5 levels | 35.9% | 23.6% | 16.8% |
| P2 PPO, Beta | 34.5% | 22.6% | 15.0% |
| P3 PPO, Beta + R6 forecast | 41.3% | 27.9% | 19.9% |
| P4 PPO that keeps learning | | 31.4% | 31.1% |
| best DQN | 46.1% | 37.7% | 34.1% |
| R2b moving price levels | 38.0% | 35.9% | 39.0% |
| R6b learning-shape Kalman + LP plan | 57.6% | 52.6% | 49.2% |

- **Frozen, PPO is weaker than DQN.** Its validation score was still rising when training stopped (best at the last check in 5 of 6 runs), and the Beta head stays timid: its mean action almost never passes 0.65 of full power.
- **Learning live is the part that helps.** From the same start, weekly updates lift test from 19.9% to 31.1%. The frozen agent falls from 36% (2021) to 14% (2025). The live one beats the best DQN in 2024 and 2025 and ties R2b in 2025 (35.4% against 35.5%).
- **It learned the moved evening peak.** Its selling hours moved from about 4-11 p.m. (end of 2020) to about 7 p.m.-midnight (July 2025), and it started buying at midday.
- R6b, which plans with a learned price shape and an exact battery model, is still well ahead.

**Round 2** (overnight on a laptop CPU, `python scripts/run_round2.py`): 3 million steps instead of 1 million, 5 seeds, and the Beta head acts with its mode (its most likely action) instead of its mean.

| agent (mean of 5 seeds) | validation | test |
|---|---|---|
| P3 frozen, round 2 | 32.6% | 25.8% |
| P4 keeps learning, round 2 | 36.7% | **36.9%** |

- Every seed earned more once it kept learning (test 18.5-35.0% frozen, 32.5-39.4% live), and the spread between seeds shrank.
- The live learner now beats the best DQN (34.1%) and is 2.1 points below R2b (39.0%); one seed of five beats R2b.
- The frozen agent still decays year by year (36.9% in 2021, 17.3% in 2025). The live one stays between 34% and 38% every year.

![PPO round 2](figures/ppo_round2.png)

![PPO comparison](figures/ppo_compare.png)

![PPO learning curves](figures/ppo_curves.png)

![live learner policy, before and after](figures/ppo_policy.png)

![live learner policy, month by month](figures/ppo_live_policy.gif)

![Beta policy spread](figures/ppo_beta_spread.png)

![live PPO in the best test week](figures/ppo_week.gif)

![learned shape](figures/r6_daily_shape.png)

![learned shape, month by month](figures/r6_daily_shape.gif)

![one week](figures/week_in_action.gif)

## Ladder (each rung gets its math, plots and an animation)

1. Rules: fixed daily schedule, price thresholds (done)
2. Ridge and Kalman forecasts feeding a rule (done)
3. Kalman forecast + LP plan, re-planned hourly (done)
4. Perfect-foresight linear program, the ceiling (done)
5. Kalman with a daily shape that updates online (done)
6. DQN: six encoders, then vanilla, double, dueling, n-step, quantile critic, forecast input (done)
7. PPO: discrete and Beta heads, forecast input, an agent that keeps learning (done)
8. Next: the market redesign due in 2027

```
python scripts/03_run_ladder.py     # about 6 minutes (MPC solves one small LP per hour)
python scripts/05_run_adaptive_kalman.py   # rung R6, about 10 minutes
python scripts/04_plot_ladder.py    # ladder figures and the week GIF
python scripts/06_plot_adaptive_kalman.py  # learned-shape figure and GIF
bash scripts/run_dqn_sweep.sh A 40000 0 1                  # DQN encoders, 2 seeds (about 2.5 h on 2 CPU cores)
BEST=E6_transformer bash scripts/run_dqn_sweep.sh B 40000 0 1   # DQN variants (about 2 h)
python scripts/09_plot_dqn.py analyse && python scripts/09_plot_dqn.py plot
bash scripts/run_ppo_sweep.sh 1 0 1                        # P1, P2, P3, 2 seeds (about 40 min on 2 CPU cores)
START=P3_beta_forecast bash scripts/run_ppo_sweep.sh 2 0 1 # P4 live learner (about 15 min)
python scripts/12_plot_ppo.py summary && python scripts/12_plot_ppo.py plot
python scripts/run_round2.py                               # PPO round 2: 5 seeds x 3M steps + live learner (about 4 h on a 4-core laptop)
python -m pytest tests              # physics, ceiling, Kalman, vectorized env, DQN and PPO checks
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
                 forecast.py (ridge, Kalman, learning-shape Kalman), vec_env.py, encoders.py, dqn.py, dqn_analysis.py, policies.py (rules), mpc.py (forecast + LP)
scripts/         01_prepare_data.py ... 06_plot_adaptive_kalman.py
results/ladder/  summary.csv, profit_by_year.csv, tuned_params.json, forecast accuracy, actions
tests/           physics, ceiling, Kalman, vectorized env and DQN tests
docs/            01_formulation.md, 02_dqn.md (the math)
results/dqn/     summary.csv, runs.csv, probes.csv; runs/<name>_s<seed>/ (weights, curves, actions)
figures/
```
