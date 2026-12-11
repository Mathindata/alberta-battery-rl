# Formulation: the battery problem and the first rungs

Plain words first, then the math. All symbols are used the same way in the code (`src/battery_rl/`).

## 1. The problem as a Markov decision process (MDP)

Time is in hours, $t = 0, 1, 2, \dots$ The market price for hour $t$ is $p_t \ge 0$ in $/MWh. The battery has

| symbol | meaning | default |
|---|---|---|
| $P$ | power limit (MW) | 1 |
| $E$ | energy capacity (MWh) | 2 |
| $\eta_c, \eta_d$ | efficiency when charging, discharging | $\sqrt{0.85}$ each, so a round trip keeps 85% |
| $w$ | wear cost per MWh sold ($/MWh) | 10 |

**State.** The charge $s_t \in [0, E]$ (MWh stored) and what we know about prices before hour $t$.

**Action.** $a_t \in [-1, 1]$. Positive means sell (discharge) at $a_t P$, negative means buy (charge) at $|a_t| P$.

**What actually happens.** Let $c_t$ be the energy bought from the grid and $d_t$ the energy sold to the grid in hour $t$ (MWh, grid side). The request is cut back to what the battery can do:

$$
d_t = \min\big(a_t^{+} P,\; \eta_d s_t\big), \qquad
c_t = \min\big(a_t^{-} P,\; (E - s_t)/\eta_c\big)
$$

where $a^{+}=\max(a,0)$ and $a^{-}=\max(-a,0)$. Energy balance in the cells:

$$
s_{t+1} = s_t + \eta_c c_t - d_t/\eta_d .
$$

**Reward** (money made in hour $t$):

$$
r_t = p_t\,(d_t - c_t) - w\, d_t .
$$

**Information.** The agent chooses $a_t$ before it sees $p_t$. It may use every price and demand value up to hour $t-1$, plus the clock. This is a deliberate, careful choice: no peeking at the hour being traded.

**Goal.** Find a rule $a_t = \pi(\text{information}_t, s_t)$ that makes the total $\sum_t r_t$ as large as possible, on years the rule was not built on.

## 2. The ceiling: perfect foresight

If all prices were known in advance, the best plan solves a linear program (LP). For a window of $T$ hours starting with charge $s_0$:

$$
\max_{c,\,d,\,s}\;\; \sum_{t=0}^{T-1} \big[\, p_t (d_t - c_t) - w\, d_t \,\big]
$$

$$
\text{subject to}\quad s_{t+1} = s_t + \eta_c c_t - d_t/\eta_d,\qquad 0 \le c_t, d_t \le P,\qquad 0 \le s_t \le E .
$$

No binary "charge or discharge, not both" variable is needed. Here is why. Suppose both $c_t > 0$ and $d_t > 0$. Lower $c_t$ by $\delta$ and $d_t$ by $\eta_c\eta_d\delta$. The stored energy does not change: $-\eta_c\delta + \eta_c\eta_d\delta/\eta_d = 0$. The profit changes by

$$
\delta\,\big[\, p_t(1 - \eta_c\eta_d) + w\,\eta_c\eta_d \,\big] \;\ge\; 0 ,
$$

so the plan is never worse without the double move. The LP therefore finds the true best plan. We solve it with HiGHS (`scipy.optimize.linprog`). No real strategy can beat it, so every rung is reported as a share of it.

## 3. The rungs

Each rung uses the same simulator. Only the choice of $a_t$ changes.

Notation: $z_t = \log(1 + p_t)$, a log scale that tames the spikes. $h(t)$ is the hour of day (0 to 23) and $\text{how}(t)$ the hour of week (0 to 167) on the Alberta clock.

### Rung 0. Do nothing

$a_t = 0$. Profit is 0. This is the floor.

### Rung 1. Fixed daily schedule

Take the average price of each hour of the day over the training years, $\mu_h = \frac{1}{N_h}\sum_{t:\,h(t)=h} p_t$. Let $C$ be the $k$ cheapest hours and $D$ the $k$ dearest.

$$
a_t = \begin{cases} -1 & h(t) \in C \\ +1 & h(t) \in D \\ 0 & \text{otherwise} \end{cases}
$$

$k \in \{1, 2, 3, 4\}$ is picked by training profit. It uses the clock only.

### Rung 2a. Price thresholds (fixed levels)

Look at last hour's price $p_{t-1}$:

$$
a_t = -\mathbf 1\{p_{t-1} \le \theta_L\} + \mathbf 1\{p_{t-1} \ge \theta_H\}.
$$

$\theta_L, \theta_H$ are quantiles $(q_L, q_H)$ of the training prices, chosen by a grid search on training profit ($q_L \in \{0.1,\dots,0.9\}$, $q_H \in \{0.5,\dots,0.99\}$, $q_L < q_H$; the same grid for every threshold rung). Prices live in different ranges in different years, so we expect a fixed level to age badly.

### Rung 2b. Price thresholds (moving levels)

Same rule, but the levels follow the last week ($W = 168$ hours):

$$
\theta_{L,t} = Q_{q_L}\big(p_{t-W},\dots,p_{t-1}\big), \qquad
\theta_{H,t} = Q_{q_H}\big(p_{t-W},\dots,p_{t-1}\big).
$$

Only the pair $(q_L, q_H)$ is tuned. The rule asks "is the price cheap or dear compared with this week?", so it carries over between price regimes.

### Rung 3. Linear forecast, then thresholds

Forecast $z_t$ with ridge regression:

$$
\hat z_t = b + w^\top x_t, \qquad
w = \big(X^\top X + \alpha I\big)^{-1} X^\top (y - \bar y),
$$

on standardized features $x_t$ built from hours $\le t-1$ only: $z_{t-1},\dots,z_{t-24}$, $z_{t-48}$, $z_{t-72}$, $z_{t-168}$, the mean of the last 168 values, three sine and cosine pairs of the hour of day, a weekend flag, and $\log$ demand at lags 1 and 24. Then compare the forecast with the recent range of forecasts:

$$
a_t = -\mathbf 1\{\hat z_t \le Q_{q_L}(\hat z_{t-W..t-1})\} + \mathbf 1\{\hat z_t \ge Q_{q_H}(\hat z_{t-W..t-1})\}.
$$

Why levels from forecasts and not from prices: a forecast is smoother than the price it predicts (it shrinks toward the mean), so it rarely reaches the top of the real price range. Levels taken from the forecasts' own recent range fix that. On the training years this choice raised the ridge rule from 29% to 36% of the ceiling, so it was kept.

### Rung 4. Kalman forecast, then thresholds

Model the log price as a weekly shape plus two hidden levels, one slow and one fast:

$$
z_t = s_{\text{how}(t)} + a_t + b_t + v_t, \qquad v_t \sim \mathcal N(0, R)
$$

$$
a_t = \phi_1 a_{t-1} + u_t,\; u_t \sim \mathcal N(0, q_1) \quad\text{(slow)}, \qquad
b_t = \phi_2 b_{t-1} + e_t,\; e_t \sim \mathcal N(0, q_2) \quad\text{(fast)}, \qquad \phi_2 < \phi_1 .
$$

$s_k$ is the training average of $z$ at hour-of-week $k$. Write the hidden state as $x_t = (a_t, b_t)^\top$, with $F = \mathrm{diag}(\phi_1, \phi_2)$, $Q = \mathrm{diag}(q_1, q_2)$, $H = (1\;\,1)$ and $r_t = z_t - s_{\text{how}(t)}$. The Kalman filter does two steps each hour:

$$
\text{predict:}\quad \hat x_{t|t-1} = F\,\hat x_{t-1|t-1}, \qquad P_{t|t-1} = F P_{t-1|t-1} F^\top + Q
$$

$$
\text{update:}\quad S = H P_{t|t-1} H^\top + R, \quad K = P_{t|t-1} H^\top / S, \quad
\hat x_{t|t} = \hat x_{t|t-1} + K\,(r_t - H\hat x_{t|t-1}), \quad P_{t|t} = (I - K H)\,P_{t|t-1}.
$$

Because $F, Q, H, R$ do not change with time, $P$ settles to a fixed value. It solves the discrete Riccati equation $P = F P F^\top - F P H^\top (H P H^\top + R)^{-1} H P F^\top + Q$. We use that steady-state gain, which turns the filter into a fixed linear filter that runs in one vectorised pass. A test checks it against the step-by-step loop (`tests/test_kalman.py`).

The parameters $(\phi_1, \phi_2, q_1, q_2, R)$ maximize the Gaussian likelihood of the one-step errors on the training years. The forecast for hour $t+k$, using data up to $t-1$ (so $m = k+1$ steps ahead), is

$$
\hat z_{t+k} = s_{\text{how}(t+k)} + \phi_1^{m}\,\hat a_{t-1} + \phi_2^{m}\,\hat b_{t-1}
$$

$$
\sigma^2_{t+k} = \big(\phi_1^{m}, \phi_2^{m}\big)\, P_{t-1|t-1}\, \big(\phi_1^{m}, \phi_2^{m}\big)^\top
+ q_1\frac{1-\phi_1^{2m}}{1-\phi_1^2} + q_2\frac{1-\phi_2^{2m}}{1-\phi_2^2} + R .
$$

The slow level carries information many hours ahead; the fast part fades within a few hours. A first version with one hidden level fitted $R \to 0$, which made it the same as a plain AR(1) around the weekly shape. That is why the model has two levels.

Decisions use the same threshold rule as Rung 3, so the two rungs differ only in the forecaster.

### Rung 5. Kalman forecast plus LP (model predictive control)

Thresholds look at one hour. A battery should plan: charge now because a dearer hour is coming. Each hour we

1. forecast $H = 48$ hours ahead with the Kalman model,
2. turn each forecast into an expected price. If $z \sim \mathcal N(\hat z, \sigma^2)$ then $\mathbb E[e^{z}] = e^{\hat z + \sigma^2/2}$, so $\hat p = e^{\hat z + \sigma^2/2} - 1$,
3. solve the Section 2 LP on $\hat p_t,\dots,\hat p_{t+H-1}$ from the current charge $s_t$,
4. do only the first hour of the plan, then repeat.

Known weakness: the plan ends at the end of 48 hours with nothing left to sell, so it may dump charge a little early near the horizon edge. The long horizon keeps this effect small for hour 0.

### Rung 6. Kalman filter whose daily shape keeps learning

**Why.** In R4 and R5 the daily shape $s_{\text{how}}$ is fixed at its 2010 to 2020 average. When the evening peak moved later in 2024, the forecast kept expecting the old peak, and R5 sold too early. The fix is to make the daily shape itself part of the hidden state, so the filter can update it hour by hour.

**Model.** Keep the slow and fast levels $a_t, b_t$ of Rung 4 and add $2K$ shape coefficients ($K = 3$ daily harmonics, periods 24, 12 and 8 hours):

$$
z_t = s_{\text{how}(t)} + a_t + b_t + \sum_{k=1}^{K} \Big[\alpha_{k,t}\cos\tfrac{2\pi k\,h(t)}{24} + \beta_{k,t}\sin\tfrac{2\pi k\,h(t)}{24}\Big] + v_t ,
$$

$$
\alpha_{k,t} = \alpha_{k,t-1} + \omega^{\alpha}_{k,t}, \qquad \beta_{k,t} = \beta_{k,t-1} + \omega^{\beta}_{k,t}, \qquad \omega \sim \mathcal N(0, q_s).
$$

The harmonic terms are a correction to the training shape $s$. They start at 0, and they can wander because they are random walks. $q_s$ sets how fast the shape may change: $q_s = 0$ gives back Rung 4 exactly.

**In matrix form.** The state is $x_t = (a_t, b_t, \alpha_{1,t}, \beta_{1,t}, \dots, \alpha_{K,t}, \beta_{K,t})^\top$ (8 numbers), with

$$
F = \mathrm{diag}(\phi_1, \phi_2, 1, \dots, 1), \qquad Q = \mathrm{diag}(q_1, q_2, q_s, \dots, q_s),
$$

$$
H_t = \big(1,\; 1,\; \cos\tfrac{2\pi h(t)}{24},\; \sin\tfrac{2\pi h(t)}{24},\; \dots,\; \cos\tfrac{2\pi K h(t)}{24},\; \sin\tfrac{2\pi K h(t)}{24}\big).
$$

The predict and update steps are the same as in Rung 4. The new part is that $H_t$ changes with the hour of day.

**One gain per hour of day.** $H_t$ repeats every 24 hours and $F, Q, R$ never change. So the covariance $P_t$ does not settle to one fixed matrix; it settles to a cycle of 24 matrices, one for each hour of day. Here is why that holds. The recursion $P \mapsto$ (predict, update with $H_h$) is applied with $h = 0, 1, \dots, 23, 0, 1, \dots$. The map over one whole day is one fixed map, and it is a contraction for an observable, stabilizable system, so it has a unique fixed point $P_0^\ast$. Then $P_1^\ast, \dots, P_{23}^\ast$ follow from it one hour at a time. We find the cycle by running the recursion for whole days until the 24 gains stop changing (`AdaptiveShapeKalman._periodic_gains`), then filter the data with gain $K_{h(t)}$. A test checks this against the full filter that updates $P$ every hour (`tests/test_kalman.py`).

**Parameters.** $(\phi_1, \phi_2, q_1, q_2, R, q_s)$ maximize the Gaussian likelihood of the one-step errors on the training years, as in Rung 4.

**Forecast.** From $\hat x_{t-1|t-1}$, for hour $t+k$ ($m = k+1$ steps ahead), with $c_{t+k}$ the harmonic part of $H_{t+k}$:

$$
\hat z_{t+k} = s_{\text{how}(t+k)} + \phi_1^m \hat a_{t-1} + \phi_2^m \hat b_{t-1} + c_{t+k}^\top (\hat\alpha, \hat\beta)_{t-1},
$$

$$
\sigma^2_{t+k} = g^\top P^\ast_{h(t-1)}\, g + q_1\frac{1-\phi_1^{2m}}{1-\phi_1^2} + q_2\frac{1-\phi_2^{2m}}{1-\phi_2^2} + m\,K\,q_s + R, \qquad g = (\phi_1^m, \phi_2^m, c_{t+k}).
$$

The term $m K q_s$ comes from the random walks: each of the $2K$ coefficients gains $m q_s$ of variance in $m$ hours, and $\cos^2 + \sin^2 = 1$ for each harmonic.

**Two rungs from one forecaster.** R6a uses the threshold rule of Rung 3 on $\hat z_t$. R6b uses the 48-hour LP plan of Rung 5. Each differs from R4 or R5 only in the forecaster, so any gap is the effect of the learning shape.

## 4. How rungs are scored

- An **episode** is one calendar year (Alberta clock). The battery starts empty each January.
- Rules, forecasters, thresholds and $k$ are chosen on **train** years (2010 to 2020) only. **Validation** (2021 to 2022) is the first check. **Test** (2023 to July 2025) is the final one.
- Score = total profit of the rung divided by total profit of the ceiling over the same years (a ratio of sums, not a mean of yearly ratios, so one weak year does not dominate).
- Also reported: profit in k$ per MW-year, and full cycles per year (energy sold divided by $E$).

## 5. What this ladder leaves out (on purpose, for now)

- **Energy only.** Alberta batteries also earn from operating reserves. We do not model that income.
- **Price taker.** A 1 MW battery does not move the price.
- **No peeking.** Rules see prices up to the previous hour. Real traders can also use the AESO hour-ahead forecast (it is in the data as `fc_1h`; a later rung can use it).
- **Constant wear cost** per MWh sold, not a ageing model.
- **Hour of week in forecasts** is counted on a continuous clock, so the two daylight saving switch days per year are off by one hour in the seasonal shape.
