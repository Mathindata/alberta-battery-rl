# PPO rungs: formulation

Same battery, observations, reward scaling and scoring as `02_dqn.md`. DQN learned a value for each action and acted greedily. PPO learns the **policy itself**, a probability distribution over actions, plus a value function that helps it learn.

## 1. Policy gradient from first principles

Write the policy as $\pi_\theta(a \mid o)$, a density over actions given the observation. The goal is the expected discounted reward

$$
J(\theta) = \mathbb E_{\tau \sim \pi_\theta}\Big[\sum_{t} \gamma^t \tilde r_t\Big],
$$

where $\tau$ is a whole trajectory. The difficulty: $\theta$ changes *which* trajectories happen, and the environment (prices, battery) is not differentiable in $\theta$. The log-derivative identity gets around this. For any density $p_\theta$,

$$
\nabla_\theta\, \mathbb E_{p_\theta}[f(x)] = \int f(x)\, \nabla_\theta p_\theta(x)\, dx = \int f(x)\, p_\theta(x)\, \nabla_\theta \log p_\theta(x)\, dx = \mathbb E_{p_\theta}\big[f(x)\, \nabla_\theta \log p_\theta(x)\big].
$$

The probability of a trajectory is a product of policy terms and environment terms, and only the policy terms depend on $\theta$, so $\nabla_\theta \log p_\theta(\tau) = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid o_t)$. Rewards earned before time $t$ cannot be caused by $a_t$, so they can be dropped, and subtracting any function of $o_t$ alone (a *baseline*) keeps the expectation unchanged, because $\mathbb E_{a \sim \pi}[\nabla_\theta \log \pi_\theta(a \mid o)] = \nabla_\theta \int \pi_\theta = \nabla_\theta 1 = 0$. With the value $V(o_t)$ as the baseline:

$$
\nabla_\theta J = \mathbb E\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid o_t)\, A_t\Big], \qquad A_t = \Big(\sum_{k \ge 0}\gamma^k \tilde r_{t+k}\Big) - V(o_t).
$$

$A_t$, the **advantage**, asks: was this action better or worse than what the policy usually gets from here? Positive: make it more likely. Negative: less likely. The baseline does not change the mean of the gradient but greatly reduces its variance.

## 2. GAE: a better advantage estimate

The full return in $A_t$ is unbiased but very noisy (a $1,000 spike 50 hours later swings it). The one-step error $\delta_t = \tilde r_t + \gamma V(o_{t+1}) - V(o_t)$ is far less noisy but biased if $V$ is wrong. Generalized advantage estimation mixes all horizons with weights $(1-\lambda)\lambda^{n-1}$ on the $n$-step estimates. The weighted sum telescopes into

$$
\hat A_t = \sum_{k \ge 0} (\gamma\lambda)^k \delta_{t+k}, \qquad \text{computed backwards as} \quad \hat A_t = \delta_t + \gamma\lambda\, \hat A_{t+1}.
$$

Why the telescoping holds: the $n$-step estimate is $\sum_{k<n}\gamma^k \tilde r_{t+k} + \gamma^n V(o_{t+n}) - V(o_t) = \sum_{k<n} \gamma^k \delta_{t+k}$, because each $\gamma^{k+1} V(o_{t+k+1})$ term from $\delta_{t+k}$ cancels the $-\gamma^{k+1}V(o_{t+k+1})$ term from $\delta_{t+k+1}$. Averaging over $n$ with weights $(1-\lambda)\lambda^{n-1}$, the term $\gamma^k\delta_{t+k}$ appears in every estimate with $n > k$, whose weights sum to $\lambda^k$. Here $\lambda = 0.95$: $\lambda = 1$ gives the full return (tested in `tests/test_ppo.py`), $\lambda = 0$ gives $\delta_t$. The value target is $\hat A_t + V(o_t)$. At the end of a 2-week rollout the last value $V(o_{T})$ stands in for the rest of the future (no terminal state, as in DQN).

## 3. Clipping: take a safe step

The gradient above is valid only for data from the *current* policy. To reuse one batch for several updates, weight each sample by the probability ratio $\rho_t(\theta) = \pi_\theta(a_t \mid o_t) / \pi_{\theta_{\text{old}}}(a_t \mid o_t)$, so that $\mathbb E_{\text{old}}[\rho_t \hat A_t]$ estimates the new policy's gain to first order. Pushed too far, the estimate is no longer trustworthy. PPO cuts the incentive off:

$$
L^{\text{clip}}(\theta) = \mathbb E_t\Big[\min\big(\rho_t \hat A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\, \hat A_t\big)\Big], \qquad \epsilon = 0.2 .
$$

When $\hat A_t > 0$ the objective stops growing once $\rho_t > 1.2$; when $\hat A_t < 0$, once $\rho_t < 0.8$. The min makes it a pessimistic bound: the clip never *adds* reward, it only removes the reason to move further. A test checks that the gradient is exactly zero past the clip.

The loss minimized per minibatch is

$$
-L^{\text{clip}} + c_v \cdot \tfrac12\big(V_\theta(o_t) - \hat R_t\big)^2 - c_e\, \mathcal H\big[\pi_\theta(\cdot \mid o_t)\big],
$$

with $c_v = 0.5$ and an entropy bonus $c_e = 0.01$ that keeps the policy from becoming certain too early. Advantages are standardized within each minibatch. Each rollout (32 batteries × 336 hours = 10,752 transitions) is used for 4 passes in minibatches of 512.

## 4. The two action heads

Policy and value share the transformer encoder and the charge path (FiLM and skip) from the DQN step; each has its own small output layer.

**Discrete (P1).** A softmax over the same 5 levels as DQN: $\pi(a_i \mid o) = e^{\ell_i} / \sum_j e^{\ell_j}$.

**Continuous Beta (P2, P3).** The network outputs $\alpha = 1 + \mathrm{softplus}(u_1)$ and $\beta = 1 + \mathrm{softplus}(u_2)$, and the action is $a = 2x - 1$ with

$$
x \sim \mathrm{Beta}(\alpha, \beta), \qquad p(x) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha, \beta)}, \quad x \in (0, 1).
$$

Why Beta and not a Gaussian: the real action lives in $[-1, 1]$. A Gaussian puts mass outside and must be clipped, and clipped samples all map to the edge while their log-density still says something else, which biases the gradient. The Beta lives exactly on the interval. Keeping $\alpha, \beta \ge 1$ makes the density single-peaked (no U-shape that piles mass on both edges). Mean $\alpha/(\alpha+\beta)$, used as the action when the policy is evaluated; variance $\alpha\beta/((\alpha+\beta)^2(\alpha+\beta+1))$, which shows how sure the policy is. The log-density and entropy used in training are checked against scipy in `tests/test_ppo.py`.

## 5. P4: an agent that keeps learning while it trades

DQN and the frozen PPO agents stop learning on 31 December 2020. The test years then change (the evening peak moved later). P4 starts from the best frozen PPO agent and keeps training while it trades, using only the past:

1. On 1 January 2021 and every 168 hours after that, at the present hour $t_{\text{now}}$:
2. **Learn.** Run 2 PPO rollouts of 16 simulated batteries × 168 hours, with learning rate $10^{-4}$. 8 batteries start at random times in the last 8 weeks, chosen so that each simulated week ends before $t_{\text{now}}$. These replay real recent prices. The other 8 start in 2010-2020, so older lessons are not overwritten (*catastrophic forgetting*).
3. **Trade.** Act with the deterministic policy for the next 168 real hours.

This is legitimate because the simulator is exact for a price-taking battery: given real past prices, simulated trades earn exactly what real trades would have earned. The agent's score is what it earned in real time. The settings (8 weeks, 2 rollouts, half recent) were fixed before any test year was run.

## 6. Results

Share of the perfect-foresight profit, mean of 2 seeds (from `results/ppo/summary.csv`). P4 has no training score: it starts in 2021.

| agent | train | validation | test |
|---|---|---|---|
| P1 PPO, 5 levels | 35.9% | 23.6% | 16.8% |
| P2 PPO, Beta | 34.5% | 22.6% | 15.0% |
| P3 PPO, Beta + R6 forecast | 41.3% | 27.9% | 19.9% |
| P4 PPO that keeps learning (starts from P3) | | 31.4% | 31.1% |
| best DQN (transformer + R6 forecast) | 46.1% | 37.7% | 34.1% |
| R2b moving price levels | 38.0% | 35.9% | 39.0% |
| R6b learning-shape Kalman + LP plan | 57.6% | 52.6% | 49.2% |

By year (2021-22 validation, 2023-25 test):

| year | P4 live | P3 frozen | best DQN | R2b | R6b |
|---|---|---|---|---|---|
| 2021 | 35.2% | 36.4% | 39.5% | 40.1% | 55.8% |
| 2022 | 29.0% | 22.6% | 36.6% | 33.3% | 50.5% |
| 2023 | 27.6% | 19.7% | 36.9% | 38.9% | 48.7% |
| 2024 | 37.7% | 22.9% | 31.7% | 40.5% | 51.3% |
| 2025 | 35.4% | 13.6% | 22.7% | 35.5% | 47.0% |

What this shows:

1. **Frozen PPO is weaker than frozen DQN here.** With the same encoder, the same inputs and a similar number of steps, PPO reaches 15 to 20% on test against 34.1% for the best DQN. One reason is clear from the curves: in 5 of 6 runs the best validation score came at the very last check, and in the sixth at the one before. PPO had not finished learning at 1 million steps. PPO uses each sample for 4 passes and then throws it away, while DQN replays each sample many times, so PPO needs more steps for the same data.
2. **The Beta head is timid.** In the March 2023 test week the mean action of P3 never went past 0.67 of full power (it passed 0.65 in 0.6% of hours), and the 10-90% band of the policy was about 0.86 wide (median). A likely cause, from the parametrization itself: with $\beta \ge 1$ the mean of $x$ is at most $\alpha/(\alpha+1)$, so an action of $2x-1 = 0.9$ (that is $x = 0.95$) needs $\alpha \ge 19$. The entropy bonus pushes against such a sharp density. A battery earns most by going all in at the peak, so a policy that stays near the middle leaves money on the table. Not tested here; a fix would be to act with the mode, or to let $\beta$ go below 1.
3. **Learning live is what helps.** Starting from the same P3 network, weekly updates on the last 8 weeks lifted test from 19.9% to 31.1%. The frozen agent decays year after year (36% in 2021, 14% in 2025). The live one does not, and from 2024 it beats the best DQN (37.7% against 31.7% in 2024, 35.4% against 22.7% in 2025) and in 2025 ties R2b (35.4% against 35.5%).
4. **It learned the moved peak.** Averaged over the days of the month, the policy at the end of 2020 sells from about 4 to 11 p.m. and buys in the early morning. By July 2025 it sells from about 7 p.m. to midnight and also buys at midday, when solar power makes prices low. Both seeds moved this way.
5. **Planning with a model is still far ahead.** R6b, which learns the daily shape with a Kalman filter and plans 48 hours with an exact battery model, earns 49.2% on test. The PPO agents must learn the battery's physics and the price pattern from reward alone.

## 7. Round 2: longer training, a bolder action, 5 seeds

Two changes from round 1, run overnight on a laptop CPU (`scripts/run_round2.py`; 5 runs side by side, about 2 h 54 min each for P3 and 55 min for P4):

1. **Act with the mode, not the mean.** For $x \sim \mathrm{Beta}(\alpha, \beta)$ with $\alpha, \beta > 1$, the density's peak is at
$$
x^\ast = \frac{\alpha - 1}{\alpha + \beta - 2}.
$$
Why this helps: the mean $\alpha/(\alpha+\beta)$ is pulled toward the middle by the whole spread of the density, while the mode only asks where the density is highest. Example: $\alpha = 5, \beta = 1.2$ gives mean $0.81$ (action $0.61$) but mode $0.95$ (action $0.90$). Training is unchanged; only the action used when the policy is evaluated (and the checkpoint chosen on validation) changes. Scored again with the mode, the two round-1 P3 agents rose on test from 22.6% to 25.0% and from 17.2% to 17.9%, with no retraining.
2. **3 million steps instead of 1 million, and 5 seeds instead of 2.**

Results (share of the perfect-foresight profit; `results/ppo/round2_summary.csv`):

| seed | P3 frozen, val | P3 frozen, test | P4 live, val | P4 live, test |
|---|---|---|---|---|
| 0 | 37.1% | 25.7% | 38.6% | 32.5% |
| 1 | 25.7% | 21.5% | 33.2% | 39.4% |
| 2 | 39.6% | 35.0% | 44.0% | 38.2% |
| 3 | 30.4% | 28.4% | 37.6% | 38.0% |
| 4 | 30.4% | 18.5% | 30.3% | 36.3% |
| **mean** | **32.6%** | **25.8%** | **36.7%** | **36.9%** |

By year, mean of 5 seeds (2021-22 validation, 2023-25 test):

| year | P4 live | P3 frozen | R2b | R6b |
|---|---|---|---|---|
| 2021 | 36.3% | 36.9% | 40.1% | 55.8% |
| 2022 | 37.1% | 29.9% | 33.3% | 50.5% |
| 2023 | 37.9% | 26.7% | 38.9% | 48.7% |
| 2024 | 35.5% | 27.1% | 40.5% | 51.3% |
| 2025 | 34.0% | 17.3% | 35.5% | 47.0% |

What this shows:

1. **The frozen agent improved, but still decays.** P3's test mean rose from 19.9% (round 1) to 25.8%, yet its yearly score falls from 36.9% in 2021 to 17.3% in 2025. Training longer does not fix a market that changes after training ends.
2. **Learning live lifts every seed.** Each of the 5 seeds earned more live than frozen, by 3 to 18 points on test, and the mean rose from 25.8% to 36.9%. The spread between seeds also shrank (standard deviation 6.4 points frozen, 2.7 live): a seed that starts badly gets fixed by the weekly updates.
3. **PPO now beats the best DQN, and nearly matches R2b.** The live learner's 36.9% is above the best DQN (34.1%, frozen, 2 seeds) and 2.1 points below R2b (39.0%). One seed (39.4%) is above R2b; it beats R2b in 2022 and is within a point in 2023, but trails it in 2024 and 2025.
4. **R6b, which plans with an exact battery model, is still well ahead (49.2%).**
