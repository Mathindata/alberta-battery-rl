# DQN rungs: formulation

Same battery, same prices, same scoring as `01_formulation.md`. What changes: no price model. The agent learns the value of each action straight from experience.

## 1. From the battery problem to a Q-function

**Actions.** Five levels, $\mathcal A = \{-1, -\tfrac12, 0, \tfrac12, 1\}$ (full charge, half charge, idle, half sell, full sell), carried out by the same physics as before.

**Observation** at decision hour $t$ (data up to $t-1$ only):

$$
o_t = \big(\, x_t,\; u_t,\; \sigma_t \,\big), \qquad
x_{t,i} = \mathrm{clip}\!\left(\frac{z_{t-169+i} - m_t}{\rho_t},\,-10,\,10\right),\; i = 1..168,
$$

with $z = \log(1+p)$, $m_t$ the median and $\rho_t$ the inter-quartile range of $z_{t-168},\dots,z_{t-1}$. Centring and scaling by the last week means the network sees *shape*, not level: a week of $30 prices and a week of $300 prices with the same pattern look alike. $u_t$ holds the hour-of-day waves (24 h and 12 h), a weekday wave, and in one variant the R6 48-hour forecast on the same scale. $\sigma_t = s_t/E$ is the charge.

**Reward used for learning.** $\tilde r_t = r_t / k_t$, where $k_t$ is the 90th minus the 10th percentile of last week's prices (at least $10). Without this, 2022's rewards would be ten times 2016's and would dominate every gradient. Scoring always uses true dollars.

**Q-function.** For a policy $\pi$, $Q^\pi(o, a) = \mathbb E\big[\sum_{k \ge 0} \gamma^k \tilde r_{t+k} \mid o_t = o, a_t = a\big]$, with $\gamma = 0.99$ (an effective horizon of about $1/(1-\gamma) = 100$ hours). The best Q satisfies the Bellman equation

$$
Q^\ast(o_t, a_t) = \mathbb E\big[\tilde r_t + \gamma \max_{a'} Q^\ast(o_{t+1}, a')\big],
$$

and the greedy policy $\pi(o) = \arg\max_a Q^\ast(o, a)$ is optimal. DQN fits a network $Q_\theta$ to this equation.

**Why bootstrap at the episode end.** Training episodes are 2-week slices, but the battery has no natural end. Cutting the return at the slice's end would teach the agent that charge left at the end is worth nothing, so it would dump charge in the last hours. We therefore always bootstrap from the last state. In the code, a transition never carries a "done" flag.

## 2. The DQN core and its variants

**Replay and target network.** Transitions go into a buffer of 300k. Each update samples a batch $B$ of 128 and minimizes

$$
L(\theta) = \frac{1}{|B|}\sum_{j \in B} \ell_\kappa\big(y_j - Q_\theta(o_j, a_j)\big), \qquad
\ell_\kappa(u) = \begin{cases} \tfrac12 u^2 & |u| \le 1 \\ |u| - \tfrac12 & \text{otherwise}\end{cases}
$$

(the Huber loss: squared for small errors, linear for large ones, so a single $1,000 spike cannot blow up the gradient). The target $y_j$ uses a slow copy $\theta^-$, updated as $\theta^- \leftarrow (1-\tau)\theta^- + \tau\theta$ with $\tau = 0.005$. The target therefore moves slowly, which keeps the fit from chasing itself.

**Vanilla target:** $y = \tilde r_t + \gamma \max_{a'} Q_{\theta^-}(o_{t+1}, a')$.

**Double DQN.** The max of noisy estimates is biased upward: $\mathbb E[\max_a \hat Q_a] \ge \max_a \mathbb E[\hat Q_a]$ (Jensen, since max is convex). Double DQN picks the action with the online network and scores it with the target network:

$$
y = \tilde r_t + \gamma\, Q_{\theta^-}\!\big(o_{t+1}, \arg\max_{a'} Q_\theta(o_{t+1}, a')\big).
$$

Two networks with different errors are unlikely to over-rate the same action, so the bias shrinks.

**n-step returns.** Sum $n$ real rewards before bootstrapping:

$$
y = \sum_{i=0}^{n-1} \gamma^i \tilde r_{t+i} + \gamma^n\, Q_{\theta^-}(o_{t+n}, a^\ast).
$$

The reward for charging at 3 a.m. arrives only when the battery sells at 6 p.m., 15 hours later. With $n = 1$ that credit must pass back through 15 bootstrapped steps, each adding error. With $n = 12$ it mostly arrives in one step. The price is a little bias, because the $n$ rewards came from an older, more random policy.

**Dueling head.** Split $Q$ into a state value and action advantages:

$$
Q(o, a) = V(o) + A(o, a) - \frac{1}{|\mathcal A|}\sum_{a'} A(o, a').
$$

The mean is subtracted so that $V$ and $A$ are identifiable. Many hours are "nothing worth doing" hours where all five actions are worth nearly the same. There the network only has to learn $V$, and every transition updates it, whichever action was taken.

**Quantile critic (QR-DQN).** Instead of the mean return, learn $N = 32$ quantiles $\theta_1(o,a), \dots, \theta_N(o,a)$ of its distribution, at levels $\tau_i = (i - \tfrac12)/N$. With target samples $y_j = \tilde r + \gamma^n \theta_j(o', a^\ast)$, the loss is

$$
L = \sum_{i=1}^{N} \frac{1}{N} \sum_{j=1}^{N} \big|\tau_i - \mathbf 1\{y_j - \theta_i < 0\}\big|\; \ell_\kappa(y_j - \theta_i).
$$

Here is why this learns quantiles. Without the Huber smoothing, the expected loss in $\theta_i$ is $\mathbb E[\,|\tau_i - \mathbf 1\{Y < \theta_i\}|\,|Y - \theta_i|\,]$. Its derivative is $P(Y < \theta_i) - \tau_i$, which is zero exactly when $\theta_i$ is the $\tau_i$-quantile of $Y$. Actions are chosen by the mean, $\frac1N\sum_i \theta_i$. One caveat: with the Huber width $\kappa = 1$, errors smaller than 1 are penalized quadratically, which pulls the estimates toward an expectile (a squared-error version of a quantile). When returns spread over about 1 unit, the learned $\theta_i$ bunch toward the middle; with a spread of 10 or more they match the quantiles within about 5% (checked in `tests/test_dqn.py`). Returns here are very skewed (rare $1,000 hours), so a mean learned through quantiles can be steadier than one learned through squared error.

**Exploration.** $\varepsilon$-greedy: with probability $\varepsilon$ take a random action. $\varepsilon$ falls linearly from 1 to 0.05 over the first 40% of updates.

## 3. Encoders: how the network represents the week

Every encoder maps $(x_t, u_t)$ to a latent vector $h_t \in \mathbb R^{128}$. They differ in what they assume about the 168 numbers.

**E1 plain MLP.** $h = W_3\,\mathrm{ReLU}(W_2\,\mathrm{ReLU}(W_1 [x; u]))$. It assumes nothing: hour 5 and hour 6 are as unrelated as hour 5 and hour 150.

**E2 residual MLP (identity skips).** After an input layer, 3 blocks of

$$
g_{\ell+1} = g_\ell + W_{\ell,2}\, \mathrm{ReLU}\big(W_{\ell,1}\, \mathrm{LN}(g_\ell)\big),
$$

where LN is layer normalization (each vector rescaled to mean 0 and variance 1, then a learned scale and shift). The skip $g_\ell$ is the key: each block only has to learn a *correction*, and the gradient reaches early layers through the identity path, $\partial g_{\ell+1}/\partial g_\ell = I + (\dots)$, so it cannot vanish.

**E3 dense MLP.** Block $\ell$ sees the input and every earlier block's output: $g_\ell = f_\ell([g_0; g_1; \dots; g_{\ell-1}])$, and the output layer sees them all. Early simple features (such as "price now vs median") stay available to the end instead of being overwritten.

**E4 dilated temporal convolution (TCN).** Treat the week as a 1-D signal. A stem convolution with stride 3 turns 168 hours into 56 three-hour steps with 24 channels. Then 5 residual blocks, each a causal convolution of width 3 with dilation $\delta \in \{1, 2, 4, 8, 16\}$:

$$
g^{(\ell+1)}_\tau = g^{(\ell)}_\tau + W^{\text{mix}}\,\mathrm{ReLU}\Big(\sum_{j=0}^{2} K_j\, g^{(\ell)}_{\tau - j\delta_\ell}\Big).
$$

The same filters slide along time (weight sharing: a "dip then spike" pattern is recognized wherever it happens). Doubling the dilation doubles the reach at each layer, so the receptive field is $1 + 2(1+2+4+8+16) = 63$ steps, or 189 hours, covering the whole week. The output joins the newest step's features, the average over the week, and the last 24 raw hours (a skip straight past the convolutions).

**E5 GRU (recurrent).** Read the week in 28 steps of 6 hours each, updating a 64-number memory:

$$
r_k = \mathrm{sig}(W_r [x_k; g_{k-1}]), \quad c_k = \mathrm{sig}(W_c [x_k; g_{k-1}]), \quad
\tilde g_k = \tanh(W [x_k; r_k \odot g_{k-1}]), \quad g_k = (1 - c_k) \odot g_{k-1} + c_k \odot \tilde g_k .
$$

The gates choose what to keep and what to overwrite. The final memory, the last 24 raw hours (skip) and $u$ form $h$.

**E6 transformer.** Cut the week into 14 patches of 12 hours, embed each, add a learned position vector, prepend a summary token, and apply 2 layers of self-attention:

$$
\mathrm{Attn}(X) = \mathrm{softmax}\!\Big(\frac{(XW_Q)(XW_K)^\top}{\sqrt{d_k}}\Big) XW_V ,
$$

each layer with pre-LayerNorm and residual skips. Every patch can look at every other patch in one step: "this afternoon looks like the afternoon 6 days ago" is one attention weight. The summary token's output, plus a linear skip from the last 24 raw hours, gives $h$.

## 4. The Q head: where the charge comes in

The charge changes which action is best more than anything else (an empty battery cannot sell), but it is one number next to 168. Two paths give it weight:

**FiLM (feature-wise linear modulation).** A small network maps $f = (\sigma, (\sigma - \tfrac12)^2)$ to a scale $\gamma(f)$ and a shift $\beta(f)$, one pair per latent feature:

$$
h' = h \odot \big(1 + \gamma(f)\big) + \beta(f).
$$

So the charge can switch latent features on or off. For example, "a spike is coming" can matter a lot when full and not at all when empty.

**Skip to the output.** The last layer sees $f$ again: $[\mathrm{ReLU}(W h'); f]$, so a simple rule such as "never sell when empty" does not need to pass through the whole network.

## 5. Training and selection

- 32 batteries step in parallel through random 2-week slices of 2010 to 2020, each starting at a random charge.
- Two gradient updates per step of the 32 batteries (one update per 16 new transitions); learning starts after 5,000 random transitions.
- Every 3,000 updates the greedy policy runs over the full calendar years 2010 to 2022, scored as in the ladder. The checkpoint kept is the one with the best **validation** (2021-22) share of the ceiling. Test years are run only once, on the kept checkpoint.
- Same number of updates for every encoder, so the comparison is fair in learning steps, not in seconds.

## 6. What happened (2 seeds per row, 40,000 updates, checkpoint chosen on validation)

Share of the perfect-foresight profit, mean of 2 seeds:

| agent | train | validation | test |
|---|---|---|---|
| E1 plain MLP | 35.0% | 20.9% | 12.3% |
| E2 residual MLP | 31.5% | 24.7% | 17.6% |
| E3 dense MLP | 34.2% | 22.9% | 11.8% |
| E4 dilated conv (TCN) | 40.5% | 31.4% | 24.7% |
| E5 GRU | 37.0% | 26.3% | 19.2% |
| E6 transformer | 42.3% | 34.4% | 27.2% |
| E6, vanilla DQN | 37.7% | 31.6% | 21.8% |
| E6, + double | 38.2% | 29.9% | 18.6% |
| E6, + dueling | 39.2% | 31.9% | 20.7% |
| E6, + 12-step (= E6 above) | 42.3% | 34.4% | 27.2% |
| E6, + quantile critic | 47.2% | 36.7% | 25.7% |
| E6, + R6 forecast as input | 46.1% | 37.7% | **34.1%** |
| R2b moving price levels (rule) | 38.0% | 35.9% | 39.0% |
| R6b learning-shape Kalman + LP plan | 57.6% | 52.6% | 49.2% |

Reading it:

- **How the week is read matters more than depth or skips.** Every encoder that treats the week as a sequence (TCN, GRU, transformer) beat every flat MLP on validation, and residual or dense skips helped the MLPs only a little. Linear probes show why: the sequence encoders keep the next-hour price (R² 0.66 to 0.72 on test, against 0.73 from the raw input) and the hour of day (0.61 to 0.84) in their hidden vector; the MLPs keep much less of both (0.46 to 0.51 and 0.10 to 0.25).
- **Among the DQN parts, multi-step returns and the quantile critic helped on validation; double and dueling did not, here.** With 2 seeds, differences under about 5 points are within the seed spread, so only the larger gaps are worth reading.
- **Nothing model-free beat the simple rule on test.** The best price-history-only agent (transformer + quantile critic) fell from 36.7% on validation to 25.7% on test. Training years never show the 2024-25 evening peak, and the agent has no way to update itself after training. R2b re-reads last week every hour, and R6b updates its daily shape every hour, so both adapt by construction.
- **Giving DQN the R6 forecast helped most on test (34.1%)**, but it still trails the R6 plan that the forecast came from (49.2%). The plan uses the forecast through an exact model of the battery; DQN has to learn that model from noisy rewards.
- **What the agent learned is sensible:** buy at night and around midday, sell around 6 to 9 p.m., more strongly when the charge is in the middle of its range (see `figures/dqn_inside.png`).
