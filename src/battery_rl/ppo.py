"""PPO with a shared encoder and either a categorical (5 levels) or a Beta (continuous) action head.

Rollouts: N batteries step through random 2-week slices in parallel. Advantages by GAE, bootstrapping
from the value of the last state (episodes are cut, not ended). Same observations and reward scaling as DQN.
"""
import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Categorical

from .encoders import ENCODERS
from .env import BatteryParams
from .vec_env import LEVELS, VecBattery, step_batch


@dataclass
class PPOConfig:
    encoder: str = "E6_transformer"
    action: str = "beta"            # "beta" (continuous) or "discrete" (5 levels)
    use_forecast: bool = False
    act: str = "mean"               # Beta head only: act with the "mean" or the "mode" when evaluated
    gamma: float = 0.99
    lam: float = 0.95               # GAE
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    lr: float = 3e-4
    n_envs: int = 32
    horizon: int = 336              # hours per rollout (one 2-week episode per battery)
    epochs: int = 4
    minibatch: int = 512
    total_steps: int = 1_000_000
    eval_every: int = 6             # rollouts between evaluations
    grad_clip: float = 0.5
    seed: int = 0


class ActorCritic(nn.Module):
    def __init__(self, encoder, H, A, action="beta", d=128, width=128, act="mean"):
        super().__init__()
        self.action, self.act = action, act
        self.enc = ENCODERS[encoder](H, A, d=d)
        self.film = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 2 * d))   # charge -> scale, shift
        self.pi_body = nn.Sequential(nn.Linear(d, width), nn.ReLU())
        self.v_body = nn.Sequential(nn.Linear(d, width), nn.ReLU())
        self.pi_out = nn.Linear(width + 2, len(LEVELS) if action == "discrete" else 2)  # skip: charge features again
        self.v_out = nn.Linear(width + 2, 1)

    def forward(self, hist, aux, soc, return_latent=False):
        h = self.enc(hist, aux)
        sf = torch.cat([soc, (soc - 0.5) ** 2], 1)
        g, b = self.film(sf).chunk(2, 1)
        hf = h * (1 + g) + b
        logits = self.pi_out(torch.cat([self.pi_body(hf), sf], 1))
        v = self.v_out(torch.cat([self.v_body(hf), sf], 1))[:, 0]
        if self.action == "discrete":
            dist = Categorical(logits=logits)
        else:
            ab = 1.0 + F.softplus(logits)                       # alpha, beta >= 1: a single-peaked Beta
            dist = Beta(ab[:, 0], ab[:, 1])
        return (dist, v, h) if return_latent else (dist, v)

    def to_level(self, a):
        """Distribution sample -> action in [-1, 1]."""
        return LEVELS[a] if self.action == "discrete" else 2.0 * a - 1.0

    def deterministic(self, dist):
        """Action used when the policy is evaluated: most likely level; for the Beta, its mean or its mode.
        Mode of Beta(a, b) with a, b > 1: (a - 1) / (a + b - 2). It reaches the edges far more easily than the mean."""
        if self.action == "discrete":
            return dist.probs.argmax(1).numpy()
        if self.act == "mode":
            a, b = dist.concentration1, dist.concentration0
            return ((a - 1) / (a + b - 2).clamp_min(1e-6)).numpy()
        return dist.mean.numpy()


def gae(rewards, values, last_value, gamma, lam):
    """rewards, values: (T, N); last_value: (N,) value of the state after the last step.
    delta_t = r_t + gamma V_{t+1} - V_t ;  A_t = delta_t + gamma lam A_{t+1}  (no terminal states)."""
    T = len(rewards)
    adv = np.zeros_like(rewards)
    nxt_v, nxt_a = last_value, 0.0
    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * nxt_v - values[t]
        nxt_a = delta + gamma * lam * nxt_a
        adv[t] = nxt_a
        nxt_v = values[t]
    return adv, adv + values


def ppo_loss(dist, actions, old_logp, adv, returns, values, clip, vf_coef, ent_coef):
    logp = dist.log_prob(actions)
    ratio = torch.exp(logp - old_logp)
    pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv).mean()
    vl = 0.5 * ((values - returns) ** 2).mean()
    ent = dist.entropy().mean()
    return pg + vf_coef * vl - ent_coef * ent, {"pg": float(pg.detach()), "vf": float(vl.detach()), "ent": float(ent.detach()),
                                                "clipfrac": float(((ratio - 1).abs() > clip).float().mean())}


class PPOAgent:
    def __init__(self, cfg, ob, p=BatteryParams()):
        self.cfg, self.ob, self.p = cfg, ob, p
        torch.manual_seed(cfg.seed)
        self.net = ActorCritic(cfg.encoder, ob.H, ob.aux_dim, cfg.action, act=getattr(cfg, "act", "mean"))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)

    def _obs(self, t, soc):
        h, a, s = self.ob.obs(t, soc, self.p.e_max)
        return torch.from_numpy(h), torch.from_numpy(a), torch.from_numpy(s)

    @torch.no_grad()
    def act_det(self, t, soc):
        dist, _ = self.net(*self._obs(t, soc))
        return self.net.to_level(self.net.deterministic(dist))

    @torch.no_grad()
    def rollout(self, price, starts, soc0, horizon, rng):
        cfg = self.cfg; N = len(starts)
        env = VecBattery(price, N, self.p); env.reset(starts, soc0)
        T_, S_, A_, LP_, V_, R_ = [], [], [], [], [], []
        for _ in range(horizon):
            t, soc = env.t.copy(), env.soc.copy()
            dist, v = self.net(*self._obs(t, soc))
            a = dist.sample()
            if cfg.action == "beta":
                a = a.clamp(1e-5, 1 - 1e-5)
            lp = dist.log_prob(a)
            r, _ = _step_levels(env, self.net.to_level(a.numpy()))
            T_.append(t); S_.append(soc.astype(np.float32)); A_.append(a.numpy()); LP_.append(lp.numpy())
            V_.append(v.numpy()); R_.append((r / self.ob.k[t]).astype(np.float32))
        _, last_v = self.net(*self._obs(env.t, env.soc))
        adv, ret = gae(np.array(R_), np.array(V_), last_v.numpy(), cfg.gamma, cfg.lam)
        return {"t": np.array(T_).ravel(), "soc": np.array(S_).ravel(), "a": np.array(A_).reshape(horizon * N, *np.array(A_).shape[2:]),
                "logp": np.array(LP_).ravel(), "adv": adv.ravel().astype(np.float32), "ret": ret.ravel().astype(np.float32),
                "reward": float(np.array(R_).mean())}

    def update(self, ro, rng, epochs=None, minibatch=None):
        cfg = self.cfg; n = len(ro["t"]); stats = []
        for _ in range(epochs or cfg.epochs):
            perm = rng.permutation(n)
            for i in range(0, n, minibatch or cfg.minibatch):
                j = perm[i:i + (minibatch or cfg.minibatch)]
                dist, v = self.net(*self._obs(ro["t"][j], ro["soc"][j]))
                adv = torch.from_numpy(ro["adv"][j]); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                a = torch.from_numpy(ro["a"][j])
                if cfg.action == "discrete":
                    a = a.long()
                loss, st = ppo_loss(dist, a, torch.from_numpy(ro["logp"][j]), adv, torch.from_numpy(ro["ret"][j]), v,
                                    cfg.clip, cfg.vf_coef, cfg.ent_coef)
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip); self.opt.step()
                stats.append(st)
        return {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}


def _step_levels(env, levels):
    """VecBattery.step takes level indices; PPO acts with continuous levels, so step the physics directly."""
    env.soc, c, d, r = step_batch(env.soc, np.asarray(levels, dtype=float), env.price[env.t], env.p)
    env.t = env.t + 1
    return r, d


@torch.no_grad()
def run_policy_years(act_fn, price, year_index, years, p=BatteryParams(), return_actions=False):
    """Deterministic policy over whole calendar years, all years in parallel (each battery starts empty)."""
    starts = np.array([year_index[y][0] for y in years]); lens = np.array([len(year_index[y]) for y in years])
    soc = np.zeros(len(years)); prof = np.zeros(len(years)); sold = np.zeros(len(years))
    acts = [np.zeros(n) for n in lens]
    for k in range(lens.max()):
        live = np.where(k < lens)[0]
        t = starts[live] + k
        lv = act_fn(t, soc[live])
        soc[live], c, d, r = step_batch(soc[live], lv, price[t], p)
        prof[live] += r; sold[live] += d
        for j, i in enumerate(live):
            acts[i][k] = lv[j]
    out = {"profit": dict(zip(map(int, years), prof)), "sold": dict(zip(map(int, years), sold))}
    if return_actions:
        out["actions"] = dict(zip(map(int, years), acts))
    return out


def train(cfg, ob, price, train_range, year_index, ceiling, eval_years, val_years, log=print):
    rng = np.random.default_rng(cfg.seed)
    agent = PPOAgent(cfg, ob)
    lo, hi = train_range
    n_rollouts = cfg.total_steps // (cfg.n_envs * cfg.horizon)
    curve, best, best_state, snapshots, t0 = [], -np.inf, None, [], time.time()
    for k in range(1, n_rollouts + 1):
        ro = agent.rollout(price, rng.integers(lo, hi - cfg.horizon, cfg.n_envs),
                           rng.uniform(0, agent.p.e_max, cfg.n_envs), cfg.horizon, rng)
        st = agent.update(ro, rng)
        if k % cfg.eval_every == 0 or k == n_rollouts:
            res = run_policy_years(agent.act_det, price, year_index, eval_years, agent.p)
            row = {"rollout": k, "steps": k * cfg.n_envs * cfg.horizon, "minutes": (time.time() - t0) / 60,
                   "mean_scaled_reward": ro["reward"], **st}
            for name, ys in (("train", [y for y in eval_years if y not in val_years]), ("val", val_years)):
                row[name] = 100 * sum(res["profit"][y] for y in ys) / sum(ceiling[y] for y in ys)
            curve.append(row)
            snapshots.append({kk: v.detach().clone() for kk, v in agent.net.state_dict().items()})
            if row["val"] > best:
                best, best_state = row["val"], copy.deepcopy(agent.net.state_dict())
            log(f"rollout {k:3d}/{n_rollouts}  {row['minutes']:5.1f} min  ent {st['ent']:+.2f}  clip {st['clipfrac']:.2f}  "
                f"train {row['train']:5.1f}%  val {row['val']:5.1f}%")
    agent.net.load_state_dict(best_state)
    agent.snapshots = snapshots
    return agent, curve, asdict(cfg)
