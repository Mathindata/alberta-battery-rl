"""DQN with switchable parts: double, dueling, n-step returns, quantile (QR-DQN) critic.

Transitions are stored as (t, soc, action, n-step return, t+k, soc_{t+k}, gamma^k); observations are rebuilt
from (t, soc) when a batch is sampled, so the replay buffer stays small.
"""
import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .encoders import QNet
from .env import BatteryParams
from .vec_env import LEVELS, VecBattery, step_batch


@dataclass
class DQNConfig:
    encoder: str = "E2_resmlp"
    double: bool = True
    dueling: bool = True
    n_step: int = 12
    n_quantiles: int = 1            # 1 = ordinary DQN, >1 = QR-DQN
    use_forecast: bool = False
    gamma: float = 0.99
    lr: float = 3e-4
    batch: int = 128
    updates: int = 30000
    n_envs: int = 32
    ep_len: int = 336               # two weeks per training episode
    replay: int = 300_000
    warmup: int = 5000              # transitions before learning starts
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_frac: float = 0.4           # share of updates over which epsilon falls
    tau: float = 0.005              # target network: theta_tgt <- (1 - tau) theta_tgt + tau theta
    updates_per_step: int = 2       # with 32 envs: one update per 16 new transitions
    eval_every: int = 3000
    grad_clip: float = 10.0
    seed: int = 0


class Replay:
    def __init__(self, cap):
        self.cap = cap; self.i = 0; self.full = False
        self.t0 = np.zeros(cap, np.int64); self.s0 = np.zeros(cap, np.float32); self.a = np.zeros(cap, np.int64)
        self.R = np.zeros(cap, np.float32); self.tk = np.zeros(cap, np.int64); self.sk = np.zeros(cap, np.float32)
        self.g = np.zeros(cap, np.float32)

    def add(self, t0, s0, a, R, tk, sk, g):
        n = len(t0); idx = (self.i + np.arange(n)) % self.cap
        self.t0[idx], self.s0[idx], self.a[idx], self.R[idx] = t0, s0, a, R
        self.tk[idx], self.sk[idx], self.g[idx] = tk, sk, g
        self.i = (self.i + n) % self.cap; self.full = self.full or self.i < n

    def __len__(self):
        return self.cap if self.full else self.i

    def sample(self, rng, b):
        j = rng.integers(0, len(self), b)
        return self.t0[j], self.s0[j], self.a[j], self.R[j], self.tk[j], self.sk[j], self.g[j]


class Agent:
    def __init__(self, cfg, ob, p=BatteryParams()):
        self.cfg, self.ob, self.p = cfg, ob, p
        torch.manual_seed(cfg.seed)
        self.net = QNet(cfg.encoder, ob.H, ob.aux_dim, len(LEVELS), dueling=cfg.dueling, n_quantiles=cfg.n_quantiles)
        self.tgt = copy.deepcopy(self.net)
        for q in self.tgt.parameters():
            q.requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        nq = cfg.n_quantiles
        self.taus = torch.tensor((np.arange(nq) + 0.5) / nq, dtype=torch.float32)

    def _obs(self, t, soc):
        h, a, s = self.ob.obs(t, soc, self.p.e_max)
        return torch.from_numpy(h), torch.from_numpy(a), torch.from_numpy(s)

    @torch.no_grad()
    def q_mean(self, t, soc, net=None):
        return (net or self.net)(*self._obs(t, soc)).mean(2)

    def act(self, t, soc, eps, rng):
        a = self.q_mean(t, soc).argmax(1).numpy()
        rand = rng.random(len(t)) < eps
        a[rand] = rng.integers(0, len(LEVELS), rand.sum())
        return a

    def update(self, batch):
        cfg = self.cfg
        t0, s0, a, R, tk, sk, g = batch
        q = self.net(*self._obs(t0, s0))                                   # (B, A, N)
        qa = q[torch.arange(len(a)), torch.from_numpy(a)]                  # (B, N)
        with torch.no_grad():
            obs_k = self._obs(tk, sk)
            qt = self.tgt(*obs_k)                                          # (B, A, N)
            choose = self.net(*obs_k).mean(2) if cfg.double else qt.mean(2)
            astar = choose.argmax(1)
            y = torch.from_numpy(R)[:, None] + torch.from_numpy(g)[:, None] * qt[torch.arange(len(a)), astar]
        if cfg.n_quantiles == 1:
            loss = F.smooth_l1_loss(qa, y)
        else:                                                              # quantile Huber loss
            u = y[:, None, :] - qa[:, :, None]                             # (B, N_i, N_j)
            hub = F.smooth_l1_loss(qa[:, :, None].expand_as(u), y[:, None, :].expand_as(u), reduction="none")
            w = (self.taus[None, :, None] - (u.detach() < 0).float()).abs()
            loss = (w * hub).mean(2).sum(1).mean()
        self.opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip)
        self.opt.step()
        with torch.no_grad():
            for pt, pn in zip(self.tgt.parameters(), self.net.parameters()):
                pt.mul_(1 - cfg.tau).add_(pn, alpha=cfg.tau)
        return float(loss.detach())


@torch.no_grad()
def run_years(agent, price, year_index, years, return_actions=False):
    """Greedy policy over whole calendar years, all years stepping together (one battery per year, starts empty).
    Returns profit ($) per year, energy sold per year, and optionally the actions."""
    p = agent.p
    starts = np.array([year_index[y][0] for y in years]); lens = np.array([len(year_index[y]) for y in years])
    soc = np.zeros(len(years)); prof = np.zeros(len(years)); sold = np.zeros(len(years))
    acts = [np.zeros(n) for n in lens]
    for k in range(lens.max()):
        live = np.where(k < lens)[0]
        t = starts[live] + k
        a = agent.q_mean(t, soc[live]).argmax(1).numpy()
        lv = LEVELS[a]
        soc[live], c, d, r = step_batch(soc[live], lv, price[t], p)
        prof[live] += r; sold[live] += d
        for j, i in enumerate(live):
            acts[i][k] = lv[j]
    out = {"profit": dict(zip(map(int, years), prof)), "sold": dict(zip(map(int, years), sold))}
    if return_actions:
        out["actions"] = dict(zip(map(int, years), acts))
    return out


def train(cfg, ob, price, train_range, year_index, ceiling, eval_years, val_years, log=print):
    """Train one agent. Selection: the checkpoint with the best validation share of the ceiling."""
    rng = np.random.default_rng(cfg.seed)
    agent = Agent(cfg, ob)
    buf = Replay(cfg.replay)
    env = VecBattery(price, cfg.n_envs, agent.p)
    lo, hi = train_range
    N, n = cfg.n_envs, cfg.n_step
    curve, best, best_state, snapshots = [], -np.inf, None, []
    upd, step_in_ep, t_start = 0, cfg.ep_len, time.time()
    eps_steps = cfg.eps_frac * cfg.updates
    hist = []                                                          # last n (t, soc, a, r) per env

    def flush(final):
        # emit transitions whose n-step window is complete (or all of them at the episode's end: bootstrap, not terminal)
        nonlocal hist
        while len(hist) >= (1 if final else n):
            k = min(n, len(hist))
            t0, s0, a0, _ = hist[0]
            R = sum(cfg.gamma ** i * hist[i][3] for i in range(k))
            buf.add(t0, s0, a0, R, env.t.copy() if k == len(hist) else hist[k][0],
                    env.soc.copy() if k == len(hist) else hist[k][1], np.full(N, cfg.gamma ** k, np.float32))
            hist = hist[1:]
            if not final:
                break

    while upd < cfg.updates:
        if step_in_ep >= cfg.ep_len:
            if hist:
                flush(final=True)
            env.reset(rng.integers(lo, hi - cfg.ep_len, N), rng.uniform(0, agent.p.e_max, N))
            step_in_ep = 0
        eps = max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * upd / eps_steps)
        t, soc = env.t.copy(), env.soc.copy()
        a = agent.act(t, soc, eps if len(buf) >= cfg.warmup else 1.0, rng)
        r, _ = env.step(a)
        hist.append((t, soc.astype(np.float32), a, (r / ob.k[t]).astype(np.float32)))
        step_in_ep += 1
        if len(hist) >= n:
            flush(final=False)
        if len(buf) < cfg.warmup:
            continue
        for _ in range(cfg.updates_per_step):
            agent.update(buf.sample(rng, cfg.batch)); upd += 1
        if upd % cfg.eval_every < cfg.updates_per_step or upd >= cfg.updates:
            res = run_years(agent, price, year_index, eval_years)
            row = {"update": upd, "minutes": (time.time() - t_start) / 60}
            for name, ys in (("train", [y for y in eval_years if y not in val_years]), ("val", val_years)):
                row[name] = 100 * sum(res["profit"][y] for y in ys) / sum(ceiling[y] for y in ys)
            curve.append(row)
            snapshots.append({k: v.detach().clone() for k, v in agent.net.state_dict().items()})
            if row["val"] > best:
                best, best_state = row["val"], copy.deepcopy(agent.net.state_dict())
            log(f"upd {upd:6d}  {row['minutes']:5.1f} min  eps {eps:.2f}  train {row['train']:5.1f}%  val {row['val']:5.1f}%")
    agent.net.load_state_dict(best_state)
    agent.snapshots = snapshots                     # weights at every evaluation, for studying the hidden space over training
    return agent, curve, asdict(cfg)
