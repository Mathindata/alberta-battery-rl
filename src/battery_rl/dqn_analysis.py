"""Look inside trained DQN agents: latents, linear probes, policy maps.

The encoder latent h(o) does not depend on the charge (charge enters later, in the Q head),
so one latent per hour describes what the network 'sees' in the market.
"""
import json
from pathlib import Path

import numpy as np
import torch

from .encoders import QNet
from .env import BatteryParams
from .vec_env import LEVELS, step_batch


def load_net(run_dir, ob, state=None):
    cfg = json.load(open(Path(run_dir) / "config.json"))
    net = QNet(cfg["encoder"], ob.H, ob.aux_dim, len(LEVELS), dueling=cfg["dueling"], n_quantiles=cfg["n_quantiles"])
    net.load_state_dict(state if state is not None else torch.load(Path(run_dir) / "model.pt"))
    net.eval()
    return net, cfg


@torch.no_grad()
def latents(net, ob, t, batch=4096):
    out = []
    for i in range(0, len(t), batch):
        h, a, _ = ob.obs(t[i:i + batch], np.zeros(len(t[i:i + batch])), 1.0)
        out.append(net.enc(torch.from_numpy(h), torch.from_numpy(a)).numpy())
    return np.concatenate(out)


def raw_inputs(ob, t):
    h, a, _ = ob.obs(t, np.zeros(len(t)), 1.0)
    return np.concatenate([h, a], 1)


def probe_targets(ob, t, local_hour):
    """What we ask the latent to reveal. All in the same week-normalized units as the input, all about the FUTURE
    except hour of day."""
    z = ob.z; m = ob.c[t]; s = ob.s[t]
    fut = z[t[:, None] + np.arange(24)]                         # z_t .. z_{t+23}: not in the input
    return {"next hour price": (fut[:, 0] - m) / s,
            "max price, next 24 h": (fut.max(1) - m) / s,
            "hours until next-24 h peak (sin)": np.sin(2 * np.pi * fut.argmax(1) / 24),
            "hours until next-24 h peak (cos)": np.cos(2 * np.pi * fut.argmax(1) / 24),
            "hour of day (sin)": np.sin(2 * np.pi * local_hour[t] / 24)}


def ridge_r2(Xtr, ytr, Xte, yte, alpha=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    w = np.linalg.solve(A.T @ A + alpha * len(A) * 1e-3 * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    pred = B @ w + ytr.mean()
    return 1 - np.mean((yte - pred) ** 2) / np.var(yte)


def pca2(X, ref=None):
    Xc = X - X.mean(0)
    _, sv, vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ vt[:2].T
    if ref is not None:                                         # flip signs to match the previous frame
        for k in range(2):
            if np.corrcoef(P[:, k], ref[:, k])[0, 1] < 0:
                P[:, k] *= -1
    return P, (sv[:2] ** 2) / (sv ** 2).sum()


@torch.no_grad()
def policy_map(net, ob, t, soc_grid, p=BatteryParams()):
    """What the greedy policy actually does in each hour of t at each charge level (MWh) in soc_grid:
    energy sold minus energy bought, as a share of the power limit (after the battery's limits cut the action back;
    an empty battery asked to sell does nothing). Array (len(t), len(soc_grid))."""
    h, a, _ = ob.obs(t, np.zeros(len(t)), 1.0)
    H = net.enc(torch.from_numpy(h), torch.from_numpy(a))
    out = np.empty((len(t), len(soc_grid)))
    for j, s in enumerate(soc_grid):
        q = net.head(H, torch.full((len(t), 1), float(s) / p.e_max)).mean(2)       # the network sees charge / capacity
        act = LEVELS[q.argmax(1).numpy()]
        _, c, d, _ = step_batch(np.full(len(t), float(s)), act, np.zeros(len(t)), p)
        out[:, j] = (d - c) / (p.p_max * p.dt)
    return out
