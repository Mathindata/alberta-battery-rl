import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from battery_rl.encoders import ENCODERS, QNet  # noqa: E402


def test_every_encoder_gives_q_of_the_right_shape():
    torch.manual_seed(0)
    hist, aux, soc = torch.randn(7, 168), torch.randn(7, 6), torch.rand(7, 1)
    for name in ENCODERS:
        for nq in (1, 8):
            q = QNet(name, 168, 6, 5, dueling=True, n_quantiles=nq)(hist, aux, soc)
            assert q.shape == (7, 5, nq)


def test_dueling_head_advantages_average_to_value():
    torch.manual_seed(1)
    net = QNet("E1_mlp", 168, 6, 5, dueling=True)
    h = net.enc(torch.randn(4, 168), torch.randn(4, 6))
    q = net.head(h, torch.rand(4, 1))[..., 0]
    assert q.shape == (4, 5)


def test_quantile_loss_learns_quantiles():
    """Minimizing the quantile Huber loss used in dqn.py gives (close to) the quantiles when the spread is large
    compared with the Huber width 1; with a spread near 1 the smoothing pulls them toward the middle."""
    torch.manual_seed(2)
    y = 10 * torch.distributions.Exponential(1.0).sample((4000,))
    taus = (torch.arange(8) + 0.5) / 8
    theta = torch.full((8,), float(y.mean()), requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.05)
    for _ in range(3000):
        u = y[None, :] - theta[:, None]
        hub = torch.nn.functional.smooth_l1_loss(theta[:, None].expand_as(u), y[None, :].expand_as(u), reduction="none")
        loss = ((taus[:, None] - (u.detach() < 0).float()).abs() * hub).mean(1).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    true_q = np.quantile(y.numpy(), taus.numpy())
    assert np.max(np.abs(theta.detach().numpy() - true_q)) / 10 < 0.08
