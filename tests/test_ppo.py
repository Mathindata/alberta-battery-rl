import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from battery_rl.ppo import ActorCritic, gae, ppo_loss  # noqa: E402


def test_gae_matches_hand_computation():
    r = np.array([[1.0], [0.0], [2.0]]); v = np.array([[0.5], [1.0], [0.2]]); last = np.array([0.4])
    g, lam = 0.9, 0.8
    d2 = 2.0 + g * 0.4 - 0.2
    d1 = 0.0 + g * 0.2 - 1.0
    d0 = 1.0 + g * 1.0 - 0.5
    a2 = d2; a1 = d1 + g * lam * a2; a0 = d0 + g * lam * a1
    adv, ret = gae(r, v, last, g, lam)
    assert np.allclose(adv[:, 0], [a0, a1, a2]) and np.allclose(ret, adv + v)


def test_gae_with_lambda_one_is_discounted_return_minus_value():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(20, 3)); v = rng.normal(size=(20, 3)); last = rng.normal(size=3)
    adv, ret = gae(r, v, last, 0.95, 1.0)
    G = last.copy()
    for t in range(19, -1, -1):
        G = r[t] + 0.95 * G
        assert np.allclose(ret[t], G)


def test_beta_head_log_density_and_entropy_match_scipy():
    torch.manual_seed(0)
    net = ActorCritic("E1_mlp", 168, 6, action="beta")
    dist, v = net(torch.randn(4, 168), torch.randn(4, 6), torch.rand(4, 1))
    a, b = dist.concentration1.detach().numpy(), dist.concentration0.detach().numpy()
    assert (a >= 1).all() and (b >= 1).all()
    x = torch.tensor([0.1, 0.4, 0.7, 0.95])
    assert np.allclose(dist.log_prob(x).detach().numpy(), stats.beta(a, b).logpdf(x.numpy()), atol=1e-5)
    assert np.allclose(dist.entropy().detach().numpy(), stats.beta(a, b).entropy(), atol=1e-5)
    assert v.shape == (4,)


def test_clipped_loss_stops_pushing_past_the_clip():
    """With advantage > 0 and the ratio already above 1 + clip, the policy-gradient term has zero gradient."""
    logits = torch.tensor([[2.0, 0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    dist = torch.distributions.Categorical(logits=logits)
    act = torch.tensor([0]); old = torch.log(torch.tensor([0.3]))     # new prob ~0.65 -> ratio ~2.2 > 1.2
    loss, _ = ppo_loss(dist, act, old, torch.tensor([1.0]), torch.tensor([0.0]), torch.tensor([0.0]), 0.2, 0.0, 0.0)
    loss.backward()
    assert torch.allclose(logits.grad, torch.zeros_like(logits.grad))


def test_beta_mode_action():
    """The mode of Beta(a, b) is (a-1)/(a+b-2); check against a fine grid of the density."""
    import torch
    from scipy.stats import beta as sbeta
    from torch.distributions import Beta
    from battery_rl.ppo import ActorCritic
    a, b = torch.tensor([5.0, 1.5]), torch.tensor([1.2, 4.0])
    net = ActorCritic.__new__(ActorCritic); net.action, net.act = "beta", "mode"
    m = net.deterministic(Beta(a, b))
    x = np.linspace(1e-4, 1 - 1e-4, 200001)
    for i in range(2):
        assert abs(m[i] - x[np.argmax(sbeta.pdf(x, a[i].item(), b[i].item()))]) < 1e-3
