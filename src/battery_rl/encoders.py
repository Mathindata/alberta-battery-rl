"""Encoders (the representation part) and the shared Q head.

Every encoder maps (history (B, H), aux (B, A)) to a latent vector h (B, d).
The Q head then brings in the battery's charge in two ways:
  FiLM  : h' = h * (1 + gamma(soc)) + beta(soc)     (charge rescales and shifts every feature)
  skip  : the last layer also sees [soc, (soc - 0.5)^2] directly
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ E1 plain MLP
class MLPEncoder(nn.Module):
    def __init__(self, H, A, d=128, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(H + A, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, d))

    def forward(self, hist, aux):
        return self.net(torch.cat([hist, aux], 1))


# ------------------------------------------------------------------ E2 residual MLP (identity skips)
class ResBlock(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.ln = nn.LayerNorm(w); self.f1 = nn.Linear(w, w); self.f2 = nn.Linear(w, w)

    def forward(self, x):
        return x + self.f2(F.relu(self.f1(self.ln(x))))          # pre-LayerNorm residual block


class ResMLPEncoder(nn.Module):
    def __init__(self, H, A, d=128, width=256, blocks=3):
        super().__init__()
        self.inp = nn.Linear(H + A, width)
        self.blocks = nn.Sequential(*[ResBlock(width) for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d))

    def forward(self, hist, aux):
        return self.out(self.blocks(self.inp(torch.cat([hist, aux], 1))))


# ------------------------------------------------------------------ E3 dense MLP (each block sees all earlier outputs)
class DenseMLPEncoder(nn.Module):
    def __init__(self, H, A, d=128, width=128, growth=64, blocks=4):
        super().__init__()
        self.inp = nn.Linear(H + A, width)
        self.blocks = nn.ModuleList()
        w = width
        for _ in range(blocks):
            self.blocks.append(nn.Sequential(nn.LayerNorm(w), nn.Linear(w, growth), nn.ReLU()))
            w += growth
        self.out = nn.Linear(w, d)

    def forward(self, hist, aux):
        feats = [F.relu(self.inp(torch.cat([hist, aux], 1)))]
        for b in self.blocks:
            feats.append(b(torch.cat(feats, 1)))
        return self.out(torch.cat(feats, 1))


# ------------------------------------------------------------------ E4 dilated temporal conv (TCN, residual skips)
class TCNBlock(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.pad = 2 * dilation                                   # causal padding, kernel 3
        self.conv = nn.Conv1d(ch, ch, 3, dilation=dilation)
        self.mix = nn.Conv1d(ch, ch, 1)

    def forward(self, x):
        y = self.conv(F.pad(x, (self.pad, 0)))
        return x + self.mix(F.relu(y))


class TCNEncoder(nn.Module):
    """Stem reads 3-hour steps (stride 3: 168 h -> 56 steps); dilations 1..16 give a 189-hour receptive field."""

    def __init__(self, H, A, d=128, ch=24, stride=3, dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        self.stem = nn.Conv1d(1, ch, stride, stride=stride)
        self.blocks = nn.Sequential(*[TCNBlock(ch, k) for k in dilations])
        self.out = nn.Sequential(nn.Linear(ch * 2 + 24 + A, 256), nn.ReLU(), nn.Linear(256, d))

    def forward(self, hist, aux):
        x = self.blocks(self.stem(hist[:, None, :]))              # (B, ch, 56)
        summary = torch.cat([x[:, :, -1], x.mean(2)], 1)          # newest step's features and the week's average
        return self.out(torch.cat([summary, hist[:, -24:], aux], 1))  # skip: the last 24 hours go straight to the output


# ------------------------------------------------------------------ E5 GRU over 6-hour steps
class GRUEncoder(nn.Module):
    def __init__(self, H, A, d=128, hidden=64, patch=6):
        super().__init__()
        self.patch = patch
        self.gru = nn.GRU(patch, hidden, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden + 24 + A, 256), nn.ReLU(), nn.Linear(256, d))

    def forward(self, hist, aux):
        B, H = hist.shape
        seq = hist.reshape(B, H // self.patch, self.patch)        # each step reads 6 hours
        _, h = self.gru(seq)
        return self.out(torch.cat([h[0], hist[:, -24:], aux], 1)) # skip: the last 24 hours go straight to the output


# ------------------------------------------------------------------ E6 small transformer on 12-hour patches
class TransformerEncoder(nn.Module):
    def __init__(self, H, A, d=128, dim=32, heads=4, layers=2, patch=12):
        super().__init__()
        self.patch = patch; n = H // patch
        self.embed = nn.Linear(patch, dim)
        self.pos = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(dim + A), nn.Linear(dim + A, 256), nn.ReLU(), nn.Linear(256, d))
        self.skip = nn.Linear(24, d)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, hist, aux):
        B, H = hist.shape
        tok = self.embed(hist.reshape(B, H // self.patch, self.patch))
        x = self.tf(torch.cat([self.cls.expand(B, -1, -1), tok], 1) + self.pos)
        return self.out(torch.cat([x[:, 0], aux], 1)) + self.skip(hist[:, -24:])  # skip: last 24 h straight to the latent


ENCODERS = {"E1_mlp": MLPEncoder, "E2_resmlp": ResMLPEncoder, "E3_densemlp": DenseMLPEncoder,
            "E4_tcn": TCNEncoder, "E5_gru": GRUEncoder, "E6_transformer": TransformerEncoder}


# ------------------------------------------------------------------ Q head
class QHead(nn.Module):
    """FiLM by charge, then dueling or plain output; n_quantiles > 1 gives a quantile (QR-DQN) head."""

    def __init__(self, d, n_actions, dueling=True, n_quantiles=1, width=128):
        super().__init__()
        self.nA, self.nQ, self.dueling = n_actions, n_quantiles, dueling
        self.film = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 2 * d))
        self.body = nn.Sequential(nn.Linear(d, width), nn.ReLU())
        k = width + 2                                             # skip: charge features enter the last layer too
        self.adv = nn.Linear(k, n_actions * n_quantiles)
        self.val = nn.Linear(k, n_quantiles) if dueling else None

    def forward(self, h, soc):
        sf = torch.cat([soc, (soc - 0.5) ** 2], 1)
        g, b = self.film(sf).chunk(2, 1)
        z = self.body(h * (1 + g) + b)
        z = torch.cat([z, sf], 1)
        adv = self.adv(z).view(-1, self.nA, self.nQ)
        if self.dueling:
            return self.val(z).view(-1, 1, self.nQ) + adv - adv.mean(1, keepdim=True)
        return adv                                                # (B, actions, quantiles)


class QNet(nn.Module):
    def __init__(self, encoder, H, A, n_actions=5, d=128, dueling=True, n_quantiles=1):
        super().__init__()
        self.enc = ENCODERS[encoder](H, A, d=d)
        self.head = QHead(d, n_actions, dueling, n_quantiles)

    def forward(self, hist, aux, soc, return_latent=False):
        h = self.enc(hist, aux)
        q = self.head(h, soc)
        return (q, h) if return_latent else q
