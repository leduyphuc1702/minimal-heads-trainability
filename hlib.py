"""One-layer attention-only model of Viswanathan et al. (arXiv:2610.25341) / xorformer model.md,
trained as an ensemble of S independent seeds in one batched tensor program.

Sequence (x_1..x_n, =); u_j = e_{x_j} + p_j; heads read from the query token '='; residual
r = u_= + sum_h W_O^h softmax(q^h . k^h_j / temp) v^h_j; output 1 iff w.r - tau > 0.
"""
import itertools
import math

import torch


def all_inputs(n):
    return torch.tensor(list(itertools.product([0, 1], repeat=n)), dtype=torch.long)


def symmetric_table(pattern, n):
    """pattern[k] = f(x) for |x| = k, k = 0..n."""
    X = all_inputs(n)
    return torch.tensor(pattern, dtype=torch.float32)[X.sum(1)]


def h_star_symmetric(pattern):
    """Proved head complexity of a symmetric function: number of value changes between consecutive
    Hamming levels (Hsu-Xu arXiv:2608.04243; Viswanathan et al. arXiv:2610.25341, with positions)."""
    return sum(pattern[k] != pattern[k + 1] for k in range(len(pattern) - 1))


class Ensemble(torch.nn.Module):
    def __init__(self, S, n, H, d, dh, init_scale=1.0, gen=None, dtype=torch.float32, fan_scaling=True):
        """fan_scaling=False gives the xorformer init: every entry N(0, init_scale^2)."""
        super().__init__()
        self.S, self.n, self.H, self.d, self.dh = S, n, H, d, dh
        r = lambda *shape, fan: torch.nn.Parameter(
            (torch.randn(*shape, generator=gen) * init_scale / (math.sqrt(fan) if fan_scaling else 1.0)).to(dtype))
        self.tok = r(S, 3, d, fan=1)
        self.pos = r(S, n + 1, d, fan=1)
        self.Wq = r(S, H, dh, d, fan=d)
        self.Wk = r(S, H, dh, d, fan=d)
        self.Wv = r(S, H, dh, d, fan=d)
        self.Wo = r(S, H, d, dh, fan=dh)
        self.w = r(S, d, fan=d)
        self.tau = torch.nn.Parameter(torch.zeros(S, dtype=dtype))
        self.register_buffer("mask", torch.ones(S, H, dtype=dtype))
        self.logit_cap = None   # if set, attention logits are squashed to (-cap, cap)

    def head_outputs(self, X, temp=1.0):
        """X: [B, n] long. Returns per-head residual contributions [S, B, H, d] and u_= [S, d]."""
        S, B = self.S, X.shape[0]
        ids = torch.cat([X, torch.full((B, 1), 2, dtype=torch.long)], 1)          # [B, n+1]
        U = self.tok[:, ids] + self.pos[:, None]                                   # [S, B, n+1, d]
        ueq = self.tok[:, 2] + self.pos[:, -1]                                     # [S, d]
        q = torch.einsum("shed,sd->she", self.Wq, ueq)                             # [S, H, dh]
        K = torch.einsum("shed,sbjd->sbhje", self.Wk, U)
        V = torch.einsum("shed,sbjd->sbhje", self.Wv, U)
        logits = torch.einsum("she,sbhje->sbhj", q, K) / temp
        if self.logit_cap is not None:
            logits = self.logit_cap * torch.tanh(logits / self.logit_cap)
        self.last_logits = logits
        a = logits.softmax(-1)
        y = torch.einsum("sbhj,sbhje->sbhe", a, V)
        out = torch.einsum("shde,sbhe->sbhd", self.Wo, y)                          # [S, B, H, d]
        return out, ueq

    def forward(self, X, temp=1.0, mask=None):
        out, ueq = self.head_outputs(X, temp)
        m = self.mask if mask is None else mask
        r = ueq[:, None] + (out * m[:, None, :, None]).sum(2)
        return torch.einsum("sbd,sd->sb", r, self.w) - self.tau[:, None]          # [S, B]


def fits(score, y):
    """Exact agreement on every input, per ensemble member."""
    return ((score > 0).float() == y[None]).all(1)


def train(model, X, y, steps=3000, lr=1e-2, temp=1.0, mask=None, stop_when_all_fit=True, check_every=100):
    """Full-batch Adam on the truth table with BCE. Returns per-seed bool of exact fit and the step
    at which each seed first fit (or -1)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    first = torch.full((model.S,), -1, dtype=torch.long)
    y = y.to(model.tau.dtype)
    yy = y[None].expand(model.S, -1)
    for t in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        s = model(X, temp, mask)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(s, yy, reduction="none").mean(1).sum()
        loss.backward()
        opt.step()
        if t % check_every == 0 or t == steps:
            with torch.no_grad():
                ok = fits(model(X, temp, mask), y)
                newly = ok & (first < 0)
                first[newly] = t
                if stop_when_all_fit and bool(ok.all()):
                    break
    with torch.no_grad():
        ok = fits(model(X, temp, mask), y)
    return ok, first
