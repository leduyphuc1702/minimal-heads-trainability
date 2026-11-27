"""Train with many heads, then greedily remove heads (each removal followed by a short fine-tune)
until the truth table can no longer be fit. Reports the smallest head count each seed reaches
next to the proved minimum H*.

usage: prune.py S big_factor steps ft_steps lr [n ...]
"""
import json
import sys
import time

import torch

from hlib import Ensemble, all_inputs, fits, h_star_symmetric, symmetric_table, train

torch.set_num_threads(8)
S = int(sys.argv[1])
big = float(sys.argv[2])
steps, ft = int(sys.argv[3]), int(sys.argv[4])
lr = float(sys.argv[5])
ns = [int(a) for a in sys.argv[6:]] or [4, 6]


def margins(model, X, y, mask):
    with torch.no_grad():
        return ((2 * y - 1)[None] * model(X, mask=mask)).min(1).values      # [S]


def prune(model, X, y, alive):
    mask = model.mask.clone()
    mask[~alive] = 0
    done = ~alive
    snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_mask = mask.clone()
    while not bool(done.all()):
        trial = mask.clone()
        for s in torch.nonzero(~done).flatten().tolist():
            heads = torch.nonzero(mask[s]).flatten().tolist()
            if len(heads) == 1:
                done[s] = True
                continue
            scores = []
            for h in heads:
                m = mask.clone()
                m[s, h] = 0
                scores.append(float(margins(model, X, y, m)[s]))
            trial[s, heads[max(range(len(heads)), key=scores.__getitem__)]] = 0
        if bool(done.all()):
            break
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        yy = y[None].expand(model.S, -1)
        for _ in range(ft):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(X, mask=trial), yy, reduction="none").mean(1)
            (loss * (~done)).sum().backward()
            opt.step()
        with torch.no_grad():
            ok = fits(model(X, mask=trial), y) & ~done
        cur = model.state_dict()
        for k in snap:
            if snap[k].dim() and snap[k].shape[0] == model.S:
                snap[k][ok] = cur[k][ok]
        best_mask[ok] = trial[ok]
        mask[ok] = trial[ok]
        done |= ~ok
        model.load_state_dict(snap)
    return best_mask.sum(1).long()


out = []
for n in ns:
    X = all_inputs(n)
    for name, pat in [(f"parity{n}", [k % 2 for k in range(n + 1)]),
                      (f"exact{n}_{n // 2}", [int(k == n // 2) for k in range(n + 1)]),
                      (f"thr{n}", [int(k > n // 2) for k in range(n + 1)])]:
        y = symmetric_table(pat, n)
        hs = h_star_symmetric(pat)
        H = max(hs + 2, round(big * hs))
        d = max(4, n + H + 2)
        model = Ensemble(S, n, H, d, d, init_scale=0.5, gen=torch.Generator().manual_seed(31 * H + n))
        t0 = time.time()
        alive, _ = train(model, X, y, steps=steps, lr=lr)
        final = prune(model, X, y, alive)
        reached = final[alive].tolist()
        rec = dict(f=name, n=n, H_star=hs, H_train=H, fit_at_train=int(alive.sum()), S=S, pruned_to=reached,
                   secs=round(time.time() - t0))
        out.append(rec)
        print(json.dumps(rec), flush=True)
json.dump(out, open(f"prune_x{big:g}_{'_'.join(map(str, ns))}.json", "w"), indent=1)
