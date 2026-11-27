"""PREREG.md test 2: attention-logit spread of fitted solutions (A) and fit rate under a logit cap (B)
for the H* = 2 functions at n = 6, H = 6."""
import json
import torch
from hlib import Ensemble, all_inputs, fits, h_star_symmetric, symmetric_table, train

torch.set_num_threads(8)
n, H = 6, 6
X = all_inputs(n)
pats = []
for code in range(1, 2 ** n):
    p = [0] + [(code >> (k - 1)) & 1 for k in range(1, n + 1)]
    if h_star_symmetric(p) == 2:
        pats.append(p)
out = open("explain.jsonl", "a")
for cap, S in [(None, 32), (4.0, 16), (2.0, 16), (1.0, 16), (0.5, 16)]:
    for p in pats:
        y = symmetric_table(p, n)
        code = int("".join(map(str, p[1:][::-1])), 2)
        m = Ensemble(S, n, H, n + H + 2, n + H + 2, init_scale=0.5, gen=torch.Generator().manual_seed(7919 * code + 13))
        m.logit_cap = cap
        ok, _ = train(m, X, y, steps=10000, lr=1e-3)
        with torch.no_grad():
            m(X)
            lg = m.last_logits                                  # [S, B, H, n+1]
            spread = (lg.max(-1).values - lg.min(-1).values).max(-1).values.mean(-1)   # [S]
        rec = dict(pattern=p, cap=cap, S=S, fit=int(ok.sum()), spread_fitted=sorted(spread[ok].tolist()))
        out.write(json.dumps(rec) + "\n"); out.flush()
        print("".join(map(str, p)), cap, f"{rec['fit']}/{S}", flush=True)
