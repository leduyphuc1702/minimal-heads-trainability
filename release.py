"""PREREG.md test 3: baseline vs cap-then-release, success judged on the uncapped model."""
import json
import torch
from hlib import Ensemble, all_inputs, fits, h_star_symmetric, symmetric_table, train

torch.set_num_threads(8)
n = 6
X = all_inputs(n)
pats = [p for p in ([0] + [(c >> (k - 1)) & 1 for k in range(1, n + 1)] for c in range(1, 2 ** n))
        if h_star_symmetric(p) == 2]
out = open("release.jsonl", "a")
for H in (6, 2):
    for p in pats:
        y = symmetric_table(p, n)
        code = int("".join(map(str, p[1:][::-1])), 2)
        rec = dict(pattern=p, H=H, S=32)
        for mode in ("base", "release"):
            m = Ensemble(32, n, H, n + H + 2, n + H + 2, init_scale=0.5,
                         gen=torch.Generator().manual_seed(104729 * code + H))
            sched = [(None, 10000)] if mode == "base" else [(2.0, 5000), (4.0, 1000), (8.0, 1000), (16.0, 1000),
                                                             (32.0, 1000), (None, 1000)]
            for cap, steps in sched:
                m.logit_cap = cap
                train(m, X, y, steps=steps, lr=1e-3)
            m.logit_cap = None
            with torch.no_grad():
                rec[mode] = int(fits(m(X), y).sum())
        out.write(json.dumps(rec) + "\n"); out.flush()
        print("".join(map(str, p)), H, rec["base"], rec["release"], flush=True)
