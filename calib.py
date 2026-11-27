import sys
import time

import torch

from hlib import Ensemble, all_inputs, h_star_symmetric, symmetric_table, train

torch.set_num_threads(8)
S = 16
cases = [("thr4", [0, 0, 0, 1, 1], 4), ("exact4_2", [0, 0, 1, 0, 0], 4), ("parity4", [0, 1, 0, 1, 0], 4)]
for name, pat, n in cases:
    X, y = all_inputs(n), symmetric_table(pat, n)
    hs = h_star_symmetric(pat)
    for H in (hs, 2 * hs):
        for lr in (1e-3, 3e-3, 1e-2, 3e-2):
            for init in (0.5, 1.0, 2.0):
                d = max(4, n + H + 2)
                m = Ensemble(S, n, H, d, d, init_scale=init, gen=torch.Generator().manual_seed(7 * H + 1))
                t0 = time.time()
                ok, first = train(m, X, y, steps=10000, lr=lr)
                fs = first[first > 0]
                print(f"{name} H*={hs} H={H} lr={lr:g} init={init}: {int(ok.sum())}/{S}  median_first={int(fs.median()) if len(fs) else -1}  {time.time() - t0:.0f}s", flush=True)
