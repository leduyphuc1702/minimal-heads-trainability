"""At the minimal budget H = H*: can smaller init, float64, a wider model or longer training rescue GD?"""
import time

import torch

from hlib import Ensemble, all_inputs, h_star_symmetric, symmetric_table, train

torch.set_num_threads(8)
S = 16
cases = [("exact4_2", [0, 0, 1, 0, 0], 4), ("parity4", [0, 1, 0, 1, 0], 4), ("exact6_3", [0, 0, 0, 1, 0, 0, 0], 6)]
configs = [  # (init, lr, dtype, width multiplier, steps)
    (0.1, 1e-3, torch.float32, 1, 20000),
    (0.25, 1e-3, torch.float32, 1, 20000),
    (0.5, 3e-4, torch.float32, 1, 20000),
    (0.25, 1e-3, torch.float64, 1, 20000),
    (0.25, 1e-3, torch.float32, 4, 20000),
]
for name, pat, n in cases:
    X, y = all_inputs(n), symmetric_table(pat, n)
    H = h_star_symmetric(pat)
    for init, lr, dt, wm, steps in configs:
        d = wm * max(4, n + H + 2)
        m = Ensemble(S, n, H, d, d, init_scale=init, dtype=dt, gen=torch.Generator().manual_seed(11 * H + n))
        t0 = time.time()
        ok, first = train(m, X, y, steps=steps, lr=lr)
        print(f"{name} H=H*={H} init={init} lr={lr:g} {str(dt)[6:]} d={d} steps={steps}: {int(ok.sum())}/{S}  {time.time() - t0:.0f}s", flush=True)
