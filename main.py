"""Success rate of full-batch Adam at exactly fitting every symmetric Boolean function on n bits,
as a function of the head budget H relative to the proved minimum H*.

Functions are taken up to complement (f and 1-f differ only in the sign of the readout), so the
pattern always has f(0) = 0; constant functions are skipped.

usage: main.py n S steps lr init dtype(32|64) mults...   e.g. main.py 6 32 10000 0.01 1.0 32 1 1.5 2 3
"""
import json
import os
import sys
import time

import torch

from hlib import Ensemble, all_inputs, h_star_symmetric, symmetric_table, train

torch.set_num_threads(8)
n, S, steps = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
lr, init = float(sys.argv[4]), float(sys.argv[5])
dtype = {"32": torch.float32, "64": torch.float64}[sys.argv[6]]
mults = [float(a) for a in sys.argv[7:]] or [1, 1.5, 2, 3]
ONLY = {int(h) for h in os.environ.get("HSTAR_ONLY", "").split(",") if h}

X = all_inputs(n)
path = f"main_n{n}.jsonl"
done = set()
try:
    for line in open(path):
        r = json.loads(line)
        done.add((tuple(r["pattern"]), r["H"]))
except FileNotFoundError:
    pass

for code in range(1, 2 ** n):
    pat = [0] + [(code >> (k - 1)) & 1 for k in range(1, n + 1)]
    hs = h_star_symmetric(pat)
    if ONLY and hs not in ONLY:
        continue
    y = symmetric_table(pat, n)
    for H in sorted({max(hs, round(m * hs)) for m in mults}):
        if (tuple(pat), H) in done:
            continue
        d = max(4, n + H + 2)
        model = Ensemble(S, n, H, d, d, init_scale=init, dtype=dtype,
                         gen=torch.Generator().manual_seed(100003 * code + 17 * H + n))
        t0 = time.time()
        ok, first = train(model, X, y, steps=steps, lr=lr)
        rec = dict(n=n, pattern=pat, H_star=hs, H=H, S=S, fit=int(ok.sum()),
                   first_fit=sorted(first[first > 0].tolist()), steps=steps, lr=lr, init=init,
                   dtype=sys.argv[6], secs=round(time.time() - t0, 1))
        with open(path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{''.join(map(str, pat))} H*={hs} H={H}: {rec['fit']}/{S} {rec['secs']}s", flush=True)
