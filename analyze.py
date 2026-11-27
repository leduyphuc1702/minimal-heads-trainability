"""Aggregate main_n*.jsonl: exact-fit rate vs head budget ratio H/H*, with Wilson 95% intervals."""
import collections
import glob
import json
import math


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


if __name__ == "__main__":
    rows = [json.loads(l) for f in sorted(glob.glob("main_n*.jsonl")) for l in open(f)]
    for n in sorted({r["n"] for r in rows}):
        R = [r for r in rows if r["n"] == n]
        print(f"\n== n={n}: {len({tuple(r['pattern']) for r in R})} functions ==")
        by = collections.defaultdict(lambda: [0, 0, 0, 0])   # fit, trials, functions, functions with >=1 fit
        for r in R:
            key = (r["H_star"], round(r["H"] / r["H_star"], 2))
            b = by[key]
            b[0] += r["fit"]; b[1] += r["S"]; b[2] += 1; b[3] += r["fit"] > 0
        print("H*  H/H*   fit-rate  [95% CI]        funcs  funcs-never-fit")
        for (hs, ratio), (k, t, nf, any_) in sorted(by.items()):
            lo, hi = wilson(k, t)
            print(f"{hs:<3} {ratio:<5}  {k / t:6.1%}  [{lo:5.1%}, {hi:5.1%}]   {nf:<5}  {nf - any_}")
        agg = collections.defaultdict(lambda: [0, 0])
        for r in R:
            m = min((1, 1.5, 2, 3), key=lambda x: abs(r["H"] - max(r["H_star"], round(x * r["H_star"]))))
            agg[m][0] += r["fit"]; agg[m][1] += r["S"]
        print("pooled over functions:", "  ".join(f"x{m:g}: {k / t:.1%}" for m, (k, t) in sorted(agg.items())))
