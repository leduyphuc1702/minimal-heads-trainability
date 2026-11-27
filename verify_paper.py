"""Recompute the correlations quoted in paper/heads.tex from main_n*.jsonl."""
import glob
import json
import statistics


def asym(p):
    n = len(p) - 1
    return abs(sum(k + 0.5 - n / 2 for k in range(n) if p[k] != p[k + 1]))


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den


rows = [json.loads(l) for f in sorted(glob.glob("main_n*.jsonl")) for l in open(f)]
for n in sorted({r["n"] for r in rows}):
    at3 = [r for r in rows if r["n"] == n and r["H"] == 3 * r["H_star"]]
    for name, sel in (("H*>=2", [r for r in at3 if r["H_star"] >= 2]), ("H*=2", [r for r in at3 if r["H_star"] == 2]),
                      ("H*=3", [r for r in at3 if r["H_star"] == 3])):
        if len(sel) < 3:
            continue
        fit = [r["fit"] / r["S"] for r in sel]
        line = f"n={n} {name:6s} ({len(sel):2d} fns): Spearman(asym, fit at 3H*) = {spearman([asym(r['pattern']) for r in sel], fit):+.2f}"
        if name == "H*>=2":
            line += f"   Spearman(H*, fit at 3H*) = {spearman([r['H_star'] for r in sel], fit):+.2f}"
        print(line)
named = {"parity6": [0, 1, 0, 1, 0, 1, 0], "EXACT1 n=6": [0, 1, 0, 0, 0, 0, 0]}
for name, p in named.items():
    r = next(r for r in rows if r["pattern"] == p and r["H"] == 3 * r["H_star"])
    print(f"{name}: H*={r['H_star']} fit at 3H* {r['fit']}/{r['S']}")
