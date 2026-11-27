"""fig_fit_rate.png: pooled exact-fit rate vs head budget H/H* for each n.
fig_asym.png: fit rate at 3H* vs asym(f) for the H* = 2 functions (the pre-registered predictor, PREREG.md)."""
import collections
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import wilson

rows = [json.loads(l) for f in sorted(glob.glob("main_n*.jsonl")) for l in open(f)]
MULTS = (1, 1.5, 2, 3)


def mult_of(r):
    return min(MULTS, key=lambda m: abs(r["H"] - max(r["H_star"], round(m * r["H_star"]))))


def asym(p):
    n = len(p) - 1
    return abs(sum(k + 0.5 - n / 2 for k in range(n) if p[k] != p[k + 1]))


fig, ax = plt.subplots(figsize=(6, 4.2))
for n in sorted({r["n"] for r in rows}):
    agg = collections.defaultdict(lambda: [0, 0])
    R = [r for r in rows if r["n"] == n]
    for r in R:
        a = agg[mult_of(r)]
        a[0] += r["fit"]; a[1] += r["S"]
    xs = sorted(agg)
    ps = [agg[x][0] / agg[x][1] for x in xs]
    cis = [wilson(*agg[x]) for x in xs]
    nf = len({tuple(r["pattern"]) for r in R})
    label = f"n = {n} ({nf} functions{', H* = 2, 3 only' if n == 7 else ''})"
    ax.errorbar(xs, ps, yerr=[[p - c[0] for p, c in zip(ps, cis)], [c[1] - p for p, c in zip(ps, cis)]],
                fmt="o-", capsize=3, label=label)
ax.set_xlabel("head budget H / proved minimum H*")
ax.set_ylabel("share of seeds that fit all 2^n inputs")
ax.set_xticks(MULTS)
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
ax.set_title("Gradient descent rarely finds the minimal-head solution")
fig.tight_layout()
fig.savefig("fig_fit_rate.png", dpi=150)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, n in zip(axes, (5, 6, 7)):
    by = collections.defaultdict(dict)
    for r in rows:
        if r["n"] == n and r["H_star"] == 2:
            by[tuple(r["pattern"])][r["H"]] = r["fit"] / r["S"]
    xs = [asym(p) for p in by]
    ys = [v[max(v)] for v in by.values()]
    ax.scatter(xs, ys, s=40, alpha=0.75)
    for p, x, y in zip(by, xs, ys):
        ax.annotate("".join(map(str, p)), (x, y), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_title(f"n = {n}, H* = 2 ({len(by)} functions){' - exploratory' if n == 6 else ' - pre-registered'}",
                 fontsize=9)
    ax.set_xlabel("asym(f) = |sum of (transition - n/2)|")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("fit rate at H = 3H* (32 seeds)")
fig.tight_layout()
fig.savefig("fig_asym.png", dpi=150)
print("saved fig_fit_rate.png fig_asym.png")
