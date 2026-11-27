"""Score PREREG.md test 2 from explain.jsonl exactly as written."""
import collections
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


rows = [json.loads(l) for l in open("explain.jsonl")]
by = collections.defaultdict(dict)
for r in rows:
    by[r["cap"]][tuple(r["pattern"])] = r

print("A. no cap, 32 seeds")
xs, ys = [], []
for p, r in sorted(by[None].items(), key=lambda kv: asym(kv[0])):
    med = statistics.median(r["spread_fitted"]) if r["spread_fitted"] else None
    print(f"  {''.join(map(str, p))} asym={asym(p):.0f} fit={r['fit']:2d}/{r['S']} median_spread="
          + (f"{med:.2f}" if med is not None else "-"))
    if med is not None:
        xs.append(asym(p)); ys.append(med)
rho = spearman(xs, ys)
print(f"  Spearman(asym, median spread) = {rho:+.2f} over {len(xs)} functions; prediction >= +0.5: "
      + ("CONFIRMED" if rho >= 0.5 else "NOT CONFIRMED"))

print("B. logit cap, 16 seeds")
chosen = None
for L in sorted(c for c in by if c is not None):
    R = by[L]
    zero = [r["fit"] / r["S"] for p, r in R.items() if asym(p) == 0]
    hi = [r["fit"] / r["S"] for p, r in R.items() if asym(p) >= 3]
    z, h = statistics.mean(zero), statistics.mean(hi)
    print(f"  L={L}: asym=0 mean fit {z:.2f} ({len(zero)} fns), asym>=3 mean fit {h:.2f} ({len(hi)} fns), "
          f"ratio {h / z if z else float('nan'):.2f}")
    if z >= 0.5 and chosen is None:
        chosen = (L, z, h)
if chosen is None:
    print("  no L with asym=0 fit >= 50%: prediction B NOT CONFIRMED (condition never met)")
else:
    L, z, h = chosen
    print(f"  smallest L with asym=0 fit >= 50%: L={L}; asym>=3 {h:.2f} vs quarter of asym=0 {z / 4:.2f}: "
          + ("CONFIRMED" if h < z / 4 else "NOT CONFIRMED"))
