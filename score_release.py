"""Score PREREG.md test 3 from release.jsonl exactly as written."""
import json

from analyze import wilson


def asym(p):
    n = len(p) - 1
    return abs(sum(k + 0.5 - n / 2 for k in range(n) if p[k] != p[k + 1]))


rows = [json.loads(l) for l in open("release.jsonl")]
for H in (6, 2):
    R = [r for r in rows if r["H"] == H]
    if not R:
        continue
    print(f"H = {H}")
    for r in sorted(R, key=lambda r: asym(r["pattern"])):
        print(f"  {''.join(map(str, r['pattern']))} asym={asym(r['pattern']):.0f} base {r['base']:2d}/32 "
              f"release {r['release']:2d}/32")
    for name, sel in (("all", R), ("asym>=3", [r for r in R if asym(r["pattern"]) >= 3])):
        N = 32 * len(sel)
        b, c = sum(r["base"] for r in sel), sum(r["release"] for r in sel)
        lo_b, hi_b = wilson(b, N)
        lo_c, hi_c = wilson(c, N)
        print(f"  {name}: base {b}/{N} = {b / N:.1%} [{lo_b:.1%}, {hi_b:.1%}]  "
              f"release {c}/{N} = {c / N:.1%} [{lo_c:.1%}, {hi_c:.1%}]  ratio {c / b if b else float('inf'):.2f}")
        if H == 6 and name == "asym>=3":
            print("  C1 (ratio >= 2):", "CONFIRMED" if c >= 2 * b else "NOT CONFIRMED")
        if H == 2 and name == "all":
            print("  C2 (ratio >= 1.5):", "CONFIRMED" if c >= 1.5 * b else "NOT CONFIRMED")
