# Pre-registered test (written 2026-11-26, before any n = 5 or n = 7 training run)

Exploratory finding on n = 6 (63 symmetric functions, 32 seeds, Adam lr 1e-3, init 0.5, 10k steps):
the fit rate at H = 3H* is predicted by
  asym(f) = | sum over transition points t of (t - n/2) |,   t = k + 1/2 where f(k) != f(k+1),
(Spearman rho = -0.51 over functions with H* >= 2; -0.89 within H* = 2), better than by H* itself (rho = -0.22).
An n = 4 observation ("f(k) = f(n-k) is easy") is the special case asym = 0 and did not hold for H* = 4 at n = 6.

Fresh data: all symmetric functions for n = 5 (`main.py 5 32 10000 0.001 0.5 32 1 1.5 2 3`), and for n = 7 the
H* = 2 and H* = 3 functions, same settings. No setting changes after seeing results.

Predictions (each counted as confirmed or failed; no re-analysis with other features):
1. n = 5, functions with H* >= 2: Spearman(asym, fit at 3H*) <= -0.3.
2. n = 5 and n = 7, H* = 2 only: Spearman(asym, fit at 3H*) <= -0.5.
3. Pooled over functions, the fit rate at H = H* is below that at 3H* for both n.
4. Spearman(asym, fit at 3H*) is more negative than Spearman(H*, fit at 3H*) at n = 5 (H* >= 2).

# Pre-registered test 2: why is asym hard? (written 2026-11-27, before running explain.py)

Hypothesis: off-centre transitions need sharp attention (large attention-logit spread across positions).
Data: the 15 H* = 2 functions at n = 6, H = 3H* = 6, init 0.5, lr 1e-3, 10k steps.
A. No cap, 32 seeds. For each fitted seed, spread = mean over inputs of max over heads of (max - min attention
   logit over the n+1 positions). Prediction A: Spearman(asym, median spread over fitted seeds) >= +0.5
   (functions with no fitted seed are left out).
B. Logits squashed to (-L, L) by L*tanh(logit/L), L in {0.5, 1, 2, 4}, 16 seeds. Prediction B: at the smallest L
   where the asym = 0 functions still fit in >= 50% of seeds, the mean fit rate of the asym >= 3 functions is
   below a quarter of that of the asym = 0 functions.

## Result of test 2 (scored 2026-11-27 by score_explain.py, unchanged after seeing data)
A. Spearman = +0.54 over 15 functions: CONFIRMED (barely). B. at L = 0.5 the asym >= 3 rate is 0.25 vs a quarter
of 1.00: NOT CONFIRMED (equal, not below). The cap did the opposite of the hypothesis: at L = 2 all 15 functions
fit in 237/240 runs (no cap: 211/480; first written as 238, corrected on recount). Caveat: with a fixed query, logits are additive in (token, position);
tanh of that is not additive, so the capped model is a larger class and its fits are not fits of the original model.

# Pre-registered test 3: does a logit cap help training of the ORIGINAL (uncapped) model? (written 2026-11-27,
# before running release.py)
Data: the 15 H* = 2 functions at n = 6, H in {H* = 2, 3H* = 6}, 32 seeds, init 0.5, lr 1e-3, paired inits.
Baseline: 10k steps, no cap. Cap-release: 5k steps at L = 2, then 1k steps each at L = 4, 8, 16, 32, then 1k
steps with no cap (10k total). Success = exact fit of the uncapped model at the end.
C1. At H = 6, pooled cap-release success over the asym >= 3 functions >= 2x the baseline's.
C2. At H = 2, pooled cap-release success over all 15 functions >= 1.5x the baseline's.

## Result of test 3 (scored 2026-11-27 by score_release.py)
C1: H = 6, asym >= 3: release 19/128 vs base 14/128, ratio 1.36: NOT CONFIRMED.
C2: H = 2, all 15: release 66/480 vs base 64/480, ratio 1.03: NOT CONFIRMED.
Not pre-registered: H = 6, all 15: 244/480 vs 190/480 (Wilson 46-55% vs 35-44%), gain from the asym 1-2 functions (asym 0: 95 -> 85).
