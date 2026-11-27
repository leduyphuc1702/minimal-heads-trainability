# Does gradient descent find the provably minimal number of attention heads?

Model: one-layer attention-only softmax transformer of Viswanathan et al. (arXiv:2610.25341) / xorformer model.md
(token + positional embeddings, query token "=", linear readout). For symmetric Boolean f the minimal head count
H*(f) is known exactly (number of value changes across Hamming levels). Training: full-batch Adam on all 2^n
inputs, BCE, success = exact fit of every input. Code: hlib.py (batched seeds), main.py, prune.py, analyze.py.

The xorformer paper states its result is "a tractable setting for studying architectural expressivity without
modeling training dynamics" (conclusion of arXiv:2610.25341). LITERATURE.md: no prior study of GD success vs H/H* with exact
ground truth or of pruning back to H* (closest: MLP teacher-student, arXiv:2304.12794, 2609.09595).

## 1. Calibration (calib.log, calib2.log)
- Init scale matters most: 0.5 best; 1.0 worse; 2.0 never fits; 0.1-0.25 worse at H = H*.
- At H = H*, nothing tried rescues GD: lr 3e-4..3e-2, 20k steps, float64, 4x wider model. Best: parity4 6/16,
  exact4_2 6/16, exact6_3 8/16.
- At H = 2H* with init 0.5, lr 1e-3: thr4, exact4_2, parity4 all 16/16.
- Settings fixed for the main runs: init 0.5, lr 1e-3, 10k steps, 32 seeds, float32, d = max(4, n+H+2).

## 2. Main sweep: all symmetric functions (up to complement), H in {1, 1.5, 2, 3} x H*
| n | functions | fit at H* | 1.5 H* | 2 H* | 3 H* |
|---|---|---|---|---|---|
| 4 | 15 | 32.5% | 44.2% | 49.7% | 76.9% |
| 5 | 31 | 21.8% | 27.6% | 30.5% | 58.1% |
| 6 | 63 | 12.2% | 18.1% | 21.8% | 45.4% |
| 7 | 56 (H* = 2, 3 only) | 6.8% | 10.5% | 20.5% | 39.4% |
(pooled over functions and seeds; per-function rows in main_n*.jsonl; fig_fit_rate.png)

- The proved minimum is rarely found and the gap grows with n.
- H* is a weak predictor of difficulty (n = 6, H* >= 2: Spearman -0.24 with fit at 3H*). Example: parity6
  (H* = 6) fits 16/32 at 3H*, while EXACT_1 on 6 bits (H* = 2) fits 5/32.
- Exploratory (n = 6, found after looking at data): asym(f) = |sum_t (t - n/2)| over transition points predicts
  fit at 3H* (Spearman -0.53 with tie-averaged ranks; -0.88 within H* = 2): bands of Hamming weights centred at
  n/2 are easy, off-centre bands hard. The n = 4 observation "f(k) = f(n-k) is easy" did not hold for H* = 4 at
  n = 6.
- Pre-registered test (PREREG.md, written before the n = 5 / n = 7 runs, settings unchanged): all 4 predictions
  confirmed.
  | prediction | threshold | result |
  |---|---|---|
  | 1. n = 5, H* >= 2: Spearman(asym, fit at 3H*) | <= -0.3 | -0.44 |
  | 2. H* = 2 only, n = 5 / n = 7 | <= -0.5 | -0.86 / -0.88 |
  | 3. pooled fit at H* below fit at 3H*, n = 5 / n = 7 | | 21.8% < 58.1% / 6.8% < 39.4% |
  | 4. n = 5: asym more predictive than H* | | -0.44 vs -0.05 |
  Not pre-registered, same data: n = 7 H* >= 2: asym -0.69 vs H* +0.02; n = 7 H* = 3: asym -0.57.
  fig_asym.png shows fit at 3H* against asym for the H* = 2 functions at n = 5, 6, 7.

## 3. Pruning back to H* (prune_ft300.log, prune_ft2000.log)
Train with H = 3H* (min H* + 2), then greedily remove the head whose removal keeps the largest margin, fine-tune,
stop when the truth table can no longer be fit.
| f | H* | seeds fit at 3H* | reach H* (ft 300) | reach H* (ft 2000) | trained at H* from scratch |
|---|---|---|---|---|---|
| thr4 / thr6 | 1 | 32 / 32 | 32 / 32 | 32 / 32 | 30 / 30 of 32 |
| parity4 | 4 | 32 | 8 | 12 | 8 of 32 |
| exact4_2 | 2 | 31 | 0 | 3 | 11 of 32 |
| exact6_3 | 2 | 31 | 6 | 21 | 19 of 32 |
| parity6 | 6 | 14 | 0 (min 11) | 0 (min 11) | 0 of 32 |
Pruning is not a reliable route to the minimum: about as good as training at H* directly, and for parity6 it
stops at 11-17 heads.

## Mechanism tests (PREREG.md tests 2 and 3, n = 6, H* = 2, 2026-11-27)
- Test 2A (logit spread of fitted seeds vs asym): Spearman +0.54, threshold 0.5, held.
- Test 2B (logit cap hurts off-centre functions): failed; the cap HELPS. L = 2: 237/240 fit vs 211/480 uncapped;
  asym >= 3: 62/64 vs 16/128. But the capped model is a larger class (tanh of an additive bit + position logit is
  not additive), so these are not fits of the original model.
- Test 3 (cap 5k steps, release to no cap, judged uncapped): C1 failed (H = 6, asym >= 3: 19/128 vs 14/128),
  C2 failed (H = 2: 66/480 vs 64/480). Not pre-registered: H = 6 all functions 244/480 vs 190/480.
- Reading: off-centre solutions sit at larger logit scales, but bounded logits do not make the original model
  easier to train. Written up as section 3.4 of paper/heads.tex (7 pages, compiled with tectonic).
