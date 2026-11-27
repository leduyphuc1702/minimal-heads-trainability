# Minimal is rare: does gradient descent find the provably minimal number of attention heads?

Le Duy Phuc (independent researcher) · [paper (PDF)](paper/heads.pdf) · preprint DOI [10.5281/zenodo.24574803](https://doi.org/10.5281/zenodo.24574803) · ORCID [0009-0007-5208-3097](https://orcid.org/0009-0007-5208-3097)

For a one-layer, attention-only softmax transformer the minimal number of heads $H^*(f)$ that computes a symmetric
Boolean function $f$ is known exactly: it is the number of times $f$ changes value between consecutive Hamming
weights (Hsu and Xu, arXiv:2608.04243; Viswanathan et al., arXiv:2610.25341). This repository measures how often
full-batch Adam actually finds an exact solution with a given head budget $H$, using that result as ground truth.

## Main findings

- **Exact solutions at $H = H^*$ are rare.** Pooled over all symmetric functions (32 seeds each), the exact-fit rate
  at $H^*$ is 32.5% for $n=4$, 21.8% for $n=5$, 12.2% for $n=6$ and 6.8% for $n=7$ ($H^*\in\{2,3\}$). Even at
  $3H^*$ it stays below 80%.
- **Pruning does not recover the minimum.** Training $3H^*$ heads and pruning greedily reaches $H^*$ about as often as
  training at $H^*$ from scratch. For 6-bit parity it stops at 11–17 heads, although 6 suffice.
- **The location of the transitions predicts difficulty better than their number.** The statistic
  $\mathrm{asym}(f)=|\sum_t (t-n/2)|$ was found on $n=6$. Four pre-registered predictions on fresh data ($n=5$, $n=7$)
  all held, e.g. Spearman −0.86 and −0.88 within $H^*=2$.
- **Bounding attention logits is not the fix.** A logit cap makes almost every function trainable, but only
  because it enlarges the model class. Releasing the cap during training leaves the original model's success rate
  unchanged at $H^*$ (13.8% vs 13.3%). Two pre-registered predictions failed here; both are reported.

## Files

| file | purpose |
|---|---|
| `hlib.py` | model (batched over seeds), exact-fit check, training loop |
| `calib.py`, `calib2.py` | calibration runs (`calib*.log`) |
| `main.py` | main sweep: `python main.py n S steps lr init dtype mults...` → `main_n{n}.jsonl` |
| `analyze.py`, `plot.py` | pooled fit rates with Wilson intervals; `fig_fit_rate.png`, `fig_asym.png` |
| `prune.py` | greedy pruning from $3H^*$ (`prune_x3_ft{300,2000}_4_6.json`, renamed from the script's default output name by fine-tuning length) |
| `explain.py`, `score_explain.py` | pre-registered test 2 (logit spread, logit cap) |
| `release.py`, `score_release.py` | pre-registered test 3 (cap, then release; judged on the uncapped model) |
| `verify_paper.py` | recomputes the correlations quoted in the paper |
| `PREREG.md` | the three pre-registered tests, with scored results appended after each |
| `RESULT.md` | working summary of all results |
| `paper/` | LaTeX source and PDF |

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python analyze.py          # main table
.venv/bin/python verify_paper.py     # correlations in the paper
.venv/bin/python score_explain.py    # test 2
.venv/bin/python score_release.py    # test 3
```

The scoring scripts read the stored per-seed results and run in seconds. Re-running the training uses fixed seeds
on CPU; the main sweeps took about 0.2, 1.3, 3.4 and 4.7 hours for $n=4,5,6,7$ on an Apple M-series laptop (float32, 8 threads), and exact counts
can differ slightly across hardware and library versions.

## Notes

- The pre-registration file was kept locally while the work was done and was not timestamped by a third party.
- This is a preprint and has not been peer-reviewed. AI tools were used for implementation, running experiments,
  drafting and literature search; the author is responsible for the content.

## License

Code: MIT. Paper, figures and data: CC BY 4.0. See `LICENSE`.
