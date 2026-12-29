# CYBINT / DNINT — Cyber and Digital Network Intelligence for Equity Markets

Seventh in a series applying the mathematical model of one intelligence
discipline at a time to the same universe of US equities. The companion
studies are
[causal-inference-research](https://github.com/heroza2000/causal-inference-research),
[masint-research](https://github.com/heroza2000/masint-research),
[finint-research](https://github.com/heroza2000/finint-research),
TECHINT and PATTERN.

Cyber and digital network intelligence joins two kinds of inference under one
name. One is statistical — estimate a baseline of normal telemetry, measure how
many standard deviations of multivariate distance separate an observation from
it, flag the far ones:

    D_M(x)² = (x − m)ᵀ S⁻¹ (x − m)

The other is algebraic — with the private exponent in hand, a ciphertext
inverts to its plaintext exactly:

    M = C^d (mod n)

This repository carries both to a market and reports what each delivers. The
second is used in its textbook form only; nothing here derives a private
exponent, factors a modulus or attacks a key, and no claim about the
difficulty of doing so is made or implied.

## What it found

| | |
|---|---|
| Chi-squared threshold set for 1% fires on | **11.7%** of clean days |
| Variance of the ten features in one direction | **62%** |
| Clean surrogate panels where the sample covariance won't invert | **37%** |
| Separation needed before 80% of anomalies are caught at 1% FPR | **≈ 5.0** |
| Per-feature detector against dependence change | **AUC 0.44–0.51** |
| One-sided test, worst realistic geometry | **AUC 0.241** (wrong-signed) |
| …repaired by scoring both tails | **AUC 0.639** |
| Network detector on drawdown stress | **AUC 0.556** |
| One rolling standard deviation on the same task | **AUC 0.892** |
| Decryption identity, 600 trials at three key sizes | **error 0.0** |

The headline is negative and the paper leads with it. Ten graph-theoretic
features, a full covariance, shrinkage and surrogate calibration are
collectively worse at identifying market stress than a single rolling standard
deviation. The seven graph features alone sit at chance. The algebraic half
does not transfer at all, and the useful part of saying so is the size of the
gap: 0.0% against 46.0%.

Three results generalise past this panel. The nominal threshold is unusable on
overlapping windows. A feature set assembled from graph statistics can be
very nearly one-dimensional, so its apparent multivariate richness is not real.
And against dependence-change anomalies the one-sided upper-tail test can be
wrong-signed rather than merely weak.

## Data

Daily closes for 84 symbols, 12 December 2016 to 11 December 2026. One index
product, one unresolved symbol and four incomplete histories are dropped,
leaving the 78 complete names the companion studies use, and 2,513 trading
days of log returns.

A day is summarised by the dependency network over a trailing 63-day window,
dated by the window's last day:

- **Graph (7):** mean |correlation|, absorption ratio, second eigenvalue share,
  correlation dispersion, thresholded edge density, degree Gini, edge turnover.
- **Activity (3):** cross-sectional dispersion, mean |return|, tail coincidence.

Baseline is the first 500 feature rows; the remaining 1,888 are out of sample.

## Reproducing

```bash
pip install -e ".[dev]"
python scripts/make_surrogates.py 120    # resumable; writes results/surrogates/
python scripts/run_calibration.py
python scripts/run_detection_power.py
python scripts/run_two_sided.py
python scripts/run_real.py
python scripts/run_crypto.py
python scripts/make_figures.py
pytest
```

Seeds are fixed throughout. `make_surrogates.py` is resumable and must run
first; everything else reads the surrogates it writes, so the calibration
study and the real-data study are calibrated against identical nulls.

## Layout

```
PREREGISTRATION.txt   criteria and six predictions, committed before the first run
FINDINGS.txt          which held, which failed, and what was not predicted
CLAUDE.md             working rules for anyone extending this
src/cybint/
  universe.py         the shared 84-symbol universe (identical across the series)
  data.py             panel loading and the per-day network state
  detect.py           Mahalanobis, covariance estimators, reference distributions
  nulls.py            phase randomisation and circular block shuffling
  surrogates.py       access to the pre-computed surrogate panels
  simulate.py         planted anomalies in two geometries
  crypto.py           the decryption identity and the precondition audit
  validate.py         AUC, TPR at fixed FPR, two-sided scoring, the error floor
scripts/              one script per part of the study
paper/                manuscript, stylesheet, figures, PDF and Word renderings
results/              every table the paper quotes
```

## Honest notes

- **Every threshold on real data is surrogate-calibrated.** The chi-squared,
  Beta and F thresholds are computed and reported because the gap between them
  and the surrogate threshold is a result. None of them decides anything.
- **The windows overlap**, so lag-one autocorrelation of the features runs from
  0.94 to 0.999 and the effective sample size is a small fraction of the row
  count. Significance comes from block bootstraps and surrogate panels, never
  from a nominal p-value.
- **Shrinkage is a precondition.** The unshrunk sample covariance of these
  features cannot be inverted on 37% of clean panels, so Ledoit-Wolf is primary
  everywhere and the intensity is reported with each result.
- **Two of six registered predictions failed** and one held in direction while
  its stated bound failed badly. All are in `FINDINGS.txt` and in the paper.
- **One feature shipped broken** in an early version — `tail_coincidence` was
  constant at 0.0635 by construction. The repair and the reason are recorded in
  the paper rather than quietly fixed.

## Citing

See `CITATION.cff`. The accompanying paper is in `paper/`.

## Licence

MIT. See `LICENSE`.
