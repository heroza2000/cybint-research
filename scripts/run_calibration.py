"""How often each nominal threshold fires on data with no anomalies in it.

Three settings, in increasing order of realism:

1. independent Gaussian features -- the assumption the formulas are derived
   under, included as a check that the implementation is right rather than as
   a result;
2. AR(1) Gaussian features -- the assumption relaxed in the one direction the
   overlapping-window construction forces;
3. phase-randomised surrogates of the real panel, put through the real
   feature pipeline -- same non-normality, same overlap, no cross-sectional
   structure and therefore no anomalies.

Writes results/calibration.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cybint.data import ACTIVITY_FEATURES, FEATURE_NAMES, GRAPH_FEATURES
from cybint.detect import ESTIMATORS, fit_baseline, mahalanobis_sq, threshold
from cybint.simulate import draw_baseline
from cybint.surrogates import feature_set_columns, load_surrogates

NOMINAL = 0.01
REFERENCES = ("chi2", "beta", "f")
BASELINE_ROWS = 500
SEED = 20261228


def _row(setting, estimator, reference, n, p, nominal, achieved, extra=""):
    return {
        "setting": setting,
        "estimator": estimator,
        "reference": reference,
        "n_baseline": n,
        "p": p,
        "nominal_fpr": nominal,
        "achieved_fpr": achieved,
        "inflation": achieved / nominal if nominal > 0 else np.nan,
        "note": extra,
    }


def gaussian_settings(rng: np.random.Generator) -> list[dict]:
    rows: list[dict] = []
    p = 10
    cov = np.eye(p)
    for n in (250, 500, 1000):
        for rho, label in ((0.0, "gaussian_iid"), (0.9, "gaussian_ar09"), (0.99, "gaussian_ar099")):
            train = draw_baseline(n, cov, rng, rho)
            test = draw_baseline(200_000, cov, rng, rho)
            base = fit_baseline(train, "sample")
            d_sq = mahalanobis_sq(test, base)
            for ref in REFERENCES:
                cut = threshold(base, NOMINAL, ref)
                rows.append(_row(label, "sample", ref, n, p, NOMINAL, float((d_sq > cut).mean())))
    return rows


def surrogate_setting(rng: np.random.Generator) -> list[dict]:
    """Run the detector on panels known to contain no joint structure.

    The surrogates are read from disk rather than drawn here, so this script
    and ``run_real.py`` calibrate against identical nulls. Each surrogate
    contributes its own out-of-sample distances and they are pooled, which is
    the right pooling: the question is how often the machinery fires on a
    clean panel, and each panel is one clean panel.

    A baseline that cannot be fitted is counted rather than skipped silently.
    The unshrunk sample covariance of the ten standardised network features is
    rank-deficient on these panels, and how often that happens is reported as
    a result: an estimator that cannot be fitted has no false-positive rate,
    and quietly substituting a pseudo-inverse would manufacture one.
    """
    rows: list[dict] = []
    stack = load_surrogates()
    print(f"  {stack.shape[0]} surrogate panels loaded", flush=True)

    for set_name in ("all", "graph_only", "activity_only"):
        cols = feature_set_columns(set_name)
        p_dim = len(cols)
        for estimator in ESTIMATORS:
            chunks: list[np.ndarray] = []
            probe = None
            failures = 0
            for s_i in range(stack.shape[0]):
                X = stack[s_i][:, cols]
                try:
                    base = fit_baseline(X[:BASELINE_ROWS], estimator)
                except (np.linalg.LinAlgError, ValueError):
                    failures += 1
                    continue
                if probe is None:
                    probe = base
                chunks.append(mahalanobis_sq(X[BASELINE_ROWS:], base))

            if probe is None:
                rows.append(
                    _row(
                        f"surrogate_{set_name}",
                        estimator,
                        "not_estimable",
                        BASELINE_ROWS,
                        p_dim,
                        NOMINAL,
                        np.nan,
                        f"baseline unfittable on all {stack.shape[0]} panels",
                    )
                )
                continue

            d_sq = np.concatenate(chunks)
            np.save(ROOT / "results" / f"null_{set_name}_{estimator}.npy", d_sq)
            for ref in REFERENCES:
                cut = threshold(probe, NOMINAL, ref)
                rows.append(
                    _row(
                        f"surrogate_{set_name}",
                        estimator,
                        ref,
                        BASELINE_ROWS,
                        p_dim,
                        NOMINAL,
                        float((d_sq > cut).mean()),
                        f"{len(chunks)}/{stack.shape[0]} panels fitted; "
                        f"{failures} unfittable; cond={probe.condition_number:.0f}",
                    )
                )
    return rows


def main() -> None:
    rng = np.random.default_rng(SEED)
    (ROOT / "results").mkdir(exist_ok=True)
    print("Gaussian settings...", flush=True)
    rows = gaussian_settings(rng)
    print("Surrogate panels...", flush=True)
    rows.extend(surrogate_setting(rng))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "calibration.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
