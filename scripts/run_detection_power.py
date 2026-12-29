"""Part A: what the detector finds when the anomalies were planted on purpose.

Power is measured against the criteria fixed in PREREGISTRATION.txt:
detected at TPR >= 0.80 and FPR = 0.01, detectable at AUC >= 0.70. The
threshold is always calibrated on a held-out clean sample rather than taken
from a nominal distribution, so a power figure here is never inflated by the
miscalibration measured in run_calibration.py.

Four axes, varied one at a time around a reference cell
(n_baseline = 500, p = 10, rho = 0, sample covariance):

  separation  how far the anomaly sits from the baseline
  estimator   sample / Ledoit-Wolf / diagonal
  dimension   p = 5, 10, 20
  dependence  AR(1) rho = 0, 0.9, 0.99 in both baseline and anomalies

Writes results/detection_power.csv.
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cybint.data import build_network_features, load_panel
from cybint.detect import fit_baseline, mahalanobis_sq
from cybint.simulate import draw_baseline, plant
from cybint.validate import DETECTABLE_AUC, DETECTED_TPR, OPERATING_FPR, roc_auc, tpr_at_fpr

SEED = 20261228
REPLICATES = 30
N_ANOMALY = 400
N_CLEAN_HELDOUT = 20_000

# Ledoit-Wolf is the reference estimator, not a refinement of one. The
# unshrunk sample covariance of ten standardised network features is
# rank-deficient on a third of the surrogate panels (run_calibration.py), so
# it cannot serve as the baseline against which the other axes are varied.
REF_N, REF_P, REF_RHO, REF_EST = 500, 10, 0.0, "ledoit_wolf"
SHIFTS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
INFLATIONS = (0.05, 0.10, 0.20, 0.30, 0.50, 0.70)


def decaying_cov(p: int, rho: float = 0.7) -> np.ndarray:
    """Correlation decaying with feature distance -- a generic dependent baseline."""
    idx = np.arange(p)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def real_feature_cov() -> np.ndarray:
    """The covariance of the real network features, standardised to a correlation.

    Used for the reference cell so that the planted geometry is the geometry
    the real detector actually faces, rather than a convenient one. It is
    computed from the whole sample on purpose: it parameterises a simulation
    and is not used to make any claim about the data, so there is nothing for
    look-ahead to contaminate.
    """
    panel = load_panel(ROOT / "data" / "close_wide.csv")
    X = build_network_features(panel.returns).X
    cov = np.cov(X, rowvar=False, ddof=1)
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


def one_cell(cov, geometry, magnitude, estimator, n_baseline, rho, rng):
    """One grid cell, averaged over replicates.

    A replicate whose baseline cannot be fitted is counted, not dropped
    silently: the failure rate is part of what distinguishes the estimators,
    and averaging only over the replicates that happened to work would report
    the unshrunk sample covariance as better than it is.
    """
    aucs, tprs, expected = [], [], []
    failures = 0
    for _ in range(REPLICATES):
        sample = plant(n_baseline, N_ANOMALY, cov, geometry, magnitude, rng, rho)
        try:
            base = fit_baseline(sample.baseline, estimator)
        except (np.linalg.LinAlgError, ValueError):
            failures += 1
            continue
        clean = draw_baseline(N_CLEAN_HELDOUT, cov, rng, rho)
        d_clean = mahalanobis_sq(clean, base)
        d_anom = mahalanobis_sq(sample.anomalies, base)
        scores = np.concatenate([d_clean[: N_ANOMALY * 5], d_anom])
        labels = np.concatenate([np.zeros(min(N_ANOMALY * 5, d_clean.size)), np.ones(N_ANOMALY)])
        aucs.append(roc_auc(scores, labels))
        tprs.append(tpr_at_fpr(d_anom, d_clean, OPERATING_FPR))
        expected.append(sample.expected_d_sq)
    if not aucs:
        return {
            "geometry": geometry, "magnitude": magnitude, "estimator": estimator,
            "n_baseline": n_baseline, "p": cov.shape[0], "ar_rho": rho,
            "expected_d_sq": np.nan, "auc": np.nan, "auc_se": np.nan,
            "tpr_at_1pct": np.nan, "tpr_se": np.nan, "detected": False,
            "detectable": False, "fit_failures": failures,
        }
    auc, tpr = float(np.mean(aucs)), float(np.mean(tprs))
    return {
        "geometry": geometry,
        "magnitude": magnitude,
        "estimator": estimator,
        "n_baseline": n_baseline,
        "p": cov.shape[0],
        "ar_rho": rho,
        "expected_d_sq": float(np.mean(expected)),
        "auc": auc,
        "auc_se": float(np.std(aucs, ddof=1) / np.sqrt(REPLICATES)),
        "tpr_at_1pct": tpr,
        "tpr_se": float(np.std(tprs, ddof=1) / np.sqrt(REPLICATES)),
        "detected": bool(tpr >= DETECTED_TPR),
        "detectable": bool(auc >= DETECTABLE_AUC),
        "fit_failures": failures,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    cov_real = real_feature_cov()
    rows: list[dict] = []

    print("separation x estimator, on the real feature covariance", flush=True)
    for geometry, mags in (("mean_shift", SHIFTS), ("covariance_inflation", INFLATIONS)):
        for mag, est in product(mags, ("sample", "ledoit_wolf", "diagonal")):
            r = one_cell(cov_real, geometry, mag, est, REF_N, REF_RHO, rng)
            if r:
                r["axis"] = "separation_x_estimator"
                rows.append(r)

    print("baseline length", flush=True)
    for n, geometry, mag in product((125, 250, 500, 1000, 2000),
                                    ("mean_shift", "covariance_inflation"),
                                    (3.0, 0.20)):
        if (geometry == "mean_shift") != (mag == 3.0):
            continue
        r = one_cell(cov_real, geometry, mag, REF_EST, n, REF_RHO, rng)
        if r:
            r["axis"] = "baseline_length"
            rows.append(r)

    print("dimension", flush=True)
    for p, geometry, mag in product((5, 10, 20, 40),
                                    ("mean_shift", "covariance_inflation"),
                                    (3.0, 0.20)):
        if (geometry == "mean_shift") != (mag == 3.0):
            continue
        r = one_cell(decaying_cov(p), geometry, mag, REF_EST, REF_N, REF_RHO, rng)
        if r:
            r["axis"] = "dimension"
            rows.append(r)

    print("dependence", flush=True)
    for rho, geometry, mag in product((0.0, 0.5, 0.9, 0.99),
                                      ("mean_shift", "covariance_inflation"),
                                      (3.0, 0.20)):
        if (geometry == "mean_shift") != (mag == 3.0):
            continue
        r = one_cell(cov_real, geometry, mag, REF_EST, REF_N, rho, rng)
        if r:
            r["axis"] = "dependence"
            rows.append(r)

    out = pd.DataFrame(rows)
    cols = ["axis", "geometry", "magnitude", "estimator", "n_baseline", "p", "ar_rho",
            "expected_d_sq", "auc", "auc_se", "tpr_at_1pct", "tpr_se", "detected",
            "detectable", "fit_failures"]
    out = out[cols]
    out.to_csv(ROOT / "results" / "detection_power.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
