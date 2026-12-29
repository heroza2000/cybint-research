"""Does scoring both tails repair the sign problem Part A found?

Run on both anomaly geometries and both baseline geometries, because the
answer is different in each and the difference is the finding.

Writes results/two_sided.csv.
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cybint.detect import fit_baseline, mahalanobis_sq
from cybint.simulate import draw_baseline, plant
from cybint.validate import OPERATING_FPR, roc_auc, tpr_at_fpr, two_sided_score

sys.path.insert(0, str(ROOT / "scripts"))
from run_detection_power import decaying_cov, real_feature_cov  # noqa: E402

SEED = 20261228
REPLICATES = 30
N_ANOMALY = 400
N_CLEAN = 20_000
ESTIMATOR = "ledoit_wolf"
N_BASELINE = 500


def main() -> None:
    rng = np.random.default_rng(SEED)
    covs = {"real_feature_geometry": real_feature_cov(), "decaying_rho07": decaying_cov(10)}
    cases = [("mean_shift", 3.0), ("covariance_inflation", 0.20), ("covariance_inflation", 0.50)]
    rows = []

    for (cov_name, cov), (geometry, magnitude) in product(covs.items(), cases):
        one_auc, two_auc, one_tpr, two_tpr = [], [], [], []
        for _ in range(REPLICATES):
            sample = plant(N_BASELINE, N_ANOMALY, cov, geometry, magnitude, rng)
            base = fit_baseline(sample.baseline, ESTIMATOR)
            clean = draw_baseline(N_CLEAN, cov, rng)
            d_clean = mahalanobis_sq(clean, base)
            d_anom = mahalanobis_sq(sample.anomalies, base)

            # A second clean sample calibrates the two-sided percentile map, so
            # the map is not fitted on the same draws it is evaluated against.
            d_cal = mahalanobis_sq(draw_baseline(N_CLEAN, cov, rng), base)
            t_clean = two_sided_score(d_clean, d_cal)
            t_anom = two_sided_score(d_anom, d_cal)

            n_neg = min(N_ANOMALY * 5, d_clean.size)
            labels = np.concatenate([np.zeros(n_neg), np.ones(N_ANOMALY)])
            one_auc.append(roc_auc(np.concatenate([d_clean[:n_neg], d_anom]), labels))
            two_auc.append(roc_auc(np.concatenate([t_clean[:n_neg], t_anom]), labels))
            one_tpr.append(tpr_at_fpr(d_anom, d_clean, OPERATING_FPR))
            two_tpr.append(tpr_at_fpr(t_anom, t_clean, OPERATING_FPR))

        rows.append({
            "baseline_geometry": cov_name,
            "geometry": geometry,
            "magnitude": magnitude,
            "auc_one_sided": float(np.mean(one_auc)),
            "auc_two_sided": float(np.mean(two_auc)),
            "tpr_one_sided": float(np.mean(one_tpr)),
            "tpr_two_sided": float(np.mean(two_tpr)),
            "auc_gain": float(np.mean(two_auc) - np.mean(one_auc)),
            "tpr_gain": float(np.mean(two_tpr) - np.mean(one_tpr)),
        })

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "two_sided.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
