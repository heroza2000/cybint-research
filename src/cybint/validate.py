"""Detection metrics, and the error floor that bounds all of them.

The study pre-declares its criteria in ``CLAUDE.md`` and they are repeated
here as constants so a run cannot quietly use a different number than the
paper reports.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = [
    "OPERATING_FPR",
    "two_sided_score",
    "DETECTED_TPR",
    "DETECTABLE_AUC",
    "roc_auc",
    "tpr_at_fpr",
    "empirical_threshold",
    "achieved_fpr",
    "bayes_error_two_gaussians",
]

#: The false-positive rate every power figure is quoted at. An analyst who
#: must triage the alerts cannot work at 5 percent of 2,388 days.
OPERATING_FPR: float = 0.01

#: Pre-declared: an anomaly class counts as **detected** when the detector
#: reaches this true-positive rate at :data:`OPERATING_FPR`.
DETECTED_TPR: float = 0.80

#: Pre-declared, and weaker: an anomaly class counts as **detectable** when
#: the ranking is this good, whatever happens at a usable threshold.
#: Detectable and detected are different claims and the paper keeps them
#: apart, as the companion study keeps detectable and recoverable apart.
DETECTABLE_AUC: float = 0.70


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve, by the rank-sum identity.

    ``labels`` is 1 for anomalies and 0 for baseline. Ties are handled by the
    mid-rank convention, which matters because a saturated feature produces
    them.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    pos, neg = int((labels == 1).sum()), int((labels == 0).sum())
    if pos == 0 or neg == 0:
        raise ValueError("AUC needs at least one observation of each class")
    ranks = stats.rankdata(scores)
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def empirical_threshold(null_scores: np.ndarray, fpr: float) -> float:
    """The score exceeded by a fraction ``fpr`` of the null distribution.

    This is the threshold the study actually uses on real data. The nominal
    ones from :func:`cybint.detect.threshold` are reported beside it to show
    the size of the gap, not used to make decisions.
    """
    null_scores = np.asarray(null_scores, dtype=float)
    if null_scores.size == 0:
        raise ValueError("empty null distribution")
    return float(np.quantile(null_scores, 1.0 - fpr))


def tpr_at_fpr(
    anomaly_scores: np.ndarray, null_scores: np.ndarray, fpr: float = OPERATING_FPR
) -> float:
    """Fraction of anomalies caught at a threshold calibrated on the null."""
    cut = empirical_threshold(null_scores, fpr)
    return float((np.asarray(anomaly_scores, dtype=float) > cut).mean())


def achieved_fpr(null_scores: np.ndarray, cut: float) -> float:
    """Fraction of a known-clean sample that a threshold flags anyway."""
    return float((np.asarray(null_scores, dtype=float) > cut).mean())


def two_sided_score(d_sq: np.ndarray, null_scores: np.ndarray) -> np.ndarray:
    """Evidence against the baseline in *either* tail of the distance distribution.

    The textbook detector flags a large Mahalanobis distance. That is the right
    test for an anomaly that displaces the mean, and it can be the wrong test
    for one that changes the dependence structure: whether tightening the
    correlations pushes a point further from the baseline mean or pulls it
    closer depends on the baseline's own geometry, and Part A finds a realistic
    geometry in which it pulls it closer. A one-sided upper-tail test then has
    power below chance -- it is not merely weak, it is pointed backwards.

    This score fixes the sign problem without assuming a distribution. Each
    distance is mapped to its percentile in the surrogate null and scored by
    how far that percentile sits from the middle, so an improbably *small*
    distance counts as evidence exactly as an improbably large one does.

    The price is paid in the obvious place: at a fixed total false-positive
    rate the two-sided test spends half its budget on each tail, so against a
    pure mean shift it is strictly worse than the one-sided test. The study
    reports both rather than recommending one.
    """
    d_sq = np.asarray(d_sq, dtype=float)
    null_sorted = np.sort(np.asarray(null_scores, dtype=float))
    percentile = np.searchsorted(null_sorted, d_sq, side="right") / null_sorted.size
    return np.abs(2.0 * percentile - 1.0)


def bayes_error_two_gaussians(separation: float) -> float:
    """Minimum achievable error separating two equal-covariance Gaussians.

    For two classes at Mahalanobis separation :math:`\\delta` with equal prior
    and shared covariance, no rule does better than
    :math:`\\Phi(-\\delta/2)` per class, so the total error rate is
    :math:`2\\Phi(-\\delta/2)/2 = \\Phi(-\\delta/2)`.

    This is the number that makes the comparison with the algebraic half of
    the discipline quantitative rather than rhetorical: modular exponentiation
    with the private exponent in hand inverts with error exactly zero, and no
    amount of estimator work moves this floor.
    """
    if separation < 0:
        raise ValueError("separation cannot be negative")
    return float(stats.norm.cdf(-separation / 2.0))
