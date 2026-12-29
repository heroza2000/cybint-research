"""Mahalanobis anomaly detection, and the reference distributions it needs.

The detector is the textbook one:

.. math::  D_M(x)^2 = (x - m)^\\top S^{-1} (x - m)

with ``m`` and ``S`` the mean and covariance of a baseline believed to contain
no anomalies. The hard part is not the statistic, it is the threshold.

Three reference distributions appear in this module and they are not
interchangeable:

``chi2``
    :math:`D^2 \\sim \\chi^2_p`. Correct only when ``m`` and ``S`` are the true
    parameters. It is what practitioners almost always use and it is almost
    always wrong, because the baseline is estimated from a finite sample.

``beta``
    correct for a point that was itself part of the baseline used to estimate
    ``m`` and ``S``:
    :math:`\\frac{n}{(n-1)^2} D^2 \\sim \\mathrm{Beta}(p/2, (n-p-1)/2)`.
    Note this distribution is bounded above by :math:`(n-1)^2/n`; an in-sample
    point cannot be arbitrarily far from a mean it helped define.

``f``
    correct for a point held out of the baseline, which is the operational
    case:
    :math:`\\frac{n(n-p)}{p(n+1)(n-1)} D^2 \\sim F(p, n-p)`.

All three assume the features are multivariate normal. Network-state features
are not, and the gap between the nominal and the achieved false-positive rate
is measured rather than assumed -- see :mod:`cybint.nulls` and
``scripts/run_calibration.py``.

**Everything is computed in standardised units.** The features of this study
differ in scale by three orders of magnitude -- a correlation of 0.34 beside a
daily dispersion of 0.018 -- and a covariance matrix built from them directly
has eigenvalues spanning so wide a range that it is numerically singular while
being of full rank. Dividing each feature by its baseline standard deviation
before forming the covariance leaves the Mahalanobis distance unchanged in
exact arithmetic, because the statistic is invariant to any invertible linear
rescaling, and makes it computable in floating point. The scale is stored on
the fitted baseline and applied to anything scored against it, so the
invariance is not quietly broken by scoring raw features against a
standardised covariance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

__all__ = [
    "Baseline",
    "ESTIMATORS",
    "condition_number",
    "fit_baseline",
    "mahalanobis_sq",
    "threshold",
    "tail_probability",
]

Estimator = Literal["sample", "ledoit_wolf", "diagonal"]

#: Covariance estimators compared in this study.
#:
#: ``diagonal`` is the control that matters. It keeps each feature's variance
#: and throws away every covariance, so it is exactly the detector you get
#: from per-feature z-scores combined without regard to the network. Any
#: claim that the dependency structure carries information has to beat it.
ESTIMATORS: tuple[str, ...] = ("sample", "ledoit_wolf", "diagonal")


@dataclass(frozen=True)
class Baseline:
    """A fitted baseline: the mean, the covariance, and its inverse."""

    mean: np.ndarray
    scale: np.ndarray
    cov: np.ndarray
    precision: np.ndarray
    n: int
    p: int
    estimator: str
    shrinkage: float | None = None
    condition_number: float = float("nan")

    def __post_init__(self) -> None:
        if self.mean.shape != (self.p,):
            raise ValueError("mean must have one entry per feature")
        if self.scale.shape != (self.p,):
            raise ValueError("scale must have one entry per feature")
        if self.cov.shape != (self.p, self.p):
            raise ValueError("covariance must be p by p")
        if self.n <= self.p + 1:
            raise ValueError(
                f"baseline of {self.n} observations cannot support {self.p} "
                "features; the reference distributions require n > p + 1"
            )


def _invert_positive_definite(cov: np.ndarray) -> np.ndarray:
    """Invert a covariance, refusing anything that is not positive definite.

    Returning a pseudo-inverse here would be the single easiest way to publish
    a wrong number: a near-singular covariance makes every Mahalanobis
    distance enormous along the degenerate directions, and the detector then
    flags noise with great confidence. Raise instead.
    """
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals.min() <= 0:  # noqa: SIM108
        raise np.linalg.LinAlgError(
            f"baseline covariance is not positive definite "
            f"(smallest eigenvalue {eigvals.min():.3e}); shrink it or drop "
            "features rather than using a pseudo-inverse"
        )
    condition = eigvals.max() / eigvals.min()
    if condition > 1e10:
        raise np.linalg.LinAlgError(
            f"baseline covariance is numerically singular (condition number "
            f"{condition:.3e})"
        )
    return np.linalg.inv(cov)


def condition_number(cov: np.ndarray) -> float:
    """Ratio of largest to smallest eigenvalue of a covariance.

    Reported with every baseline. On standardised network features it is the
    number that says how close the ten features are to describing one thing.
    """
    eigvals = np.linalg.eigvalsh(np.asarray(cov, dtype=float))
    return float(eigvals.max() / eigvals.min()) if eigvals.min() > 0 else float("inf")


def _ledoit_wolf(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage towards a scaled identity.

    Implemented here rather than imported so the shrinkage intensity is
    visible and reportable; it is a parameter of every result that uses it.
    """
    n, p = X.shape
    centred = X - X.mean(axis=0, keepdims=True)
    sample = centred.T @ centred / n
    mu = np.trace(sample) / p
    target = mu * np.eye(p)

    delta_sq = float(((sample - target) ** 2).sum() / p)
    beta_sq = 0.0
    for i in range(n):
        xi = centred[i : i + 1]
        beta_sq += float((((xi.T @ xi) - sample) ** 2).sum() / p)
    beta_sq /= n**2
    shrinkage = float(np.clip(beta_sq / delta_sq, 0.0, 1.0)) if delta_sq > 0 else 1.0
    cov = shrinkage * target + (1.0 - shrinkage) * sample
    # Rescale to the unbiased convention so n and the reference distributions agree.
    cov *= n / (n - 1)
    return cov, shrinkage


def fit_baseline(X: np.ndarray, estimator: Estimator = "sample") -> Baseline:
    """Estimate a baseline mean and covariance from observations believed normal.

    Parameters
    ----------
    X
        ``(n, p)`` matrix of baseline observations.
    estimator
        One of :data:`ESTIMATORS`.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be two-dimensional")
    n, p = X.shape
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=1)
    if np.any(scale <= 0):
        bad = [int(i) for i in np.flatnonzero(scale <= 0)]
        raise ValueError(f"features {bad} are constant across the baseline")
    Z = (X - mean) / scale
    shrinkage: float | None = None

    if estimator == "sample":
        cov = np.cov(Z, rowvar=False, ddof=1)
    elif estimator == "ledoit_wolf":
        cov, shrinkage = _ledoit_wolf(Z)
    elif estimator == "diagonal":
        # In standardised units this is the identity, which is exactly the
        # point: the diagonal detector is the sum of squared z-scores and
        # knows nothing about the network.
        cov = np.diag(Z.var(axis=0, ddof=1))
    else:
        raise ValueError(f"unknown estimator {estimator!r}; expected one of {ESTIMATORS}")

    cov = np.atleast_2d(cov)
    return Baseline(
        mean=mean,
        scale=scale,
        cov=cov,
        precision=_invert_positive_definite(cov),
        n=n,
        p=p,
        estimator=estimator,
        shrinkage=shrinkage,
        condition_number=condition_number(cov),
    )


def mahalanobis_sq(X: np.ndarray, baseline: Baseline) -> np.ndarray:
    """Squared Mahalanobis distance of each row of ``X`` from ``baseline``.

    Squared, not rooted. The reference distributions are all stated for the
    square, and taking a square root only to square it again inside a
    threshold comparison invites a sign or a factor to go missing.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[1] != baseline.p:
        raise ValueError(
            f"X has {X.shape[1]} features, baseline was fitted on {baseline.p}"
        )
    delta = (X - baseline.mean) / baseline.scale
    return np.einsum("ij,jk,ik->i", delta, baseline.precision, delta)


def threshold(
    baseline: Baseline, alpha: float, reference: Literal["chi2", "beta", "f"]
) -> float:
    """The squared-distance threshold whose nominal false-positive rate is ``alpha``.

    ``reference`` selects which of the three distributions in the module
    docstring is used. The study reports all three because the differences
    between them are a result, not a technicality.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    n, p = baseline.n, baseline.p

    if reference == "chi2":
        return float(stats.chi2.ppf(1.0 - alpha, df=p))
    if reference == "beta":
        if n - p - 1 <= 0:
            raise ValueError("Beta reference needs n > p + 1")
        q = stats.beta.ppf(1.0 - alpha, p / 2.0, (n - p - 1) / 2.0)
        return float(q * (n - 1) ** 2 / n)
    if reference == "f":
        if n - p <= 0:
            raise ValueError("F reference needs n > p")
        q = stats.f.ppf(1.0 - alpha, p, n - p)
        return float(q * p * (n + 1) * (n - 1) / (n * (n - p)))
    raise ValueError(f"unknown reference {reference!r}")


def tail_probability(
    d_sq: np.ndarray, baseline: Baseline, reference: Literal["chi2", "beta", "f"]
) -> np.ndarray:
    """Upper-tail probability of each squared distance under ``reference``.

    These are nominal p-values. On real network features they are not
    calibrated, and the study never uses them as if they were; they are
    reported so the size of the miscalibration can be seen.
    """
    d_sq = np.asarray(d_sq, dtype=float)
    n, p = baseline.n, baseline.p
    if reference == "chi2":
        return np.asarray(stats.chi2.sf(d_sq, df=p), dtype=float)
    if reference == "beta":
        scaled = d_sq * n / (n - 1) ** 2
        return np.asarray(stats.beta.sf(np.clip(scaled, 0, 1), p / 2.0, (n - p - 1) / 2.0), dtype=float)
    if reference == "f":
        scaled = d_sq * n * (n - p) / (p * (n + 1) * (n - 1))
        return np.asarray(stats.f.sf(scaled, p, n - p), dtype=float)
    raise ValueError(f"unknown reference {reference!r}")
