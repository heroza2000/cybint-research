"""Planted anomalies, where the answer is known before the detector runs.

Half of this study has ground truth and the working rules say to use it. Any
claim about what the detector can find in the real dependency network should
first be measured where the anomalies were put there on purpose, at a
magnitude chosen rather than estimated.

Two anomaly geometries, because they are not equally easy and the realistic
one is the harder one.

**Mean shift.** The feature vector moves a known Mahalanobis distance from
the baseline mean. This is the case the textbook formula is written for.

**Covariance inflation.** The mean does not move at all; the dependence
between features tightens. Every feature stays at its usual level and the
*joint* configuration becomes improbable. This is what a market stress
episode actually looks like, and what a per-feature z-score cannot see by
construction.

The baseline can be generated with AR(1) dependence so the cost of
autocorrelation can be measured here, where the truth is known, rather than
inferred from the real panel where it cannot be separated from everything
else.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["PlantedSample", "draw_baseline", "mean_shift", "inflate_covariance", "plant"]


@dataclass(frozen=True)
class PlantedSample:
    """Baseline draws, anomaly draws, and the parameters that made them."""

    baseline: np.ndarray
    anomalies: np.ndarray
    geometry: str
    magnitude: float
    expected_d_sq: float
    ar_rho: float


def _cholesky(cov: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - guard
        raise np.linalg.LinAlgError(
            "covariance passed to the simulator is not positive definite"
        ) from exc


def draw_baseline(
    n: int, cov: np.ndarray, rng: np.random.Generator, ar_rho: float = 0.0
) -> np.ndarray:
    """``n`` baseline observations with marginal covariance ``cov``.

    With ``ar_rho`` nonzero the series follows
    ``x_t = rho * x_{t-1} + sqrt(1 - rho^2) * e_t``, which leaves the marginal
    covariance equal to ``cov`` while giving consecutive observations the
    stated correlation. Marginal covariance is held fixed on purpose: it
    isolates the effect of dependence from the effect of scale, so a drop in
    power can be attributed to one and not the other.
    """
    if not -1.0 < ar_rho < 1.0:
        raise ValueError("ar_rho must lie strictly inside (-1, 1)")
    L = _cholesky(np.asarray(cov, dtype=float))
    p = L.shape[0]
    innovations = rng.standard_normal((n, p)) @ L.T
    if ar_rho == 0.0:
        return innovations
    out = np.empty_like(innovations)
    out[0] = innovations[0]
    scale = np.sqrt(1.0 - ar_rho**2)
    for t in range(1, n):
        out[t] = ar_rho * out[t - 1] + scale * innovations[t]
    return out


def mean_shift(
    n: int,
    cov: np.ndarray,
    delta: float,
    rng: np.random.Generator,
    ar_rho: float = 0.0,
) -> tuple[np.ndarray, float]:
    """``n`` anomalies displaced exactly ``delta`` Mahalanobis units.

    The direction is drawn uniformly on the Mahalanobis unit sphere, so no
    result depends on the anomaly conveniently lying along a principal axis of
    the baseline. Returns the draws and the expected squared distance, which
    is ``delta**2 + p`` -- the displacement plus the dispersion the anomalies
    carry in their own right.
    """
    cov = np.asarray(cov, dtype=float)
    L = _cholesky(cov)
    p = L.shape[0]
    direction = rng.standard_normal(p)
    direction /= np.linalg.norm(direction)
    offset = delta * (L @ direction)
    draws = draw_baseline(n, cov, rng, ar_rho) + offset
    return draws, float(delta**2 + p)


def inflate_covariance(
    n: int,
    cov: np.ndarray,
    factor: float,
    rng: np.random.Generator,
    ar_rho: float = 0.0,
) -> tuple[np.ndarray, float]:
    """``n`` anomalies with the baseline mean and a tightened dependence structure.

    The correlation matrix is pushed towards all-ones by ``factor`` while each
    marginal variance is held at its baseline value. Nothing about any single
    feature's distribution changes; only the joint configuration does. The
    expected squared distance is ``trace(S^-1 S_anomaly)``, which is reported
    so this geometry can be placed on the same axis as a mean shift.
    """
    cov = np.asarray(cov, dtype=float)
    if not 0.0 <= factor < 1.0:
        raise ValueError("factor must lie in [0, 1)")
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    tightened = (1.0 - factor) * corr + factor * np.ones_like(corr)
    np.fill_diagonal(tightened, 1.0)
    cov_anom = tightened * np.outer(sd, sd)
    draws = draw_baseline(n, cov_anom, rng, ar_rho)
    expected = float(np.trace(np.linalg.solve(cov, cov_anom)))
    return draws, expected


def plant(
    n_baseline: int,
    n_anomaly: int,
    cov: np.ndarray,
    geometry: str,
    magnitude: float,
    rng: np.random.Generator,
    ar_rho: float = 0.0,
) -> PlantedSample:
    """Draw a baseline and a matching anomaly set of the requested geometry."""
    baseline = draw_baseline(n_baseline, cov, rng, ar_rho)
    if geometry == "mean_shift":
        anomalies, expected = mean_shift(n_anomaly, cov, magnitude, rng, ar_rho)
    elif geometry == "covariance_inflation":
        anomalies, expected = inflate_covariance(n_anomaly, cov, magnitude, rng, ar_rho)
    else:
        raise ValueError(f"unknown geometry {geometry!r}")
    return PlantedSample(
        baseline=baseline,
        anomalies=anomalies,
        geometry=geometry,
        magnitude=float(magnitude),
        expected_d_sq=expected,
        ar_rho=float(ar_rho),
    )
