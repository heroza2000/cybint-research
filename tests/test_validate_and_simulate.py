"""Metrics and planted data: the parts that decide what counts as a result."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from cybint.detect import fit_baseline, mahalanobis_sq
from cybint.simulate import draw_baseline, inflate_covariance, mean_shift, plant
from cybint.validate import (
    DETECTABLE_AUC,
    DETECTED_TPR,
    OPERATING_FPR,
    bayes_error_two_gaussians,
    empirical_threshold,
    roc_auc,
    tpr_at_fpr,
    two_sided_score,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(41)


def test_the_declared_criteria_are_what_the_preregistration_says():
    """If these drift, every verdict in the paper silently changes."""
    assert OPERATING_FPR == 0.01
    assert DETECTED_TPR == 0.80
    assert DETECTABLE_AUC == 0.70


def test_auc_matches_the_closed_form_for_two_gaussians(rng):
    n = 40_000
    scores = np.concatenate([rng.standard_normal(n), rng.standard_normal(n) + 2.0])
    labels = np.concatenate([np.zeros(n), np.ones(n)])
    assert roc_auc(scores, labels) == pytest.approx(stats.norm.cdf(2.0 / np.sqrt(2)), abs=0.01)


def test_auc_handles_ties_at_the_mid_rank(rng):
    scores = np.array([1.0, 1.0, 1.0, 1.0])
    labels = np.array([0, 0, 1, 1])
    assert roc_auc(scores, labels) == pytest.approx(0.5)


def test_auc_needs_both_classes():
    with pytest.raises(ValueError):
        roc_auc(np.arange(5.0), np.ones(5))


def test_empirical_threshold_delivers_the_requested_rate(rng):
    null = rng.standard_normal(200_000)
    cut = empirical_threshold(null, 0.01)
    assert float((null > cut).mean()) == pytest.approx(0.01, abs=0.001)


def test_mean_shift_lands_at_the_requested_separation(rng):
    """A planted anomaly has to be where it was planted or Part A measures nothing."""
    cov = np.array([[2.0, 0.9], [0.9, 1.0]])
    for delta in (1.0, 3.0, 5.0):
        draws, expected = mean_shift(200_000, cov, delta, rng)
        base = fit_baseline(draw_baseline(50_000, cov, rng), "sample")
        assert float(np.mean(mahalanobis_sq(draws, base))) == pytest.approx(expected, rel=0.05)
        assert expected == pytest.approx(delta**2 + 2, rel=1e-9)


def test_covariance_inflation_moves_no_marginal_mean(rng):
    """The anomaly that a per-feature detector is meant to be blind to."""
    cov = np.array([[1.0, 0.2, 0.1], [0.2, 1.0, 0.15], [0.1, 0.15, 1.0]])
    draws, _ = inflate_covariance(400_000, cov, 0.6, rng)
    assert np.allclose(draws.mean(axis=0), 0.0, atol=0.02)
    assert np.allclose(draws.var(axis=0, ddof=1), np.diag(cov), rtol=0.05)
    off = np.corrcoef(draws, rowvar=False)[np.triu_indices(3, 1)]
    assert (off > 0.5).all()


def test_ar_baseline_keeps_its_marginal_covariance(rng):
    cov = np.array([[1.0, 0.5], [0.5, 2.0]])
    draws = draw_baseline(400_000, cov, rng, ar_rho=0.95)
    assert np.allclose(np.cov(draws, rowvar=False, ddof=1), cov, atol=0.08)
    assert np.corrcoef(draws[:-1, 0], draws[1:, 0])[0, 1] == pytest.approx(0.95, abs=0.02)


def test_two_sided_score_catches_improbably_small_distances(rng):
    """The repair for the wrong-signed test, pinned.

    A one-sided upper-tail test cannot see a sample that sits closer to the
    baseline mean than the baseline itself does. The two-sided score must.
    """
    null = rng.chisquare(10, 200_000)
    shrunken = rng.chisquare(10, 20_000) * 0.25

    one_sided = float((shrunken > empirical_threshold(null, 0.01)).mean())
    two_sided = tpr_at_fpr(two_sided_score(shrunken, null), two_sided_score(null, null))

    # The claim is comparative, and the comparison is not close: the one-sided
    # test is blind to this anomaly by construction, the two-sided test is not.
    # The absolute level is not asserted, because half the false-positive
    # budget goes to the tail where nothing is happening and the achievable
    # rate depends on how far the distances have shrunk.
    assert one_sided < 0.001
    assert two_sided > 0.30
    assert two_sided > 100 * max(one_sided, 1e-5)


def test_bayes_error_floor_is_the_standard_expression():
    assert bayes_error_two_gaussians(0.0) == pytest.approx(0.5)
    assert bayes_error_two_gaussians(2.0) == pytest.approx(stats.norm.cdf(-1.0))
    assert bayes_error_two_gaussians(6.0) < 0.002
    with pytest.raises(ValueError):
        bayes_error_two_gaussians(-1.0)


def test_plant_rejects_an_unknown_geometry(rng):
    with pytest.raises(ValueError, match="unknown geometry"):
        plant(100, 10, np.eye(3), "teleportation", 1.0, rng)
