"""The detector's invariants, and the failures it must refuse to paper over."""

from __future__ import annotations

import numpy as np
import pytest

from cybint.detect import (
    ESTIMATORS,
    condition_number,
    fit_baseline,
    mahalanobis_sq,
    tail_probability,
    threshold,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(11)


def test_mahalanobis_is_invariant_to_rescaling_features(rng):
    """Scaling a feature must not change any distance.

    The whole justification for standardising inside ``fit_baseline`` is that
    it changes nothing mathematically. If this ever fails, the scale is being
    applied on one side only and every reported distance is wrong.
    """
    X = rng.standard_normal((400, 6)) @ np.triu(np.ones((6, 6)))
    scale = np.array([1.0, 1e3, 1e-3, 7.0, 1e6, 0.25])

    base_a = fit_baseline(X[:300], "sample")
    base_b = fit_baseline(X[:300] * scale, "sample")
    d_a = mahalanobis_sq(X[300:], base_a)
    d_b = mahalanobis_sq(X[300:] * scale, base_b)
    assert np.allclose(d_a, d_b, rtol=1e-8)


def test_diagonal_estimator_is_the_sum_of_squared_z_scores(rng):
    """The control has to be the thing it claims to be.

    The diagonal detector is meant to be exactly what you get from per-feature
    z-scores with no knowledge of the network. If it is anything else, the
    comparison that justifies the whole multivariate apparatus is not the
    comparison the paper says it is.
    """
    X = rng.standard_normal((500, 8)) * np.array([1, 5, 0.1, 2, 3, 1, 4, 0.5])
    base = fit_baseline(X[:400], "diagonal")
    z = (X[400:] - X[:400].mean(axis=0)) / X[:400].std(axis=0, ddof=1)
    assert np.allclose(mahalanobis_sq(X[400:], base), (z**2).sum(axis=1))


def test_singular_covariance_raises_rather_than_pseudo_inverting(rng):
    """A duplicated feature must stop the fit, not be silently absorbed.

    Returning a pseudo-inverse here is the single easiest way to publish a
    wrong number: along a degenerate direction every distance becomes enormous
    and the detector flags noise with great confidence.
    """
    X = rng.standard_normal((300, 4))
    X = np.column_stack([X, X[:, 0]])  # exact duplicate
    with pytest.raises(np.linalg.LinAlgError):
        fit_baseline(X, "sample")


def test_constant_feature_raises(rng):
    """A column that cannot vary is worse than no column at all."""
    X = np.column_stack([rng.standard_normal((200, 3)), np.full(200, 0.5)])
    with pytest.raises(ValueError, match="constant"):
        fit_baseline(X, "sample")


def test_baseline_smaller_than_the_reference_distributions_allow_raises(rng):
    with pytest.raises(ValueError, match="cannot support"):
        fit_baseline(rng.standard_normal((9, 8)), "sample")


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_every_estimator_fits_well_conditioned_data(rng, estimator):
    base = fit_baseline(rng.standard_normal((400, 5)), estimator)
    assert base.estimator == estimator
    assert np.isfinite(base.condition_number)
    assert base.condition_number >= 1.0 - 1e-9


def test_f_reference_is_the_best_calibrated_out_of_sample(rng):
    """On exactly Gaussian independent data the F threshold should hit nominal.

    This pins the claim the calibration study rests on. Chi-squared ignores
    that the baseline was estimated and over-rejects; the F reference accounts
    for it. If this inverts, Section V of the paper is measuring something
    else.
    """
    train = rng.standard_normal((500, 10))
    test = rng.standard_normal((400_000, 10))
    base = fit_baseline(train, "sample")
    d_sq = mahalanobis_sq(test, base)

    achieved = {
        ref: float((d_sq > threshold(base, 0.01, ref)).mean())
        for ref in ("chi2", "beta", "f")
    }
    assert abs(achieved["f"] - 0.01) < abs(achieved["chi2"] - 0.01)
    assert achieved["f"] == pytest.approx(0.01, abs=0.003)


def test_thresholds_are_ordered_and_tail_probabilities_agree_with_them(rng):
    base = fit_baseline(rng.standard_normal((300, 6)), "sample")
    for ref in ("chi2", "beta", "f"):
        cut = threshold(base, 0.05, ref)
        p = tail_probability(np.array([cut]), base, ref)[0]
        assert p == pytest.approx(0.05, rel=1e-6)
        assert threshold(base, 0.01, ref) > cut


def test_beta_reference_is_bounded_as_the_theory_says(rng):
    """An in-sample point cannot be arbitrarily far from a mean it helped define."""
    n, p = 200, 5
    base = fit_baseline(rng.standard_normal((n, p)), "sample")
    assert threshold(base, 1e-9, "beta") < (n - 1) ** 2 / n


def test_condition_number_of_the_identity_is_one():
    assert condition_number(np.eye(7)) == pytest.approx(1.0)
