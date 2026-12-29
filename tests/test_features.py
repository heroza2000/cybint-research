"""The network features: no look-ahead, no constants, and bounds that hold."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cybint.data import (
    FEATURE_NAMES,
    build_network_features,
    load_panel,
    network_state,
)

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "close_wide.csv"


@pytest.fixture(scope="module")
def panel():
    return load_panel(PANEL)


@pytest.fixture(scope="module")
def features(panel):
    return build_network_features(panel.returns)


def test_panel_is_the_universe_the_companion_studies_use(panel):
    assert len(panel.names) == 78
    assert len(panel) == 2513
    assert "SPY" not in panel.names and "Q" not in panel.names


def test_no_feature_is_constant(features):
    """The bug that shipped once and must not ship again.

    ``tail_coincidence`` was first measured against its own window's fifth
    percentile, which is the same fraction of that window whatever the window
    contains, and it returned 0.0635 on all 2,388 days. A constant column is
    invisible in the formula, obvious in the standard deviation, and fatal to
    the covariance.
    """
    sd = features.X.std(axis=0, ddof=1)
    constant = [name for name, s in zip(FEATURE_NAMES, sd) if s < 1e-12]
    assert not constant, f"constant features: {constant}"


def test_features_use_no_information_from_after_their_own_date(panel, features):
    """Perturbing the tail of the panel must leave every earlier row untouched.

    A feature row is dated by the last day of its window. This is the test
    that the dating is honest rather than merely intended.
    """
    returns = panel.returns.copy()
    cut = len(returns) - 200
    rng = np.random.default_rng(3)
    perturbed = returns.copy()
    perturbed.iloc[cut:] += rng.standard_normal(perturbed.iloc[cut:].shape) * 0.05

    after = build_network_features(perturbed)
    keep = features.dates < returns.index[cut]
    assert keep.sum() > 1000
    assert np.allclose(features.X[keep], after.X[keep], atol=1e-12)
    # and the perturbation did reach the later rows, or the test proves nothing
    assert not np.allclose(features.X[~keep], after.X[~keep])


def test_dates_are_the_last_day_of_each_window(panel, features):
    window = features.window
    assert features.dates[0] == panel.returns.index[2 * window - 1]
    assert features.dates[-1] == panel.returns.index[-1]
    assert features.X.shape[0] == len(panel.returns) - 2 * window + 1


def test_graph_quantities_stay_inside_their_bounds(features):
    f = features.frame()
    assert f.mean_abs_corr.between(0, 1).all()
    assert f.absorption_ratio.between(0, 1).all()
    assert f.eig2_share.between(0, 1).all()
    assert (f.absorption_ratio >= f.eig2_share).all()
    assert f.edge_density.between(0, 1).all()
    assert f.degree_gini.between(0, 1).all()
    assert f.tail_coincidence.between(0, 1).all()


def test_absorption_ratio_rises_when_a_common_factor_is_added():
    """A feature that does not respond to the thing it measures is not a feature."""
    rng = np.random.default_rng(5)
    independent = rng.standard_normal((63, 40))
    common = independent + 2.0 * rng.standard_normal((63, 1))

    low, _, _ = network_state(independent)
    high, _, _ = network_state(common)
    assert high["absorption_ratio"] > low["absorption_ratio"] + 0.2
    assert high["mean_abs_corr"] > low["mean_abs_corr"] + 0.2


def test_degree_gini_is_zero_for_a_regular_graph():
    """Every name coupled to every other is a complete graph, and has no hubs."""
    rng = np.random.default_rng(7)
    factor = rng.standard_normal((63, 1))
    almost_identical = factor + 0.01 * rng.standard_normal((63, 20))
    feats, _, _ = network_state(almost_identical)
    assert feats["edge_density"] == pytest.approx(1.0)
    assert feats["degree_gini"] == pytest.approx(0.0, abs=1e-9)


def test_a_zero_variance_name_in_a_window_is_refused():
    rng = np.random.default_rng(9)
    R = rng.standard_normal((63, 5))
    R[:, 2] = 0.0
    with pytest.raises(ValueError, match="zero variance"):
        network_state(R)


def test_features_are_strongly_autocorrelated_as_the_paper_states(features):
    """The overlap problem is real and the paper's handling of it depends on it."""
    f = features.frame()
    ac1 = f.apply(lambda c: c.autocorr(1))
    assert (ac1 > 0.9).all(), ac1[ac1 <= 0.9]
