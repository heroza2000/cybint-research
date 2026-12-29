"""Surrogates must destroy exactly what they claim to destroy, and keep the rest."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cybint.nulls import circular_block_shuffle, phase_randomise, phase_randomise_panel


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(23)


def test_phase_randomisation_preserves_the_power_spectrum(rng):
    x = np.cumsum(rng.standard_normal(1024)) * 0.01
    y = phase_randomise(x, rng)
    assert np.allclose(np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(y)))
    assert np.isrealobj(y)
    assert y.shape == x.shape


def test_phase_randomisation_changes_the_series(rng):
    x = np.cumsum(rng.standard_normal(512))
    assert not np.allclose(x, phase_randomise(x, rng))


def test_panel_surrogates_destroy_cross_correlation(rng):
    """The mistake this guards against produces a null that is no test at all.

    Drawing one phase vector and applying it to every name preserves the
    cross-correlation structure exactly. The detector then fires on the
    surrogates as often as on the real panel, which reads as a reassuring null
    result and establishes nothing.
    """
    T, N = 1024, 12
    common = rng.standard_normal((T, 1))
    panel = pd.DataFrame(
        common + 0.3 * rng.standard_normal((T, N)),
        index=pd.RangeIndex(T),
        columns=[f"n{i}" for i in range(N)],
    )
    iu = np.triu_indices(N, k=1)
    before = np.abs(np.corrcoef(panel.to_numpy(), rowvar=False)[iu]).mean()
    after = np.abs(
        np.corrcoef(phase_randomise_panel(panel, rng).to_numpy(), rowvar=False)[iu]
    ).mean()
    assert before > 0.8
    assert after < 0.15


def test_panel_surrogates_keep_each_name_s_own_spectrum(rng):
    T, N = 512, 5
    panel = pd.DataFrame(rng.standard_normal((T, N)))
    surrogate = phase_randomise_panel(panel, rng)
    for j in range(N):
        assert np.allclose(
            np.abs(np.fft.rfft(panel.iloc[:, j].to_numpy())),
            np.abs(np.fft.rfft(surrogate.iloc[:, j].to_numpy())),
        )


def test_block_shuffle_keeps_length_and_draws_from_the_original(rng):
    X = np.arange(100, dtype=float).reshape(-1, 1)
    out = circular_block_shuffle(X, 10, rng)
    assert out.shape == X.shape
    assert set(np.unique(out)).issubset(set(np.unique(X)))


def test_block_shuffle_preserves_short_range_structure(rng):
    """Blocks exist so that autocorrelation survives the shuffle."""
    x = np.cumsum(rng.standard_normal(2000)).reshape(-1, 1)
    blocked = circular_block_shuffle(x, 200, rng).ravel()
    pointwise = circular_block_shuffle(x, 1, rng).ravel()
    ac = lambda v: float(np.corrcoef(v[:-1], v[1:])[0, 1])  # noqa: E731
    assert ac(blocked) > 0.8
    assert abs(ac(pointwise)) < 0.2


def test_block_length_must_be_sane(rng):
    with pytest.raises(ValueError):
        circular_block_shuffle(np.zeros((10, 1)), 0, rng)
    with pytest.raises(ValueError):
        circular_block_shuffle(np.zeros((10, 1)), 11, rng)
