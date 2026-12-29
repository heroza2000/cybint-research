"""Surrogates. No exceedance count in this study is reported without one.

A Mahalanobis detector run on overlapping network features will produce
exceedances on data with no anomalies in it at all, for three reasons that
have nothing to do with the market: the features are not Gaussian, the
baseline covariance is estimated, and consecutive observations share all but
one day of their window. The only way to know how many exceedances that
machinery generates on its own is to run it on data where the answer is known
to be none.

Two surrogates, answering different questions.

``phase_randomise``
    Randomises the Fourier phases of each name's return series independently.
    Each name keeps its own power spectrum, so its volatility clustering and
    autocorrelation survive, but the phase scramble destroys dependence
    *between* names. A network feature that still looks eventful on these
    surrogates was never measuring the network.

``circular_block_shuffle``
    Reorders blocks of already-computed feature rows. Within-block
    autocorrelation survives; the ordering of episodes does not. This asks
    whether a result depends on *when* the eventful stretches fall relative
    to the baseline window, which for a detector trained on the first part of
    a sample is not a small question.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["phase_randomise", "phase_randomise_panel", "circular_block_shuffle"]


def phase_randomise(series: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One phase-randomised surrogate of a single series.

    The amplitude spectrum is preserved exactly; the phases are replaced by
    independent uniform draws, with the zero frequency and, for an
    even-length series, the Nyquist frequency left real so the inverse
    transform is real.
    """
    x = np.asarray(series, dtype=float)
    T = x.size
    spectrum = np.fft.rfft(x)
    phases = rng.uniform(0.0, 2.0 * np.pi, spectrum.size)
    phases[0] = 0.0
    if T % 2 == 0:
        phases[-1] = 0.0
    surrogate = np.fft.irfft(np.abs(spectrum) * np.exp(1j * phases), n=T)
    return surrogate


def phase_randomise_panel(
    returns: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """A surrogate panel with every name's spectrum kept and all cross-dependence removed.

    Phases are drawn independently per name. Drawing one phase vector and
    applying it to every name would preserve the cross-correlation structure
    and defeat the purpose; that mistake produces surrogates on which the
    detector fires exactly as often as on the real panel, which reads as a
    reassuring null result and is in fact no test at all.
    """
    values = returns.to_numpy(dtype=float)
    out = np.empty_like(values)
    for j in range(values.shape[1]):
        out[:, j] = phase_randomise(values[:, j], rng)
    return pd.DataFrame(out, index=returns.index, columns=returns.columns)


def circular_block_shuffle(
    X: np.ndarray, block: int, rng: np.random.Generator
) -> np.ndarray:
    """Reassemble the rows of ``X`` from randomly ordered circular blocks.

    Blocks wrap around the end of the sample, so every row is equally likely
    to appear and the surrogate has exactly the same length as the original.
    """
    X = np.asarray(X, dtype=float)
    T = X.shape[0]
    if not 0 < block <= T:
        raise ValueError("block length must lie in (0, T]")
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=n_blocks)
    pieces = [X[(s + np.arange(block)) % T] for s in starts]
    return np.concatenate(pieces, axis=0)[:T]
