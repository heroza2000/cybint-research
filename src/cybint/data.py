"""The panel, and the per-day network state computed from it.

The unit of observation in this study is a **day**, not a name. That is what
separates it from the companion pattern-recognition study on the same panel,
where a name was a point in feature space and the question was which class it
belonged to. Here a day is a point in feature space and the question is
whether it belongs to the baseline at all.

A day is summarised by the state of the dependency network among the names
over a trailing window: how tightly the names move together, how concentrated
that co-movement is, how the graph is wired, and how much it has rewired
since the previous window. Seven of the ten features are properties of the
correlation graph; three are activity levels, the market analogue of traffic
volume.

Two facts about the construction have to be stated because every result
depends on them.

**The windows overlap.** Consecutive observations share all but one day of
their data, so the feature series are strongly autocorrelated and the
effective number of independent observations is far smaller than the number
of rows. No nominal p-value in this study is trusted on that account; see
:mod:`cybint.nulls`.

**The correlation matrix is rank-deficient.** With 78 names and a 63-day
window the sample correlation matrix has rank at most 62, and its leading
eigenvalue is biased upward by the dimension-to-sample ratio alone. The
absorption ratio is therefore never interpreted against zero; it is
interpreted against the value the same estimator returns on
cross-sectionally independent surrogates of the same shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .universe import NON_SINGLE_NAME, SECTORS, UNRESOLVED

__all__ = [
    "FEATURE_NAMES",
    "GRAPH_FEATURES",
    "ACTIVITY_FEATURES",
    "DEFAULT_WINDOW",
    "EDGE_THRESHOLD",
    "TAIL_Z",
    "Panel",
    "NetworkFeatures",
    "load_panel",
    "network_state",
    "build_network_features",
]

#: Trailing window, in trading days, over which the dependency network is
#: measured. A quarter. Short enough that a regime change shows up within one
#: window, long enough that a pairwise correlation is not pure noise.
DEFAULT_WINDOW: int = 63

#: Correlation above which a pair counts as an edge of the thresholded graph.
EDGE_THRESHOLD: float = 0.5

#: How many standard deviations below zero a return must fall, measured
#: against the preceding window's dispersion, to count as a tail day.
TAIL_Z: float = 1.645

#: Properties of the correlation graph itself.
GRAPH_FEATURES: tuple[str, ...] = (
    "mean_abs_corr",
    "absorption_ratio",
    "eig2_share",
    "corr_dispersion",
    "edge_density",
    "degree_gini",
    "edge_turnover",
)

#: Activity levels -- the market analogue of traffic volume and burstiness.
ACTIVITY_FEATURES: tuple[str, ...] = (
    "cross_sec_dispersion",
    "mean_abs_return",
    "tail_coincidence",
)

FEATURE_NAMES: tuple[str, ...] = GRAPH_FEATURES + ACTIVITY_FEATURES


@dataclass(frozen=True)
class Panel:
    """Daily closes and the log returns derived from them."""

    dates: pd.DatetimeIndex
    closes: pd.DataFrame
    returns: pd.DataFrame

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.returns.columns)

    def __len__(self) -> int:
        return len(self.returns)


@dataclass(frozen=True)
class NetworkFeatures:
    """One row per day, one column per feature."""

    X: np.ndarray
    dates: pd.DatetimeIndex
    feature_names: tuple[str, ...]
    window: int

    def __post_init__(self) -> None:
        if self.X.shape[0] != len(self.dates):
            raise ValueError("one row per day")
        if self.X.shape[1] != len(self.feature_names):
            raise ValueError("one column per feature")
        if not np.isfinite(self.X).all():
            raise ValueError("feature matrix contains non-finite values")

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.X, index=self.dates, columns=list(self.feature_names))


def load_panel(
    path: str | Path,
    *,
    drop_non_single_names: bool = True,
    require_complete: bool = True,
) -> Panel:
    """Read the wide close panel and derive log returns.

    ``require_complete`` keeps only names with no missing close over the whole
    window. On this panel that is 78 of 84, the same 78 the companion studies
    use, and the six it drops are names that listed or were acquired partway
    through. A network feature is a cross-sectional quantity, so a name that
    appears halfway through would change the number of nodes mid-sample and
    move every graph statistic for reasons that have nothing to do with the
    market. Dropping them is the conservative choice and its cost is that the
    names with the most unusual histories are the ones removed.
    """
    frame = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    dates = pd.DatetimeIndex(frame["date"])
    closes = frame.drop(columns=["date"])
    closes.index = dates

    drop: set[str] = set()
    if drop_non_single_names:
        drop |= set(NON_SINGLE_NAME) | set(UNRESOLVED)
    closes = closes.drop(columns=[c for c in drop if c in closes.columns])

    if require_complete:
        complete = [c for c in closes.columns if closes[c].notna().all()]
        closes = closes[complete]

    returns = np.log(closes).diff().iloc[1:]
    return Panel(dates=pd.DatetimeIndex(returns.index), closes=closes, returns=returns)


def _gini(values: np.ndarray) -> float:
    """Gini coefficient of a non-negative vector.

    Used on node degrees, where it answers whether the edges of the graph are
    spread evenly over the names or concentrated on a few hubs. Zero for a
    regular graph, approaching one when all edges touch one node.
    """
    v = np.sort(np.asarray(values, dtype=float))
    if v.size == 0 or v.sum() <= 0:
        return 0.0
    n = v.size
    index = np.arange(1, n + 1)
    return float((2.0 * (index * v).sum()) / (n * v.sum()) - (n + 1.0) / n)


def network_state(
    window_returns: np.ndarray,
    *,
    previous_corr: np.ndarray | None = None,
    reference_sd: np.ndarray | None = None,
    edge_threshold: float = EDGE_THRESHOLD,
    tail_z: float = TAIL_Z,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Summarise one window of returns as a network state.

    Parameters
    ----------
    window_returns
        ``(W, N)`` array: ``W`` days of returns for ``N`` names.
    previous_corr
        The correlation matrix of the preceding non-overlapping window, used
        for ``edge_turnover``. ``None`` yields a turnover of zero, which is
        why :func:`build_network_features` discards the first window rather
        than reporting it.
    reference_sd
        Per-name standard deviation estimated from the **preceding** window,
        used to decide what counts as a tail day. Measuring the tail against
        the current window's own dispersion would make the feature constant:
        a fixed quantile of a window is the same fraction of that window by
        definition. Falls back to the current window's dispersion when not
        supplied, which is weaker but still varies with the shape of the
        return distribution.

    Returns
    -------
    The feature dictionary, the correlation matrix, and the per-name standard
    deviation, so the caller can pass both back for the next window without
    recomputing them.
    """
    R = np.asarray(window_returns, dtype=float)
    W, N = R.shape
    if W < 3 or N < 3:
        raise ValueError("window must hold at least 3 days and 3 names")

    sd = R.std(axis=0, ddof=1)
    if np.any(sd <= 0):
        raise ValueError("a name has zero variance in this window")
    corr = np.corrcoef(R, rowvar=False)
    np.fill_diagonal(corr, 1.0)

    iu = np.triu_indices(N, k=1)
    off = corr[iu]

    eigvals = np.linalg.eigvalsh(corr)[::-1]
    total = float(eigvals.sum())

    adjacency = (np.abs(corr) > edge_threshold).astype(float)
    np.fill_diagonal(adjacency, 0.0)
    degrees = adjacency.sum(axis=1)

    if previous_corr is None:
        turnover = 0.0
    else:
        turnover = float(np.mean(np.abs(off - previous_corr[iu])))

    # A name is in its left tail on a day if its return falls below
    # ``-tail_z`` times the dispersion it had going into the window.
    # Coincidence is the mean, over days, of the fraction of names
    # simultaneously in that state: the market analogue of many hosts
    # beaconing at once.
    scale = sd if reference_sd is None else np.asarray(reference_sd, dtype=float)
    if np.any(scale <= 0):
        raise ValueError("reference dispersion must be strictly positive")
    in_tail = R < (-tail_z * scale)
    tail_coincidence = float(in_tail.mean(axis=1).mean())

    features = {
        "mean_abs_corr": float(np.mean(np.abs(off))),
        "absorption_ratio": float(eigvals[0] / total),
        "eig2_share": float(eigvals[1] / total),
        "corr_dispersion": float(np.std(off, ddof=1)),
        "edge_density": float(adjacency.sum() / (N * (N - 1))),
        "degree_gini": _gini(degrees),
        "edge_turnover": turnover,
        "cross_sec_dispersion": float(np.mean(R.std(axis=1, ddof=1))),
        "mean_abs_return": float(np.mean(np.abs(R))),
        "tail_coincidence": tail_coincidence,
    }
    return features, corr, sd


def build_network_features(
    returns: pd.DataFrame,
    *,
    window: int = DEFAULT_WINDOW,
    edge_threshold: float = EDGE_THRESHOLD,
) -> NetworkFeatures:
    """Compute the network state for every day with a full trailing window.

    The first ``2 * window - 1`` days are consumed: one window to measure the
    network and one more before it to give ``edge_turnover`` something to
    compare against. A feature row is dated by the **last** day of its window,
    so no row uses information from after its own date.
    """
    values = returns.to_numpy(dtype=float)
    T, N = values.shape
    if T < 2 * window:
        raise ValueError(f"need at least {2 * window} days, have {T}")

    rows: list[list[float]] = []
    dates: list[pd.Timestamp] = []
    index = returns.index

    # Walk forward one day at a time, carrying the previous window's
    # correlation matrix and dispersion rather than recomputing them.
    prev_corr: np.ndarray | None = None
    prev_sd: np.ndarray | None = None
    for end in range(window, T + 1):
        current = values[end - window : end]
        feats, corr, sd = network_state(
            current,
            previous_corr=prev_corr,
            reference_sd=prev_sd,
            edge_threshold=edge_threshold,
        )
        if end >= 2 * window:
            rows.append([feats[name] for name in FEATURE_NAMES])
            dates.append(index[end - 1])
        # The window one step back is the reference for the next step. Holding
        # it at a one-day lag rather than a full-window lag would make
        # ``edge_turnover`` measure a single day's effect on a 63-day
        # correlation, which is almost nothing; the lag is a full window.
        if (end - window) % window == 0:
            prev_corr, prev_sd = corr, sd

    return NetworkFeatures(
        X=np.asarray(rows, dtype=float),
        dates=pd.DatetimeIndex(dates),
        feature_names=FEATURE_NAMES,
        window=window,
    )
