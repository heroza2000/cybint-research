"""Access to the pre-computed surrogate feature matrices.

``scripts/make_surrogates.py`` writes one ``.npy`` per phase-randomised
panel. Every script that needs a null reads them from here, so the
calibration study and the real-data study are calibrated against the same
surrogates rather than against independently drawn ones. That matters: a
threshold is only comparable across two analyses if the null behind it is the
same null.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import ACTIVITY_FEATURES, FEATURE_NAMES, GRAPH_FEATURES

__all__ = ["SURROGATE_DIR", "load_surrogates", "feature_set_columns", "FEATURE_SETS"]

SURROGATE_DIR = Path(__file__).resolve().parents[2] / "results" / "surrogates"

#: The three feature sets the study compares. ``graph_only`` against
#: ``activity_only`` is the comparison that decides whether the dependency
#: network contributes anything the activity level does not.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "all": FEATURE_NAMES,
    "graph_only": GRAPH_FEATURES,
    "activity_only": ACTIVITY_FEATURES,
}


def feature_set_columns(set_name: str) -> list[int]:
    """Column indices of a named feature set within the full feature matrix."""
    if set_name not in FEATURE_SETS:
        raise KeyError(f"unknown feature set {set_name!r}")
    return [FEATURE_NAMES.index(name) for name in FEATURE_SETS[set_name]]


def load_surrogates(limit: int | None = None, directory: Path | None = None) -> np.ndarray:
    """Stack the surrogate feature matrices into one ``(S, T, p)`` array."""
    directory = SURROGATE_DIR if directory is None else directory
    paths = sorted(directory.glob("surr_*.npy"))
    if not paths:
        raise FileNotFoundError(
            f"no surrogates in {directory}; run scripts/make_surrogates.py first"
        )
    if limit is not None:
        paths = paths[:limit]
    return np.stack([np.load(path) for path in paths])
