"""CYBINT / DNINT: statistical network-anomaly detection on an equity dependency network.

The package separates the two halves of the discipline deliberately, because
the study's central claim is that they are not the same kind of thing:

``detect``
    the statistical half -- Mahalanobis distance from a baseline, with the
    reference distributions that are actually correct when the baseline
    covariance is estimated rather than known.

``crypto``
    the algebraic half -- the modular-exponentiation decryption identity, and
    an audit of which of its preconditions a market observable fails to meet.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["universe", "data", "detect", "nulls", "simulate", "crypto", "validate"]
