"""Pre-compute the surrogate feature matrices once, resumably.

Every calibration and significance statement in this study needs network
features computed from phase-randomised panels, and computing them is the
expensive step. They are generated here, one file per surrogate, so a run can
be interrupted and resumed and so every later script reads exactly the same
surrogates rather than drawing its own.

The seed is fixed and the surrogate index is folded into it, so surrogate 37
is the same panel on every machine and in every re-run.

    python scripts/make_surrogates.py [n_surrogates]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cybint.data import build_network_features, load_panel
from cybint.nulls import phase_randomise_panel

SEED = 20261228
OUT = ROOT / "results" / "surrogates"


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 150.0
    OUT.mkdir(parents=True, exist_ok=True)
    panel = load_panel(ROOT / "data" / "close_wide.csv")

    import time

    started = time.time()
    made = 0
    for i in range(n):
        path = OUT / f"surr_{i:04d}.npy"
        if path.exists():
            continue
        if time.time() - started > budget:
            print(f"budget reached; {i} of {n} present, re-run to continue", flush=True)
            break
        rng = np.random.default_rng(SEED + i)
        nf = build_network_features(phase_randomise_panel(panel.returns, rng))
        np.save(path, nf.X.astype(np.float64))
        made += 1
    present = len(list(OUT.glob("surr_*.npy")))
    print(f"made {made} this run; {present} of {n} present in {OUT}", flush=True)


if __name__ == "__main__":
    main()
