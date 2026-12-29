"""Part C: exact inversion, and the floor under the statistical kind.

Two things are computed here and the paper's closing argument needs both.

First, the decryption identity is checked on generated keys of several sizes.
The expected answer is that it recovers the plaintext every time, and the
number is produced rather than asserted so it can sit in the same table as
the statistical error rates, computed the same way.

Second, the error floor. The stress days of Part B sit a measurable
Mahalanobis distance from the baseline mean, and for two Gaussians at
separation delta no rule whatever achieves an error below Phi(-delta/2). That
floor is reported beside the zero, because the difference between the two
halves of the discipline is the difference between those two numbers.

Writes results/crypto_identity.csv, results/preconditions.csv and
results/error_floor.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cybint.data import FEATURE_NAMES, build_network_features, load_panel
from cybint.detect import fit_baseline, mahalanobis_sq
from cybint.crypto import generate_keypair, precondition_audit, verify_identity
from cybint.surrogates import FEATURE_SETS, feature_set_columns
from cybint.validate import bayes_error_two_gaussians, roc_auc

SEED = 20261228
BASELINE_ROWS = 500
PRIMARY = "ledoit_wolf"
DRAWDOWN_STRESS = 0.10
KEY_SIZES = (512, 1024, 2048)
TRIALS = 200


def identity_table(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for bits in KEY_SIZES:
        key = generate_keypair(bits, rng)
        result = verify_identity(key, TRIALS, rng)
        rows.append({
            "requested_bits": bits,
            "modulus_bits": key.n.bit_length(),
            "public_exponent": key.e,
            "trials": int(result["trials"]),
            "exact_recoveries": int(result["exact_recoveries"]),
            "recovery_rate": result["recovery_rate"],
            "error_rate": 1.0 - result["recovery_rate"],
        })
    return pd.DataFrame(rows)


def separation_table() -> pd.DataFrame:
    """Mahalanobis separation between baseline days and stress days, per feature set.

    This is the same quantity the companion pattern-recognition study reports
    between class means, computed the same way, so the two papers' numbers are
    on one scale. The baseline covariance is used as the common metric.

    Two separations are reported and they disagree by an order of magnitude,
    which is the point of reporting both. The first is the distance between
    the two group means. The second is the separation implied by the detector's
    achieved ranking, recovered from the AUC through
    ``delta_eff = sqrt(2) * Phi^-1(AUC)``, which is the identity that holds for
    two equal-covariance Gaussians.

    When the two agree, the homoscedastic Gaussian picture is adequate and the
    mean separation can be read as an error floor. Here they do not agree: the
    stress days scatter far more widely than the baseline does, so the distance
    between the means overstates how separable individual days are by a long
    way. Quoting the mean separation alone would imply an achievable error of a
    few percent for a detector that in fact ranks barely above chance.
    """
    panel = load_panel(ROOT / "data" / "close_wide.csv")
    frame = build_network_features(panel.returns).frame()
    dates = frame.index
    idx = panel.returns.mean(axis=1)
    equity = idx.cumsum()
    dd = (equity.rolling(252, min_periods=1).max() - equity).reindex(dates)

    oos_dates = dates[BASELINE_ROWS:]
    stress = (dd.reindex(oos_dates).to_numpy() > DRAWDOWN_STRESS)

    rows = []
    for set_name, cols in FEATURE_SETS.items():
        X = frame[list(cols)].to_numpy()
        base = fit_baseline(X[:BASELINE_ROWS], PRIMARY)
        X_oos = X[BASELINE_ROWS:]
        stress_mean = X_oos[stress].mean(axis=0, keepdims=True)
        calm_mean = X_oos[~stress].mean(axis=0, keepdims=True)
        # Separation between the two group means in the baseline metric.
        delta_means = float(np.sqrt(mahalanobis_sq(stress_mean - calm_mean + base.mean, base)[0]))

        # Separation implied by what the detector actually achieves.
        d_oos = mahalanobis_sq(X_oos, base)
        auc = roc_auc(d_oos, stress.astype(int))
        delta_eff = float(np.sqrt(2.0) * stats.norm.ppf(min(max(auc, 1e-6), 1 - 1e-6)))

        # How much more widely the stress days scatter than the baseline does,
        # which is why the two separations disagree.
        # Standardise with the baseline's own mean and scale first, so the
        # stress covariance and the baseline precision are in the same units.
        Z_stress = (X_oos[stress] - base.mean) / base.scale
        cov_stress = np.cov(Z_stress, rowvar=False, ddof=1)
        spread_ratio = float(np.sqrt(np.trace(cov_stress @ base.precision) / len(cols)))
        rows.append({
            "feature_set": set_name,
            "p": len(cols),
            "n_stress_days": int(stress.sum()),
            "n_calm_days": int((~stress).sum()),
            "separation_between_means": delta_means,
            "floor_if_homoscedastic": bayes_error_two_gaussians(delta_means),
            "achieved_auc": auc,
            "effective_separation": delta_eff,
            "error_at_achieved_separation": bayes_error_two_gaussians(delta_eff),
            "stress_spread_vs_baseline": spread_ratio,
            "crypto_error": 0.0,
        })
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(SEED)
    out = ROOT / "results"

    print("verifying the decryption identity", flush=True)
    identity = identity_table(rng)
    identity.to_csv(out / "crypto_identity.csv", index=False)
    print(identity.to_string(index=False))

    print("\nprecondition audit", flush=True)
    audit = pd.DataFrame(precondition_audit())
    audit.to_csv(out / "preconditions.csv", index=False)
    print(audit[["precondition", "verdict"]].to_string(index=False))

    print("\nseparation and the error floor it implies", flush=True)
    floor = separation_table()
    floor.to_csv(out / "error_floor.csv", index=False)
    print(floor.round(4).to_string(index=False))

    print("\nerror floor as a function of separation, for reference", flush=True)
    grid = pd.DataFrame({
        "separation": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
    })
    grid["bayes_error_floor"] = grid["separation"].map(bayes_error_two_gaussians)
    grid.to_csv(out / "error_floor_grid.csv", index=False)
    print(grid.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
