"""Part B: the detector on the real dependency network of 78 US equities.

Every threshold here is calibrated on the surrogate panels, never on a
nominal distribution. The questions, in the order the paper asks them:

1. What does the detector flag, and are the flags events or regimes?
2. Does the graph carry anything the activity level does not? Three feature
   sets run side by side -- all ten features, the seven graph features alone,
   and the three activity features alone. If graph-only collapses towards
   chance while activity-only holds, the network was never the signal.
3. Does the detector beat a univariate realised-volatility benchmark?
4. Do flags lead, coincide with, or lag what they are supposed to warn about?

Ledoit-Wolf is the primary estimator throughout, for the reason established
in run_calibration.py: the unshrunk sample covariance of these features is
rank-deficient on a third of the surrogate panels, so it has no usable null.
It is still reported where it can be fitted.

Writes results/real_detection.csv, results/flagged_episodes.csv,
results/benchmark.csv, results/forward.csv and results/lead_lag.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cybint.data import DEFAULT_WINDOW, FEATURE_NAMES, build_network_features, load_panel
from cybint.detect import ESTIMATORS, fit_baseline, mahalanobis_sq, threshold
from cybint.nulls import circular_block_shuffle
from cybint.surrogates import FEATURE_SETS, feature_set_columns, load_surrogates
from cybint.validate import OPERATING_FPR, empirical_threshold, roc_auc, two_sided_score

SEED = 20261228
BASELINE_ROWS = 500
PRIMARY = "ledoit_wolf"
DRAWDOWN_STRESS = 0.10
BLOCK = DEFAULT_WINDOW


def index_series(panel) -> pd.Series:
    """Equal-weight log return of the 78 names: the market proxy used throughout."""
    return panel.returns.mean(axis=1)


def drawdown(index_returns: pd.Series, lookback: int = 252) -> pd.Series:
    """Log drawdown of the equal-weight index from its trailing peak.

    A path quantity rather than a dispersion quantity, so that comparing a
    volatility detector against a network detector on it is not comparing a
    volatility detector against itself.
    """
    equity = index_returns.cumsum()
    return equity.rolling(lookback, min_periods=1).max() - equity


def surrogate_null(set_name: str, estimator: str, stack: np.ndarray) -> tuple[np.ndarray, int]:
    """Pooled out-of-sample distances from panels with no cross-sectional structure.

    The baseline is re-fitted inside each surrogate, exactly as on the real
    panel, so the null carries the same estimation error as the thing it
    judges. Panels whose baseline cannot be fitted are counted and returned.
    """
    cols = feature_set_columns(set_name)
    chunks, failures = [], 0
    for s_i in range(stack.shape[0]):
        X = stack[s_i][:, cols]
        try:
            base = fit_baseline(X[:BASELINE_ROWS], estimator)
        except (np.linalg.LinAlgError, ValueError):
            failures += 1
            continue
        chunks.append(mahalanobis_sq(X[BASELINE_ROWS:], base))
    if not chunks:
        raise RuntimeError(f"{estimator} unfittable on every surrogate for {set_name}")
    return np.concatenate(chunks), failures


def runs_of_true(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start index and length of each contiguous True run."""
    out, start = [], None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            out.append((start, i - start))
            start = None
    if start is not None:
        out.append((start, len(mask) - start))
    return out


def block_p(values: np.ndarray, flags: np.ndarray, rng: np.random.Generator,
            n_boot: int = 2000, block: int = BLOCK) -> float:
    """Two-sided p-value for the flagged/unflagged mean gap, under block reshuffling.

    Reshuffling in blocks keeps the autocorrelation of the outcome series
    intact, so the null is "these flags fell where they did by accident", not
    "these returns are independent", which they are not.
    """
    observed = values[flags].mean() - values[~flags].mean()
    count = 0
    for _ in range(n_boot):
        shuffled = circular_block_shuffle(values.reshape(-1, 1), block, rng).ravel()
        if abs(shuffled[flags].mean() - shuffled[~flags].mean()) >= abs(observed):
            count += 1
    return (count + 1) / (n_boot + 1)


def main() -> None:
    rng = np.random.default_rng(SEED)
    panel = load_panel(ROOT / "data" / "close_wide.csv")
    stack = load_surrogates()
    print(f"{stack.shape[0]} surrogate panels loaded", flush=True)
    frame = build_network_features(panel.returns).frame()
    dates = frame.index

    idx = index_series(panel)
    dd = drawdown(idx).reindex(dates)
    realised_vol = idx.rolling(DEFAULT_WINDOW).std().reindex(dates)
    forward = {
        h: idx[::-1].rolling(h).sum()[::-1].shift(-1).reindex(dates) for h in (1, 5, 21)
    }

    rows, bench_rows, forward_rows, lag_rows = [], [], [], []
    oos_dates = dates[BASELINE_ROWS:]
    stress = (dd.reindex(oos_dates).to_numpy() > DRAWDOWN_STRESS).astype(int)
    vol = realised_vol.reindex(oos_dates).to_numpy()
    vol_train = realised_vol.reindex(dates[:BASELINE_ROWS]).to_numpy()
    vol_z_sq = ((vol - np.nanmean(vol_train)) / np.nanstd(vol_train, ddof=1)) ** 2

    primary_scores: dict[str, np.ndarray] = {}
    primary_cuts: dict[str, float] = {}

    for set_name, cols in FEATURE_SETS.items():
        X = frame[list(cols)].to_numpy()
        print(f"feature set {set_name} ({len(cols)} features)", flush=True)

        for estimator in ESTIMATORS:
            try:
                base = fit_baseline(X[:BASELINE_ROWS], estimator)
                null, failures = surrogate_null(set_name, estimator, stack)
            except (np.linalg.LinAlgError, ValueError, RuntimeError) as exc:
                rows.append({
                    "feature_set": set_name, "estimator": estimator, "p": len(cols),
                    "status": f"not estimable: {type(exc).__name__}",
                })
                continue

            d_sq = mahalanobis_sq(X, base)
            d_oos = d_sq[BASELINE_ROWS:]
            cut_emp = empirical_threshold(null, OPERATING_FPR)
            cuts = {ref: threshold(base, OPERATING_FPR, ref) for ref in ("chi2", "beta", "f")}
            flags = d_oos > cut_emp
            lengths = [length for _, length in runs_of_true(flags)]

            rows.append({
                "feature_set": set_name,
                "estimator": estimator,
                "p": len(cols),
                "status": "ok",
                "shrinkage": base.shrinkage,
                "condition_number": base.condition_number,
                "surrogate_fit_failures": failures,
                "n_out_of_sample": int(d_oos.size),
                "empirical_cut": cut_emp,
                "chi2_cut": cuts["chi2"],
                "f_cut": cuts["f"],
                "flagged_frac_empirical": float(flags.mean()),
                "flagged_frac_chi2": float((d_oos > cuts["chi2"]).mean()),
                "flagged_frac_f": float((d_oos > cuts["f"]).mean()),
                "n_runs": len(lengths),
                "median_run_length": float(np.median(lengths)) if lengths else 0.0,
                "max_run_length": int(max(lengths)) if lengths else 0,
            })

            if estimator == PRIMARY:
                primary_scores[set_name] = d_sq
                primary_cuts[set_name] = cut_emp

                ok = np.isfinite(vol_z_sq) & np.isfinite(d_oos)
                two = two_sided_score(d_oos, null)
                bench_rows.append({
                    "feature_set": set_name,
                    "n_stress_days": int(stress.sum()),
                    "auc_network_one_sided": roc_auc(d_oos[ok], stress[ok]),
                    "auc_network_two_sided": roc_auc(two[ok], stress[ok]),
                    "auc_volatility_only": roc_auc(vol_z_sq[ok], stress[ok]),
                    "spearman_network_vs_vol": float(
                        stats.spearmanr(d_oos[ok], vol_z_sq[ok]).statistic
                    ),
                })

                for h, series in forward.items():
                    f = series.reindex(oos_dates).to_numpy()
                    good = np.isfinite(f)
                    a, b = f[good & flags], f[good & ~flags]
                    if a.size > 10 and b.size > 10:
                        forward_rows.append({
                            "feature_set": set_name,
                            "horizon_days": h,
                            "mean_after_flag": float(a.mean()),
                            "mean_after_no_flag": float(b.mean()),
                            "difference": float(a.mean() - b.mean()),
                            "block_bootstrap_p": block_p(f[good], flags[good], rng),
                            "n_flagged": int(a.size),
                        })

                for lag in (-21, -5, -1, 0, 1, 5, 21):
                    shifted = realised_vol.shift(-lag).reindex(oos_dates).to_numpy()
                    good = np.isfinite(shifted) & np.isfinite(d_oos)
                    lag_rows.append({
                        "feature_set": set_name,
                        "lag_days": lag,
                        "spearman_score_vs_vol": float(
                            stats.spearmanr(d_oos[good], shifted[good]).statistic
                        ),
                    })

    out = ROOT / "results"
    pd.DataFrame(rows).to_csv(out / "real_detection.csv", index=False)
    pd.DataFrame(bench_rows).to_csv(out / "benchmark.csv", index=False)
    pd.DataFrame(forward_rows).to_csv(out / "forward.csv", index=False)
    pd.DataFrame(lag_rows).to_csv(out / "lead_lag.csv", index=False)

    d_sq = primary_scores["all"]
    cut = primary_cuts["all"]
    d_oos = d_sq[BASELINE_ROWS:]
    episodes = []
    for start, length in runs_of_true(d_oos > cut):
        window = slice(start, start + length)
        episodes.append({
            "start": oos_dates[start].date().isoformat(),
            "end": oos_dates[start + length - 1].date().isoformat(),
            "length_days": length,
            "peak_d_sq": float(d_oos[window].max()),
            "index_return_over_episode": float(idx.reindex(oos_dates[window]).sum()),
            "max_drawdown_in_episode": float(dd.reindex(oos_dates[window]).max()),
            "mean_abs_corr": float(frame["mean_abs_corr"].reindex(oos_dates[window]).mean()),
            "absorption_ratio": float(frame["absorption_ratio"].reindex(oos_dates[window]).mean()),
        })
    pd.DataFrame(episodes).sort_values("peak_d_sq", ascending=False).to_csv(
        out / "flagged_episodes.csv", index=False
    )
    frame.assign(d_sq_all=d_sq).to_csv(out / "network_features.csv")

    pd.set_option("display.width", 240)
    print("\n== detector summary ==")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("\n== benchmark against volatility ==")
    print(pd.DataFrame(bench_rows).round(4).to_string(index=False))
    print("\n== forward behaviour after a flag ==")
    print(pd.DataFrame(forward_rows).round(6).to_string(index=False))
    print("\n== lead / lag against realised volatility ==")
    print(pd.DataFrame(lag_rows).round(4).to_string(index=False))
    print(f"\n== {len(episodes)} flagged episodes, longest first ==")
    print(pd.DataFrame(episodes).sort_values("length_days", ascending=False)
          .head(12).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
