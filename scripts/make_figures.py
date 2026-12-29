"""Six figures. Each carries one claim the paper makes.

House style follows the companion repositories: one panel per claim, a
recessive grid, direct labels rather than legends where a series can be named
in place, and a blue/vermillion/green/grey palette that stays separable under
the common forms of colour vision deficiency and in print.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cybint.data import FEATURE_NAMES, build_network_features, load_panel  # noqa: E402
from cybint.detect import fit_baseline  # noqa: E402

R, FIGS = ROOT / "results", ROOT / "figures"

BLUE, VERM, GREEN, GREY = "#1f5fa8", "#c0471f", "#4a7a35", "#8a8a8a"
INK, GRID = "#222222", "#d9d9d9"

NOMINAL = 0.01
DETECTED_TPR = 0.80
DETECTABLE_AUC = 0.70
BASELINE_ROWS = 500

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "axes.edgecolor": INK, "axes.linewidth": 0.6, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, name: str, dpi: int) -> None:
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}.png")


def fig1_calibration(dpi: int) -> None:
    """The nominal threshold is wrong, and by how much depends on the dependence."""
    c = pd.read_csv(R / "calibration.csv")
    c = c[c.reference == "f"]

    order = [
        ("gaussian_iid", "independent Gaussian", GREY),
        ("gaussian_ar09", "Gaussian, AR(0.9)", GREEN),
        ("gaussian_ar099", "Gaussian, AR(0.99)", VERM),
    ]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})

    for setting, label, colour in order:
        sub = c[c.setting == setting].sort_values("n_baseline")
        if sub.empty:
            continue
        ax.plot(sub.n_baseline, sub.achieved_fpr, "o-", color=colour, lw=1.3, ms=4)
        offset = (5, 7) if setting == "gaussian_iid" else (5, 0)
        ax.annotate(label, (sub.n_baseline.iloc[-1], sub.achieved_fpr.iloc[-1]),
                    xytext=offset, textcoords="offset points", color=colour,
                    va="center", fontsize=8)

    ax.axhline(NOMINAL, color=BLUE, lw=0.9, ls="--")
    ax.annotate("nominal 0.01", (250, NOMINAL), xytext=(0, -12),
                textcoords="offset points", color=BLUE, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("baseline observations")
    ax.set_ylabel("achieved false-positive rate")
    ax.set_xlim(190, 1750)
    ax.set_ylim(5e-3, 2.0)
    ax.set_title("Autocorrelation alone breaks the threshold", loc="left")

    surr = c[c.setting.str.startswith("surrogate")].copy()
    surr["label"] = surr.setting.str.replace("surrogate_", "", regex=False) + "\n" + surr.estimator
    surr = surr.sort_values("achieved_fpr")
    colours = [VERM if e == "sample" else BLUE if e == "ledoit_wolf" else GREY
               for e in surr.estimator]
    ax2.barh(range(len(surr)), surr.achieved_fpr, color=colours, height=0.72)
    ax2.set_yticks(range(len(surr)))
    ax2.set_yticklabels(surr.label, fontsize=7)
    ax2.axvline(NOMINAL, color=INK, lw=0.9, ls="--")
    ax2.set_xlabel("achieved false-positive rate, F threshold")
    ax2.set_title("Real features, surrogate panels", loc="left")
    for i, v in enumerate(surr.achieved_fpr):
        ax2.annotate(f"{v / NOMINAL:.0f}x", (v, i), xytext=(3, 0),
                     textcoords="offset points", va="center", fontsize=7, color=INK)
    ax2.set_xlim(0, surr.achieved_fpr.max() * 1.22)
    save(fig, "fig1_calibration", dpi)


def fig2_collinearity(dpi: int) -> None:
    """Ten network features, and very nearly one direction."""
    panel = load_panel(ROOT / "data" / "close_wide.csv")
    X = build_network_features(panel.returns).X
    base = fit_baseline(X[:BASELINE_ROWS], "sample")
    eig = np.linalg.eigvalsh(base.cov)[::-1]
    share = eig / eig.sum()

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})

    ax.bar(np.arange(1, len(share) + 1), share, color=BLUE, width=0.68)
    ax.plot(np.arange(1, len(share) + 1), np.cumsum(share), "o-",
            color=VERM, lw=1.2, ms=3.5)
    ax.annotate(f"{share[0]:.0%} in one direction", (1, share[0]),
                xytext=(8, 6), textcoords="offset points", color=BLUE, fontsize=8)
    ax.annotate("cumulative", (len(share), 1.0), xytext=(-6, -12),
                textcoords="offset points", color=VERM, fontsize=8, ha="right")
    ax.set_xlabel("eigenvector of the feature correlation matrix")
    ax.set_ylabel("share of variance")
    ax.set_ylim(0, 1.08)
    ax.set_title("The feature set is nearly degenerate", loc="left")

    C = base.cov
    im = ax2.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(FEATURE_NAMES)))
    ax2.set_yticks(range(len(FEATURE_NAMES)))
    short = [n.replace("_", " ") for n in FEATURE_NAMES]
    ax2.set_xticklabels(short, rotation=90, fontsize=6.5)
    ax2.set_yticklabels(short, fontsize=6.5)
    ax2.grid(False)
    ax2.set_title(f"Correlation, condition number {base.condition_number:,.0f}", loc="left")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    save(fig, "fig2_collinearity", dpi)


def fig3_power(dpi: int) -> None:
    """Detectable well before detected, and the diagonal estimator blind to dependence."""
    d = pd.read_csv(R / "detection_power.csv")
    d = d[d.axis == "separation_x_estimator"]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True)
    specs = [("mean_shift", "Mean shift", "separation (Mahalanobis units)"),
             ("covariance_inflation", "Covariance inflation", "inflation factor")]

    for ax, (geometry, title, xlabel) in zip(axes, specs):
        sub = d[d.geometry == geometry]
        for est, colour in (("sample", VERM), ("ledoit_wolf", BLUE), ("diagonal", GREY)):
            s = sub[sub.estimator == est].sort_values("magnitude")
            ax.plot(s.magnitude, s.auc, "o-", color=colour, lw=1.3, ms=4)
            ax.plot(s.magnitude, s.tpr_at_1pct, "s--", color=colour, lw=1.0, ms=3, alpha=0.75)
        ax.axhline(DETECTABLE_AUC, color=GREEN, lw=0.8, ls=":")
        ax.axhline(DETECTED_TPR, color=GREEN, lw=0.8, ls="--")
        ax.axhline(0.5, color=INK, lw=0.6, alpha=0.5)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1.02)
        if geometry == "mean_shift":
            ax.set_xlim(0.2, 6.8)

    axes[0].set_ylabel("AUC (solid) and TPR at 1% FPR (dashed)")
    axes[0].annotate("detectable, 0.70", (0.3, DETECTABLE_AUC), xytext=(0, 4),
                     textcoords="offset points", color=GREEN, fontsize=7.5)
    axes[0].annotate("detected, 0.80", (0.3, DETECTED_TPR), xytext=(0, 4),
                     textcoords="offset points", color=GREEN, fontsize=7.5)
    axes[0].annotate("sample", (5.15, 0.995), color=VERM, fontsize=8, ha="left", va="center")
    axes[0].annotate("Ledoit-Wolf", (5.15, 0.915), color=BLUE, fontsize=8, ha="left", va="center")
    axes[0].annotate("diagonal", (5.15, 0.845), color=GREY, fontsize=8, ha="left", va="center")
    axes[1].annotate("diagonal: at chance, then below it", (0.69, 0.44),
                     color=GREY, fontsize=7.5, ha="right", va="top")
    save(fig, "fig3_power", dpi)


def fig4_sign_problem(dpi: int) -> None:
    """A one-sided test can point backwards, and scoring both tails repairs it."""
    t = pd.read_csv(R / "two_sided.csv")
    t = t[t.geometry == "covariance_inflation"].copy()
    t["label"] = (t.baseline_geometry.str.replace("_", " ", regex=False)
                  + "\nfactor " + t.magnitude.astype(str))

    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.barh(y - 0.19, t.auc_one_sided, height=0.36, color=VERM, label="one-sided")
    ax.barh(y + 0.19, t.auc_two_sided, height=0.36, color=BLUE, label="two-sided")
    ax.axvline(0.5, color=INK, lw=0.9, ls="--")
    ax.annotate("chance", (0.5, len(t) - 0.4), xytext=(3, 0),
                textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(t.label, fontsize=7.5)
    ax.set_xlabel("AUC against covariance-inflation anomalies")
    ax.set_xlim(0, 1.0)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Below chance is not weakness, it is the wrong sign", loc="left")
    for i, (one, two) in enumerate(zip(t.auc_one_sided, t.auc_two_sided)):
        ax.annotate(f"{one:.2f}", (one, i - 0.19), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=7, color=VERM)
        ax.annotate(f"{two:.2f}", (two, i + 0.19), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=7, color=BLUE)
    save(fig, "fig4_sign_problem", dpi)


def fig6_benchmark(dpi: int) -> None:
    """One rolling standard deviation beats the whole apparatus."""
    b = pd.read_csv(R / "benchmark.csv")
    labels = list(b.feature_set) + ["realised volatility\n(one feature)"]
    values = list(b.auc_network_one_sided) + [b.auc_volatility_only.iloc[0]]
    colours = [BLUE] * len(b) + [VERM]

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    bars = ax.bar(range(len(values)), values, color=colours, width=0.62)
    ax.axhline(0.5, color=INK, lw=0.9, ls="--")
    ax.annotate("chance", (len(values) - 0.42, 0.5), xytext=(0, 4),
                textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels([str(x).replace("_", " ") for x in labels], fontsize=8)
    ax.set_ylabel("AUC, identifying drawdown stress days")
    ax.set_ylim(0, 1.0)
    ax.set_title("Mahalanobis on ten network features against one volatility number", loc="left")
    for bar, v in zip(bars, values):
        ax.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    save(fig, "fig6_benchmark", dpi)


def fig5_timeline(dpi: int) -> None:
    """What the detector flags: regimes, in both directions."""
    f = pd.read_csv(R / "network_features.csv", index_col=0, parse_dates=True)
    det = pd.read_csv(R / "real_detection.csv")
    cut = float(det[(det.feature_set == "all") & (det.estimator == "ledoit_wolf")]
                .empirical_cut.iloc[0])

    oos = f.iloc[BASELINE_ROWS:]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.4, 4.4), sharex=True,
                                  gridspec_kw={"height_ratios": [1.25, 1]})

    ax.plot(oos.index, oos.d_sq_all, color=BLUE, lw=0.7)
    ax.axhline(cut, color=VERM, lw=0.9, ls="--")
    ax.annotate(f"surrogate-calibrated 1% threshold ({cut:.0f})",
                (oos.index[20], cut), xytext=(0, -14), textcoords="offset points",
                color=VERM, fontsize=7.5)
    ax.fill_between(oos.index, 0, oos.d_sq_all.max() * 1.05,
                    where=oos.d_sq_all > cut, color=VERM, alpha=0.10, lw=0)
    ax.set_yscale("log")
    ax.set_ylabel("squared Mahalanobis distance")
    ax.set_title("Flags are regimes, not events", loc="left")

    mean_corr = f.mean_abs_corr
    ax2.plot(oos.index, oos.mean_abs_corr, color=GREEN, lw=0.8)
    ax2.axhline(mean_corr.mean(), color=GREY, lw=0.8, ls=":")
    ax2.annotate("sample mean", (oos.index[20], mean_corr.mean()), xytext=(0, -13),
                 textcoords="offset points", color=GREY, fontsize=7.5)
    ax2.set_ylim(0.08, 0.98)
    ax2.fill_between(oos.index, *ax2.get_ylim(),
                     where=oos.d_sq_all > cut, color=VERM, alpha=0.10, lw=0)
    ax2.set_ylabel("mean |correlation|")
    ax2.set_xlabel("")
    ax2.annotate("flagged for coupling", (pd.Timestamp("2020-07-01"), 0.90),
                 color=INK, fontsize=7.5, ha="center")
    ax2.annotate("flagged for decoupling", (pd.Timestamp("2025-09-01"), 0.90),
                 color=INK, fontsize=7.5, ha="center")
    save(fig, "fig5_timeline", dpi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    print("writing figures")
    for fn in (fig1_calibration, fig2_collinearity, fig3_power,
               fig4_sign_problem, fig5_timeline, fig6_benchmark):
        fn(args.dpi)


if __name__ == "__main__":
    main()
