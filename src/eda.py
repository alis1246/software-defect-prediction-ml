"""Exploratory data analysis, statistical tests, and visualization generation for JM1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu

from src.data_loader import (
    FEATURE_COLS,
    METRICS_DIR,
    PROJECT_ROOT,
    TARGET_COL,
    build_dataset_variants,
    load_raw_arff,
)

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

# Consistent visual palette (colorblind-friendly)
COLOR_NON_DEFECTIVE = "#4C78A8"
COLOR_DEFECTIVE = "#E45756"
COLOR_ACCENT = "#F58518"
COLOR_NEUTRAL = "#72B7B2"


def configure_style() -> None:
    """Apply clean publication-grade matplotlib/seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
            "axes.titleweight": "bold",
        }
    )


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values."""
    pvals = np.asarray(pvalues, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    qvals = ranked * n / np.arange(1, n + 1)
    qvals = np.minimum.accumulate(qvals[::-1])[::-1]
    qvals = np.clip(qvals, 0.0, 1.0)
    adjusted = np.empty(n, dtype=float)
    adjusted[order] = qvals
    return adjusted


def compute_descriptive_and_statistical_tests(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute descriptive statistics and Mann-Whitney U tests (defective vs. non-defective)."""
    desc_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []

    pos = df.loc[df[TARGET_COL] == 1]
    neg = df.loc[df[TARGET_COL] == 0]
    n1 = len(pos)
    n0 = len(neg)

    for col in FEATURE_COLS:
        s = df[col]
        desc_rows.append(
            {
                "feature": col,
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std()), 4),
                "min": round(float(s.min()), 4),
                "q25": round(float(s.quantile(0.25)), 4),
                "median": round(float(s.median()), 4),
                "q75": round(float(s.quantile(0.75)), 4),
                "q99": round(float(s.quantile(0.99)), 4),
                "max": round(float(s.max()), 4),
                "skewness": round(float(s.skew()), 3),
                "zero_pct": round(float((s == 0).mean() * 100.0), 2),
            }
        )

        u_stat, p_val = mannwhitneyu(pos[col], neg[col], alternative="two-sided")
        # Rank-biserial correlation: r = (2U / (n1*n0)) - 1 (positive => defective higher)
        rbc = (2.0 * u_stat) / (n1 * n0) - 1.0
        stat_rows.append(
            {
                "feature": col,
                "median_non_defective": round(float(neg[col].median()), 4),
                "median_defective": round(float(pos[col].median()), 4),
                "mean_non_defective": round(float(neg[col].mean()), 4),
                "mean_defective": round(float(pos[col].mean()), 4),
                "mann_whitney_u": round(float(u_stat), 1),
                "p_value": float(p_val),
                "rank_biserial_r": round(float(rbc), 4),
            }
        )

    desc_df = pd.DataFrame(desc_rows)
    stat_df = pd.DataFrame(stat_rows)
    stat_df["fdr_q_value"] = benjamini_hochberg(stat_df["p_value"].to_numpy())
    stat_df["significant_fdr_005"] = stat_df["fdr_q_value"] < 0.05
    stat_df = stat_df.sort_values("rank_biserial_r", key=lambda x: x.abs(), ascending=False).reset_index(
        drop=True
    )
    return desc_df, stat_df


def plot_class_distribution_comparison(audit: dict[str, Any], out_path: Path) -> None:
    """Plot class distribution across raw data and approved cleaning variants."""
    labels = [
        "Raw ARFF\n(n=10,885)",
        "Base Clean\nNo Dedup\n(n={:,})".format(audit["variants"]["no_dedup"]["n_rows"]),
        "Primary\nExact Dedup\n(n={:,})".format(audit["variants"]["primary"]["n_rows"]),
        "Conflict-Free\nVariant\n(n={:,})".format(audit["variants"]["conflict_free"]["n_rows"]),
    ]
    false_counts = [
        audit["raw_summary"]["n_false"],
        audit["variants"]["no_dedup"]["n_false"],
        audit["variants"]["primary"]["n_false"],
        audit["variants"]["conflict_free"]["n_false"],
    ]
    true_counts = [
        audit["raw_summary"]["n_true"],
        audit["variants"]["no_dedup"]["n_true"],
        audit["variants"]["primary"]["n_true"],
        audit["variants"]["conflict_free"]["n_true"],
    ]
    pct_true = [
        audit["raw_summary"]["pct_true"],
        audit["variants"]["no_dedup"]["pct_true"],
        audit["variants"]["primary"]["pct_true"],
        audit["variants"]["conflict_free"]["pct_true"],
    ]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bars_f = ax.bar(x - width / 2, false_counts, width, label="Non-defective (false)", color=COLOR_NON_DEFECTIVE)
    bars_t = ax.bar(x + width / 2, true_counts, width, label="Defective (true)", color=COLOR_DEFECTIVE)

    for b in bars_f:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 120, f"{int(b.get_height()):,}", ha="center", va="bottom", fontsize=8.5)
    for b, pct in zip(bars_t, pct_true):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 120, f"{int(b.get_height()):,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.2)

    ax.set_ylabel("Number of Modules")
    ax.set_title("JM1 Class Distribution Across Dataset Cleaning Stages")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(false_counts) * 1.18)
    ax.legend(frameon=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_data_quality_overview(variants: dict[str, pd.DataFrame], audit: dict[str, Any], out_path: Path) -> None:
    """Two-panel visual summary of zero-Halstead defect rates and conflicting group multiplicity."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel A: Zero-Halstead block defect rate vs complete rows (primary dataset)
    p = variants["primary"]
    zh_stats = p.groupby("halstead_all_zero")[TARGET_COL].agg(["count", "mean"]).reset_index()
    zh_labels = [
        f"Non-zero Halstead\n(n={int(zh_stats.loc[0, 'count']):,})",
        f"All-zero Halstead\n(n={int(zh_stats.loc[1, 'count']):,})",
    ]
    zh_rates = zh_stats["mean"].to_numpy() * 100.0
    bars = axes[0].bar(zh_labels, zh_rates, color=[COLOR_NON_DEFECTIVE, COLOR_ACCENT], width=0.55)
    for b, r in zip(bars, zh_rates):
        axes[0].text(b.get_x() + b.get_width() / 2, r + 0.6, f"{r:.2f}%", ha="center", va="bottom", fontweight="bold")
    axes[0].set_ylabel("Defective Modules (%)")
    axes[0].set_title("A. Defect Rate: All-Zero Halstead Block (Primary)")
    axes[0].set_ylim(0, max(zh_rates) * 1.25)

    # Panel B: Top 5 largest conflicting-label groups (raw vs after exact dedup)
    top5 = audit["conflicting_group_audit"]["top_5_largest_conflicting_groups"]
    g_labels = [f"G{i+1}\n(n={g['count']})" for i, g in enumerate(top5)]
    raw_rates = [g["raw_pos_rate"] * 100.0 for g in top5]
    dedup_rates = [50.0 for _ in top5]
    xg = np.arange(len(top5))
    w = 0.36
    axes[1].bar(xg - w / 2, raw_rates, w, label="Original multiplicity", color=COLOR_NEUTRAL)
    axes[1].bar(xg + w / 2, dedup_rates, w, label="After exact dedup (1 false, 1 true)", color=COLOR_DEFECTIVE, alpha=0.85)
    axes[1].set_xticks(xg)
    axes[1].set_xticklabels(g_labels)
    axes[1].set_ylabel("Defective Share Within Group (%)")
    axes[1].set_title("B. Conflicting Groups: Top 5 Largest Duplicate Vectors")
    axes[1].set_ylim(0, 62)
    axes[1].legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_feature_distributions(df: pd.DataFrame, out_path: Path) -> None:
    """Plot log1p-transformed distributions of 6 representative metrics by defect class."""
    selected = ["loc", "v(g)", "iv(g)", "v", "e", "branchCount"]
    titles = {
        "loc": "Lines of Code (loc)",
        "v(g)": "Cyclomatic Complexity v(g)",
        "iv(g)": "Design Complexity iv(g)",
        "v": "Halstead Volume (v)",
        "e": "Halstead Effort (e)",
        "branchCount": "Branch Count",
    }

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    for ax, col in zip(axes.ravel(), selected):
        plot_df = pd.DataFrame(
            {
                "value": np.log1p(df[col]),
                "Class": df[TARGET_COL].map({0: "Non-defective", 1: "Defective"}),
            }
        )
        sns.kdeplot(
            data=plot_df,
            x="value",
            hue="Class",
            common_norm=False,
            fill=True,
            alpha=0.28,
            palette={"Non-defective": COLOR_NON_DEFECTIVE, "Defective": COLOR_DEFECTIVE},
            ax=ax,
        )
        ax.set_title(titles[col])
        ax.set_xlabel(f"log1p({col})")
        ax.set_ylabel("Density")

    fig.suptitle("Distributions of Key Software Metrics by Defect Class (Primary Dataset)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_boxplots_key_metrics(df: pd.DataFrame, out_path: Path) -> None:
    """Log-scale boxplots comparing defective vs. non-defective modules across 8 key metrics."""
    selected = ["loc", "v(g)", "ev(g)", "iv(g)", "n", "v", "d", "lOCode"]
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.2))
    labels = df[TARGET_COL].map({0: "Non-defective", 1: "Defective"})

    for ax, col in zip(axes.ravel(), selected):
        temp = pd.DataFrame({"val": np.log1p(df[col]), "Class": labels})
        sns.boxplot(
            data=temp,
            x="Class",
            y="val",
            hue="Class",
            legend=False,
            palette={"Non-defective": COLOR_NON_DEFECTIVE, "Defective": COLOR_DEFECTIVE},
            showfliers=False,
            ax=ax,
        )
        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_ylabel(f"log1p({col})")

    fig.suptitle("Defective vs. Non-defective Metric Shifts (Outliers Hidden, log1p Scale)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, out_path: Path) -> list[dict[str, Any]]:
    """Plot Spearman correlation heatmap (robust to extreme skew) and return top correlated pairs."""
    corr = df[FEATURE_COLS].corr(method="spearman")
    pearson = df[FEATURE_COLS].corr(method="pearson")

    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(12.8, 10.6))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.8, "label": "Spearman ρ"},
        ax=ax,
    )
    ax.set_title("Spearman Correlation Matrix of the 21 JM1 Software Metrics (Primary Dataset)")
    fig.savefig(out_path)
    plt.close(fig)

    high_pairs: list[dict[str, Any]] = []
    for i in range(len(FEATURE_COLS)):
        for j in range(i + 1, len(FEATURE_COLS)):
            pr = float(pearson.iloc[i, j])
            sr = float(corr.iloc[i, j])
            if abs(pr) >= 0.95 or abs(sr) >= 0.95:
                high_pairs.append(
                    {
                        "feature_a": FEATURE_COLS[i],
                        "feature_b": FEATURE_COLS[j],
                        "pearson_r": round(pr, 5),
                        "spearman_rho": round(sr, 5),
                    }
                )
    high_pairs.sort(key=lambda d: max(abs(d["pearson_r"]), abs(d["spearman_rho"])), reverse=True)
    return high_pairs


def plot_effect_sizes(stat_df: pd.DataFrame, out_path: Path) -> None:
    """Horizontal bar chart of Mann-Whitney rank-biserial correlations with defects."""
    plot_df = stat_df.sort_values("rank_biserial_r", ascending=True)
    colors = [COLOR_DEFECTIVE if v >= 0 else COLOR_NON_DEFECTIVE for v in plot_df["rank_biserial_r"]]

    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    ax.barh(plot_df["feature"], plot_df["rank_biserial_r"], color=colors)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_xlabel("Rank-Biserial Correlation (positive = higher in defective modules)")
    ax.set_title("Univariate Effect Size of Software Metrics vs. Defects (Mann-Whitney U)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_eda() -> dict[str, Any]:
    """Execute full EDA, save tables, statistical tests, and charts."""
    configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_arff()
    variants, audit = build_dataset_variants(raw_df)
    primary_df = variants["primary"]

    desc_df, stat_df = compute_descriptive_and_statistical_tests(primary_df)
    desc_df.to_csv(METRICS_DIR / "eda_descriptive_stats.csv", index=False)
    stat_df.to_csv(METRICS_DIR / "eda_mann_whitney_tests.csv", index=False)

    plot_class_distribution_comparison(audit, FIGURES_DIR / "01_class_distribution.png")
    plot_data_quality_overview(variants, audit, FIGURES_DIR / "02_data_quality_audit.png")
    plot_feature_distributions(primary_df, FIGURES_DIR / "03_feature_distributions.png")
    plot_boxplots_key_metrics(primary_df, FIGURES_DIR / "04_metric_boxplots.png")
    high_pairs = plot_correlation_heatmap(primary_df, FIGURES_DIR / "05_correlation_heatmap.png")
    plot_effect_sizes(stat_df, FIGURES_DIR / "06_univariate_effect_sizes.png")

    summary = {
        "n_primary_rows": int(len(primary_df)),
        "n_features": len(FEATURE_COLS),
        "n_significant_features_fdr_005": int(stat_df["significant_fdr_005"].sum()),
        "top_5_features_by_effect_size": stat_df.head(5)[
            ["feature", "median_non_defective", "median_defective", "rank_biserial_r", "fdr_q_value"]
        ].to_dict(orient="records"),
        "n_high_corr_pairs_ge_095": len(high_pairs),
        "high_corr_pairs_top10": high_pairs[:10],
        "high_corr_pairs_all": high_pairs,
    }
    with (METRICS_DIR / "eda_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


if __name__ == "__main__":
    result = run_eda()
    print(json.dumps({k: v for k, v in result.items() if k != "high_corr_pairs_all"}, indent=2))
