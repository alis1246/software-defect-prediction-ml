"""Feature importance and model interpretation for Logistic Regression and Random Forest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance

from src.data_loader import (
    FEATURE_COLS,
    METRICS_DIR,
    PROJECT_ROOT,
    REDUNDANT_COLS_FOR_LINEAR,
    TARGET_COL,
    build_dataset_variants,
    load_raw_arff,
)
from src.train_evaluate import MODELS_DIR, RANDOM_STATE, build_lr_pipeline

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
            "axes.titleweight": "bold",
        }
    )


def plot_lr_coefficients(coef_df: pd.DataFrame, out_path: Path) -> None:
    """Horizontal bar chart of standardized Logistic Regression coefficients (non-redundant set)."""
    plot_df = coef_df.sort_values("std_coef", ascending=True)
    colors = ["#E45756" if v >= 0 else "#4C78A8" for v in plot_df["std_coef"]]

    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    ax.barh(plot_df["feature"], plot_df["std_coef"], color=colors)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_xlabel("Standardized Coefficient (on log1p-transformed, scaled metrics)")
    ax.set_title("Logistic Regression (Balanced) Feature Coefficients\n(Exact redundant t and b dropped for interpretability)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_rf_importance_comparison(rf_df: pd.DataFrame, out_path: Path) -> None:
    """Side-by-side comparison of RF permutation importance (ROC-AUC) vs. Gini impurity."""
    top_perm = rf_df.sort_values("perm_auc_mean", ascending=False).head(15)
    top_perm = top_perm.sort_values("perm_auc_mean", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.4), sharey=True)
    axes[0].barh(
        top_perm["feature"],
        top_perm["perm_auc_mean"],
        xerr=top_perm["perm_auc_std"],
        color="#E45756",
        capsize=3,
    )
    axes[0].axvline(0, color="#333333", linewidth=0.9)
    axes[0].set_xlabel("Mean Decrease in Holdout ROC-AUC (15 repeats)")
    axes[0].set_title("A. Permutation Importance (Holdout)")

    axes[1].barh(top_perm["feature"], top_perm["gini_importance"], color="#4C78A8")
    axes[1].set_xlabel("Mean Decrease in Impurity (Training)")
    axes[1].set_title("B. Gini Impurity Importance (Train)")

    fig.suptitle("Random Forest (Tuned, Balanced): Top 15 Features by Permutation Importance", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_interpretation() -> dict[str, Any]:
    """Compute LR standardized coefficients and RF permutation/impurity importances."""
    configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_arff()
    variants, _ = build_dataset_variants(raw_df)
    primary_df = variants["primary"]

    split_path = MODELS_DIR / "holdout_split.npz"
    rf_model_path = MODELS_DIR / "rf_tuned_balanced.joblib"
    if not split_path.exists() or not rf_model_path.exists():
        raise FileNotFoundError(
            "Saved model artifacts missing in outputs/models/. Run `python -m src.train_evaluate` first."
        )
    split_npz = np.load(split_path)
    train_idx = split_npz["train_idx"]
    test_idx = split_npz["test_idx"]

    X_train = primary_df.iloc[train_idx][FEATURE_COLS].reset_index(drop=True)
    y_train = primary_df.iloc[train_idx][TARGET_COL].to_numpy()
    X_test = primary_df.iloc[test_idx][FEATURE_COLS].reset_index(drop=True)
    y_test = primary_df.iloc[test_idx][TARGET_COL].to_numpy()

    exp_summary_path = METRICS_DIR / "experiment_summary.json"
    best_lr_c = 1.0
    if exp_summary_path.exists():
        with exp_summary_path.open("r", encoding="utf-8") as fh:
            best_lr_c = float(json.load(fh)["tuning"]["lr_best_C"])

    # 1) Logistic Regression standardized coefficients on reduced (non-redundant t, b) set
    reduced_cols = [c for c in FEATURE_COLS if c not in REDUNDANT_COLS_FOR_LINEAR]
    lr_reduced = build_lr_pipeline(class_weight="balanced", c_val=best_lr_c)
    lr_reduced.fit(X_train[reduced_cols], y_train)
    coefs = lr_reduced.named_steps["clf"].coef_[0]
    lr_coef_df = pd.DataFrame(
        {
            "feature": reduced_cols,
            "std_coef": np.round(coefs, 4),
            "abs_std_coef": np.round(np.abs(coefs), 4),
            "odds_ratio_per_1sd": np.round(np.exp(coefs), 4),
        }
    ).sort_values("abs_std_coef", ascending=False).reset_index(drop=True)
    lr_coef_df.to_csv(METRICS_DIR / "lr_coefficients.csv", index=False)

    # Compute LR permutation importance on the same reduced (non-redundant t, b) model
    # so exact collinearity (t = e/18) does not distort permutation drops via sign cancellation.
    lr_perm = permutation_importance(
        lr_reduced,
        X_test[reduced_cols],
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    lr_perm_df = pd.DataFrame(
        {
            "feature": reduced_cols,
            "perm_auc_mean": np.round(lr_perm.importances_mean, 5),
            "perm_auc_std": np.round(lr_perm.importances_std, 5),
        }
    ).sort_values("perm_auc_mean", ascending=False).reset_index(drop=True)
    lr_perm_df.to_csv(METRICS_DIR / "lr_permutation_importance.csv", index=False)

    # 2) Random Forest permutation importance (holdout) + Gini impurity importance (train)
    rf_model = joblib.load(rf_model_path)
    rf_gini = rf_model.named_steps["clf"].feature_importances_
    rf_perm = permutation_importance(
        rf_model, X_test, y_test, scoring="roc_auc", n_repeats=15, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_imp_df = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "perm_auc_mean": np.round(rf_perm.importances_mean, 5),
            "perm_auc_std": np.round(rf_perm.importances_std, 5),
            "gini_importance": np.round(rf_gini, 5),
        }
    ).sort_values("perm_auc_mean", ascending=False).reset_index(drop=True)
    rf_imp_df.to_csv(METRICS_DIR / "rf_feature_importance.csv", index=False)

    plot_lr_coefficients(lr_coef_df, FIGURES_DIR / "12_lr_coefficients.png")
    plot_rf_importance_comparison(rf_imp_df, FIGURES_DIR / "13_rf_feature_importance.png")

    summary = {
        "lr_reduced_features_note": "Dropped algebraically redundant t and b before refitting LR(Balanced) for cleaner coefficient signs.",
        "lr_top_8_by_abs_coef": lr_coef_df.head(8).to_dict(orient="records"),
        "lr_top_8_by_perm_auc": lr_perm_df.head(8).to_dict(orient="records"),
        "rf_top_8_by_perm_auc": rf_imp_df.head(8).to_dict(orient="records"),
        "rf_top_8_by_gini": rf_imp_df.sort_values("gini_importance", ascending=False)
        .head(8)[["feature", "gini_importance", "perm_auc_mean"]]
        .to_dict(orient="records"),
    }
    with (METRICS_DIR / "interpretation_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


if __name__ == "__main__":
    print(json.dumps(run_interpretation(), indent=2))
