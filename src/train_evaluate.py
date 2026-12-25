"""Model training, group-aware cross-validation, holdout evaluation, and sensitivity analysis."""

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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data_loader import (
    FEATURE_COLS,
    METRICS_DIR,
    PROJECT_ROOT,
    REDUNDANT_COLS_FOR_LINEAR,
    TARGET_COL,
    build_dataset_variants,
    load_raw_arff,
    make_group_holdout_split,
)

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
RANDOM_STATE = 42
N_SPLITS = 5

COLOR_MAP = {
    "Dummy (Most Frequent)": "#9E9E9E",
    "Logistic Regression (Unweighted)": "#4C78A8",
    "Logistic Regression (Balanced)": "#1F4E79",
    "Random Forest (Unweighted)": "#F58518",
    "Random Forest (Balanced)": "#B84A00",
    "Random Forest (Tuned, Balanced)": "#E45756",
}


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


def build_lr_pipeline(class_weight: str | None = None, c_val: float = 1.0) -> Pipeline:
    """Logistic Regression pipeline with log1p skew reduction and StandardScaler."""
    return Pipeline(
        [
            ("log1p", FunctionTransformer(np.log1p, validate=False)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    alpha=1.0 / c_val,
                    class_weight=class_weight,
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_rf_pipeline(
    class_weight: str | None = None,
    n_estimators: int = 300,
    max_depth: int | None = 12,
    min_samples_leaf: int = 5,
) -> Pipeline:
    """Random Forest pipeline (scaling not required for tree ensembles)."""
    return Pipeline(
        [
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight=class_weight,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            )
        ]
    )


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute binary classification metrics with positive class = 1 (defective)."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "false_alarm_rate_pf": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_cv(
    model_builder,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray | None,
    use_group_cv: bool = True,
) -> tuple[dict[str, float], np.ndarray]:
    """Run 5-fold CV and return mean/std metrics plus out-of-fold probabilities."""
    if use_group_cv:
        assert groups is not None, "groups must be provided when use_group_cv=True"
        splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        splits = list(splitter.split(X, y, groups))
    else:
        splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        splits = list(splitter.split(X, y))

    fold_metrics: list[dict[str, Any]] = []
    oof_probs = np.zeros(len(y), dtype=float)
    seen_counts = np.zeros(len(y), dtype=int)

    for tr_idx, va_idx in splits:
        if use_group_cv:
            overlap = set(groups[tr_idx]) & set(groups[va_idx])
            if overlap:
                raise AssertionError(f"CV group leakage detected: {len(overlap)} overlapping groups")
        pipe = model_builder()
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        probs = pipe.predict_proba(X.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = probs
        seen_counts[va_idx] += 1
        fold_metrics.append(compute_metrics(y[va_idx], probs, threshold=0.5))

    if not (seen_counts == 1).all():
        raise AssertionError("CV folds failed to cover every observation exactly once.")

    agg: dict[str, float] = {}
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_alarm_rate_pf"]:
        vals = [m[key] for m in fold_metrics]
        agg[f"{key}_mean"] = round(float(np.mean(vals)), 4)
        agg[f"{key}_std"] = round(float(np.std(vals, ddof=1)), 4)
    return agg, oof_probs


def find_best_f1_threshold(y_true: np.ndarray, oof_probs: np.ndarray) -> float:
    """Select decision threshold maximizing F1 strictly on training OOF probabilities."""
    thresholds = np.linspace(0.10, 0.85, 76)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        score = f1_score(y_true, (oof_probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 3)


def plot_roc_and_pr_curves(
    y_test: np.ndarray,
    prob_map: dict[str, np.ndarray],
    out_roc: Path,
    out_pr: Path,
) -> None:
    """Generate ROC and Precision-Recall comparison plots on the holdout test set."""
    # ROC Curve
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    for name, probs in prob_map.items():
        if name.startswith("Dummy"):
            continue
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", linewidth=2.0, color=COLOR_MAP.get(name))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.1, label="Random Chance (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate (Probability of False Alarm)")
    ax.set_ylabel("True Positive Rate (Recall / Probability of Detection)")
    ax.set_title("Holdout ROC Curves (Group-Aware Test Split)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.8)
    fig.savefig(out_roc)
    plt.close(fig)

    # PR Curve
    prevalence = float(np.mean(y_test))
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    for name, probs in prob_map.items():
        if name.startswith("Dummy"):
            continue
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap_val = average_precision_score(y_test, probs)
        ax.plot(rec, prec, label=f"{name} (AP = {ap_val:.3f})", linewidth=2.0, color=COLOR_MAP.get(name))
    ax.axhline(prevalence, color="black", linestyle="--", linewidth=1.1, label=f"No-Skill Baseline (AP = {prevalence:.3f})")
    ax.set_xlabel("Recall (Defective Class)")
    ax.set_ylabel("Precision (Defective Class)")
    ax.set_title("Holdout Precision-Recall Curves (Group-Aware Test Split)")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", frameon=True, fontsize=8.8)
    fig.savefig(out_pr)
    plt.close(fig)


def plot_confusion_matrices(
    y_test: np.ndarray,
    prob_map: dict[str, np.ndarray],
    selected_models: list[tuple[str, float]],
    out_path: Path,
) -> None:
    """Plot side-by-side confusion matrices on the holdout test set."""
    n = len(selected_models)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2))
    if n == 1:
        axes = [axes]

    for ax, (name, thresh) in zip(axes, selected_models):
        y_pred = (prob_map[name] >= thresh).astype(int)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        annot = np.array(
            [[f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
        )
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: false", "Pred: true"],
            yticklabels=["Actual: false", "Actual: true"],
            ax=ax,
        )
        ax.set_title(f"{name}\n(threshold = {thresh:.2f})", fontsize=10)

    fig.suptitle("Holdout Confusion Matrices (Row-Normalized Percentages)", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_threshold_tradeoff(
    y_val_oof: np.ndarray,
    oof_probs: np.ndarray,
    chosen_thresh: float,
    model_name: str,
    out_path: Path,
) -> None:
    """Plot precision, recall, and F1 vs. decision threshold on training OOF predictions."""
    thresholds = np.linspace(0.05, 0.85, 81)
    precs, recs, f1s = [], [], []
    for t in thresholds:
        yp = (oof_probs >= t).astype(int)
        precs.append(precision_score(y_val_oof, yp, zero_division=0))
        recs.append(recall_score(y_val_oof, yp, zero_division=0))
        f1s.append(f1_score(y_val_oof, yp, zero_division=0))

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.plot(thresholds, precs, label="Precision", linewidth=2.0, color="#4C78A8")
    ax.plot(thresholds, recs, label="Recall", linewidth=2.0, color="#E45756")
    ax.plot(thresholds, f1s, label="F1-Score", linewidth=2.2, color="#2E8B57")
    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1.2, label="Default (0.50)")
    ax.axvline(chosen_thresh, color="#F58518", linestyle="--", linewidth=1.5, label=f"OOF-Best F1 ({chosen_thresh:.2f})")
    ax.set_xlabel("Decision Threshold (P(defects = true))")
    ax.set_ylabel("Score")
    ax.set_title(f"Threshold Trade-off on Training OOF Predictions: {model_name}")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_sensitivity_comparison(sens_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart comparing ROC-AUC and PR-AUC across data-cleaning & split variants."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=False)
    bar_h = 0.36

    for ax, metric_col, std_col, title in [
        (axes[0], "roc_auc_mean", "roc_auc_std", "5-Fold CV ROC-AUC"),
        (axes[1], "pr_auc_mean", "pr_auc_std", "5-Fold CV PR-AUC (Average Precision)"),
    ]:
        lr_sub = sens_df[sens_df["model"] == "Logistic Regression (Balanced)"].reset_index(drop=True)
        rf_sub = sens_df[sens_df["model"] == "Random Forest (Balanced)"].reset_index(drop=True)
        v_labels = lr_sub["variant_label"].tolist()
        yp = np.arange(len(v_labels))
        ax.barh(yp - bar_h / 2, lr_sub[metric_col], bar_h, xerr=lr_sub[std_col], label="LR (Balanced)", color="#4C78A8", capsize=3)
        ax.barh(yp + bar_h / 2, rf_sub[metric_col], bar_h, xerr=rf_sub[std_col], label="RF (Balanced)", color="#E45756", capsize=3)
        ax.set_yticks(yp)
        ax.set_yticklabels(v_labels)
        ax.set_xlabel(title)
        ax.set_title(title)
        ax.invert_yaxis()
        ax.legend(
            frameon=True,
            fontsize=8.5,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=2,
        )
        ax.set_xlim(0, min(1.0, max(lr_sub[metric_col].max(), rf_sub[metric_col].max()) + 0.14))

    fig.suptitle("Sensitivity Analysis: Impact of Cleaning & Split Strategy (Mean ± SD, 5-Fold CV)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.subplots_adjust(bottom=0.22, wspace=0.45)
    fig.savefig(out_path)
    plt.close(fig)


def run_training_and_evaluation() -> dict[str, Any]:
    """Execute primary experiments, tuning, holdout evaluation, and sensitivity ablations."""
    configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_arff()
    variants, audit = build_dataset_variants(raw_df)
    primary_df = variants["primary"]

    # Deterministic ~80/20 group-aware holdout split
    train_idx, test_idx = make_group_holdout_split(primary_df, n_splits=5, test_fold=0)
    X_train = primary_df.iloc[train_idx][FEATURE_COLS].reset_index(drop=True)
    y_train = primary_df.iloc[train_idx][TARGET_COL].to_numpy()
    g_train = primary_df.iloc[train_idx]["feature_group_id"].to_numpy()

    X_test = primary_df.iloc[test_idx][FEATURE_COLS].reset_index(drop=True)
    y_test = primary_df.iloc[test_idx][TARGET_COL].to_numpy()
    g_test = primary_df.iloc[test_idx]["feature_group_id"].to_numpy()

    assert len(set(g_train) & set(g_test)) == 0, "Holdout train/test group leakage!"

    split_info = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_groups": int(len(np.unique(g_train))),
        "test_groups": int(len(np.unique(g_test))),
        "overlapping_groups": 0,
        "train_positive_count": int(y_train.sum()),
        "train_positive_pct": round(float(y_train.mean() * 100.0), 2),
        "test_positive_count": int(y_test.sum()),
        "test_positive_pct": round(float(y_test.mean() * 100.0), 2),
    }

    # Lightweight group-aware hyperparameter tuning for Logistic Regression & Random Forest
    inner_cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    lr_grid = GridSearchCV(
        build_lr_pipeline(class_weight="balanced"),
        param_grid={"clf__alpha": [0.1, 1.0, 10.0, 100.0]},
        scoring="roc_auc",
        cv=inner_cv,
        n_jobs=-1,
        refit=True,
    )
    lr_grid.fit(X_train, y_train, groups=g_train)
    best_lr_c = round(1.0 / float(lr_grid.best_params_["clf__alpha"]), 6)

    rf_grid = GridSearchCV(
        build_rf_pipeline(class_weight="balanced"),
        param_grid={
            "clf__max_depth": [8, 12, 20, None],
            "clf__min_samples_leaf": [2, 5, 10],
        },
        scoring="roc_auc",
        cv=inner_cv,
        n_jobs=-1,
        refit=True,
    )
    rf_grid.fit(X_train, y_train, groups=g_train)
    best_rf_params = {
        "max_depth": rf_grid.best_params_["clf__max_depth"],
        "min_samples_leaf": int(rf_grid.best_params_["clf__min_samples_leaf"]),
    }

    # Model registry for primary comparison
    model_specs = {
        "Dummy (Most Frequent)": lambda: Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression (Unweighted)": lambda: build_lr_pipeline(class_weight=None, c_val=best_lr_c),
        "Logistic Regression (Balanced)": lambda: build_lr_pipeline(class_weight="balanced", c_val=best_lr_c),
        "Random Forest (Unweighted)": lambda: build_rf_pipeline(class_weight=None, max_depth=12, min_samples_leaf=5),
        "Random Forest (Balanced)": lambda: build_rf_pipeline(class_weight="balanced", max_depth=12, min_samples_leaf=5),
        "Random Forest (Tuned, Balanced)": lambda: build_rf_pipeline(
            class_weight="balanced",
            n_estimators=400,
            max_depth=best_rf_params["max_depth"],
            min_samples_leaf=best_rf_params["min_samples_leaf"],
        ),
    }

    cv_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    holdout_probs: dict[str, np.ndarray] = {}
    oof_store: dict[str, np.ndarray] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, builder in model_specs.items():
        cv_agg, oof_probs = evaluate_cv(builder, X_train, y_train, g_train, use_group_cv=True)
        oof_store[name] = oof_probs
        cv_rows.append({"model": name, **cv_agg})

        pipe = builder()
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe
        test_probs = pipe.predict_proba(X_test)[:, 1]
        holdout_probs[name] = test_probs

        default_m = compute_metrics(y_test, test_probs, threshold=0.5)
        holdout_rows.append({"model": name, "threshold_mode": "default_0.50", **default_m})

    # Threshold tuning strictly from training OOF predictions (applied to holdout test once)
    tuned_thresholds: dict[str, float] = {}
    for name in [
        "Logistic Regression (Unweighted)",
        "Logistic Regression (Balanced)",
        "Random Forest (Unweighted)",
        "Random Forest (Tuned, Balanced)",
    ]:
        best_t = find_best_f1_threshold(y_train, oof_store[name])
        tuned_thresholds[name] = best_t
        tuned_m = compute_metrics(y_test, holdout_probs[name], threshold=best_t)
        holdout_rows.append({"model": name, "threshold_mode": "oof_max_f1", **tuned_m})

    cv_df = pd.DataFrame(cv_rows)
    holdout_df = pd.DataFrame(holdout_rows)
    cv_df.to_csv(METRICS_DIR / "cv_results_primary.csv", index=False)
    holdout_df.to_csv(METRICS_DIR / "holdout_results_primary.csv", index=False)

    # Save primary fitted models + split indices for src/interpret.py
    joblib.dump(fitted_models["Logistic Regression (Balanced)"], MODELS_DIR / "lr_balanced.joblib")
    joblib.dump(fitted_models["Random Forest (Tuned, Balanced)"], MODELS_DIR / "rf_tuned_balanced.joblib")
    np.savez(MODELS_DIR / "holdout_split.npz", train_idx=train_idx, test_idx=test_idx)

    # Additional quick feature ablations on primary dataset (5-fold group CV)
    ablation_rows: list[dict[str, Any]] = []
    # 1) LR without exact algebraically redundant cols (t, b)
    X_no_tb = primary_df[[c for c in FEATURE_COLS if c not in REDUNDANT_COLS_FOR_LINEAR]]
    m_no_tb, _ = evaluate_cv(
        lambda: build_lr_pipeline(class_weight="balanced", c_val=best_lr_c),
        X_no_tb,
        primary_df[TARGET_COL].to_numpy(),
        primary_df["feature_group_id"].to_numpy(),
        use_group_cv=True,
    )
    ablation_rows.append({"ablation": "LR (Balanced) drop t & b", **m_no_tb})

    # 2) LR & RF adding explicit halstead_all_zero binary indicator
    X_with_flag = primary_df[FEATURE_COLS + ["halstead_all_zero"]]
    for lbl, fn in [
        ("LR (Balanced) + halstead_all_zero flag", lambda: build_lr_pipeline(class_weight="balanced", c_val=best_lr_c)),
        ("RF (Balanced) + halstead_all_zero flag", lambda: build_rf_pipeline(class_weight="balanced", max_depth=12, min_samples_leaf=5)),
    ]:
        m_flag, _ = evaluate_cv(
            fn,
            X_with_flag,
            primary_df[TARGET_COL].to_numpy(),
            primary_df["feature_group_id"].to_numpy(),
            use_group_cv=True,
        )
        ablation_rows.append({"ablation": lbl, **m_flag})
    pd.DataFrame(ablation_rows).to_csv(METRICS_DIR / "feature_ablations.csv", index=False)

    # Sensitivity comparison across 5 cleaning / splitting strategies (5-fold CV on full variant)
    sensitivity_configs = [
        ("primary", "Primary\n(Exact dedup, group CV)", variants["primary"], True),
        ("no_dedup", "No Dedup\n(Keep counts, group CV)", variants["no_dedup"], True),
        ("conflict_free", "Conflict-Free\n(Drop 88 groups, group CV)", variants["conflict_free"], True),
        ("naive_split", "Primary + Naive Split\n(NO grouping — ungrouped CV)", variants["primary"], False),
        ("no_zero_hal", "Primary\n(Drop zero-Halstead, group CV)", variants["primary_no_zero_halstead"], True),
    ]
    sens_rows: list[dict[str, Any]] = []
    for key, label, vdf, use_grp in sensitivity_configs:
        Xv = vdf[FEATURE_COLS]
        yv = vdf[TARGET_COL].to_numpy()
        gv = vdf["feature_group_id"].to_numpy() if use_grp else None
        for mname, builder in [
            ("Logistic Regression (Balanced)", lambda: build_lr_pipeline(class_weight="balanced", c_val=best_lr_c)),
            ("Random Forest (Balanced)", lambda: build_rf_pipeline(class_weight="balanced", max_depth=12, min_samples_leaf=5)),
        ]:
            agg, _ = evaluate_cv(builder, Xv, yv, gv, use_group_cv=use_grp)
            sens_rows.append(
                {
                    "variant_key": key,
                    "variant_label": label,
                    "n_rows": int(len(vdf)),
                    "use_group_cv": use_grp,
                    "model": mname,
                    **agg,
                }
            )
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(METRICS_DIR / "sensitivity_comparison.csv", index=False)

    # Generate evaluation plots
    plot_roc_and_pr_curves(
        y_test,
        holdout_probs,
        FIGURES_DIR / "07_roc_curves.png",
        FIGURES_DIR / "08_pr_curves.png",
    )
    plot_confusion_matrices(
        y_test,
        holdout_probs,
        [
            ("Random Forest (Unweighted)", 0.50),
            ("Logistic Regression (Balanced)", 0.50),
            ("Random Forest (Unweighted)", tuned_thresholds["Random Forest (Unweighted)"]),
        ],
        FIGURES_DIR / "09_confusion_matrices.png",
    )
    plot_threshold_tradeoff(
        y_train,
        oof_store["Random Forest (Unweighted)"],
        tuned_thresholds["Random Forest (Unweighted)"],
        "Random Forest (Unweighted)",
        FIGURES_DIR / "10_threshold_tradeoff_rf.png",
    )
    plot_sensitivity_comparison(sens_df, FIGURES_DIR / "11_sensitivity_comparison.png")

    summary = {
        "split_info": split_info,
        "tuning": {
            "lr_best_C": best_lr_c,
            "lr_best_cv_roc_auc": round(float(lr_grid.best_score_), 4),
            "rf_best_params": best_rf_params,
            "rf_best_cv_roc_auc": round(float(rf_grid.best_score_), 4),
        },
        "oof_best_f1_thresholds": tuned_thresholds,
        "cv_results_primary": cv_rows,
        "holdout_results_primary": holdout_rows,
        "feature_ablations": ablation_rows,
        "sensitivity_comparison": sens_rows,
        "cleaning_variant_counts": {k: v["n_rows"] for k, v in audit["variants"].items()},
    }
    with (METRICS_DIR / "experiment_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


if __name__ == "__main__":
    out = run_training_and_evaluation()
    print("Split:", json.dumps(out["split_info"]))
    print("Tuning:", json.dumps(out["tuning"]))
    print("Thresholds:", json.dumps(out["oof_best_f1_thresholds"]))
