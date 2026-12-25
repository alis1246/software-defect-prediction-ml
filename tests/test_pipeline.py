"""Automated verification tests for data integrity, leakage prevention, and generated artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from src.data_loader import (
    EXPECTED_MD5,
    FEATURE_COLS,
    METRICS_DIR,
    PROCESSED_CSV_PATH,
    PROJECT_ROOT,
    RAW_ARFF_PATH,
    REDUNDANT_COLS_FOR_LINEAR,
    TARGET_COL,
    build_dataset_variants,
    compute_md5,
    ensure_raw_dataset,
    load_raw_arff,
    make_group_holdout_split,
    prepare_base_clean,
)

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


def test_raw_dataset_integrity_and_md5() -> None:
    assert RAW_ARFF_PATH.exists(), "Raw jm1.arff file is missing."
    assert compute_md5(RAW_ARFF_PATH) == EXPECTED_MD5, "Raw jm1.arff MD5 checksum mismatch."


def test_raw_schema_and_actual_class_counts() -> None:
    raw = load_raw_arff()
    assert raw.shape[0] == 10885
    assert list(raw.columns[:22]) == FEATURE_COLS + [TARGET_COL]
    assert int((raw[TARGET_COL] == 0).sum()) == 8779
    assert int((raw[TARGET_COL] == 1).sum()) == 2106
    assert int(raw[FEATURE_COLS].isna().any(axis=1).sum()) == 5
    assert int(raw[FEATURE_COLS].isna().sum().sum()) == 25


def test_primary_cleaning_retains_conflicts_and_removes_exact_duplicates() -> None:
    variants, audit = build_dataset_variants()
    primary = variants["primary"]
    conflict_free = variants["conflict_free"]

    # No missing values remain
    assert int(primary[FEATURE_COLS].isna().sum().sum()) == 0
    # Zero exact full-row duplicates remain
    assert int(primary.duplicated(subset=FEATURE_COLS + [TARGET_COL]).sum()) == 0
    # All 88 conflicting-label groups are retained in primary
    group_nlabels = primary.groupby("feature_group_id")[TARGET_COL].nunique()
    n_conflicting = int((group_nlabels > 1).sum())
    assert n_conflicting == 88
    # Conflict-free subset is strictly smaller by 2 * 88 = 176 rows
    assert len(primary) - len(conflict_free) == 176
    assert audit["base_cleaning"]["n_sentinel_removed"] == 2
    assert audit["base_cleaning"]["n_missing_rows_removed"] == 5


def test_zero_feature_vector_leakage_in_holdout_and_cv() -> None:
    variants, _ = build_dataset_variants()
    primary = variants["primary"]

    train_idx, test_idx = make_group_holdout_split(primary, n_splits=5, test_fold=0)
    assert len(set(train_idx) & set(test_idx)) == 0
    train_groups = set(primary.iloc[train_idx]["feature_group_id"])
    test_groups = set(primary.iloc[test_idx]["feature_group_id"])
    assert len(train_groups & test_groups) == 0

    # Verify exact feature tuples do not overlap either
    tr_keys = set(primary.iloc[train_idx][FEATURE_COLS].itertuples(index=False, name=None))
    te_keys = set(primary.iloc[test_idx][FEATURE_COLS].itertuples(index=False, name=None))
    assert len(tr_keys & te_keys) == 0

    # Verify all 5 CV folds have zero group overlap
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold_tr, fold_va in sgkf.split(
        primary[FEATURE_COLS], primary[TARGET_COL], primary["feature_group_id"]
    ):
        g_tr = set(primary.iloc[fold_tr]["feature_group_id"])
        g_va = set(primary.iloc[fold_va]["feature_group_id"])
        assert len(g_tr & g_va) == 0


def test_processed_csv_and_experiment_artifacts_exist_and_match() -> None:
    assert PROCESSED_CSV_PATH.exists(), "Processed CSV missing."
    processed = pd.read_csv(PROCESSED_CSV_PATH)
    variants, _ = build_dataset_variants()
    assert len(processed) == len(variants["primary"])

    required_metrics = [
        "cleaning_audit.json",
        "eda_descriptive_stats.csv",
        "eda_mann_whitney_tests.csv",
        "eda_summary.json",
        "cv_results_primary.csv",
        "holdout_results_primary.csv",
        "feature_ablations.csv",
        "sensitivity_comparison.csv",
        "experiment_summary.json",
        "lr_coefficients.csv",
        "lr_permutation_importance.csv",
        "rf_feature_importance.csv",
        "interpretation_summary.json",
    ]
    for fname in required_metrics:
        p = METRICS_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty metric artifact: {fname}"

    with (METRICS_DIR / "experiment_summary.json").open("r", encoding="utf-8") as fh:
        exp = json.load(fh)
    assert exp["split_info"]["overlapping_groups"] == 0

    holdout_df = pd.read_csv(METRICS_DIR / "holdout_results_primary.csv")
    # Sanity check confusion matrix sums equal holdout test size
    n_test = exp["split_info"]["n_test"]
    for _, row in holdout_df.iterrows():
        cm_sum = int(row["tn"] + row["fp"] + row["fn"] + row["tp"])
        assert cm_sum == n_test, f"Confusion matrix sum mismatch for {row['model']}"
        assert 0.0 <= row["roc_auc"] <= 1.0
        assert 0.0 <= row["pr_auc"] <= 1.0

    # Verify all expected figures were generated and are non-empty PNGs
    pngs = sorted(FIGURES_DIR.glob("*.png"))
    assert len(pngs) == 13, f"Expected 13 figures, found {len(pngs)}: {[p.name for p in pngs]}"
    for png in pngs:
        assert png.stat().st_size > 5000, f"Figure looks unexpectedly small: {png.name}"


def test_md5_record_file_matches_constant() -> None:
    md5_file = PROJECT_ROOT / "data" / "raw" / "jm1.arff.md5"
    assert md5_file.exists(), "Tracked MD5 checksum file is missing."
    recorded = md5_file.read_text(encoding="utf-8").splitlines()[0].split()[0].lower()
    assert recorded == EXPECTED_MD5


def test_ensure_raw_dataset_rejects_corrupt_checksum(tmp_path: Path) -> None:
    corrupt = tmp_path / "jm1.arff"
    corrupt.write_bytes(b"corrupted content")
    with pytest.raises(ValueError, match="MD5 mismatch"):
        ensure_raw_dataset(corrupt, download_if_missing=False)


def test_load_raw_arff_rejects_ragged_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    header = ["@relation TEST"]
    for col in FEATURE_COLS:
        header.append(f"@attribute {col} numeric")
    header.append(f"@attribute {TARGET_COL} {{false,true}}")
    header.append("@data")
    # Truncated row: only 21 values instead of 22
    header.append(",".join(["1"] * len(FEATURE_COLS)))
    bad_file = tmp_path / "bad.arff"
    bad_file.write_text("\n".join(header), encoding="utf-8")

    monkeypatch.setattr("src.data_loader.ensure_raw_dataset", lambda path, download_if_missing=True: path)
    with pytest.raises(ValueError, match="Malformed ARFF row"):
        load_raw_arff(bad_file, download_if_missing=False)


def test_prepare_base_clean_handles_non_default_index() -> None:
    raw = load_raw_arff()
    reindexed = raw.copy()
    reindexed.index = range(1000, 1000 + len(raw))
    cleaned, stats = prepare_base_clean(reindexed)
    assert stats["n_sentinel_removed"] == 2
    assert stats["n_missing_rows_removed"] == 5
    assert len(cleaned) == 10878


def test_all_variants_finite_non_negative_and_lr_perm_non_redundant() -> None:
    variants, _ = build_dataset_variants()
    for name, df in variants.items():
        arr = df[FEATURE_COLS].to_numpy(dtype=float)
        assert not np.isnan(arr).any(), f"NaN found in variant {name}"
        assert not np.isinf(arr).any(), f"Inf found in variant {name}"
        assert (arr >= 0).all(), f"Negative value found in variant {name} (breaks log1p)"

    cv_df = pd.read_csv(METRICS_DIR / "cv_results_primary.csv")
    assert len(cv_df) == 6
    sens_df = pd.read_csv(METRICS_DIR / "sensitivity_comparison.csv")
    assert len(sens_df) == 10
    ab_df = pd.read_csv(METRICS_DIR / "feature_ablations.csv")
    assert len(ab_df) == 3

    lr_perm_df = pd.read_csv(METRICS_DIR / "lr_permutation_importance.csv")
    assert len(lr_perm_df) == len(FEATURE_COLS) - len(REDUNDANT_COLS_FOR_LINEAR)
    assert not set(REDUNDANT_COLS_FOR_LINEAR) & set(lr_perm_df["feature"])
