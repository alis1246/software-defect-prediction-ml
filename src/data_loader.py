"""Data acquisition, integrity verification, ARFF parsing, cleaning, and splitting for JM1."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

RAW_ARFF_PATH = RAW_DIR / "jm1.arff"
PROCESSED_CSV_PATH = PROCESSED_DIR / "jm1_cleaned_primary.csv"
CLEANING_AUDIT_PATH = METRICS_DIR / "cleaning_audit.json"

OPENML_URL = "https://openml.org/data/v1/download/53936/jm1.arff"
EXPECTED_MD5 = "0c19aefce52ccb955d0de57e4c0fe8bf"
TARGET_COL = "defects"

# Exact ARFF attribute names (note lowercase 'oc' in locCodeAndComment)
FEATURE_COLS = [
    "loc",
    "v(g)",
    "ev(g)",
    "iv(g)",
    "n",
    "v",
    "l",
    "d",
    "i",
    "e",
    "b",
    "t",
    "lOCode",
    "lOComment",
    "lOBlank",
    "locCodeAndComment",
    "uniq_Op",
    "uniq_Opnd",
    "total_Op",
    "total_Opnd",
    "branchCount",
]

# Columns 5..20 (indices 4..19) that are simultaneously 0 on 1,332 rows
HALSTEAD_AND_LINE_COLS = FEATURE_COLS[4:20]

# Exact or near-exact algebraically redundant derived columns (r >= 0.999)
REDUNDANT_COLS_FOR_LINEAR = ["t", "b"]

# Sentinel / placeholder row indices observed at the start of raw jm1.arff
SENTINEL_ROW_INDICES = (0, 1)


def compute_md5(file_path: Path) -> str:
    """Compute hexadecimal MD5 digest for a file."""
    digest = hashlib.md5()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_raw_dataset(
    raw_path: Path = RAW_ARFF_PATH,
    download_if_missing: bool = True,
    timeout_seconds: int = 60,
) -> Path:
    """Verify the raw ARFF exists and matches the expected MD5 checksum.

    Downloads atomically to a temporary file and validates MD5 before moving it
    into place, so interrupted or corrupted downloads never leave a broken file
    at `raw_path`.
    """
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        if not download_if_missing:
            raise FileNotFoundError(f"Raw dataset not found at {raw_path}")
        tmp_path = raw_path.with_suffix(raw_path.suffix + ".tmp")
        try:
            with urlopen(OPENML_URL, timeout=timeout_seconds) as resp, tmp_path.open("wb") as out:
                shutil.copyfileobj(resp, out)
            downloaded_md5 = compute_md5(tmp_path)
            if downloaded_md5 != EXPECTED_MD5:
                raise ValueError(
                    f"Downloaded MD5 mismatch for {OPENML_URL}: "
                    f"expected {EXPECTED_MD5}, got {downloaded_md5}"
                )
            tmp_path.replace(raw_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    actual_md5 = compute_md5(raw_path)
    if actual_md5 != EXPECTED_MD5:
        raise ValueError(
            f"MD5 mismatch for {raw_path}: expected {EXPECTED_MD5}, got {actual_md5}"
        )
    return raw_path


def load_raw_arff(
    raw_path: Path = RAW_ARFF_PATH,
    download_if_missing: bool = True,
) -> pd.DataFrame:
    """Parse OpenML/PROMISE jm1.arff into a DataFrame preserving original row indices.

    If `raw_path` is absent and `download_if_missing=True`, the file is fetched
    automatically from OpenML and verified against `EXPECTED_MD5`. Missing values
    marked as '?' are parsed as NaN. Target 'defects' is encoded as integer binary
    (0 = false / non-defective, 1 = true / defective).
    """
    ensure_raw_dataset(raw_path, download_if_missing=download_if_missing)

    attributes: list[str] = []
    rows: list[list[str]] = []
    in_data = False

    with raw_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            low = line.lower()
            if low.startswith("@attribute"):
                parts = line.split()
                attributes.append(parts[1].strip("'\""))
            elif low.startswith("@data"):
                in_data = True
            elif in_data:
                parts = [item.strip() for item in line.split(",")]
                if len(parts) != len(attributes):
                    raise ValueError(
                        f"Malformed ARFF row {len(rows)}: expected {len(attributes)} fields, got {len(parts)}"
                    )
                rows.append(parts)

    if not attributes or not rows:
        raise ValueError(f"Failed to parse attributes or rows from {raw_path}")

    df = pd.DataFrame(rows, columns=attributes)

    expected_cols = FEATURE_COLS + [TARGET_COL]
    if list(df.columns) != expected_cols:
        raise ValueError(
            f"Unexpected schema in {raw_path}: got {list(df.columns)}, expected {expected_cols}"
        )

    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col].replace("?", np.nan), errors="raise")

    valid_labels = {"false": 0, "true": 1}
    unknown_labels = set(df[TARGET_COL].unique()) - set(valid_labels)
    if unknown_labels:
        raise ValueError(f"Unexpected target labels: {unknown_labels}")

    df[TARGET_COL] = df[TARGET_COL].map(valid_labels).astype(int)
    df["raw_row_id"] = np.arange(len(df), dtype=int)
    return df


def assign_feature_group_ids(df: pd.DataFrame, feature_cols: list[str] = FEATURE_COLS) -> pd.Series:
    """Assign a deterministic integer group ID to every unique feature vector.

    Rows sharing identical values across all 21 software metrics receive the
    same `feature_group_id` so group-aware splitting prevents identical metric
    vectors from leaking across training and test sets.
    """
    # Use exact tuple keys to eliminate any theoretical hash collision risk
    keys = pd.Series(
        list(df[feature_cols].itertuples(index=False, name=None)),
        index=df.index,
    )
    codes, _ = pd.factorize(keys, sort=True)
    return pd.Series(codes, index=df.index, name="feature_group_id", dtype=int)


def add_halstead_zero_flag(df: pd.DataFrame) -> pd.Series:
    """Flag rows where all 16 Halstead and line-count metrics are simultaneously zero."""
    return (df[HALSTEAD_AND_LINE_COLS].fillna(-1).eq(0).all(axis=1)).astype(int)


def prepare_base_clean(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove the 2 dummy sentinel rows and 5 rows containing missing '?' values."""
    df = raw_df.reset_index(drop=True).copy()
    n_raw = len(df)

    # Verify the two sentinel rows match expected anomalies before dropping
    # (uses explicit ValueError instead of assert so checks survive `python -O`)
    row0 = df.iloc[0]
    row1 = df.iloc[1]
    if not (np.isclose(row0["loc"], 1.1) and row0[TARGET_COL] == 0):
        raise ValueError("Row 0 sentinel check failed; refusing to drop unexpected row.")
    if not ((row1[FEATURE_COLS] == 1.0).all() and row1[TARGET_COL] == 1):
        raise ValueError("Row 1 sentinel check failed; refusing to drop unexpected row.")

    df = df.drop(index=list(SENTINEL_ROW_INDICES)).copy()
    n_after_sentinel = len(df)

    missing_mask = df[FEATURE_COLS].isna().any(axis=1)
    missing_row_ids = df.loc[missing_mask, "raw_row_id"].tolist()
    missing_labels = df.loc[missing_mask, TARGET_COL].value_counts().sort_index().to_dict()
    df = df.loc[~missing_mask].copy().reset_index(drop=True)
    n_after_missing = len(df)

    df["halstead_all_zero"] = add_halstead_zero_flag(df)
    df["feature_group_id"] = assign_feature_group_ids(df, FEATURE_COLS)

    stats = {
        "n_raw": n_raw,
        "md5_verified": EXPECTED_MD5,
        "n_sentinel_removed": n_raw - n_after_sentinel,
        "sentinel_raw_row_ids": list(SENTINEL_ROW_INDICES),
        "n_missing_rows_removed": n_after_sentinel - n_after_missing,
        "missing_raw_row_ids": missing_row_ids,
        "missing_rows_label_counts": {str(k): int(v) for k, v in missing_labels.items()},
        "n_after_base_clean": n_after_missing,
        "n_halstead_all_zero_base": int(df["halstead_all_zero"].sum()),
    }
    return df, stats


def summarize_dataset(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Compute reproducible class, duplicate, conflict, and group statistics."""
    group_nlabels = df.groupby("feature_group_id")[TARGET_COL].nunique()
    conflicting_gids = set(group_nlabels[group_nlabels > 1].index)
    conflict_mask = df["feature_group_id"].isin(conflicting_gids)

    n_total = len(df)
    n_pos = int((df[TARGET_COL] == 1).sum())
    n_neg = int((df[TARGET_COL] == 0).sum())
    n_groups = int(df["feature_group_id"].nunique())
    n_exact_dups = int(df.duplicated(subset=FEATURE_COLS + [TARGET_COL], keep="first").sum())

    return {
        "variant": name,
        "n_rows": n_total,
        "n_unique_feature_groups": n_groups,
        "n_exact_duplicate_rows_remaining": n_exact_dups,
        "n_conflicting_feature_groups": len(conflicting_gids),
        "n_rows_in_conflicting_groups": int(conflict_mask.sum()),
        "pct_rows_in_conflicting_groups": round(float(conflict_mask.mean() * 100.0), 2),
        "n_halstead_all_zero": int(df["halstead_all_zero"].sum()),
        "n_false": n_neg,
        "n_true": n_pos,
        "pct_false": round(n_neg / n_total * 100.0, 2),
        "pct_true": round(n_pos / n_total * 100.0, 2),
        "imbalance_ratio_false_to_true": round(n_neg / n_pos, 2) if n_pos else None,
    }


def build_dataset_variants(raw_df: pd.DataFrame | None = None) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Build primary approved dataset plus sensitivity variants.

    Variants:
    - primary: base clean -> remove exact full-row duplicates -> RETAIN conflicting-label groups.
    - no_dedup: base clean only (retains duplicate multiplicity and empirical label frequencies).
    - conflict_free: primary -> remove all rows belonging to conflicting-label groups.
    - primary_no_zero_halstead: primary -> exclude rows with all-zero Halstead/line block.
    """
    if raw_df is None:
        raw_df = load_raw_arff()

    base_df, base_stats = prepare_base_clean(raw_df)

    # Primary: exact full-row deduplication while retaining conflicting-label groups
    primary_df = (
        base_df.drop_duplicates(subset=FEATURE_COLS + [TARGET_COL], keep="first")
        .copy()
        .reset_index(drop=True)
    )
    # Reassign compact sequential group IDs (exact feature mapping unchanged)
    primary_df["feature_group_id"] = assign_feature_group_ids(primary_df, FEATURE_COLS)

    # Sensitivity A: keep exact duplicates (original empirical frequencies)
    no_dedup_df = base_df.copy().reset_index(drop=True)

    # Sensitivity B: drop all conflicting-label feature groups
    n_labels = primary_df.groupby("feature_group_id")[TARGET_COL].nunique()
    conflicting_gids = set(n_labels[n_labels > 1].index)
    conflict_free_df = (
        primary_df.loc[~primary_df["feature_group_id"].isin(conflicting_gids)]
        .copy()
        .reset_index(drop=True)
    )
    conflict_free_df["feature_group_id"] = assign_feature_group_ids(conflict_free_df, FEATURE_COLS)

    # Sensitivity D: exclude all-zero Halstead rows from primary dataset
    no_zero_hal_df = (
        primary_df.loc[primary_df["halstead_all_zero"] == 0]
        .copy()
        .reset_index(drop=True)
    )
    no_zero_hal_df["feature_group_id"] = assign_feature_group_ids(no_zero_hal_df, FEATURE_COLS)

    # Quantify multiplicity-collapse impact for conflicting groups (crucial transparency note!)
    raw_conflict_rows = base_df.groupby("feature_group_id")[TARGET_COL].agg(["count", "sum", "nunique"])
    raw_conflict_rows = raw_conflict_rows[raw_conflict_rows["nunique"] > 1].copy()
    raw_conflict_rows["raw_pos_rate"] = raw_conflict_rows["sum"] / raw_conflict_rows["count"]
    raw_conflict_rows["after_exact_dedup_pos_rate"] = 0.5  # exactly 1 false + 1 true remain
    raw_conflict_rows["n_false_raw"] = raw_conflict_rows["count"] - raw_conflict_rows["sum"]

    top_conflicts = (
        raw_conflict_rows.sort_values("count", ascending=False)
        .head(5)
        .reset_index()[["feature_group_id", "count", "n_false_raw", "sum", "raw_pos_rate"]]
        .rename(columns={"sum": "n_true_raw"})
        .to_dict(orient="records")
    )
    for item in top_conflicts:
        item["raw_pos_rate"] = round(float(item["raw_pos_rate"]), 4)

    audit = {
        "base_cleaning": base_stats,
        "raw_summary": {
            "n_rows": int(len(raw_df)),
            "n_missing_rows": int(raw_df[FEATURE_COLS].isna().any(axis=1).sum()),
            "n_missing_cells": int(raw_df[FEATURE_COLS].isna().sum().sum()),
            "missing_by_column": {
                col: int(cnt) for col, cnt in raw_df[FEATURE_COLS].isna().sum().items() if cnt > 0
            },
            "n_false": int((raw_df[TARGET_COL] == 0).sum()),
            "n_true": int((raw_df[TARGET_COL] == 1).sum()),
            "pct_false": round(float((raw_df[TARGET_COL] == 0).mean() * 100.0), 2),
            "pct_true": round(float((raw_df[TARGET_COL] == 1).mean() * 100.0), 2),
        },
        "exact_duplicates_removed_from_base": int(len(base_df) - len(primary_df)),
        "variants": {
            "primary": summarize_dataset(primary_df, "primary"),
            "no_dedup": summarize_dataset(no_dedup_df, "no_dedup"),
            "conflict_free": summarize_dataset(conflict_free_df, "conflict_free"),
            "primary_no_zero_halstead": summarize_dataset(
                no_zero_hal_df, "primary_no_zero_halstead"
            ),
        },
        "conflicting_group_audit": {
            "n_conflicting_groups": int(len(raw_conflict_rows)),
            "n_base_rows_in_conflicting_groups": int(raw_conflict_rows["count"].sum()),
            "n_base_false_in_conflicting_groups": int(raw_conflict_rows["n_false_raw"].sum()),
            "n_base_true_in_conflicting_groups": int(raw_conflict_rows["sum"].sum()),
            "n_primary_rows_in_conflicting_groups": int(len(raw_conflict_rows) * 2),
            "mean_raw_pos_rate_unweighted": round(float(raw_conflict_rows["raw_pos_rate"].mean()), 4),
            "top_5_largest_conflicting_groups": top_conflicts,
        },
    }

    variants = {
        "primary": primary_df,
        "no_dedup": no_dedup_df,
        "conflict_free": conflict_free_df,
        "primary_no_zero_halstead": no_zero_hal_df,
    }
    return variants, audit


def make_group_holdout_split(
    df: pd.DataFrame,
    n_splits: int = 5,
    test_fold: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic ~80/20 stratified group-aware train/test split.

    Uses StratifiedGroupKFold(n_splits=5) grouped by `feature_group_id` so:
    - No identical feature vector appears in both train and test.
    - Class balance is preserved as closely as possible.
    Note: scikit-learn's StratifiedGroupKFold ignores random_state when shuffle=False;
    we pass shuffle=True, random_state=42 for deterministic reproducible shuffling.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    splits = list(sgkf.split(df[FEATURE_COLS], df[TARGET_COL], df["feature_group_id"]))
    train_idx, test_idx = splits[test_fold]

    # Assert zero feature-vector group overlap between train and test
    train_groups = set(df.iloc[train_idx]["feature_group_id"])
    test_groups = set(df.iloc[test_idx]["feature_group_id"])
    overlap = train_groups & test_groups
    if overlap:
        raise AssertionError(f"Group leakage detected! {len(overlap)} overlapping groups.")

    return train_idx, test_idx


def export_processed_and_audit() -> dict[str, Any]:
    """Run full loading/cleaning pipeline and export primary CSV and audit JSON."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_arff()
    variants, audit = build_dataset_variants(raw_df)
    variants["primary"].to_csv(PROCESSED_CSV_PATH, index=False)

    with CLEANING_AUDIT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    return audit


if __name__ == "__main__":
    summary = export_processed_and_audit()
    print(json.dumps(summary, indent=2))
