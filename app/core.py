"""Core model loading, validation, and inference logic (UI-independent)."""

from __future__ import annotations

import difflib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_loader import (
    EXPECTED_MD5,
    FEATURE_COLS,
    HALSTEAD_AND_LINE_COLS,
    METRICS_DIR,
    PROCESSED_CSV_PATH,
    PROJECT_ROOT,
    TARGET_COL,
)

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
MAX_UPLOAD_MB = 200
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a frozen, persisted model served by the application."""

    key: str
    display_name: str
    artifact_filename: str
    default_threshold: float
    documented_thresholds: tuple[tuple[str, float], ...]
    preprocessing_note: str
    summary: str

    @property
    def artifact_path(self) -> Path:
        return MODELS_DIR / self.artifact_filename


MODEL_SPECS: dict[str, ModelSpec] = {
    "rf_tuned_balanced": ModelSpec(
        key="rf_tuned_balanced",
        display_name="Random Forest (Tuned, Balanced)",
        artifact_filename="rf_tuned_balanced.joblib",
        default_threshold=0.50,
        documented_thresholds=(("Default / OOF-Best F1 (0.50)", 0.50),),
        preprocessing_note="No feature scaling required (tree-based ensemble).",
        summary=(
            "400 trees, max_depth=8, min_samples_leaf=10, class_weight='balanced'. "
            "Trained on 7,123 deduplicated modules (5-fold group-aware CV ROC-AUC 0.7054, "
            "holdout ROC-AUC 0.6846, F1 0.4442)."
        ),
    ),
    "lr_balanced": ModelSpec(
        key="lr_balanced",
        display_name="Logistic Regression (Balanced)",
        artifact_filename="lr_balanced.joblib",
        default_threshold=0.50,
        documented_thresholds=(
            ("Default (0.50)", 0.50),
            ("OOF-Best F1 (0.52)", 0.52),
        ),
        preprocessing_note="Internal Pipeline: log1p(x) → StandardScaler → L2 Logistic Regression (alpha=1.0).",
        summary=(
            "Regularized linear classifier with class_weight='balanced'. "
            "Trained on 7,123 deduplicated modules (5-fold group-aware CV ROC-AUC 0.7027, "
            "holdout ROC-AUC 0.6831, F1 0.4328 at 0.50 / 0.4371 at 0.52)."
        ),
    ),
}

FEATURE_GROUPS: dict[str, list[tuple[str, str]]] = {
    "Size & McCabe Complexity": [
        ("loc", "McCabe total lines of code"),
        ("v(g)", "Cyclomatic complexity"),
        ("ev(g)", "Essential complexity"),
        ("iv(g)", "Design complexity"),
        ("branchCount", "Control-flow branch count"),
    ],
    "Line Count Breakdown": [
        ("lOCode", "Lines of executable code"),
        ("lOComment", "Lines of comments"),
        ("lOBlank", "Blank lines"),
        ("locCodeAndComment", "Lines with code and comment"),
    ],
    "Halstead Base Counts": [
        ("uniq_Op", "Unique operators (μ1)"),
        ("uniq_Opnd", "Unique operands (μ2)"),
        ("total_Op", "Total operators (N1)"),
        ("total_Opnd", "Total operands (N2)"),
    ],
    "Halstead Derived Metrics": [
        ("n", "Program length (N1 + N2)"),
        ("v", "Program volume"),
        ("l", "Program level"),
        ("d", "Difficulty"),
        ("i", "Intelligence content"),
        ("e", "Programming effort"),
        ("b", "Halstead estimated bugs"),
        ("t", "Time estimator (seconds)"),
    ],
}

FEATURE_DESCRIPTIONS: dict[str, str] = {
    col: desc for items in FEATURE_GROUPS.values() for col, desc in items
}


def check_local_artifacts() -> dict[str, bool]:
    """Report availability of local tracked and gitignored runtime assets."""
    return {
        "metrics_available": (METRICS_DIR / "experiment_summary.json").exists(),
        "figures_available": len(list(FIGURES_DIR.glob("*.png"))) == 13,
        "processed_data_available": PROCESSED_CSV_PATH.exists(),
        "rf_model_available": MODEL_SPECS["rf_tuned_balanced"].artifact_path.exists(),
        "lr_model_available": MODEL_SPECS["lr_balanced"].artifact_path.exists(),
    }


def load_model(model_key: str):
    """Load a persisted scikit-learn pipeline and verify its schema matches FEATURE_COLS."""
    if model_key not in MODEL_SPECS:
        raise KeyError(f"Unknown model key '{model_key}'. Choose from {list(MODEL_SPECS)}.")
    spec = MODEL_SPECS[model_key]
    if not spec.artifact_path.exists():
        raise FileNotFoundError(
            f"Saved model '{spec.artifact_path.name}' not found in {MODELS_DIR}. "
            "Run `python -m src.run_all` from the repository root to regenerate models."
        )
    model = joblib.load(spec.artifact_path)
    expected_in = list(getattr(model, "feature_names_in_", []))
    if expected_in and expected_in != FEATURE_COLS:
        raise ValueError(
            f"Model feature schema mismatch for '{spec.artifact_filename}': "
            f"expected {FEATURE_COLS}, got {expected_in}."
        )
    return model


def load_metrics_bundle() -> dict[str, Any]:
    """Load tracked evaluation tables and JSON summaries from outputs/metrics/."""
    required = [
        "cleaning_audit.json",
        "eda_summary.json",
        "experiment_summary.json",
        "interpretation_summary.json",
        "eda_descriptive_stats.csv",
        "eda_mann_whitney_tests.csv",
        "cv_results_primary.csv",
        "holdout_results_primary.csv",
        "feature_ablations.csv",
        "sensitivity_comparison.csv",
        "lr_coefficients.csv",
        "lr_permutation_importance.csv",
        "rf_feature_importance.csv",
    ]
    missing = [f for f in required if not (METRICS_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing metric artifacts in {METRICS_DIR}: {missing}. "
            "Run `python -m src.run_all` to regenerate them."
        )

    return {
        "cleaning_audit": json.loads((METRICS_DIR / "cleaning_audit.json").read_text(encoding="utf-8")),
        "eda_summary": json.loads((METRICS_DIR / "eda_summary.json").read_text(encoding="utf-8")),
        "experiment_summary": json.loads((METRICS_DIR / "experiment_summary.json").read_text(encoding="utf-8")),
        "interpretation_summary": json.loads((METRICS_DIR / "interpretation_summary.json").read_text(encoding="utf-8")),
        "eda_descriptive": pd.read_csv(METRICS_DIR / "eda_descriptive_stats.csv"),
        "eda_mann_whitney": pd.read_csv(METRICS_DIR / "eda_mann_whitney_tests.csv"),
        "cv_results": pd.read_csv(METRICS_DIR / "cv_results_primary.csv"),
        "holdout_results": pd.read_csv(METRICS_DIR / "holdout_results_primary.csv"),
        "feature_ablations": pd.read_csv(METRICS_DIR / "feature_ablations.csv"),
        "sensitivity": pd.read_csv(METRICS_DIR / "sensitivity_comparison.csv"),
        "lr_coefficients": pd.read_csv(METRICS_DIR / "lr_coefficients.csv"),
        "lr_permutation": pd.read_csv(METRICS_DIR / "lr_permutation_importance.csv"),
        "rf_importance": pd.read_csv(METRICS_DIR / "rf_feature_importance.csv"),
    }


def load_primary_dataset() -> pd.DataFrame | None:
    """Load the local processed CSV if present (returns None on fresh clone without running pipeline)."""
    if not PROCESSED_CSV_PATH.exists():
        return None
    return pd.read_csv(PROCESSED_CSV_PATH)


def get_median_defaults(descriptive_df: pd.DataFrame) -> dict[str, float]:
    """Return neutral primary-dataset medians strictly as input-form defaults."""
    med_map = dict(zip(descriptive_df["feature"], descriptive_df["median"]))
    return {col: float(med_map.get(col, 0.0)) for col in FEATURE_COLS}


def build_csv_template_bytes() -> bytes:
    """Generate a blank CSV template containing an optional module_id plus exact 21 JM1 columns."""
    buf = io.StringIO()
    cols = ["module_id"] + FEATURE_COLS
    pd.DataFrame(columns=cols).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _suggest_column_match(missing_col: str, available_cols: list[str]) -> str | None:
    low_map = {c.strip().lower(): c for c in available_cols}
    exact_ci = low_map.get(missing_col.lower())
    if exact_ci is not None:
        return exact_ci
    # Catch near-typos like OpenML's prose spelling 'lOCodeAndComment' vs 'locCodeAndComment'
    matches = difflib.get_close_matches(missing_col.lower(), list(low_map.keys()), n=1, cutoff=0.82)
    return low_map[matches[0]] if matches else None


def inspect_csv_schema(raw_columns: list[str]) -> dict[str, Any]:
    """Audit uploaded CSV headers against exact case-sensitive 21 JM1 feature names."""
    seen: set[str] = set()
    duplicates: list[str] = []
    for col in raw_columns:
        if col in seen and col not in duplicates:
            duplicates.append(col)
        seen.add(col)

    missing_cols = [c for c in FEATURE_COLS if c not in seen]
    case_hints: dict[str, str] = {}
    for mc in missing_cols:
        suggestion = _suggest_column_match(mc, raw_columns)
        if suggestion is not None:
            case_hints[mc] = suggestion

    extra_cols = [c for c in raw_columns if c not in FEATURE_COLS and c != TARGET_COL]
    has_target_col = TARGET_COL in seen

    return {
        "valid_schema": len(duplicates) == 0 and len(missing_cols) == 0,
        "duplicate_columns": duplicates,
        "missing_columns": missing_cols,
        "case_hints": case_hints,
        "extra_columns": extra_cols,
        "has_target_column": has_target_col,
        "matched_count": len(FEATURE_COLS) - len(missing_cols),
    }


def _validate_single_value(raw_val: Any) -> tuple[float | None, str | None]:
    if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
        return None, "missing/blank"
    try:
        if isinstance(raw_val, bool):
            return None, "boolean not allowed"
        val = float(raw_val)
    except (TypeError, ValueError):
        return None, f"non-numeric ('{raw_val}')"
    if np.isnan(val):
        return None, "missing (NaN)"
    if np.isinf(val):
        return None, "non-finite (Inf)"
    if val < 0:
        return None, f"negative ({val:g})"
    return val, None


def validate_single_input(values: dict[str, Any]) -> tuple[pd.DataFrame | None, list[str], bool]:
    """Validate one module's 21 JM1 metric inputs and return exact-ordered 1-row DataFrame."""
    errors: list[str] = []
    parsed: dict[str, float] = {}
    for col in FEATURE_COLS:
        if col not in values:
            errors.append(f"Missing required feature '{col}'.")
            continue
        val, err = _validate_single_value(values[col])
        if err is not None:
            errors.append(f"'{col}': {err}.")
        else:
            parsed[col] = val  # type: ignore[assignment]

    if errors:
        return None, errors, False

    row_df = pd.DataFrame([[parsed[col] for col in FEATURE_COLS]], columns=FEATURE_COLS)
    halstead_zero = bool(row_df[HALSTEAD_AND_LINE_COLS].eq(0).all(axis=1).iloc[0])
    return row_df, [], halstead_zero


def predict_single(
    model,
    spec: ModelSpec,
    row_df: pd.DataFrame,
    threshold: float,
) -> dict[str, Any]:
    """Score a validated 1-row DataFrame strictly in FEATURE_COLS order."""
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Threshold must lie in (0, 1), got {threshold}.")
    ordered = row_df[FEATURE_COLS].astype(float)
    prob = float(model.predict_proba(ordered)[0, 1])
    pred_class = int(prob >= threshold)
    halstead_zero = bool(ordered[HALSTEAD_AND_LINE_COLS].eq(0).all(axis=1).iloc[0])
    return {
        "model_key": spec.key,
        "model_name": spec.display_name,
        "threshold": float(threshold),
        "defect_probability": prob,
        "predicted_class": pred_class,
        "predicted_label": "Defective" if pred_class == 1 else "Non-defective",
        "halstead_all_zero": halstead_zero,
    }


def validate_and_predict_batch(
    raw_df: pd.DataFrame,
    model,
    spec: ModelSpec,
    threshold: float,
    id_column: str | None = None,
) -> dict[str, Any]:
    """Validate an uploaded batch CSV row-by-row and score every valid row identically to training.

    - Never silently reorders wrongly or drops invalid rows without reporting them.
    - Preserves `id_column` when supplied.
    - Flags duplicate headers, missing columns, case mismatches, extra columns, and
      per-row missing/non-numeric/Inf/negative values.
    """
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Threshold must lie in (0, 1), got {threshold}.")

    schema = inspect_csv_schema(list(raw_df.columns))
    if not schema["valid_schema"]:
        return {
            "ok": False,
            "schema": schema,
            "error": "Uploaded CSV failed required schema validation.",
            "total_rows": int(len(raw_df)),
            "valid_rows": 0,
            "invalid_rows": int(len(raw_df)),
            "results_df": pd.DataFrame(),
            "invalid_df": pd.DataFrame(),
        }

    if len(raw_df) == 0:
        return {
            "ok": False,
            "schema": schema,
            "error": "Uploaded CSV contains headers but zero data rows.",
            "total_rows": 0,
            "valid_rows": 0,
            "invalid_rows": 0,
            "results_df": pd.DataFrame(),
            "invalid_df": pd.DataFrame(),
        }

    if id_column is not None and id_column not in raw_df.columns:
        raise ValueError(f"Selected identifier column '{id_column}' is not in the uploaded CSV.")

    valid_indices: list[int] = []
    valid_feature_rows: list[list[float]] = []
    invalid_records: list[dict[str, Any]] = []

    for pos, (_, row) in enumerate(raw_df.iterrows()):
        row_errors: list[str] = []
        parsed_vals: list[float] = []
        for col in FEATURE_COLS:
            val, err = _validate_single_value(row[col])
            if err is not None:
                row_errors.append(f"{col}: {err}")
            else:
                parsed_vals.append(val)  # type: ignore[arg-type]

        if row_errors:
            rec: dict[str, Any] = {"csv_row": pos + 2}  # 1-indexed + header row
            if id_column is not None:
                rec[id_column] = row[id_column]
            rec["error_count"] = len(row_errors)
            rec["validation_errors"] = "; ".join(row_errors)
            invalid_records.append(rec)
        else:
            valid_indices.append(pos)
            valid_feature_rows.append(parsed_vals)

    invalid_df = pd.DataFrame(invalid_records)

    if not valid_feature_rows:
        return {
            "ok": True,
            "schema": schema,
            "error": None,
            "total_rows": int(len(raw_df)),
            "valid_rows": 0,
            "invalid_rows": int(len(invalid_df)),
            "predicted_defective": 0,
            "predicted_non_defective": 0,
            "defective_rate_pct": 0.0,
            "halstead_zero_count": 0,
            "mean_probability": None,
            "results_df": pd.DataFrame(),
            "invalid_df": invalid_df,
        }

    X_valid = pd.DataFrame(valid_feature_rows, columns=FEATURE_COLS, dtype=float)
    probs = model.predict_proba(X_valid[FEATURE_COLS])[:, 1]
    preds = (probs >= threshold).astype(int)
    zh_flags = X_valid[HALSTEAD_AND_LINE_COLS].eq(0).all(axis=1).to_numpy()

    out_data: dict[str, Any] = {"csv_row": [idx + 2 for idx in valid_indices]}
    if id_column is not None:
        out_data[id_column] = raw_df.iloc[valid_indices][id_column].tolist()

    out_data["predicted_class"] = preds
    out_data["predicted_label"] = np.where(preds == 1, "Defective", "Non-defective")
    out_data["defect_probability"] = np.round(probs, 4)
    out_data["threshold_used"] = round(float(threshold), 2)
    out_data["model_used"] = spec.display_name
    out_data["halstead_all_zero"] = zh_flags
    for col in FEATURE_COLS:
        out_data[col] = X_valid[col].to_numpy()

    results_df = pd.DataFrame(out_data)
    n_def = int((preds == 1).sum())
    n_val = int(len(results_df))

    return {
        "ok": True,
        "schema": schema,
        "error": None,
        "total_rows": int(len(raw_df)),
        "valid_rows": n_val,
        "invalid_rows": int(len(invalid_df)),
        "predicted_defective": n_def,
        "predicted_non_defective": n_val - n_def,
        "defective_rate_pct": round(n_def / n_val * 100.0, 2),
        "halstead_zero_count": int(zh_flags.sum()),
        "mean_probability": round(float(np.mean(probs)), 4),
        "results_df": results_df,
        "invalid_df": invalid_df,
    }


def read_uploaded_csv(file_bytes: bytes) -> pd.DataFrame:
    """Parse uploaded CSV bytes preserving raw strings so validation catches every anomaly."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise ValueError(
            f"Uploaded file ({size_mb:.1f} MB) exceeds the {MAX_UPLOAD_MB} MB limit. "
            "Split the CSV into smaller batches and try again."
        )
    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Uploaded file is not valid UTF-8 text CSV.") from exc
    except MemoryError as exc:
        raise ValueError(
            f"Not enough memory to decode this CSV ({len(file_bytes) / (1024 * 1024):.1f} MB). "
            "Try splitting it into smaller batches."
        ) from exc
    # Keep duplicate column names visible (no silent .1 mangling when possible) and preserve strings
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    # Check raw header line explicitly because pandas auto-renames duplicate column names
    first_line = next((ln for ln in text.splitlines() if ln.strip()), "")
    if first_line:
        raw_headers = [h.strip().strip('"') for h in first_line.split(",")]
        if len(raw_headers) != len(set(raw_headers)):
            seen: set[str] = set()
            dups = []
            for h in raw_headers:
                if h in seen and h not in dups:
                    dups.append(h)
                seen.add(h)
            raise ValueError(f"Uploaded CSV contains duplicate column headers: {dups}.")
    return df


def format_artifact_info() -> dict[str, str]:
    """Return short static provenance metadata for display in the sidebar/footer."""
    return {
        "dataset": "NASA PROMISE JM1 (OpenML ID 1053)",
        "md5": EXPECTED_MD5,
        "target": TARGET_COL,
        "n_features": str(len(FEATURE_COLS)),
    }
