"""Unit tests for the Streamlit application core logic (app/core.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.core import (
    MODEL_SPECS,
    build_csv_template_bytes,
    get_median_defaults,
    inspect_csv_schema,
    load_metrics_bundle,
    load_model,
    predict_single,
    read_uploaded_csv,
    validate_and_predict_batch,
    validate_single_input,
)
from src.data_loader import FEATURE_COLS, HALSTEAD_AND_LINE_COLS


def _sample_row_dict(value: float = 10.0) -> dict[str, float]:
    return {col: value for col in FEATURE_COLS}


def test_csv_template_has_exact_headers() -> None:
    data = build_csv_template_bytes()
    df = pd.read_csv(pd.io.common.BytesIO(data))
    assert list(df.columns) == ["module_id"] + FEATURE_COLS
    assert len(df) == 0


def test_inspect_csv_schema_detects_missing_case_mismatch_and_extras() -> None:
    bad_cols = [
        "lOCodeAndComment" if c == "locCodeAndComment" else c
        for c in FEATURE_COLS
    ] + ["module_id", "extra_notes", "defects"]
    info = inspect_csv_schema(bad_cols)
    assert not info["valid_schema"]
    assert info["missing_columns"] == ["locCodeAndComment"]
    assert info["case_hints"]["locCodeAndComment"] == "lOCodeAndComment"
    assert info["extra_columns"] == ["lOCodeAndComment", "module_id", "extra_notes"]
    assert info["has_target_column"] is True


def test_read_uploaded_csv_rejects_duplicate_headers_and_empty() -> None:
    with pytest.raises(ValueError, match="empty"):
        read_uploaded_csv(b"")

    dup_csv = "loc,loc,v(g)\n1,2,3\n".encode("utf-8")
    with pytest.raises(ValueError, match="duplicate column headers"):
        read_uploaded_csv(dup_csv)


def test_validate_single_input_rejects_invalid_and_flags_zero_halstead() -> None:
    bad = _sample_row_dict(5.0)
    bad["loc"] = -1.0
    bad["v(g)"] = "abc"
    bad["n"] = ""
    df, errors, zh = validate_single_input(bad)
    assert df is None
    assert len(errors) == 3
    assert zh is False

    zeros = _sample_row_dict(1.0)
    for col in HALSTEAD_AND_LINE_COLS:
        zeros[col] = 0.0
    df_z, errors_z, zh_z = validate_single_input(zeros)
    assert df_z is not None
    assert errors_z == []
    assert zh_z is True


def test_loaded_models_match_feature_schema_and_single_prediction_exact() -> None:
    bundle = load_metrics_bundle()
    medians = get_median_defaults(bundle["eda_descriptive"])
    row_df, errs, _ = validate_single_input(medians)
    assert row_df is not None and errs == []

    for key, spec in MODEL_SPECS.items():
        if not spec.artifact_path.exists():
            pytest.skip(f"Local model {spec.artifact_filename} not generated.")
        model = load_model(key)
        assert list(model.feature_names_in_) == FEATURE_COLS
        direct_prob = float(model.predict_proba(row_df[FEATURE_COLS])[0, 1])
        pred = predict_single(model, spec, row_df, spec.default_threshold)
        assert np.isclose(pred["defect_probability"], direct_prob, atol=1e-12)
        assert pred["predicted_class"] == int(direct_prob >= spec.default_threshold)


def test_batch_prediction_reorders_safely_preserves_id_and_reports_invalid_rows() -> None:
    spec = MODEL_SPECS["lr_balanced"]
    if not spec.artifact_path.exists():
        pytest.skip("Local lr_balanced.joblib not generated.")
    model = load_model("lr_balanced")

    bundle = load_metrics_bundle()
    medians = get_median_defaults(bundle["eda_descriptive"])

    # Valid row 1 (medians), invalid row 2 (negative loc + non-numeric v), valid row 3 (zeros Halstead)
    r1 = {"module_id": "MOD_A", **medians}
    r2 = {"module_id": "MOD_BAD", **medians, "loc": "-5", "v": "oops"}
    r3 = {"module_id": "MOD_ZERO", **{k: (0.0 if k in HALSTEAD_AND_LINE_COLS else v) for k, v in medians.items()}}
    r4 = {"module_id": "MOD_INF", **medians, "e": "inf"}

    # Deliberately reverse column order to verify feature-order invariance!
    reversed_cols = ["module_id"] + list(reversed(FEATURE_COLS)) + ["unused_extra"]
    df_rev = pd.DataFrame([{**r, "unused_extra": "x"} for r in (r1, r2, r3, r4)])[reversed_cols]

    res = validate_and_predict_batch(df_rev, model, spec, threshold=0.52, id_column="module_id")
    assert res["ok"] is True
    assert res["total_rows"] == 4
    assert res["valid_rows"] == 2
    assert res["invalid_rows"] == 2
    assert res["halstead_zero_count"] == 1
    assert res["schema"]["extra_columns"] == ["module_id", "unused_extra"]

    # Preserved IDs
    assert list(res["results_df"]["module_id"]) == ["MOD_A", "MOD_ZERO"]
    assert list(res["invalid_df"]["module_id"]) == ["MOD_BAD", "MOD_INF"]
    assert "negative" in res["invalid_df"].iloc[0]["validation_errors"]
    assert "non-numeric" in res["invalid_df"].iloc[0]["validation_errors"]
    assert "non-finite" in res["invalid_df"].iloc[1]["validation_errors"]

    # Exact probability match against canonical FEATURE_COLS ordering
    canon_X = pd.DataFrame([[r1[c] for c in FEATURE_COLS], [r3[c] for c in FEATURE_COLS]], columns=FEATURE_COLS, dtype=float)
    expected_probs = np.round(model.predict_proba(canon_X)[:, 1], 4)
    np.testing.assert_allclose(res["results_df"]["defect_probability"].to_numpy(), expected_probs, atol=1e-12)
    assert list(res["results_df"]["predicted_class"]) == [int(p >= 0.52) for p in model.predict_proba(canon_X)[:, 1]]


def test_load_model_unknown_key_raises() -> None:
    with pytest.raises(KeyError):
        load_model("nonexistent_model")


def test_exact_locCodeAndComment_spelling_everywhere() -> None:
    from app.core import FEATURE_DESCRIPTIONS, FEATURE_GROUPS

    assert "locCodeAndComment" in FEATURE_COLS
    assert "lOCodeAndComment" not in FEATURE_COLS
    assert "IOCodeAndComment" not in FEATURE_COLS

    line_group_names = [feat for feat, _ in FEATURE_GROUPS["Line Count Breakdown"]]
    assert "locCodeAndComment" in line_group_names
    assert "lOCodeAndComment" not in line_group_names
    assert "locCodeAndComment" in FEATURE_DESCRIPTIONS

    tpl_cols = list(pd.read_csv(pd.io.common.BytesIO(build_csv_template_bytes())).columns)
    assert "locCodeAndComment" in tpl_cols
    assert "lOCodeAndComment" not in tpl_cols

    for key, spec in MODEL_SPECS.items():
        if spec.artifact_path.exists():
            model = load_model(key)
            assert "locCodeAndComment" in list(model.feature_names_in_)
            assert "lOCodeAndComment" not in list(model.feature_names_in_)
