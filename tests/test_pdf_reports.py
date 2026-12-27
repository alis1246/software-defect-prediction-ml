"""Tests for ReportLab PDF exports (Full Analysis & Batch Predictions) and teal theming."""

from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
import pytest
from pypdf import PdfReader

from app.core import (
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    MODEL_SPECS,
    get_median_defaults,
    load_metrics_bundle,
    load_model,
    validate_and_predict_batch,
)
from app.pdf_reports import (
    LARGE_BATCH_PDF_WARN_ROWS,
    generate_batch_prediction_pdf,
    generate_full_analysis_pdf,
)
from app.theme import build_css, configure_altair_chart, get_theme_tokens
from src.data_loader import FEATURE_COLS, HALSTEAD_AND_LINE_COLS


def _extract_text(pdf_bytes: bytes) -> tuple[int, str, int]:
    """Return (num_pages, full_extracted_text, embedded_image_count)."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    img_count = sum(len(page.images) for page in reader.pages)
    return len(reader.pages), text, img_count


def test_full_analysis_pdf_sections_metrics_and_figures() -> None:
    bundle = load_metrics_bundle()
    pdf_bytes = generate_full_analysis_pdf(bundle, generated_at=datetime(2026, 12, 26, 22, 0))
    assert pdf_bytes.startswith(b"%PDF-")

    n_pages, text, n_images = _extract_text(pdf_bytes)
    assert n_pages >= 8, f"Expected multi-page full report, got {n_pages} pages."
    assert n_images >= 13, f"Expected all 13 embedded figures, found {n_images}."

    # Verify required section headings appear
    required_headings = [
        "Executive Summary",
        "Project Objective and Problem Statement",
        "Dataset Overview",
        "Data Cleaning and Preprocessing",
        "Exploratory Data Analysis",
        "Statistical Analysis",
        "Model Descriptions and Methodology",
        "Cross-Validation and Holdout Evaluation",
        "Model Comparison Tables",
        "ROC and Precision-Recall Curves",
        "Confusion Matrices",
        "Feature Importance and Model Interpretation",
        "Sensitivity and Ablation Analysis",
        "Key Findings and Observations",
        "Limitations and Technical Caveats",
        "Conclusion and Future Scope",
    ]
    for heading in required_headings:
        assert heading in text, f"Missing required section heading: {heading}"

    # Verify actual project metrics appear (no fabricated numbers)
    for token in ["10,885", "8,905", "8,817", "0.7054", "0.7027", "0.6846", "0.6831", "0.4598", "0.2250", "2026-12-26"]:
        assert token in text, f"Missing verified metric/metadata token in PDF: {token}"


def test_batch_pdf_metadata_valid_invalid_separation_and_zero_halstead() -> None:
    spec = MODEL_SPECS["rf_tuned_balanced"]
    if not spec.artifact_path.exists():
        pytest.skip("Local rf_tuned_balanced.joblib not available.")
    model = load_model("rf_tuned_balanced")
    med = get_median_defaults(load_metrics_bundle()["eda_descriptive"])

    rows = [
        {"module_id": "VALID_MED", **med},
        {"module_id": "ZERO_HAL_OK", **{k: (0.0 if k in HALSTEAD_AND_LINE_COLS else v) for k, v in med.items()}},
        {"module_id": "INVALID_NEG_BAD", **med, "loc": -7, "v": "not_a_number"},
    ]
    df = pd.DataFrame(rows)
    outcome = validate_and_predict_batch(df, model, spec, threshold=0.50, id_column="module_id")

    pdf_bytes = generate_batch_prediction_pdf(
        outcome=outcome,
        filename="qa_upload.csv",
        model_spec=spec,
        threshold=0.50,
        id_column="module_id",
        generated_at=datetime(2026, 12, 26, 22, 15),
    )
    assert pdf_bytes.startswith(b"%PDF-")
    n_pages, text, _ = _extract_text(pdf_bytes)
    assert n_pages >= 1
    assert "qa_upload.csv" in text
    assert spec.display_name in text
    assert "0.50" in text
    assert "2026-12-26" in text
    assert "Halstead" in text

    # Split text into Valid section and Invalid section to confirm invalid row is NEVER scored
    pred_split = text.split("Invalid-Row Validation Errors")
    assert len(pred_split) == 2
    valid_section, invalid_section = pred_split[0], pred_split[1]
    assert "VALID_MED" in valid_section
    assert "ZERO_HAL_OK" in valid_section
    assert "INVALID_NEG_BAD" not in valid_section
    assert "INVALID_NEG_BAD" in invalid_section
    assert "negative (-7)" in invalid_section
    assert "not_a_number" in invalid_section


def test_batch_pdf_includes_all_records_without_truncation() -> None:
    """Confirm ALL valid & invalid records appear in multi-page Batch PDF (no silent truncation)."""
    spec = MODEL_SPECS["lr_balanced"]
    n_valid = 540
    n_invalid = 10
    results_df = pd.DataFrame(
        {
            "csv_row": list(range(2, 2 + n_valid)),
            "module_id": [f"M_{i:04d}" for i in range(n_valid)],
            "predicted_class": [1 if i % 3 == 0 else 0 for i in range(n_valid)],
            "predicted_label": ["Defective" if i % 3 == 0 else "Non-defective" for i in range(n_valid)],
            "defect_probability": [round((i % 100) / 100.0, 4) for i in range(n_valid)],
            "halstead_all_zero": [False] * n_valid,
            "loc": [25.0] * n_valid,
            "v(g)": [4.0] * n_valid,
            "branchCount": [7.0] * n_valid,
        }
    )
    invalid_df = pd.DataFrame(
        {
            "csv_row": list(range(2 + n_valid, 2 + n_valid + n_invalid)),
            "module_id": [f"BAD_{j:02d}" for j in range(n_invalid)],
            "error_count": [1] * n_invalid,
            "validation_errors": ["loc: negative (-1)"] * n_invalid,
        }
    )
    outcome = {
        "ok": True,
        "schema": {"extra_columns": ["module_id"], "has_target_column": False},
        "total_rows": n_valid + n_invalid,
        "valid_rows": n_valid,
        "invalid_rows": n_invalid,
        "predicted_defective": int((results_df["predicted_class"] == 1).sum()),
        "predicted_non_defective": int((results_df["predicted_class"] == 0).sum()),
        "defective_rate_pct": round(float((results_df["predicted_class"] == 1).mean() * 100), 1),
        "halstead_zero_count": 0,
        "mean_probability": 0.495,
        "results_df": results_df,
        "invalid_df": invalid_df,
    }
    pdf_bytes = generate_batch_prediction_pdf(outcome, "full_550.csv", spec, threshold=0.52, id_column="module_id")
    n_pages, text, _ = _extract_text(pdf_bytes)
    assert n_pages >= 10, f"Expected multi-page table pagination, got {n_pages} pages."
    assert "Page 2 of" in text
    assert f"All {n_valid:,} Records" in text
    assert f"All {n_invalid:,} Excluded Records" in text

    pred_part, inv_part = text.split("Invalid-Row Validation Errors")
    # Every single valid row ID must appear in the valid predictions section
    missing_valid = [f"M_{i:04d}" for i in range(n_valid) if f"M_{i:04d}" not in pred_part]
    assert not missing_valid, f"Missing valid rows in Batch PDF: {missing_valid[:5]}"
    # Every single invalid row ID must appear ONLY in the invalid section (never scored!)
    for j in range(n_invalid):
        bid = f"BAD_{j:02d}"
        assert bid not in pred_part
        assert bid in inv_part
    assert LARGE_BATCH_PDF_WARN_ROWS >= 1000


def test_batch_pdf_empty_or_invalid_schema_outcome() -> None:
    spec = MODEL_SPECS["lr_balanced"]
    empty_outcome = {
        "ok": False,
        "schema": {"extra_columns": [], "has_target_column": False},
        "error": "Uploaded CSV failed required schema validation.",
        "total_rows": 0,
        "valid_rows": 0,
        "invalid_rows": 0,
        "results_df": pd.DataFrame(),
        "invalid_df": pd.DataFrame(),
    }
    pdf_bytes = generate_batch_prediction_pdf(empty_outcome, "bad.csv", spec, threshold=0.50)
    assert pdf_bytes.startswith(b"%PDF-")
    _, text, _ = _extract_text(pdf_bytes)
    assert "failed schema/content validation" in text
    assert "No valid rows were available for prediction" in text

    with pytest.raises(ValueError):
        generate_batch_prediction_pdf("not-a-dict", "bad.csv", spec, 0.50)  # type: ignore[arg-type]


def test_teal_theme_light_and_dark_tokens_and_css() -> None:
    light = get_theme_tokens("light")
    dark = get_theme_tokens("dark")
    assert light["primary"] == "#005961"
    assert light["accent"] == "#168C89"
    assert light["bg"] == "#F3F8F7"
    assert light["surface_alt"] == "#D9EFEC"
    assert light["text"] == "#243B3D"
    assert dark["accent"] == "#168C89"
    assert dark["bg"] != light["bg"]

    css_light = build_css("light")
    css_dark = build_css("dark")
    for expected in ["#005961", "#168C89", "#F3F8F7", "#D9EFEC", "#243B3D", "@media"]:
        assert expected in css_light
    assert "#0C181A" in css_dark
    assert "#0E8A86" in css_dark
    assert '[data-testid="stMain"]' in css_dark
    assert "overflow: hidden" in css_light
    assert "button:disabled" in css_dark
    assert "padding-top: 4.35rem" in css_light
    assert "stTooltipIcon" in css_dark
    assert "stNumberInputStepDown" in css_dark
    assert "stNumberInputStepUp" in css_dark
    assert "intel_header_row" in css_light
    assert "react-aria-ComboBox" in css_dark
    assert "stFileChip" in css_dark
    assert 'div[data-testid="stForm"]' in css_light

    with pytest.raises(ValueError):
        get_theme_tokens("sepia")

    import altair as alt

    chart = alt.Chart(pd.DataFrame({"x": ["a", "b"], "y": [1, 2]})).mark_bar().encode(x="x:N", y="y:Q")
    cfg_l = configure_altair_chart(chart, "light").to_dict()
    cfg_d = configure_altair_chart(chart, "dark").to_dict()
    # Charts MUST ALWAYS retain a light #FFFFFF background regardless of app theme!
    assert cfg_l["config"]["background"] == "#FFFFFF"
    assert cfg_d["config"]["background"] == "#FFFFFF"
    assert cfg_l["config"]["view"]["fill"] == "#FFFFFF"
    assert cfg_d["config"]["view"]["fill"] == "#FFFFFF"


def test_upload_limit_constant_and_text_only_nav_labels() -> None:
    assert MAX_UPLOAD_MB == 200
    assert MAX_UPLOAD_BYTES == 200 * 1024 * 1024
    from app.streamlit_app import NAV_PAGES

    assert NAV_PAGES == [
        "Overview & Analytics",
        "Individual Prediction",
        "Batch CSV Prediction",
        "Model Intelligence",
    ]
    for label in NAV_PAGES:
        assert all(ord(ch) < 128 for ch in label), f"Non-ASCII icon/emoji found in nav label: {label}"


def test_cv_model_short_labels_unambiguous_and_complete() -> None:
    from app.streamlit_app import CV_MODEL_ORDER, CV_MODEL_SHORT_LABELS

    cv_models = set(load_metrics_bundle()["cv_results"]["model"].tolist())
    assert cv_models.issubset(set(CV_MODEL_SHORT_LABELS.keys()))
    assert len(CV_MODEL_SHORT_LABELS.values()) == len(set(CV_MODEL_SHORT_LABELS.values()))
    assert CV_MODEL_ORDER == list(CV_MODEL_SHORT_LABELS.keys())
    for full_name, wrapped in CV_MODEL_SHORT_LABELS.items():
        parts = wrapped.split("|")
        assert len(parts) == 2 and all(len(p) <= 15 for p in parts), f"Label may clip: {full_name} -> {wrapped}"
