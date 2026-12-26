"""Software Quality Analytics & Defect Prediction Platform (Streamlit UI).

Built cleanly around the frozen ML pipeline in `src/`. Serves only the two
persisted, audited models: `rf_tuned_balanced.joblib` and `lr_balanced.joblib`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Ensure repository root is importable when launched via `streamlit run app/streamlit_app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.core import (
    FEATURE_DESCRIPTIONS,
    FEATURE_GROUPS,
    FIGURES_DIR,
    MODEL_SPECS,
    ModelSpec,
    build_csv_template_bytes,
    check_local_artifacts,
    format_artifact_info,
    get_median_defaults,
    load_metrics_bundle,
    load_model,
    load_primary_dataset,
    predict_single,
    read_uploaded_csv,
    validate_and_predict_batch,
    validate_single_input,
)
from src.data_loader import FEATURE_COLS, TARGET_COL

# Consistent visual palette matching generated matplotlib figures
NAVY = "#1F4E79"
SLATE_BLUE = "#4C78A8"
CORAL = "#E45756"
AMBER = "#F58518"
SAGE = "#2E8B57"

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1240px;
    }
    .hero-banner {
        background: linear-gradient(125deg, #163A5F 0%, #1F4E79 58%, #2B6CA3 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.65rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 14px rgba(22, 58, 95, 0.14);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 1.62rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.01em;
    }
    .hero-banner p {
        color: #E2ECF7;
        font-size: 0.94rem;
        margin: 0;
        line-height: 1.45;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #1F4E79;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        min-height: 112px;
        height: 100%;
    }
    .kpi-card.coral { border-top-color: #E45756; }
    .kpi-card.sage  { border-top-color: #2E8B57; }
    .kpi-card.amber { border-top-color: #F58518; }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.52rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.80rem;
        color: #64748B;
        margin-top: 0.22rem;
    }
    .result-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        margin-top: 0.6rem;
    }
    .result-card.defective {
        border-left: 6px solid #E45756;
        background: #FFF9F9;
    }
    .result-card.clean {
        border-left: 6px solid #2E8B57;
        background: #F6FBF8;
    }
    .badge-pill {
        display: inline-block;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    .badge-defective { background: #FEE2E2; color: #B91C1C; }
    .badge-clean     { background: #DCFCE7; color: #166534; }
    .badge-info      { background: #E0F2FE; color: #075985; }
    .sidebar-brand {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1F4E79;
        line-height: 1.25;
        margin-bottom: 0.15rem;
    }
    .sidebar-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-bottom: 0.85rem;
    }
    .status-row {
        font-size: 0.80rem;
        padding: 0.18rem 0;
        color: #334155;
    }
    .disclaimer-box {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #64748B;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.85rem;
        color: #334155;
        margin-top: 0.85rem;
    }
</style>
"""


def kpi_card(label: str, value: str, sub: str = "", accent: str = "") -> str:
    cls = f"kpi-card {accent}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def hero_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero-banner"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def cached_metrics_bundle() -> dict[str, Any]:
    return load_metrics_bundle()


@st.cache_data(show_spinner=False)
def cached_primary_dataset() -> pd.DataFrame | None:
    return load_primary_dataset()


@st.cache_resource(show_spinner="Loading trained model pipeline...")
def cached_model(model_key: str):
    return load_model(model_key)


def show_missing_models_notice(missing_name: str) -> None:
    st.error(
        f"Required local model artifact (`{missing_name}`) is not available. "
        "Model binaries are intentionally excluded from Git tracking. "
        "Run the frozen ML pipeline locally to regenerate them:"
    )
    st.code(".\\.venv\\Scripts\\python.exe -m src.run_all", language="powershell")
    st.info(
        "The **Analytics Dashboard** and **Model Intelligence** pages work directly "
        "from tracked metrics and figures even without local model files."
    )


def render_model_selector(key_prefix: str) -> tuple[ModelSpec | None, float]:
    """Shared sidebar-style inline model and documented-threshold selector."""
    model_keys = list(MODEL_SPECS.keys())
    col_m, col_t = st.columns([1.4, 1.0])
    with col_m:
        selected_key = st.selectbox(
            "Select trained model",
            options=model_keys,
            format_func=lambda k: MODEL_SPECS[k].display_name,
            key=f"{key_prefix}_model",
        )
    spec = MODEL_SPECS[selected_key]
    with col_t:
        threshold_options = list(spec.documented_thresholds)
        if len(threshold_options) == 1:
            label, threshold = threshold_options[0]
            st.selectbox(
                "Decision threshold",
                options=[threshold],
                format_func=lambda _: label,
                disabled=True,
                key=f"{key_prefix}_thr_single_{selected_key}",
            )
        else:
            choice = st.selectbox(
                "Decision threshold (documented)",
                options=threshold_options,
                format_func=lambda item: item[0],
                key=f"{key_prefix}_thr_{selected_key}",
            )
            threshold = choice[1]

    st.caption(f"**Preprocessing:** {spec.preprocessing_note}  \n**Benchmark:** {spec.summary}")
    return spec, float(threshold)


def render_sidebar() -> str:
    st.sidebar.markdown(
        '<div class="sidebar-brand">Software Quality Analytics<br>&amp; Defect Prediction Platform</div>'
        '<div class="sidebar-sub">NASA PROMISE JM1 · Frozen ML Pipeline</div>',
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Analytics Dashboard",
            "Individual Prediction",
            "Batch CSV Prediction",
            "Model Intelligence",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.markdown("**Local Artifact Status**")
    status = check_local_artifacts()
    items = [
        ("Tracked metrics", status["metrics_available"]),
        ("Tracked figures (13)", status["figures_available"]),
        ("Processed CSV (local)", status["processed_data_available"]),
        ("RF Tuned Balanced model", status["rf_model_available"]),
        ("LR Balanced model", status["lr_model_available"]),
    ]
    for label, ok in items:
        dot = "🟢" if ok else "⚪"
        st.sidebar.markdown(f'<div class="status-row">{dot} {label}</div>', unsafe_allow_html=True)

    if not (status["rf_model_available"] and status["lr_model_available"]):
        st.sidebar.warning("Run `python -m src.run_all` to enable predictions.")

    meta = format_artifact_info()
    st.sidebar.divider()
    st.sidebar.caption(
        f"**Dataset:** {meta['dataset']}  \n"
        f"**Features:** {meta['n_features']} static metrics  \n"
        f"**Target:** `{meta['target']}` (`0/1`)  \n"
        f"**MD5:** `{meta['md5'][:12]}…`"
    )
    return page


# ---------------------------------------------------------------------------
# Page 1: Analytics Dashboard
# ---------------------------------------------------------------------------
def page_analytics_dashboard(bundle: dict[str, Any], primary_df: pd.DataFrame | None) -> None:
    hero_banner(
        "Software Quality Analytics Dashboard",
        "Exploratory analytics, data-quality audit, class distribution, and statistical "
        "comparisons across the verified NASA PROMISE JM1 software defect dataset.",
    )

    audit = bundle["cleaning_audit"]
    raw_s = audit["raw_summary"]
    pri = audit["variants"]["primary"]
    eda_sum = bundle["eda_summary"]

    st.subheader("Dataset Overview (Raw vs. Cleaned Primary Kept Separate)")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        kpi_card(
            "Raw JM1 Modules",
            f"{raw_s['n_rows']:,}",
            f"{raw_s['n_true']:,} defective ({raw_s['pct_true']:.2f}%) · 4.17:1",
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        kpi_card(
            "Cleaned Primary Modules",
            f"{pri['n_rows']:,}",
            f"{pri['n_true']:,} defective ({pri['pct_true']:.2f}%) · 3.45:1",
            accent="sage",
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        kpi_card(
            "Unique Feature Groups",
            f"{pri['n_unique_feature_groups']:,}",
            f"{pri['n_conflicting_feature_groups']} conflicting groups retained",
            accent="amber",
        ),
        unsafe_allow_html=True,
    )
    c4.markdown(
        kpi_card(
            "All-Zero Halstead Rows",
            f"{pri['n_halstead_all_zero']:,}",
            f"Raw: {audit['base_cleaning']['n_halstead_all_zero_base']:,} · High collinearity ({eda_sum['n_high_corr_pairs_ge_095']} pairs ≥0.95)",
            accent="coral",
        ),
        unsafe_allow_html=True,
    )

    st.markdown("")
    col_l, col_r = st.columns([1.25, 1.0])
    with col_l:
        st.markdown("#### Class Distribution Across Cleaning Stages")
        stage_rows = [
            {"Stage": "Raw ARFF", "Class": "Non-defective", "Modules": raw_s["n_false"]},
            {"Stage": "Raw ARFF", "Class": "Defective", "Modules": raw_s["n_true"]},
            {"Stage": "No Dedup (Base Clean)", "Class": "Non-defective", "Modules": audit["variants"]["no_dedup"]["n_false"]},
            {"Stage": "No Dedup (Base Clean)", "Class": "Defective", "Modules": audit["variants"]["no_dedup"]["n_true"]},
            {"Stage": "Primary (Exact Dedup)", "Class": "Non-defective", "Modules": pri["n_false"]},
            {"Stage": "Primary (Exact Dedup)", "Class": "Defective", "Modules": pri["n_true"]},
            {"Stage": "Conflict-Free Variant", "Class": "Non-defective", "Modules": audit["variants"]["conflict_free"]["n_false"]},
            {"Stage": "Conflict-Free Variant", "Class": "Defective", "Modules": audit["variants"]["conflict_free"]["n_true"]},
        ]
        stage_df = pd.DataFrame(stage_rows)
        chart_cls = (
            alt.Chart(stage_df)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Stage:N", sort=["Raw ARFF", "No Dedup (Base Clean)", "Primary (Exact Dedup)", "Conflict-Free Variant"], title=None),
                y=alt.Y("Modules:Q", title="Number of Modules"),
                color=alt.Color(
                    "Class:N",
                    scale=alt.Scale(domain=["Non-defective", "Defective"], range=[SLATE_BLUE, CORAL]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                xOffset="Class:N",
                tooltip=["Stage", "Class", alt.Tooltip("Modules:Q", format=",")],
            )
            .properties(height=300)
        )
        st.altair_chart(chart_cls, width="stretch")

    with col_r:
        st.markdown("#### Cleaning Audit Summary")
        clean_tbl = pd.DataFrame(
            [
                ("Sentinel/dummy rows removed (raw 0, 1)", audit["base_cleaning"]["n_sentinel_removed"]),
                ("Rows with missing '?' removed (raw)", audit["base_cleaning"]["n_missing_rows_removed"]),
                ("Exact full-row duplicates removed", audit["exact_duplicates_removed_from_base"]),
                ("Conflicting-label groups retained", audit["conflicting_group_audit"]["n_conflicting_groups"]),
                ("Rows in conflicting groups (primary)", audit["conflicting_group_audit"]["n_primary_rows_in_conflicting_groups"]),
                ("Rows in conflicting groups (raw base)", audit["conflicting_group_audit"]["n_base_rows_in_conflicting_groups"]),
            ],
            columns=["Audit Item", "Count"],
        )
        st.dataframe(clean_tbl, hide_index=True, width="stretch")
        st.caption(
            "OpenML metadata prose reverses `false` and `true` counts and claims zero missing values. "
            "All counts above come directly from parsing `jm1.arff`."
        )

    st.divider()
    st.subheader("Interactive Feature Distribution Explorer")
    if primary_df is not None:
        ctrl1, ctrl2 = st.columns([1.4, 1.0])
        with ctrl1:
            sel_feat = st.selectbox(
                "Select JM1 metric (primary cleaned dataset, n = 8,905)",
                options=FEATURE_COLS,
                format_func=lambda c: f"{c} — {FEATURE_DESCRIPTIONS[c]}",
            )
        with ctrl2:
            use_log = st.toggle("Apply log1p scale (recommended for skewed metrics)", value=True)

        plot_df = pd.DataFrame(
            {
                "value": np.log1p(primary_df[sel_feat]) if use_log else primary_df[sel_feat],
                "Class": primary_df[TARGET_COL].map({0: "Non-defective", 1: "Defective"}),
            }
        )
        x_title = f"log1p({sel_feat})" if use_log else sel_feat
        hist = (
            alt.Chart(plot_df)
            .mark_bar(opacity=0.58, binSpacing=1)
            .encode(
                x=alt.X("value:Q", bin=alt.Bin(maxbins=40), title=x_title),
                y=alt.Y("count():Q", stack=None, title="Module Count"),
                color=alt.Color(
                    "Class:N",
                    scale=alt.Scale(domain=["Non-defective", "Defective"], range=[SLATE_BLUE, CORAL]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[alt.Tooltip("count():Q", title="Modules"), "Class"],
            )
            .properties(height=280)
        )
        st.altair_chart(hist, width="stretch")
    else:
        st.info(
            "Interactive histograms require the local processed CSV (`data/processed/jm1_cleaned_primary.csv`), "
            "which is gitignored. Run `python -m src.run_all` locally to enable live feature exploration. "
            "Pre-computed statistics and EDA figures are shown below."
        )

    tab_stats, tab_mw, tab_corr, tab_figs = st.tabs(
        [
            "Descriptive Statistics",
            "Defective vs. Non-Defective Tests",
            "High Correlations (≥ 0.95)",
            "Generated EDA Figures (01–06)",
        ]
    )

    with tab_stats:
        st.dataframe(bundle["eda_descriptive"], hide_index=True, width="stretch")
    with tab_mw:
        st.warning(
            "**Statistical significance ≠ practical importance:** With `n = 8,905`, Mann-Whitney U "
            "produces tiny FDR-adjusted `q`-values across all 21 metrics even when effect sizes (`rank_biserial_r`) "
            "are modest. Use multivariate **permutation importance** (Model Intelligence page) to judge predictive utility."
        )
        mw_df = bundle["eda_mann_whitney"].copy()
        st.dataframe(
            mw_df[
                [
                    "feature",
                    "median_non_defective",
                    "median_defective",
                    "mean_non_defective",
                    "mean_defective",
                    "rank_biserial_r",
                    "fdr_q_value",
                    "significant_fdr_005",
                ]
            ],
            hide_index=True,
            width="stretch",
        )
    with tab_corr:
        st.markdown(
            f"**{eda_sum['n_high_corr_pairs_ge_095']} feature pairs** exhibit `|Pearson r| ≥ 0.95` "
            "or `|Spearman ρ| ≥ 0.95` in the primary dataset — classic multicollinearity among McCabe/Halstead metrics."
        )
        st.dataframe(pd.DataFrame(eda_sum["high_corr_pairs_all"]), hide_index=True, width="stretch")
    with tab_figs:
        fig_items = [
            ("01_class_distribution.png", "Figure 1 — Class distribution across raw and cleaned dataset variants."),
            ("02_data_quality_audit.png", "Figure 2 — Defect rate in all-zero Halstead block and conflicting-group multiplicity collapse."),
            ("03_feature_distributions.png", "Figure 3 — log1p KDE distributions of six key metrics by defect class."),
            ("04_metric_boxplots.png", "Figure 4 — Defective vs. non-defective shifts across eight core metrics."),
            ("05_correlation_heatmap.png", "Figure 5 — Spearman correlation heatmap across all 21 JM1 metrics."),
            ("06_univariate_effect_sizes.png", "Figure 6 — Mann-Whitney rank-biserial effect sizes."),
        ]
        for idx in range(0, len(fig_items), 2):
            cols = st.columns(2)
            for col, (fname, caption) in zip(cols, fig_items[idx : idx + 2]):
                fpath = FIGURES_DIR / fname
                if fpath.exists():
                    col.image(str(fpath), caption=caption, width="stretch")


# ---------------------------------------------------------------------------
# Page 2: Individual Prediction
# ---------------------------------------------------------------------------
def page_individual_prediction(bundle: dict[str, Any]) -> None:
    hero_banner(
        "Individual Software Module Prediction",
        "Enter the exact 21 static code metrics (McCabe, line counts, and Halstead measures) "
        "to obtain a probabilistic defect-risk estimate from the frozen, trained ML pipelines.",
    )

    spec, threshold = render_model_selector("single")
    if spec is None:
        return
    if not spec.artifact_path.exists():
        show_missing_models_notice(spec.artifact_filename)
        return

    medians = get_median_defaults(bundle["eda_descriptive"])

    # Initialize session state cleanly with neutral primary-dataset medians
    if "single_inputs" not in st.session_state:
        st.session_state["single_inputs"] = dict(medians)

    b1, b2, _ = st.columns([1.0, 1.0, 2.5])
    if b1.button("Reset to dataset medians", width="stretch"):
        st.session_state["single_inputs"] = dict(medians)
        for col in FEATURE_COLS:
            st.session_state[f"inp_{col}"] = float(medians[col])
        st.rerun()
    if b2.button("Clear all to 0.0", width="stretch"):
        st.session_state["single_inputs"] = {col: 0.0 for col in FEATURE_COLS}
        for col in FEATURE_COLS:
            st.session_state[f"inp_{col}"] = 0.0
        st.rerun()

    st.caption(
        "*Input fields start at neutral **primary-dataset medians** solely as convenient starting values — "
        "they are not sample predictions. All values must be finite and non-negative (`≥ 0`).*"
    )

    with st.form("single_prediction_form"):
        entered: dict[str, float] = {}
        for group_name, items in FEATURE_GROUPS.items():
            st.markdown(f"#### {group_name}")
            cols = st.columns(3)
            for i, (feat, desc) in enumerate(items):
                default_val = float(st.session_state["single_inputs"].get(feat, medians[feat]))
                entered[feat] = cols[i % 3].number_input(
                    f"{feat}",
                    min_value=0.0,
                    value=default_val,
                    step=1.0 if feat not in {"l", "d", "i", "v", "e", "b", "t"} else 0.01,
                    format="%.4f" if feat in {"l", "b"} else "%.2f",
                    help=f"{desc} (dataset median: {medians[feat]:g})",
                    key=f"inp_{feat}",
                )
        submitted = st.form_submit_button("Run Defect Risk Prediction", type="primary", width="stretch")

    if submitted:
        st.session_state["single_inputs"] = dict(entered)
        row_df, errors, _ = validate_single_input(entered)
        if errors:
            st.error("Please correct the following input errors:")
            for err in errors:
                st.write(f"- {err}")
            return

        assert row_df is not None
        try:
            model = cached_model(spec.key)
            result = predict_single(model, spec, row_df, threshold)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        prob = result["defect_probability"]
        is_def = result["predicted_class"] == 1
        card_cls = "defective" if is_def else "clean"
        badge_cls = "badge-defective" if is_def else "badge-clean"
        headline = "Elevated Defect Risk (Defective)" if is_def else "Lower Defect Risk (Non-defective)"

        st.markdown(
            f'<div class="result-card {card_cls}">'
            f'<span class="badge-pill {badge_cls}">{result["predicted_label"]}</span> '
            f'<span class="badge-pill badge-info">{spec.display_name} · Threshold {threshold:.2f}</span>'
            f'<h3 style="margin:0.55rem 0 0.25rem 0; color:#0F172A;">{headline}</h3>'
            f'<p style="margin:0; font-size:0.96rem; color:#334155;">'
            f'Estimated defect probability: <strong>{prob * 100:.2f}%</strong> '
            f'(classification rule: <code>P(defect) ≥ {threshold:.2f}</code>).</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.progress(min(max(prob, 0.0), 1.0), text=f"Estimated Defect Probability: {prob:.4f}")

        if result["halstead_all_zero"]:
            st.warning(
                "**All-zero Halstead extraction warning:** All 16 Halstead and line-count metrics are `0`. "
                "In JM1, `971` deduplicated modules (`1,332` raw) share this pattern and had a `31.10%` defect rate "
                "(likely metric-extractor failures rather than genuinely empty modules). Treat this estimate cautiously."
            )

        st.markdown("#### Input Profile vs. Primary Dataset Median")
        comp_rows = []
        for col in FEATURE_COLS:
            med = medians[col]
            val = float(row_df[col].iloc[0])
            log_diff = float(np.log1p(val) - np.log1p(med))
            comp_rows.append({"feature": col, "input_value": val, "dataset_median": med, "log1p_shift": round(log_diff, 3)})
        comp_df = pd.DataFrame(comp_rows).sort_values("log1p_shift", key=lambda s: s.abs(), ascending=False).head(10)
        shift_chart = (
            alt.Chart(comp_df)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                y=alt.Y("feature:N", sort="-x", title=None),
                x=alt.X("log1p_shift:Q", title="log1p(Input) − log1p(Dataset Median)"),
                color=alt.condition(alt.datum.log1p_shift >= 0, alt.value(CORAL), alt.value(SLATE_BLUE)),
                tooltip=["feature", "input_value", "dataset_median", "log1p_shift"],
            )
            .properties(height=270)
        )
        st.altair_chart(shift_chart, width="stretch")

        st.markdown(
            '<div class="disclaimer-box"><strong>Important Disclaimer:</strong> '
            "Predictions are <strong>probabilistic risk estimates</strong> generated from historical "
            "NASA JM1 C-language static code metrics — they are <strong>not guarantees</strong> that a module "
            "contains or is free of defects. On the untouched JM1 holdout split, the served models achieve "
            "moderate discrimination (ROC-AUC ≈ 0.683–0.685, F1 ≈ 0.433–0.444). Use estimates only to "
            "help prioritize manual code review and testing.</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 3: Batch CSV Prediction
# ---------------------------------------------------------------------------
def page_batch_prediction() -> None:
    hero_banner(
        "Batch CSV Defect Prediction",
        "Upload a CSV containing multiple software modules, validate every column and row strictly, "
        "score valid records using the exact training feature order and preprocessing, and export results.",
    )

    spec, threshold = render_model_selector("batch")
    if spec is None:
        return
    if not spec.artifact_path.exists():
        show_missing_models_notice(spec.artifact_filename)
        return

    with st.expander("Required CSV format & blank template", expanded=False):
        st.markdown(
            "Your CSV must include **all 21 exact case-sensitive JM1 metric headers** "
            "(note lowercase `oc` in `locCodeAndComment`). Any extra identifier column such as "
            "`module_id` can be preserved in the output."
        )
        st.code(", ".join(FEATURE_COLS), language="text")
        st.download_button(
            "Download blank CSV template (with optional module_id)",
            data=build_csv_template_bytes(),
            file_name="jm1_batch_template.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader("Upload software metrics CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a UTF-8 `.csv` file above to begin schema validation and batch scoring.")
        return

    try:
        raw_df = read_uploaded_csv(uploaded.getvalue())
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        return

    extra_candidates = [c for c in raw_df.columns if c not in FEATURE_COLS and c != TARGET_COL]
    default_id_idx = 0
    for i, c in enumerate(extra_candidates, start=1):
        if any(tok in c.lower() for tok in ("id", "name", "module", "func", "file")):
            default_id_idx = i
            break
    id_choice = st.selectbox(
        "Optional identifier column to preserve in results",
        options=["(None)"] + extra_candidates,
        index=default_id_idx,
    )
    id_col = None if id_choice == "(None)" else id_choice

    try:
        model = cached_model(spec.key)
        with st.spinner("Validating rows and scoring valid modules..."):
            outcome = validate_and_predict_batch(raw_df, model, spec, threshold, id_column=id_col)
    except Exception as exc:
        st.error(f"Batch prediction error: {exc}")
        return

    schema = outcome["schema"]
    if schema["extra_columns"]:
        st.warning(
            f"Unexpected extra column(s) detected and **not** passed to the model: "
            f"`{', '.join(schema['extra_columns'])}`."
        )
    if schema["has_target_column"]:
        st.info(
            "Target column `defects` was detected in the upload; it is **ignored** during inference "
            "to avoid any label leakage."
        )

    if not outcome["ok"]:
        st.error(outcome["error"])
        if schema["missing_columns"]:
            st.markdown("**Missing required column(s):**")
            for mc in schema["missing_columns"]:
                hint = schema["case_hints"].get(mc)
                if hint:
                    st.write(f"- `{mc}` (did you mean `{hint}`?)")
                else:
                    st.write(f"- `{mc}`")
        if schema["duplicate_columns"]:
            st.write(f"**Duplicate header(s):** {schema['duplicate_columns']}")
        return

    # KPI summary row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(kpi_card("Total Rows", f"{outcome['total_rows']:,}"), unsafe_allow_html=True)
    k2.markdown(kpi_card("Valid Scored", f"{outcome['valid_rows']:,}", accent="sage"), unsafe_allow_html=True)
    k3.markdown(
        kpi_card("Invalid Rows", f"{outcome['invalid_rows']:,}", accent="amber" if outcome["invalid_rows"] else ""),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card("Predicted Defective", f"{outcome['predicted_defective']:,}", f"{outcome['defective_rate_pct']:.1f}% of valid", accent="coral"),
        unsafe_allow_html=True,
    )
    mean_p_str = f"{outcome['mean_probability']:.4f}" if outcome["mean_probability"] is not None else "—"
    k5.markdown(kpi_card("Mean Probability", mean_p_str, f"Threshold {threshold:.2f}"), unsafe_allow_html=True)

    st.markdown("")
    if outcome["invalid_rows"] > 0:
        with st.expander(f"Invalid rows report ({outcome['invalid_rows']:,} skipped)", expanded=True):
            st.dataframe(outcome["invalid_df"], hide_index=True, width="stretch")
            st.download_button(
                "Download invalid-rows report (CSV)",
                data=outcome["invalid_df"].to_csv(index=False).encode("utf-8"),
                file_name="jm1_batch_invalid_rows.csv",
                mime="text/csv",
            )

    results_df = outcome["results_df"]
    if results_df.empty:
        st.warning("No valid rows remained to score.")
        return

    if outcome["halstead_zero_count"] > 0:
        st.warning(
            f"**{outcome['halstead_zero_count']:,}** valid row(s) have all 16 Halstead/line-count metrics equal to `0` "
            "(flagged in the `halstead_all_zero` column)."
        )

    ch1, ch2 = st.columns([1.0, 1.4])
    with ch1:
        cnt_df = pd.DataFrame(
            {
                "Prediction": ["Non-defective", "Defective"],
                "Modules": [outcome["predicted_non_defective"], outcome["predicted_defective"]],
            }
        )
        bar = (
            alt.Chart(cnt_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width=68)
            .encode(
                x=alt.X("Prediction:N", title=None),
                y=alt.Y("Modules:Q", title="Module Count"),
                color=alt.Color(
                    "Prediction:N",
                    scale=alt.Scale(domain=["Non-defective", "Defective"], range=[SAGE, CORAL]),
                    legend=None,
                ),
                tooltip=["Prediction", "Modules"],
            )
            .properties(height=250, title="Prediction Counts")
        )
        st.altair_chart(bar, width="stretch")

    with ch2:
        hist = (
            alt.Chart(results_df)
            .mark_bar(color=SLATE_BLUE, opacity=0.82)
            .encode(
                x=alt.X("defect_probability:Q", bin=alt.Bin(maxbins=25, extent=[0, 1]), title="Predicted Defect Probability"),
                y=alt.Y("count():Q", title="Modules"),
                tooltip=[alt.Tooltip("count():Q", title="Modules")],
            )
        )
        rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(color=CORAL, strokeDash=[5, 4], strokeWidth=2).encode(x="t:Q")
        st.altair_chart((hist + rule).properties(height=250, title=f"Probability Distribution (dashed line = threshold {threshold:.2f})"), width="stretch")

    filter_opt = st.radio(
        "Filter results table",
        options=["All valid rows", "Defective only", "Non-defective only", "Zero-Halstead flagged only"],
        horizontal=True,
    )
    view_df = results_df
    if filter_opt == "Defective only":
        view_df = results_df[results_df["predicted_class"] == 1]
    elif filter_opt == "Non-defective only":
        view_df = results_df[results_df["predicted_class"] == 0]
    elif filter_opt == "Zero-Halstead flagged only":
        view_df = results_df[results_df["halstead_all_zero"]]

    st.dataframe(view_df.sort_values("defect_probability", ascending=False), hide_index=True, width="stretch")
    st.download_button(
        "Download scored predictions (CSV)",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name=f"jm1_predictions_{spec.key}.csv",
        mime="text/csv",
        type="primary",
    )
    st.markdown(
        '<div class="disclaimer-box">Predictions reflect probabilistic estimates based on historical NASA JM1 '
        "static code metrics — not guaranteed bug counts. Always validate high-risk modules through code review "
        "and testing.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 4: Model Intelligence
# ---------------------------------------------------------------------------
def page_model_intelligence(bundle: dict[str, Any]) -> None:
    hero_banner(
        "Model Intelligence & Evaluation",
        "Group-aware cross-validation benchmarks, holdout test metrics, confusion matrices, "
        "sensitivity analyses, feature importance, and honest dataset/model limitations.",
    )

    exp = bundle["experiment_summary"]
    si = exp["split_info"]
    tun = exp["tuning"]

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        kpi_card("Train / Holdout Split", f"{si['n_train']:,} / {si['n_test']:,}", "StratifiedGroupKFold (0 overlap)"),
        unsafe_allow_html=True,
    )
    c2.markdown(
        kpi_card("Served RF (Tuned, Bal.)", "0.6846", f"CV ROC-AUC 0.7054 · Holdout F1 0.4442", accent="coral"),
        unsafe_allow_html=True,
    )
    c3.markdown(
        kpi_card("Served LR (Balanced)", "0.6831", f"CV ROC-AUC 0.7027 · Holdout F1 0.4328", accent="sage"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        kpi_card("Dummy Baseline", "0.5000", f"Accuracy 0.7750 · Recall 0.0000 · AP 0.2250", accent="amber"),
        unsafe_allow_html=True,
    )

    st.markdown("")
    st.info(
        "**Models served vs. benchmarked:** The frozen ML pipeline persists **two** models locally "
        "(`rf_tuned_balanced.joblib` and `lr_balanced.joblib`). All benchmarked research variants — including "
        "`Random Forest (Unweighted)` (which achieved the highest holdout F1 `0.4598` at OOF-tuned threshold `0.25`) — "
        "appear in the verified evaluation tables below for transparency."
    )

    t_eval, t_curves, t_sens, t_imp, t_lim = st.tabs(
        [
            "CV & Holdout Tables",
            "ROC, PR & Confusion Matrices",
            "Sensitivity & Ablations",
            "Feature Importance",
            "Limitations & Caveats",
        ]
    )

    with t_eval:
        st.markdown("#### 5-Fold Group-Aware Cross-Validation (Training Set, n = 7,123)")
        st.dataframe(bundle["cv_results"], hide_index=True, width="stretch")
        st.caption(
            f"Tuning summary (on training set only): LR best `alpha = {1.0/tun['lr_best_C']:.2f}` "
            f"(CV ROC-AUC `{tun['lr_best_cv_roc_auc']}`); RF `GridSearchCV` (300 trees) best params "
            f"`{tun['rf_best_params']}` (CV ROC-AUC `{tun['rf_best_cv_roc_auc']}`, refit with 400 trees → `0.7054`)."
        )
        st.markdown("#### Untouched Group-Aware Holdout Test Set (n = 1,782, 401 Defective)")
        st.dataframe(bundle["holdout_results"], hide_index=True, width="stretch")

    with t_curves:
        c_l, c_r = st.columns(2)
        if (FIGURES_DIR / "07_roc_curves.png").exists():
            c_l.image(str(FIGURES_DIR / "07_roc_curves.png"), caption="Holdout ROC curves (group-aware test split).", width="stretch")
        if (FIGURES_DIR / "08_pr_curves.png").exists():
            c_r.image(str(FIGURES_DIR / "08_pr_curves.png"), caption="Holdout Precision-Recall curves vs. 0.225 prevalence baseline.", width="stretch")
        if (FIGURES_DIR / "09_confusion_matrices.png").exists():
            st.image(
                str(FIGURES_DIR / "09_confusion_matrices.png"),
                caption="Confusion matrices comparing unweighted RF (0.50), balanced LR (0.50), and OOF-tuned unweighted RF (0.25).",
                width="stretch",
            )
        if (FIGURES_DIR / "10_threshold_tradeoff_rf.png").exists():
            st.image(
                str(FIGURES_DIR / "10_threshold_tradeoff_rf.png"),
                caption="Precision / Recall / F1 trade-off computed strictly on training out-of-fold probabilities.",
                width="stretch",
            )

    with t_sens:
        st.markdown("#### Cleaning & Splitting Strategy Sensitivity (5-Fold CV on Full Variant)")
        st.dataframe(bundle["sensitivity"], hide_index=True, width="stretch")
        if (FIGURES_DIR / "11_sensitivity_comparison.png").exists():
            st.image(str(FIGURES_DIR / "11_sensitivity_comparison.png"), caption="Mean ± SD across 5 cleaning/splitting strategies.", width="stretch")
        st.markdown("#### Feature Ablations (5-Fold Group-Aware CV, Primary Dataset)")
        st.dataframe(bundle["feature_ablations"], hide_index=True, width="stretch")

    with t_imp:
        st.markdown("#### Random Forest: Permutation Importance (Holdout) vs. Gini Impurity (Train)")
        st.dataframe(bundle["rf_importance"].head(12), hide_index=True, width="stretch")
        if (FIGURES_DIR / "13_rf_feature_importance.png").exists():
            st.image(
                str(FIGURES_DIR / "13_rf_feature_importance.png"),
                caption="`loc` and `lOBlank` dominate holdout permutation importance; correlated Halstead features get inflated Gini scores.",
                width="stretch",
            )
        st.markdown("#### Logistic Regression (Balanced, 19 Non-Redundant Features without `t` and `b`)")
        ci1, ci2 = st.columns(2)
        with ci1:
            st.caption("Standardized Coefficients & Odds Ratios")
            st.dataframe(bundle["lr_coefficients"].head(10), hide_index=True, width="stretch")
        with ci2:
            st.caption("Holdout Permutation Importance (19-feature model)")
            st.dataframe(bundle["lr_permutation"].head(10), hide_index=True, width="stretch")
        if (FIGURES_DIR / "12_lr_coefficients.png").exists():
            st.image(
                str(FIGURES_DIR / "12_lr_coefficients.png"),
                caption="Sign flips on correlated pairs (e.g., `total_Op` vs. `v` and `total_Opnd`) reflect severe multicollinearity.",
                width="stretch",
            )

    with t_lim:
        st.markdown(
            """
            - **Moderate predictive ceiling:** On deduplicated, group-separated JM1 modules, static code metrics alone yield holdout ROC-AUC around **`0.683–0.698`** and PR-AUC **`0.406–0.425`** (vs. `0.225` no-skill baseline). Models are **not production-ready** defect detectors and should only support review prioritization.
            - **Single legacy C project:** JM1 comes from one real-time NASA ground system written in C. Findings may not generalize to modern object-oriented, web, or distributed codebases.
            - **No process/change metrics:** Commit churn, author history, test coverage, and code-review metadata are absent.
            - **Conflicting-label ambiguity:** `88` identical feature vectors carry both `false` and `true` labels. Exact full-row deduplication collapses each conflicting group to `1 false + 1 true`, altering raw frequencies (e.g., `1/173` → `1/2`).
            - **All-zero Halstead block:** `971` deduplicated rows (`1,332` raw) have all 16 Halstead/line-count columns simultaneously equal to `0` despite positive `loc` and McCabe complexity — likely extractor failures.
            - **Severe multicollinearity:** `31` metric pairs reach `|r|` or `|ρ| ≥ 0.95`, distorting raw Gini importances and flipping linear coefficient signs.
            - **Minor non-nested CV caveat:** Inside the training set, tuned hyperparameters were evaluated on the same 5-fold CV splits used by `GridSearchCV` (zero holdout test leakage; CV mean scores for tuned configurations carry minor optimism risk).
            - **Redistribution policy:** Raw and processed JM1 files and `.joblib` model binaries are excluded from Git tracking; `data/raw/jm1.arff.md5` is tracked and `src/data_loader.py` auto-downloads and MD5-verifies `jm1.arff` on first run.
            """
        )


def main() -> None:
    st.set_page_config(
        page_title="Software Quality Analytics & Defect Prediction Platform",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    page = render_sidebar()

    try:
        bundle = cached_metrics_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    primary_df = cached_primary_dataset()

    if page == "Analytics Dashboard":
        page_analytics_dashboard(bundle, primary_df)
    elif page == "Individual Prediction":
        page_individual_prediction(bundle)
    elif page == "Batch CSV Prediction":
        page_batch_prediction()
    elif page == "Model Intelligence":
        page_model_intelligence(bundle)


if __name__ == "__main__":
    main()
