"""Software Quality Analytics & Defect Prediction Platform (Streamlit UI).

Refined version:
- Pure text-only native button sidebar navigation (no emojis, icons, or radio circles).
- Visible high-contrast sidebar collapse/expand chevron & compact sidebar-only spacing.
- Single continuous 21-metric Individual Prediction form (config at top, submit at bottom).
- Explicit 200 MB CSV upload limit and consistent CSV-vs-PDF instructions.
- Aligned Model Intelligence PDF button & neighbouring note box.
- Always-light charts regardless of Light/Dark application theme.
- Dark-mode table cell styling via supported pandas Styler API (no fragile canvas hacks).
- Full-record Batch Prediction PDF (no silent truncation; pre-generation warning for huge batches).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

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
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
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
from app.pdf_reports import (
    LARGE_BATCH_PDF_WARN_ROWS,
    generate_batch_prediction_pdf,
    generate_full_analysis_pdf,
)
from app.theme import LIGHT_THEME, build_css, configure_altair_chart, get_theme_tokens
from src.data_loader import FEATURE_COLS, TARGET_COL

# Exact text-only navigation labels (no emojis, no icons, no decorative symbols)
NAV_PAGES = [
    "Overview & Analytics",
    "Individual Prediction",
    "Batch CSV Prediction",
    "Model Intelligence",
]

# Light-theme semantic colors used for ALL charts (charts ALWAYS stay light)
CHART_PRIMARY = LIGHT_THEME["primary"]      # #005961
CHART_ACCENT = LIGHT_THEME["accent"]        # #168C89
CHART_DEFECTIVE = LIGHT_THEME["defective"]  # #C94A4A

# Readable two-line wrapped X-axis labels for the 5-Fold CV Metric Comparison chart.
# Full model names are preserved in tooltips and the caption below the chart.
CV_MODEL_SHORT_LABELS: dict[str, str] = {
    "Dummy (Most Frequent)": "Dummy|(Most Freq.)",
    "Logistic Regression (Unweighted)": "Log. Reg.|(Unweighted)",
    "Logistic Regression (Balanced)": "Log. Reg.|(Balanced)",
    "Random Forest (Unweighted)": "Random Forest|(Unweighted)",
    "Random Forest (Balanced)": "Random Forest|(Balanced)",
    "Random Forest (Tuned, Balanced)": "Random Forest|(Tuned, Bal.)",
}
CV_MODEL_ORDER: list[str] = list(CV_MODEL_SHORT_LABELS.keys())


def kpi_card(label: str, value: str, sub: str = "", accent: str = "") -> str:
    cls = f"kpi-card {accent}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-header">'
        f'<div class="page-eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1>"
        f"<p>{subtitle}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_dataframe(df: pd.DataFrame, theme_mode: str, *, height: Any = "auto") -> None:
    """Render DataFrame with native sorting/scrolling; applies supported pandas Styler in dark mode."""
    if theme_mode == "dark" and not df.empty and len(df) <= 1000:
        t = get_theme_tokens("dark")
        styled = df.style.set_properties(
            **{
                "background-color": t["surface"],
                "color": t["text"],
                "border-color": t["border"],
            }
        )
        st.dataframe(styled, hide_index=True, width="stretch", height=height)
    else:
        st.dataframe(df, hide_index=True, width="stretch", height=height)


@st.cache_data(show_spinner=False)
def cached_metrics_bundle() -> dict[str, Any]:
    return load_metrics_bundle()


@st.cache_data(show_spinner=False)
def cached_primary_dataset() -> pd.DataFrame | None:
    return load_primary_dataset()


@st.cache_resource(show_spinner="Loading trained model pipeline...")
def cached_model(model_key: str):
    return load_model(model_key)


@st.cache_data(show_spinner="Building Full Analysis PDF report...")
def cached_full_analysis_pdf() -> bytes:
    return generate_full_analysis_pdf(load_metrics_bundle())


def show_missing_models_notice(missing_name: str) -> None:
    st.error(
        f"Required local model artifact (`{missing_name}`) is not available. "
        "Model binaries are excluded from Git tracking. Run the frozen ML pipeline locally:"
    )
    st.code(".\\.venv\\Scripts\\python.exe -m src.run_all", language="powershell")
    st.info(
        "The **Overview & Analytics** and **Model Intelligence** sections (plus the **Full Analysis PDF**) "
        "work directly from tracked metrics and figures."
    )


def render_model_selector(key_prefix: str) -> tuple[ModelSpec, float]:
    with st.container(border=True):
        col_m, col_t = st.columns([1.45, 1.0])
        with col_m:
            selected_key = st.selectbox(
                "Model",
                options=list(MODEL_SPECS.keys()),
                format_func=lambda k: MODEL_SPECS[k].display_name,
                key=f"{key_prefix}_model",
            )
        spec = MODEL_SPECS[selected_key]
        with col_t:
            threshold_options = list(spec.documented_thresholds)
            if len(threshold_options) == 1:
                label, threshold = threshold_options[0]
                st.selectbox(
                    "Classification Threshold",
                    options=[threshold],
                    format_func=lambda _: label,
                    disabled=True,
                    key=f"{key_prefix}_thr_single_{selected_key}",
                )
            else:
                choice = st.selectbox(
                    "Classification Threshold",
                    options=threshold_options,
                    format_func=lambda item: item[0],
                    key=f"{key_prefix}_thr_{selected_key}",
                )
                threshold = choice[1]

        st.caption(
            f"**Preprocessing:** {spec.preprocessing_note}  \n"
            f"**Benchmark:** {spec.summary}"
        )
    return spec, float(threshold)


def render_sidebar() -> tuple[str, str]:
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "light"
    if "active_nav_page" not in st.session_state:
        st.session_state["active_nav_page"] = NAV_PAGES[0]

    st.sidebar.markdown(
        '<div class="sidebar-brand-card">'
        '<div class="sidebar-brand-icon">SQ</div>'
        "<div>"
        '<div class="sidebar-brand-title">Software Quality Analytics</div>'
        '<div class="sidebar-brand-sub">Defect Prediction Platform</div>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)
    for page_name in NAV_PAGES:
        is_active = st.session_state["active_nav_page"] == page_name
        if st.sidebar.button(
            page_name,
            key=f"nav_{page_name}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            if not is_active:
                st.session_state["active_nav_page"] = page_name
                st.rerun()

    st.sidebar.divider()
    st.sidebar.markdown('<div class="sidebar-section-label">Appearance</div>', unsafe_allow_html=True)
    is_dark = st.sidebar.toggle(
        "Dark mode",
        value=(st.session_state["theme_mode"] == "dark"),
        key="dark_mode_toggle",
        help="Switch between light (default) and dark teal themes. Charts always stay light.",
    )
    theme_mode = "dark" if is_dark else "light"
    st.session_state["theme_mode"] = theme_mode

    st.sidebar.divider()
    st.sidebar.markdown('<div class="sidebar-section-label">Artifact Health</div>', unsafe_allow_html=True)
    status = check_local_artifacts()
    rows = [
        ("Tracked metrics", status["metrics_available"]),
        ("Tracked figures (13)", status["figures_available"]),
        ("Processed CSV", status["processed_data_available"]),
        ("RF Tuned model", status["rf_model_available"]),
        ("LR Balanced model", status["lr_model_available"]),
    ]
    for label, ok in rows:
        dot_cls = "ok" if ok else "missing"
        tag_cls = "" if ok else "missing"
        tag_txt = "Ready" if ok else "Local"
        st.sidebar.markdown(
            f'<div class="status-pill-row">'
            f'<span><span class="status-dot {dot_cls}"></span>{label}</span>'
            f'<span class="status-tag {tag_cls}">{tag_txt}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

    if not (status["rf_model_available"] and status["lr_model_available"]):
        st.sidebar.warning("Run `python -m src.run_all` to enable predictions.")

    meta = format_artifact_info()
    st.sidebar.divider()
    st.sidebar.caption(
        f"**Dataset:** {meta['dataset']}  \n"
        f"**Schema:** {meta['n_features']} metrics · `{meta['target']}`  \n"
        f"**MD5:** `{meta['md5'][:12]}…`"
    )
    return st.session_state["active_nav_page"], theme_mode


def render_full_pdf_button(key: str) -> None:
    try:
        pdf_bytes = cached_full_analysis_pdf()
        st.download_button(
            "Download Full Analysis Report (PDF)",
            data=pdf_bytes,
            file_name="JM1_Full_Analysis_Report.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
            key=key,
        )
    except Exception as exc:
        st.error(f"Could not generate Full Analysis PDF: {exc}")


# ---------------------------------------------------------------------------
# Page 1: Overview & Analytics
# ---------------------------------------------------------------------------
def page_analytics_dashboard(bundle: dict[str, Any], primary_df: pd.DataFrame | None, theme_mode: str) -> None:
    page_header(
        "Overview & Exploratory Analytics",
        "Software Quality Analytics Dashboard",
        "Verified dataset audit, class-balance comparisons, interactive metric distributions, "
        "and statistical testing across the NASA PROMISE JM1 software defect benchmark.",
    )

    bar_l, bar_r = st.columns([2.1, 1.0], vertical_alignment="center")
    with bar_l:
        st.markdown(
            '<span class="badge-pill badge-teal">NASA PROMISE JM1</span>'
            '<span class="badge-pill badge-clean">MD5 Verified</span>'
            '<span class="badge-pill badge-teal">Frozen ML Pipeline</span>',
            unsafe_allow_html=True,
        )
        st.caption("Raw dataset metrics and cleaned primary dataset metrics are reported separately below.")
    with bar_r:
        render_full_pdf_button("pdf_full_dashboard")

    audit = bundle["cleaning_audit"]
    raw_s = audit["raw_summary"]
    pri = audit["variants"]["primary"]
    eda_sum = bundle["eda_summary"]

    st.markdown("")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        kpi_card("Raw JM1 Modules", f"{raw_s['n_rows']:,}", f"{raw_s['n_true']:,} defective ({raw_s['pct_true']:.2f}%) · 4.17:1"),
        unsafe_allow_html=True,
    )
    c2.markdown(
        kpi_card("Cleaned Primary", f"{pri['n_rows']:,}", f"{pri['n_true']:,} defective ({pri['pct_true']:.2f}%) · 3.45:1", accent="accent"),
        unsafe_allow_html=True,
    )
    c3.markdown(
        kpi_card("Unique Feature Groups", f"{pri['n_unique_feature_groups']:,}", f"{pri['n_conflicting_feature_groups']} conflicting groups retained", accent="warn"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        kpi_card("Zero-Halstead Block", f"{pri['n_halstead_all_zero']:,}", f"Raw: {audit['base_cleaning']['n_halstead_all_zero_base']:,} · {eda_sum['n_high_corr_pairs_ge_095']} pairs ≥0.95", accent="coral"),
        unsafe_allow_html=True,
    )

    st.markdown("")
    col_l, col_r = st.columns([1.35, 1.0])
    with col_l:
        st.markdown("#### Class Distribution Across Cleaning Stages")
        stage_order = ["Raw ARFF", "No Dedup (Base)", "Primary (Exact Dedup)", "Conflict-Free"]
        stage_rows = [
            {"Stage": "Raw ARFF", "Class": "Non-defective", "Modules": raw_s["n_false"]},
            {"Stage": "Raw ARFF", "Class": "Defective", "Modules": raw_s["n_true"]},
            {"Stage": "No Dedup (Base)", "Class": "Non-defective", "Modules": audit["variants"]["no_dedup"]["n_false"]},
            {"Stage": "No Dedup (Base)", "Class": "Defective", "Modules": audit["variants"]["no_dedup"]["n_true"]},
            {"Stage": "Primary (Exact Dedup)", "Class": "Non-defective", "Modules": pri["n_false"]},
            {"Stage": "Primary (Exact Dedup)", "Class": "Defective", "Modules": pri["n_true"]},
            {"Stage": "Conflict-Free", "Class": "Non-defective", "Modules": audit["variants"]["conflict_free"]["n_false"]},
            {"Stage": "Conflict-Free", "Class": "Defective", "Modules": audit["variants"]["conflict_free"]["n_true"]},
        ]
        chart_cls = (
            alt.Chart(pd.DataFrame(stage_rows))
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Stage:N", sort=stage_order, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Modules:Q", title="Number of Modules"),
                color=alt.Color(
                    "Class:N",
                    scale=alt.Scale(domain=["Non-defective", "Defective"], range=[CHART_ACCENT, CHART_DEFECTIVE]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                xOffset="Class:N",
                tooltip=["Stage", "Class", alt.Tooltip("Modules:Q", format=",")],
            )
            .properties(height=360)
        )
        st.altair_chart(configure_altair_chart(chart_cls), width="stretch")

    with col_r:
        st.markdown("#### Data Cleaning Audit")
        clean_tbl = pd.DataFrame(
            [
                ("Sentinel rows removed (raw 0, 1)", audit["base_cleaning"]["n_sentinel_removed"]),
                ("Rows with missing '?' removed", audit["base_cleaning"]["n_missing_rows_removed"]),
                ("Exact full-row duplicates removed", audit["exact_duplicates_removed_from_base"]),
                ("Conflicting-label groups retained", audit["conflicting_group_audit"]["n_conflicting_groups"]),
                ("Conflicting rows (primary)", audit["conflicting_group_audit"]["n_primary_rows_in_conflicting_groups"]),
                ("Conflicting rows (raw base)", audit["conflicting_group_audit"]["n_base_rows_in_conflicting_groups"]),
            ],
            columns=["Audit Item", "Count"],
        )
        render_dataframe(clean_tbl, theme_mode, height=255)
        st.caption(
            "OpenML metadata prose reverses `false` and `true` counts and states no missing values. "
            "All values shown come directly from parsing `jm1.arff`."
        )

    st.divider()
    st.subheader("Interactive Feature Distribution Explorer")
    if primary_df is not None:
        ctrl1, ctrl2 = st.columns([1.6, 1.0], vertical_alignment="bottom")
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
        hist = (
            alt.Chart(plot_df)
            .mark_bar(opacity=0.68, binSpacing=1, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
            .encode(
                x=alt.X("value:Q", bin=alt.Bin(maxbins=42), title=f"log1p({sel_feat})" if use_log else sel_feat),
                y=alt.Y("count():Q", stack=None, title="Module Count"),
                color=alt.Color(
                    "Class:N",
                    scale=alt.Scale(domain=["Non-defective", "Defective"], range=[CHART_ACCENT, CHART_DEFECTIVE]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[alt.Tooltip("count():Q", title="Modules"), "Class"],
            )
            .properties(height=360)
        )
        st.altair_chart(configure_altair_chart(hist), width="stretch")
    else:
        st.info(
            "Interactive histograms require the local processed CSV (`data/processed/jm1_cleaned_primary.csv`). "
            "Run `python -m src.run_all` locally to enable live exploration. Tracked statistics and figures are below."
        )

    tab_stats, tab_mw, tab_corr, tab_figs = st.tabs(
        [
            "Descriptive Statistics",
            "Defective vs. Non-Defective Tests",
            "High Correlations (≥ 0.95)",
            "EDA Figures (01–06)",
        ]
    )
    with tab_stats:
        render_dataframe(bundle["eda_descriptive"], theme_mode)
    with tab_mw:
        st.warning(
            "**Statistical significance ≠ practical importance:** With `n = 8,905`, Mann-Whitney U "
            "produces tiny FDR-adjusted `q`-values across all 21 metrics even when effect sizes (`rank_biserial_r`) "
            "are modest. Use multivariate **permutation importance** (Model Intelligence) to assess predictive utility."
        )
        mw_df = bundle["eda_mann_whitney"]
        render_dataframe(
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
            theme_mode,
        )
    with tab_corr:
        st.markdown(
            f"**{eda_sum['n_high_corr_pairs_ge_095']} feature pairs** exhibit `|Pearson r| ≥ 0.95` "
            "or `|Spearman ρ| ≥ 0.95` in the primary dataset — classic multicollinearity across McCabe/Halstead metrics."
        )
        render_dataframe(pd.DataFrame(eda_sum["high_corr_pairs_all"]), theme_mode)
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
# Page 2: Individual Prediction (Single Continuous 21-Metric Form)
# ---------------------------------------------------------------------------
def page_individual_prediction(bundle: dict[str, Any], theme_mode: str) -> None:
    t = get_theme_tokens(theme_mode)
    page_header(
        "Single-Module Risk Estimation",
        "Individual Prediction",
        "Configure the trained model and classification threshold, enter all 21 exact JM1 static "
        "code metrics on one continuous form, and submit once for a probabilistic risk estimate.",
    )

    # A. Prediction Configuration (TOP)
    st.subheader("A. Prediction Configuration")
    spec, threshold = render_model_selector("single")
    if not spec.artifact_path.exists():
        show_missing_models_notice(spec.artifact_filename)
        return

    medians = get_median_defaults(bundle["eda_descriptive"])
    if "single_inputs" not in st.session_state:
        st.session_state["single_inputs"] = dict(medians)

    b1, b2, _ = st.columns([1.35, 1.0, 2.25])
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

    # B. Module Metrics (Single Continuous Form — ALL 21 metrics visible, NO tabs)
    st.subheader("B. Module Metrics")
    st.caption(
        "All 21 exact case-sensitive JM1 features are displayed below. Fields start at neutral "
        "**primary-dataset medians** solely for convenience — they are not sample predictions. "
        "Values must be finite and non-negative (`≥ 0`)."
    )

    with st.form("single_prediction_form"):
        entered: dict[str, float] = {}
        for group_name, items in FEATURE_GROUPS.items():
            st.markdown(f'<div class="metric-group-heading">{group_name}</div>', unsafe_allow_html=True)
            cols = st.columns(3)
            for i, (feat, desc) in enumerate(items):
                default_val = float(st.session_state["single_inputs"].get(feat, medians[feat]))
                entered[feat] = cols[i % 3].number_input(
                    feat,
                    min_value=0.0,
                    value=default_val,
                    step=1.0 if feat not in {"l", "d", "i", "v", "e", "b", "t"} else 0.01,
                    format="%.4f" if feat in {"l", "b"} else "%.2f",
                    help=f"{desc} (dataset median: {medians[feat]:g})",
                    key=f"inp_{feat}",
                )

        # C. Prediction Action (ONE prominent button at BOTTOM)
        st.divider()
        st.markdown("#### C. Prediction Action")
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

        r_left, r_right = st.columns([1.65, 1.0])
        with r_left:
            st.markdown(
                f'<div class="result-card {card_cls}">'
                f'<span class="badge-pill {badge_cls}">{result["predicted_label"]}</span>'
                f'<span class="badge-pill badge-teal">{spec.display_name}</span>'
                f'<div class="result-title">{headline}</div>'
                f'<div class="result-prob {card_cls}">{prob * 100:.2f}%</div>'
                f'<p style="margin:0; font-size:0.88rem; color:{t["text_muted"]};">'
                f'Estimated probability of ≥ 1 defect · Classification rule: <code>P(defect) ≥ {threshold:.2f}</code></p>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with r_right:
            st.markdown(
                f'<div class="result-card">'
                f'<div class="kpi-label">Model Decision Details</div>'
                f'<div style="font-size:0.86rem; line-height:1.75; margin-top:0.35rem;">'
                f"<b>Model:</b> {spec.display_name}<br/>"
                f"<b>Threshold:</b> <code>{threshold:.2f}</code><br/>"
                f'<b>Predicted Class:</b> <code>{result["predicted_class"]}</code> ({result["predicted_label"]})<br/>'
                f'<b>Zero-Halstead Flag:</b> {"Yes" if result["halstead_all_zero"] else "No"}'
                f"</div></div>",
                unsafe_allow_html=True,
            )

        st.progress(min(max(prob, 0.0), 1.0), text=f"Estimated Defect Probability: {prob:.4f}")

        if result["halstead_all_zero"]:
            st.warning(
                "**All-zero Halstead warning:** All 16 Halstead and line-count metrics are `0`. "
                "In JM1, `971` deduplicated modules (`1,332` raw) share this pattern and had a `31.10%` defect rate "
                "(probable extractor failures). Interpret this estimate cautiously."
            )

        st.markdown("#### Input Profile vs. Primary Dataset Median (Top 10 Deviations)")
        comp_rows = []
        for col in FEATURE_COLS:
            med = medians[col]
            val = float(row_df[col].iloc[0])
            comp_rows.append(
                {
                    "feature": col,
                    "input_value": val,
                    "dataset_median": med,
                    "log1p_shift": round(float(np.log1p(val) - np.log1p(med)), 3),
                }
            )
        comp_df = pd.DataFrame(comp_rows).sort_values("log1p_shift", key=lambda s: s.abs(), ascending=False).head(10)
        shift_chart = (
            alt.Chart(comp_df)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                y=alt.Y("feature:N", sort="-x", title=None),
                x=alt.X("log1p_shift:Q", title="log1p(Input) − log1p(Dataset Median)"),
                color=alt.condition(alt.datum.log1p_shift >= 0, alt.value(CHART_DEFECTIVE), alt.value(CHART_ACCENT)),
                tooltip=["feature", "input_value", "dataset_median", "log1p_shift"],
            )
            .properties(height=340)
        )
        st.altair_chart(configure_altair_chart(shift_chart), width="stretch")

        st.markdown(
            '<div class="disclaimer-box"><strong>Important Estimate Disclaimer:</strong> '
            "Predictions are <strong>probabilistic risk estimates</strong> derived from historical NASA JM1 "
            "C-language static code metrics — they are <strong>not guarantees</strong> of defect presence or absence. "
            "Served models reach moderate holdout discrimination (ROC-AUC ≈ 0.683–0.685, F1 ≈ 0.433–0.444). "
            "Use estimates only to prioritise manual code review and testing.</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 3: Batch CSV Prediction
# ---------------------------------------------------------------------------
def page_batch_prediction(theme_mode: str) -> None:
    page_header(
        "Multi-Module Scoring & Export",
        "Batch CSV Prediction",
        "Upload a CSV containing software module metrics, run strict column and row-level validation, "
        "score every valid record identically to training, and export scored CSV or complete PDF reports.",
    )

    spec, threshold = render_model_selector("batch")
    if not spec.artifact_path.exists():
        show_missing_models_notice(spec.artifact_filename)
        return

    st.subheader("Upload CSV for Batch Prediction")
    st.markdown(
        "Upload a CSV containing the 21 required case-sensitive JM1 software metric columns. "
        "Optional identifier columns are supported."
    )
    st.markdown(
        f'<div class="upload-limit-note">Supported format: CSV &nbsp;|&nbsp; Maximum file size: {MAX_UPLOAD_MB} MB</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Input / export format guide & blank CSV template", expanded=False):
        ops_df = pd.DataFrame(
            [
                ("Upload batch input", "CSV", "Exact 21 JM1 headers; optional ID column; max 200 MB"),
                ("Download blank input template", "CSV", "Ready-to-fill header row with optional module_id"),
                ("Download scored predictions", "CSV", "All valid rows with probabilities & flags"),
                ("Download invalid rows report", "CSV", "Skipped rows with exact validation error details"),
                ("Download full analysis report", "PDF", "Export only — never upload PDFs for scoring"),
                ("Download batch prediction report", "PDF", "Export only — includes ALL valid & invalid records"),
            ],
            columns=["Operation", "Format", "Notes"],
        )
        render_dataframe(ops_df, theme_mode)
        st.caption("**Required 21 exact case-sensitive headers** (note lowercase `oc` in `locCodeAndComment`):")
        st.code(", ".join(FEATURE_COLS), language="text")
        st.download_button(
            "Download blank CSV template (CSV)",
            data=build_csv_template_bytes(),
            file_name="jm1_batch_template.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader(
        "Select CSV file",
        type=["csv"],
        help=f"Supported format: CSV only. Maximum file size: {MAX_UPLOAD_MB} MB.",
        label_visibility="collapsed",
    )
    if uploaded is None:
        st.info(f"Upload a UTF-8 `.csv` file (up to {MAX_UPLOAD_MB} MB) to begin validation and batch prediction.")
        return

    if uploaded.size > MAX_UPLOAD_BYTES:
        size_mb = uploaded.size / (1024 * 1024)
        st.error(
            f"Uploaded file (`{uploaded.name}`, {size_mb:.1f} MB) exceeds the {MAX_UPLOAD_MB} MB maximum limit. "
            "Please split the CSV into smaller files."
        )
        return

    file_size_mb = uploaded.size / (1024 * 1024)
    if file_size_mb >= 25.0:
        st.warning(
            f"Large CSV detected ({file_size_mb:.1f} MB). Strict row-by-row validation may take noticeable time "
            "and memory. Keep the tab open until processing finishes."
        )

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
    except MemoryError:
        st.error(
            "Not enough memory to validate and score this CSV in one batch. "
            "Please split the CSV into smaller files and try again."
        )
        return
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
        st.info("Target column `defects` was detected in the upload and **ignored** during inference.")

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

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(kpi_card("Total Submitted", f"{outcome['total_rows']:,}", "CSV rows"), unsafe_allow_html=True)
    k2.markdown(kpi_card("Valid Scored", f"{outcome['valid_rows']:,}", "Passed 21-col check", accent="accent"), unsafe_allow_html=True)
    k3.markdown(
        kpi_card("Invalid Rows", f"{outcome['invalid_rows']:,}", "Skipped safely", accent="warn" if outcome["invalid_rows"] else ""),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card("Defective Pred.", f"{outcome['predicted_defective']:,}", f"{outcome['defective_rate_pct']:.1f}% of valid", accent="coral"),
        unsafe_allow_html=True,
    )
    mean_p_str = f"{outcome['mean_probability']:.4f}" if outcome["mean_probability"] is not None else "—"
    k5.markdown(kpi_card("Mean Probability", mean_p_str, f"Threshold {threshold:.2f}"), unsafe_allow_html=True)

    st.markdown("")
    if outcome["valid_rows"] > 0:
        st.markdown(
            f'<div class="valid-banner"><strong>Valid records ({outcome["valid_rows"]:,}):</strong> '
            f'Scored using <b>{spec.display_name}</b> at threshold <code>{threshold:.2f}</code> '
            f"with exact training feature order.</div>",
            unsafe_allow_html=True,
        )
    if outcome["invalid_rows"] > 0:
        st.markdown(
            f'<div class="invalid-banner"><strong>Invalid records ({outcome["invalid_rows"]:,}):</strong> '
            f"Excluded from prediction (never scored). Review exact per-row errors below.</div>",
            unsafe_allow_html=True,
        )

    results_df = outcome["results_df"]
    total_pdf_rows = int(outcome["valid_rows"]) + int(outcome["invalid_rows"])
    est_pages = max(1, int(np.ceil(total_pdf_rows / 32.0)))

    dl_c1, dl_c2, dl_c3 = st.columns([1.2, 1.35, 1.0])
    with dl_c1:
        if not results_df.empty:
            st.download_button(
                "Download scored predictions (CSV)",
                data=results_df.to_csv(index=False).encode("utf-8"),
                file_name=f"jm1_predictions_{spec.key}.csv",
                mime="text/csv",
                width="stretch",
            )
    with dl_c3:
        if outcome["invalid_rows"] > 0:
            st.download_button(
                "Download invalid rows (CSV)",
                data=outcome["invalid_df"].to_csv(index=False).encode("utf-8"),
                file_name="jm1_batch_invalid_rows.csv",
                mime="text/csv",
                width="stretch",
            )

    with dl_c2:
        if total_pdf_rows <= LARGE_BATCH_PDF_WARN_ROWS:
            try:
                batch_pdf = generate_batch_prediction_pdf(
                    outcome=outcome,
                    filename=uploaded.name,
                    model_spec=spec,
                    threshold=threshold,
                    id_column=id_col,
                )
                st.download_button(
                    "Download Batch Prediction Report (PDF)",
                    data=batch_pdf,
                    file_name=f"jm1_batch_report_{spec.key}.pdf",
                    mime="application/pdf",
                    type="primary",
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"Could not generate Batch PDF: {exc}")
        else:
            st.warning(
                f"This batch contains **{total_pdf_rows:,} records** (~{est_pages:,} PDF pages). "
                "Generating an all-record PDF may take significant time and memory. "
                "The **CSV export** is recommended for very large batches."
            )
            confirm_key = f"confirm_large_pdf_{uploaded.name}_{total_pdf_rows}_{spec.key}_{threshold}"
            if st.button(f"Generate Complete Batch PDF (All {total_pdf_rows:,} Rows)", key=confirm_key, type="primary", width="stretch"):
                try:
                    with st.spinner(f"Building complete PDF for all {total_pdf_rows:,} records..."):
                        big_pdf = generate_batch_prediction_pdf(
                            outcome=outcome,
                            filename=uploaded.name,
                            model_spec=spec,
                            threshold=threshold,
                            id_column=id_col,
                        )
                    st.session_state["ready_large_batch_pdf"] = (confirm_key, big_pdf)
                except MemoryError:
                    st.error("Insufficient memory to build this PDF. Please download the complete CSV instead.")
                except Exception as exc:
                    st.error(f"Could not generate Batch PDF: {exc}")

            cached_big = st.session_state.get("ready_large_batch_pdf")
            if cached_big and cached_big[0] == confirm_key:
                st.download_button(
                    "Download Batch Prediction Report (PDF)",
                    data=cached_big[1],
                    file_name=f"jm1_batch_report_{spec.key}.pdf",
                    mime="application/pdf",
                    type="primary",
                    width="stretch",
                )

    if outcome["invalid_rows"] > 0:
        with st.expander(f"Invalid rows report ({outcome['invalid_rows']:,} skipped)", expanded=True):
            render_dataframe(outcome["invalid_df"], theme_mode)

    if results_df.empty:
        st.warning("No valid rows remained to score.")
        return

    if outcome["halstead_zero_count"] > 0:
        st.warning(
            f"**{outcome['halstead_zero_count']:,}** valid row(s) have all 16 Halstead/line-count metrics equal to `0` "
            "(flagged in `halstead_all_zero`)."
        )

    st.markdown("")
    ch1, ch2 = st.columns([1.0, 1.45])
    with ch1:
        cnt_df = pd.DataFrame(
            {
                "Prediction": ["Non-defective", "Defective"],
                "Modules": [outcome["predicted_non_defective"], outcome["predicted_defective"]],
            }
        )
        bar = (
            alt.Chart(cnt_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, width=76)
            .encode(
                x=alt.X("Prediction:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Modules:Q", title="Module Count"),
                color=alt.Color(
                    "Prediction:N",
                    scale=alt.Scale(domain=["Non-defective", "Defective"], range=[CHART_ACCENT, CHART_DEFECTIVE]),
                    legend=None,
                ),
                tooltip=["Prediction", "Modules"],
            )
            .properties(height=320, title="Prediction Counts")
        )
        st.altair_chart(configure_altair_chart(bar), width="stretch")

    with ch2:
        hist = (
            alt.Chart(results_df)
            .mark_bar(color=CHART_PRIMARY, opacity=0.84, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("defect_probability:Q", bin=alt.Bin(maxbins=25, extent=[0, 1]), title="Predicted Defect Probability"),
                y=alt.Y("count():Q", title="Modules"),
                tooltip=[alt.Tooltip("count():Q", title="Modules")],
            )
        )
        rule = (
            alt.Chart(pd.DataFrame({"t": [threshold]}))
            .mark_rule(color=CHART_DEFECTIVE, strokeDash=[6, 4], strokeWidth=2.5)
            .encode(x="t:Q")
        )
        st.altair_chart(
            configure_altair_chart(
                (hist + rule).properties(height=320, title=f"Probability Distribution (dashed line = threshold {threshold:.2f})")
            ),
            width="stretch",
        )

    filter_opt = st.radio(
        "Filter valid predictions",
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

    render_dataframe(view_df.sort_values("defect_probability", ascending=False), theme_mode)
    st.markdown(
        '<div class="disclaimer-box"><strong>Note:</strong> Predictions are probabilistic risk estimates from '
        "historical NASA JM1 static code metrics — not guaranteed bug counts. Always confirm high-risk modules "
        "through manual code review and testing.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 4: Model Intelligence
# ---------------------------------------------------------------------------
def page_model_intelligence(bundle: dict[str, Any], theme_mode: str) -> None:
    page_header(
        "Benchmarks, Explainability & Caveats",
        "Model Intelligence",
        "Group-aware cross-validation benchmarks, untouched holdout performance, "
        "sensitivity analysis, feature importance, and honest dataset/model limitations.",
    )

    # Symmetrically aligned note box & PDF download button (dynamic equal height, vertically centered)
    with st.container(key="intel_header_row"):
        bar_l, bar_r = st.columns([2.15, 1.0], vertical_alignment="top")
        with bar_l:
            st.markdown(
                '<div class="intel-note-box">'
                "<div><strong>Models served vs. benchmarked:</strong> The frozen ML pipeline persists "
                "<strong>two</strong> models locally (<code>rf_tuned_balanced.joblib</code> and "
                "<code>lr_balanced.joblib</code>). All benchmarked variants — including "
                "<code>Random Forest (Unweighted)</code> (best holdout F1 <code>0.4598</code> at OOF-tuned "
                "threshold <code>0.25</code>) — appear below for full transparency.</div>"
                "</div>",
                unsafe_allow_html=True,
            )
        with bar_r:
            with st.container(key="intel_pdf_btn"):
                render_full_pdf_button("pdf_full_intel")

    exp = bundle["experiment_summary"]
    si = exp["split_info"]
    tun = exp["tuning"]

    st.markdown("")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_card("Train / Holdout Split", f"{si['n_train']:,} / {si['n_test']:,}", "StratifiedGroupKFold (0 overlap)"), unsafe_allow_html=True)
    c2.markdown(kpi_card("RF (Tuned, Balanced)", "0.6846", "CV AUC 0.7054 · Holdout F1 0.4442", accent="coral"), unsafe_allow_html=True)
    c3.markdown(kpi_card("LR (Balanced)", "0.6831", "CV AUC 0.7027 · Holdout F1 0.4328", accent="accent"), unsafe_allow_html=True)
    c4.markdown(kpi_card("Dummy Baseline", "0.5000", "Accuracy 0.7750 · AP 0.2250", accent="warn"), unsafe_allow_html=True)

    st.markdown("")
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
        cv_df = bundle["cv_results"]
        render_dataframe(cv_df, theme_mode)

        cv_long = cv_df.melt(
            id_vars=["model"],
            value_vars=["roc_auc_mean", "pr_auc_mean", "f1_mean"],
            var_name="Metric",
            value_name="Score",
        )
        cv_long["Metric"] = cv_long["Metric"].map(
            {"roc_auc_mean": "ROC-AUC", "pr_auc_mean": "PR-AUC", "f1_mean": "F1-Score"}
        )
        cv_long["model_short"] = cv_long["model"].map(CV_MODEL_SHORT_LABELS).fillna(cv_long["model"])
        short_order = [CV_MODEL_SHORT_LABELS[m] for m in CV_MODEL_ORDER if m in set(cv_df["model"])]
        cv_chart = (
            alt.Chart(cv_long)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    "model_short:N",
                    sort=short_order,
                    title=None,
                    axis=alt.Axis(
                        labelAngle=0,
                        labelExpr="split(datum.value, '|')",
                        labelLimit=160,
                        labelFontSize=11,
                        labelLineHeight=14,
                        labelPadding=8,
                    ),
                ),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 0.85])),
                color=alt.Color(
                    "Metric:N",
                    scale=alt.Scale(domain=["ROC-AUC", "PR-AUC", "F1-Score"], range=[CHART_PRIMARY, CHART_ACCENT, CHART_DEFECTIVE]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                xOffset="Metric:N",
                tooltip=[alt.Tooltip("model:N", title="Model"), "Metric", alt.Tooltip("Score:Q", format=".4f")],
            )
            .properties(
                height=360,
                padding={"top": 8, "right": 12, "bottom": 18, "left": 8},
                title="5-Fold CV Metric Comparison",
            )
        )
        st.altair_chart(configure_altair_chart(cv_chart), width="stretch")
        st.caption(
            "X-axis abbreviations: `Log. Reg.` = Logistic Regression · `Most Freq.` = Most Frequent · "
            "`Bal.` = Balanced. Hover any bar for the full model name and exact score."
        )

        st.caption(
            f"Tuning summary (training set only): LR best `alpha = {1.0/tun['lr_best_C']:.2f}` "
            f"(CV ROC-AUC `{tun['lr_best_cv_roc_auc']}`); RF `GridSearchCV` (300 trees) best params "
            f"`{tun['rf_best_params']}` (CV ROC-AUC `{tun['rf_best_cv_roc_auc']}`, refit with 400 trees → `0.7054`)."
        )
        st.markdown("#### Untouched Group-Aware Holdout Test Set (n = 1,782, 401 Defective)")
        render_dataframe(bundle["holdout_results"], theme_mode)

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
        render_dataframe(bundle["sensitivity"], theme_mode)
        if (FIGURES_DIR / "11_sensitivity_comparison.png").exists():
            st.image(str(FIGURES_DIR / "11_sensitivity_comparison.png"), caption="Mean ± SD across 5 cleaning/splitting strategies.", width="stretch")
        st.markdown("#### Feature Ablations (5-Fold Group-Aware CV, Primary Dataset)")
        render_dataframe(bundle["feature_ablations"], theme_mode)

    with t_imp:
        st.markdown("#### Random Forest: Top 12 Features (Permutation vs. Gini)")
        rf_top = bundle["rf_importance"].head(12)
        rf_chart = (
            alt.Chart(rf_top)
            .mark_bar(color=CHART_PRIMARY, cornerRadiusEnd=4)
            .encode(
                y=alt.Y("feature:N", sort="-x", title=None),
                x=alt.X("perm_auc_mean:Q", title="Mean Decrease in Holdout ROC-AUC (15 repeats)"),
                tooltip=["feature", alt.Tooltip("perm_auc_mean:Q", format=".5f"), alt.Tooltip("gini_importance:Q", format=".5f")],
            )
            .properties(height=360, title="Interactive RF Permutation Importance (Holdout)")
        )
        st.altair_chart(configure_altair_chart(rf_chart), width="stretch")
        render_dataframe(rf_top, theme_mode)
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
            render_dataframe(bundle["lr_coefficients"].head(10), theme_mode)
        with ci2:
            st.caption("Holdout Permutation Importance (19-feature model)")
            render_dataframe(bundle["lr_permutation"].head(10), theme_mode)
        if (FIGURES_DIR / "12_lr_coefficients.png").exists():
            st.image(
                str(FIGURES_DIR / "12_lr_coefficients.png"),
                caption="Sign flips on correlated pairs (e.g., `total_Op` vs. `v` and `total_Opnd`) reflect severe multicollinearity.",
                width="stretch",
            )

    with t_lim:
        st.markdown(
            """
            <div class="surface-panel">
            <ul style="margin:0; padding-left:1.25rem; line-height:1.68;">
                <li><strong>Moderate predictive ceiling:</strong> On deduplicated, group-separated JM1 modules, static code metrics yield holdout ROC-AUC <code>0.683–0.698</code> and PR-AUC <code>0.406–0.425</code> (vs. <code>0.225</code> no-skill baseline). Models are <strong>not production-ready</strong> automated bug detectors.</li>
                <li><strong>Single legacy C project:</strong> JM1 represents one NASA real-time ground system in C; results may not generalise to modern OO, web, or distributed codebases.</li>
                <li><strong>Missing process metrics:</strong> Commit churn, developer experience, review history, and test coverage are absent.</li>
                <li><strong>Conflicting-label ambiguity:</strong> <code>88</code> identical feature vectors carry both labels; exact full-row deduplication collapses each to a <code>1:1</code> pair, altering raw frequency ratios.</li>
                <li><strong>All-zero Halstead block:</strong> <code>971</code> deduplicated rows (<code>1,332</code> raw) have all 16 Halstead/line-count columns equal to zero despite positive <code>loc</code> and McCabe complexity.</li>
                <li><strong>Severe multicollinearity:</strong> <code>31</code> metric pairs reach <code>|r|</code> or <code>|ρ| ≥ 0.95</code>, distorting raw Gini scores and flipping conditional LR coefficient signs.</li>
                <li><strong>Minor non-nested CV caveat:</strong> Inside the training set, tuned hyperparameters were evaluated on the same 5-fold CV splits used by <code>GridSearchCV</code> (zero holdout leakage).</li>
                <li><strong>Redistribution &amp; artifacts:</strong> Raw/processed CSVs and <code>.joblib</code> binaries are gitignored; <code>data/raw/jm1.arff.md5</code> is tracked and auto-downloaded on first run.</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="Software Quality Analytics & Defect Prediction Platform",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    page, theme_mode = render_sidebar()
    st.markdown(build_css(theme_mode), unsafe_allow_html=True)

    try:
        bundle = cached_metrics_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    primary_df = cached_primary_dataset()

    if page == "Overview & Analytics":
        page_analytics_dashboard(bundle, primary_df, theme_mode)
    elif page == "Individual Prediction":
        page_individual_prediction(bundle, theme_mode)
    elif page == "Batch CSV Prediction":
        page_batch_prediction(theme_mode)
    elif page == "Model Intelligence":
        page_model_intelligence(bundle, theme_mode)


if __name__ == "__main__":
    main()
