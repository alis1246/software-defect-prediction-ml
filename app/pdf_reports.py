"""In-memory ReportLab PDF report generators (Full Analysis & Batch Predictions).

Never writes files to tracked `outputs/metrics/` or `outputs/figures/` directories;
all PDFs are generated strictly in memory and returned as raw bytes for direct
Streamlit download.
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.core import (
    FEATURE_DESCRIPTIONS,
    FIGURES_DIR,
    ModelSpec,
)
from src.data_loader import EXPECTED_MD5, FEATURE_COLS

# Teal brand palette matching the web application
DEEP_TEAL = colors.HexColor("#005961")
ACCENT_TEAL = colors.HexColor("#168C89")
PALE_TEAL = colors.HexColor("#D9EFEC")
SOFT_BG = colors.HexColor("#F3F8F7")
DARK_TEXT = colors.HexColor("#243B3D")
MUTED_TEXT = colors.HexColor("#526D70")
BORDER_TEAL = colors.HexColor("#B8D4D0")
CORAL = colors.HexColor("#C94A4A")
CORAL_BG = colors.HexColor("#FDF2F2")
WARN_TEXT = colors.HexColor("#7C5210")
WARN_BG = colors.HexColor("#FEFAEE")
WARN_BORDER = colors.HexColor("#E8CF92")
WHITE = colors.white

# Threshold above which the UI warns the user before generating a very large all-row PDF
# (records are NEVER silently truncated!)
LARGE_BATCH_PDF_WARN_ROWS = 2500

_UNICODE_REPLACEMENTS = {
    "—": " - ",
    "–": "-",
    "−": "-",
    "×": "x",
    "≥": ">=",
    "≤": "<=",
    "≠": "!=",
    "±": "+/-",
    "≈": "~",
    "→": "->",
    "ρ": "rho",
    "μ": "mu",
    "α": "alpha",
    "∈": "in",
    "’": "'",
    "‘": "'",
    "“": '"',
    "”": '"',
    "…": "...",
    "·": "|",
    "\u00a0": " ",
}


def _plain_safe(value: Any) -> str:
    """Convert text to Latin-1-safe plain text (for ReportLab Canvas drawString)."""
    text = str(value)
    for src, dst in _UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _safe(value: Any) -> str:
    """Convert any value to Latin-1-safe XML-escaped text for ReportLab Paragraphs."""
    return escape(_plain_safe(value))


def _format_timestamp(generated_at: datetime | None) -> str:
    dt = generated_at or datetime.now()
    return dt.strftime("%Y-%m-%d %H:%M")


class NumberedCanvas(canvas.Canvas):
    """Canvas adding crisp header rule & 'Page X of Y' footer (skipping page 1 cover if requested)."""

    def __init__(self, *args, report_label: str = "", skip_first_page: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._report_label = report_label
        self._skip_first_page = skip_first_page

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        page_num = self._pageNumber
        if self._skip_first_page and page_num == 1:
            return
        width, height = A4
        self.saveState()
        # Subtle top header rule
        self.setStrokeColor(BORDER_TEAL)
        self.setLineWidth(0.6)
        self.line(1.6 * cm, height - 1.35 * cm, width - 1.6 * cm, height - 1.35 * cm)
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(DEEP_TEAL)
        self.drawString(1.6 * cm, height - 1.18 * cm, _plain_safe(self._report_label))
        self.setFont("Helvetica", 7.5)
        self.setFillColor(MUTED_TEXT)
        self.drawRightString(width - 1.6 * cm, height - 1.18 * cm, "NASA PROMISE JM1")

        # Bottom footer rule & Page X of Y
        self.setStrokeColor(BORDER_TEAL)
        self.line(1.6 * cm, 1.25 * cm, width - 1.6 * cm, 1.25 * cm)
        self.setFont("Helvetica", 7.5)
        self.setFillColor(MUTED_TEXT)
        self.drawString(
            1.6 * cm,
            0.88 * cm,
            "Software Quality Analytics & Defect Prediction Platform (App-Generated Report)",
        )
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(DEEP_TEAL)
        self.drawRightString(width - 1.6 * cm, 0.88 * cm, f"Page {page_num} of {total_pages}")
        self.restoreState()


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_eyebrow": ParagraphStyle(
            "cover_eyebrow",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            textColor=PALE_TEAL,
            leading=12,
            alignment=TA_LEFT,
            spaceAfter=6,
        ),
        "cover_title": ParagraphStyle(
            "cover_title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            textColor=WHITE,
            leading=30,
            alignment=TA_LEFT,
            spaceAfter=8,
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12,
            textColor=PALE_TEAL,
            leading=17,
            alignment=TA_LEFT,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14.5,
            textColor=DEEP_TEAL,
            leading=19,
            spaceBefore=12,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            textColor=ACCENT_TEAL,
            leading=14.5,
            spaceBefore=8,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            textColor=DARK_TEXT,
            leading=13.4,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "body_left": ParagraphStyle(
            "body_left",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            textColor=DARK_TEXT,
            leading=13,
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.0,
            textColor=DARK_TEXT,
            leading=12.8,
            leftIndent=12,
            firstLineIndent=-7,
            spaceAfter=2.8,
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.2,
            textColor=MUTED_TEXT,
            leading=10.8,
            alignment=TA_CENTER,
            spaceBefore=2,
            spaceAfter=8,
        ),
        "table_title": ParagraphStyle(
            "table_title",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.8,
            textColor=DEEP_TEAL,
            leading=11.5,
            spaceBefore=6,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "th": ParagraphStyle(
            "th",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.4,
            textColor=WHITE,
            leading=9.2,
            alignment=TA_LEFT,
        ),
        "td": ParagraphStyle(
            "td",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.2,
            textColor=DARK_TEXT,
            leading=9.0,
            alignment=TA_LEFT,
        ),
        "td_small": ParagraphStyle(
            "td_small",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=6.8,
            textColor=DARK_TEXT,
            leading=8.5,
            alignment=TA_LEFT,
        ),
        "callout": ParagraphStyle(
            "callout",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.6,
            textColor=DARK_TEXT,
            leading=12.2,
        ),
    }


def _callout(text: str, styles: dict[str, ParagraphStyle], width: float, bg=SOFT_BG, border=ACCENT_TEAL) -> Table:
    tbl = Table([[Paragraph(text, styles["callout"])]], colWidths=[width])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, border),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_TEAL if bg != WARN_BG else WARN_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def _styled_table(
    headers: list[str],
    rows: list[list[Any]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    cell_style_key: str = "td",
    align_right_cols: set[int] | None = None,
) -> Table:
    align_right_cols = align_right_cols or set()
    data: list[list[Paragraph]] = []
    hdr_row = [Paragraph(_safe(h), styles["th"]) for h in headers]
    data.append(hdr_row)
    base_style = styles[cell_style_key]
    right_style = ParagraphStyle(
        f"{cell_style_key}_r",
        parent=base_style,
        alignment=TA_RIGHT,
    )
    for row in rows:
        cells = []
        for idx, val in enumerate(row):
            st_obj = right_style if idx in align_right_cols else base_style
            cells.append(Paragraph(_safe(val), st_obj))
        data.append(cells)

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), DEEP_TEAL),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, SOFT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER_TEAL),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
            ]
        )
    )
    return tbl


def _kpi_strip(items: list[tuple[str, str, str]], total_width: float) -> Table:
    col_w = total_width / len(items)
    cells = []
    for label, value, sub in items:
        html = (
            f'<font size="6.5" color="#526D70"><b>{_safe(label).upper()}</b></font><br/>'
            f'<font size="14" color="#005961"><b>{_safe(value)}</b></font><br/>'
            f'<font size="6.6" color="#526D70">{_safe(sub)}</font>'
        )
        cells.append(Paragraph(html, ParagraphStyle("kpi_cell", leading=12.5, alignment=TA_CENTER)))
    tbl = Table([cells], colWidths=[col_w] * len(items))
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), SOFT_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_TEAL),
                ("INNERGRID", (0, 0), (-1, -1), 0.6, BORDER_TEAL),
                ("LINEABOVE", (0, 0), (-1, 0), 2.5, ACCENT_TEAL),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return tbl


def _fit_figure(
    fig_path: Path,
    caption: str,
    styles: dict[str, ParagraphStyle],
    max_width: float,
    max_height: float = 9.2 * cm,
) -> KeepTogether | Paragraph:
    if not fig_path.exists():
        return Paragraph(f"<i>[Figure unavailable locally: {_safe(fig_path.name)}]</i>", styles["caption"])
    with PILImage.open(fig_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    draw_w = max_width
    draw_h = draw_w / ratio
    if draw_h > max_height:
        draw_h = max_height
        draw_w = draw_h * ratio
    img = Image(str(fig_path), width=draw_w, height=draw_h)
    img.hAlign = "CENTER"
    return KeepTogether([img, Paragraph(_safe(caption), styles["caption"])])


def _section_heading(num: int, title: str, styles: dict[str, ParagraphStyle]) -> list[Any]:
    return [
        Paragraph(f"{num}. {_safe(title)}", styles["h1"]),
        HRFlowable(width="100%", thickness=0.9, color=PALE_TEAL, spaceAfter=5),
    ]


# ---------------------------------------------------------------------------
# 1) Full Analysis Report (PDF) — All 17 Required Sections
# ---------------------------------------------------------------------------
def generate_full_analysis_pdf(
    bundle: dict[str, Any],
    generated_at: datetime | None = None,
) -> bytes:
    """Build the complete 17-section analytical PDF report from tracked project outputs."""
    ts = _format_timestamp(generated_at)
    buf = io.BytesIO()
    page_w, page_h = A4
    margin_x = 1.6 * cm
    content_w = page_w - 2 * margin_x

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=1.8 * cm,
        bottomMargin=1.65 * cm,
        title="Software Quality Analytics & Defect Prediction - Full Analysis Report",
        author="Software Quality Analytics & Defect Prediction Platform",
    )

    styles = _build_styles()
    story: list[Any] = []

    audit = bundle["cleaning_audit"]
    raw_s = audit["raw_summary"]
    pri = audit["variants"]["primary"]
    base_c = audit["base_cleaning"]
    conf = audit["conflicting_group_audit"]
    eda_s = bundle["eda_summary"]
    exp = bundle["experiment_summary"]
    si = exp["split_info"]
    tun = exp["tuning"]

    # ---------------- Section 1: Cover Page ----------------
    cover_block = Table(
        [
            [
                Paragraph("APPLICATION-GENERATED ANALYTICAL REPORT", styles["cover_eyebrow"]),
            ],
            [
                Paragraph("Software Quality Analytics &amp;<br/>Defect Prediction Platform", styles["cover_title"]),
            ],
            [
                Paragraph(
                    "Comprehensive Machine Learning Analysis of the NASA PROMISE JM1 Dataset "
                    "Using Group-Aware Validation, Logistic Regression, and Random Forest",
                    styles["cover_sub"],
                )
            ],
        ],
        colWidths=[content_w],
    )
    cover_block.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), DEEP_TEAL),
                ("LEFTPADDING", (0, 0), (-1, -1), 24),
                ("RIGHTPADDING", (0, 0), (-1, -1), 24),
                ("TOPPADDING", (0, 0), (0, 0), 34),
                ("BOTTOMPADDING", (0, 0), (0, 0), 4),
                ("TOPPADDING", (0, 1), (0, 1), 6),
                ("BOTTOMPADDING", (0, 1), (0, 1), 10),
                ("TOPPADDING", (0, 2), (0, 2), 4),
                ("BOTTOMPADDING", (0, 2), (0, 2), 34),
            ]
        )
    )
    story.append(Spacer(1, 1.3 * cm))
    story.append(cover_block)
    story.append(Spacer(1, 0.9 * cm))

    meta_rows = [
        ["Dataset Source", "NASA PROMISE JM1 (OpenML ID 1053, file_id 53936, ARFF)"],
        ["MD5 Checksum", EXPECTED_MD5],
        ["Raw vs. Primary Rows", f"{raw_s['n_rows']:,} raw -> {pri['n_rows']:,} cleaned primary ({pri['n_unique_feature_groups']:,} unique groups)"],
        ["Validation Strategy", f"5-fold StratifiedGroupKFold (Train: {si['n_train']:,} | Holdout: {si['n_test']:,} | Overlap: {si['overlapping_groups']})"],
        ["Served Models", "Random Forest (Tuned, Balanced) & Logistic Regression (Balanced)"],
        ["Generated On", ts],
    ]
    story.append(_styled_table(["Report Metadata", "Value"], meta_rows, [5.4 * cm, content_w - 5.4 * cm], styles))
    story.append(Spacer(1, 0.8 * cm))
    story.append(
        _kpi_strip(
            [
                ("Raw Modules", f"{raw_s['n_rows']:,}", f"{raw_s['pct_true']:.2f}% defective"),
                ("Primary Cleaned", f"{pri['n_rows']:,}", f"{pri['pct_true']:.2f}% defective"),
                ("RF Tuned CV AUC", "0.7054", "Holdout AUC 0.6846"),
                ("LR Bal. CV AUC", "0.7027", "Holdout AUC 0.6831"),
            ],
            content_w,
        )
    )
    story.append(Spacer(1, 1.1 * cm))
    story.append(
        _callout(
            "<b>Scope &amp; Notice:</b> This is an analytical project report generated automatically "
            "from the tracked outputs of the frozen machine learning pipeline. It is separate from "
            "the official GSFC University industrial internship report. Every metric, table, and chart "
            "reflects actual executed experiments; no fabricated values are included.",
            styles,
            content_w,
            bg=SOFT_BG,
            border=DEEP_TEAL,
        )
    )
    story.append(Spacer(1, 0.7 * cm))
    story.append(Paragraph("Contents Overview", styles["h2"]))
    toc_lines = [
        "1. Cover Page &amp; Project Title   |   2. Executive Summary   |   3. Objective &amp; Problem Statement",
        "4. Dataset Overview   |   5. Data Cleaning &amp; Preprocessing   |   6. Exploratory Data Analysis",
        "7. Statistical Analysis   |   8. Model Descriptions &amp; Methodology   |   9. CV &amp; Holdout Evaluation",
        "10. Model Comparison Tables   |   11. ROC &amp; PR Curves   |   12. Confusion Matrices",
        "13. Feature Importance &amp; Interpretation   |   14. Sensitivity &amp; Ablation Analysis",
        "15. Key Findings &amp; Observations   |   16. Limitations &amp; Technical Caveats   |   17. Conclusion &amp; Future Scope",
    ]
    for ln in toc_lines:
        story.append(Paragraph(ln, styles["body_left"]))
    story.append(PageBreak())

    # ---------------- Section 2: Executive Summary ----------------
    story.extend(_section_heading(2, "Executive Summary", styles))
    story.append(
        Paragraph(
            _safe(
                f"This report summarises the audited machine learning pipeline behind the Software Quality Analytics "
                f"& Defect Prediction Platform, built on the NASA PROMISE JM1 dataset ({raw_s['n_rows']:,} raw C-language "
                f"modules, 21 static code metrics, binary target defects). A first-hand audit uncovered inverted class "
                f"counts in OpenML's prose metadata (actual raw distribution: {raw_s['n_false']:,} non-defective / "
                f"{raw_s['pct_false']:.2f}% and {raw_s['n_true']:,} defective / {raw_s['pct_true']:.2f}%), "
                f"{base_c['n_missing_rows_removed']} rows with missing '?' markers, {base_c['n_sentinel_removed']} dummy "
                f"sentinel rows, {base_c['n_halstead_all_zero_base']:,} raw rows with an all-zero Halstead block, "
                f"{audit['exact_duplicates_removed_from_base']:,} exact full-row duplicates, and "
                f"{conf['n_conflicting_groups']} conflicting-label feature vectors."
            ),
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            _safe(
                f"After transparent cleaning and exact deduplication (retaining all {conf['n_conflicting_groups']} "
                f"conflicting-label groups), the primary dataset contains {pri['n_rows']:,} modules across "
                f"{pri['n_unique_feature_groups']:,} unique metric vectors ({pri['pct_true']:.2f}% defective, "
                f"imbalance {pri['imbalance_ratio_false_to_true']:.2f}:1). Using leakage-safe StratifiedGroupKFold "
                f"splitting (zero overlapping feature vectors between train and test), both Logistic Regression "
                f"(Balanced) and Tuned Random Forest (Balanced) achieved moderate, realistic ranking power: "
                f"5-fold CV ROC-AUC 0.7027 and 0.7054, holdout ROC-AUC 0.6831 and 0.6846, and PR-AUC ~0.41-0.42 "
                f"compared with the 0.2250 no-skill baseline (1.8x-1.9x). Class weighting or training-OOF threshold "
                f"tuning raised defect recall from 12%-15% to 52%-58%."
            ),
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        _kpi_strip(
            [
                ("Best CV ROC-AUC", "0.7054", "RF Tuned (Balanced)"),
                ("Best Holdout F1", "0.4598", "RF Unweighted @ 0.25"),
                ("Holdout PR-AUC", "0.4249", "vs. 0.2250 baseline"),
                ("Group Overlap", "0", "Strict leak-free split"),
            ],
            content_w,
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    # ---------------- Section 3: Project Objective & Problem Statement ----------------
    story.extend(_section_heading(3, "Project Objective and Problem Statement", styles))
    story.append(
        Paragraph(
            "Exhaustive manual inspection and testing of every software module are costly. "
            "Software defect prediction uses historical static code metrics (size, McCabe complexity, "
            "and Halstead measures) to estimate whether a module is likely to contain one or more defects, "
            "helping quality-assurance teams prioritise limited review effort.",
            styles["body"],
        )
    )
    for b in [
        "Verify the provenance, schema, checksum, and data quality of the public NASA PROMISE JM1 dataset.",
        "Apply reproducible, leakage-safe preprocessing and group-aware train/test validation.",
        "Compare DummyClassifier, Logistic Regression, and Random Forest with imbalance handling.",
        "Quantify cleaning and splitting sensitivity across five documented variants.",
        "Interpret drivers using permutation importance and multicollinearity-aware coefficient analysis.",
        "Deliver an honest, transparent, application-ready analytics and risk-estimation interface.",
    ]:
        story.append(Paragraph(f"- {_safe(b)}", styles["bullet"]))

    # ---------------- Section 4: Dataset Overview ----------------
    story.extend(_section_heading(4, "Dataset Overview", styles))
    story.append(
        Paragraph(
            _safe(
                "JM1 originates from NASA's Metrics Data Program (C-language real-time predictive ground system) "
                "and is distributed via the PROMISE repository and OpenML (dataset ID 1053, file ID 53936). "
                "Raw and regenerable processed datasets are excluded from public Git tracking pending explicit "
                "SPDX redistribution licensing; data/raw/jm1.arff.md5 is tracked and src/data_loader.py downloads "
                "and verifies the file automatically on first run. Exact ARFF attribute names are listed below "
                "(note lowercase 'oc' in locCodeAndComment)."
            ),
            styles["body"],
        )
    )
    schema_rows = [[str(i + 1), col, FEATURE_DESCRIPTIONS[col]] for i, col in enumerate(FEATURE_COLS)]
    schema_rows.append(["22", "defects (target)", "Binary label: false -> 0 (non-defective), true -> 1 (defective)"])
    story.append(Paragraph("Table 1: Verified NASA PROMISE JM1 Schema (21 Numeric Predictors + 1 Target)", styles["table_title"]))
    story.append(_styled_table(["#", "Column Name", "Description"], schema_rows, [1.0 * cm, 4.4 * cm, content_w - 5.4 * cm], styles))
    story.append(PageBreak())

    # ---------------- Section 5: Data Cleaning and Preprocessing ----------------
    story.extend(_section_heading(5, "Data Cleaning and Preprocessing", styles))
    story.append(
        Paragraph(
            _safe(
                f"Direct file inspection revealed five concrete quality issues: (1) inverted metadata class counts "
                f"(actual raw: {raw_s['n_false']:,} false vs. {raw_s['n_true']:,} true), (2) {base_c['n_missing_rows_removed']} "
                f"rows containing '?' missing markers across 5 columns ({raw_s['n_missing_cells']} cells, 0.046%), "
                f"(3) {base_c['n_sentinel_removed']} dummy sentinel rows at indices 0 and 1, "
                f"(4) {base_c['n_halstead_all_zero_base']:,} raw rows ({pri['n_halstead_all_zero']:,} after exact dedup) "
                f"with all 16 Halstead/line-count columns equal to zero despite positive loc and McCabe metrics "
                f"(defect rate 31.10% vs. 21.44% in primary data), and (5) {audit['exact_duplicates_removed_from_base']:,} "
                f"exact duplicate rows plus {conf['n_conflicting_groups']} conflicting-label feature vectors."
            ),
            styles["body"],
        )
    )
    v_rows = []
    for k, label in [
        ("no_dedup", "No Dedup (Base Clean)"),
        ("primary", "Primary (Exact Dedup, Retain Conflicts)"),
        ("conflict_free", "Conflict-Free (Drop 88 Groups)"),
        ("primary_no_zero_halstead", "Primary (Drop Zero-Halstead)"),
    ]:
        v = audit["variants"][k]
        v_rows.append([
            label,
            f"{v['n_rows']:,}",
            f"{v['n_unique_feature_groups']:,}",
            f"{v['n_conflicting_feature_groups']} ({v['n_rows_in_conflicting_groups']})",
            f"{v['n_false']:,} ({v['pct_false']:.2f}%)",
            f"{v['n_true']:,} ({v['pct_true']:.2f}%)",
            f"{v['imbalance_ratio_false_to_true']:.2f}:1",
        ])
    story.append(Paragraph("Table 2: Cleaning Variants and Class Distribution (Raw ARFF: 10,885 Rows, 19.35% Defective)", styles["table_title"]))
    story.append(
        _styled_table(
            ["Variant", "Rows", "Groups", "Conflicts (Rows)", "Non-defective", "Defective", "Ratio"],
            v_rows,
            [5.0 * cm, 1.5 * cm, 1.5 * cm, 2.3 * cm, 2.75 * cm, 2.65 * cm, 1.3 * cm],
            styles,
            align_right_cols={1, 2, 6},
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "Pipeline note: Exact full-row deduplication collapses each conflicting-label group to exactly "
            "1 non-defective and 1 defective row (50%/50%), regardless of original frequency (for example, "
            "the largest group had 172 false and 1 true instance, or 0.58% defective). Feature-vector grouping "
            "with StratifiedGroupKFold guarantees zero identical feature vectors cross train/test boundaries. "
            "Preprocessing (log1p + StandardScaler for Logistic Regression) is encapsulated inside scikit-learn "
            "Pipelines and fit strictly on training folds.",
            styles["body"],
        )
    )
    cg_rows = [
        [f"G{i+1} (id={g['feature_group_id']})", str(g["count"]), str(g["n_false_raw"]), str(g["n_true_raw"]), f"{g['raw_pos_rate']*100:.2f}%", "50.00% (1/1)"]
        for i, g in enumerate(conf["top_5_largest_conflicting_groups"])
    ]
    story.append(Paragraph("Table 3: Top 5 Largest Conflicting-Label Groups (Original vs. Post-Deduplication Share)", styles["table_title"]))
    story.append(
        _styled_table(
            ["Group", "Raw Rows", "Raw False", "Raw True", "Raw Defect %", "After Exact Dedup"],
            cg_rows,
            [3.2 * cm, 2.0 * cm, 2.1 * cm, 2.0 * cm, 3.0 * cm, content_w - 12.3 * cm],
            styles,
            align_right_cols={1, 2, 3, 4},
        )
    )

    # ---------------- Section 6: Exploratory Data Analysis ----------------
    story.extend(_section_heading(6, "Exploratory Data Analysis", styles))
    story.append(
        Paragraph(
            "Static code metrics in JM1 are heavily right-skewed and zero-inflated (for example, Halstead effort "
            "'e' has skewness 41.848, median 3,424.18, and max 31,079,782.27; locCodeAndComment is 85.85% zeros; "
            "lOComment is 61.02% zeros). Figures 1-4 summarise class balance, extraction anomalies, and metric "
            "distributions across the cleaned primary dataset.",
            styles["body"],
        )
    )
    desc_df = bundle["eda_descriptive"]
    d_rows = [
        [r["feature"], f"{r['min']:g}", f"{r['median']:g}", f"{r['mean']:.2f}", f"{r['q99']:.1f}", f"{r['max']:g}", f"{r['skewness']:.2f}", f"{r['zero_pct']:.1f}%"]
        for _, r in desc_df.iterrows()
    ]
    story.append(Paragraph("Table 4: Primary Dataset Descriptive Statistics (n = 8,905)", styles["table_title"]))
    story.append(
        _styled_table(
            ["Feature", "Min", "Median", "Mean", "Q99", "Max", "Skew", "Zeros"],
            d_rows,
            [3.4 * cm, 1.3 * cm, 1.9 * cm, 2.3 * cm, 2.2 * cm, 2.6 * cm, 1.7 * cm, content_w - 15.4 * cm],
            styles,
            cell_style_key="td_small",
            align_right_cols={1, 2, 3, 4, 5, 6, 7},
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    story.append(_fit_figure(FIGURES_DIR / "01_class_distribution.png", "Figure 1: JM1 class distribution across raw and cleaned dataset variants.", styles, content_w, 7.8 * cm))
    story.append(_fit_figure(FIGURES_DIR / "02_data_quality_audit.png", "Figure 2: All-zero Halstead defect rate and top 5 conflicting-label duplicate groups.", styles, content_w, 7.2 * cm))
    story.append(_fit_figure(FIGURES_DIR / "03_feature_distributions.png", "Figure 3: log1p KDE distributions of six key metrics by defect class (note zero-Halstead spike).", styles, content_w, 8.6 * cm))
    story.append(_fit_figure(FIGURES_DIR / "04_metric_boxplots.png", "Figure 4: Defective vs. non-defective shifts across eight core metrics (log1p scale).", styles, content_w, 8.2 * cm))

    # ---------------- Section 7: Statistical Analysis ----------------
    story.extend(_section_heading(7, "Statistical Analysis", styles))
    story.append(
        Paragraph(
            _safe(
                "Because metrics are strongly skewed and non-normal, two-sided Mann-Whitney U tests with "
                "Benjamini-Hochberg FDR adjustment (alpha = 0.05) compared defective vs. non-defective modules, "
                "paired with rank-biserial correlation (r) as effect size. All 21/21 features reached FDR q < 0.05, "
                f"and {eda_s['n_high_corr_pairs_ge_095']} feature pairs reached |Pearson r| >= 0.95 or |Spearman rho| >= 0.95."
            ),
            styles["body"],
        )
    )
    story.append(
        _callout(
            "<b>Statistical Significance vs. Practical Importance:</b> With n = 8,905, even weak shifts produce "
            "tiny p-values (q from 10^-24 to 10^-138). Significance alone does not imply strong predictive utility. "
            "For example, locCodeAndComment (q = 1.68e-32, r = +0.1055) has a Random Forest permutation AUC drop "
            "of only 0.00147, and t (q = 4.14e-37, r = +0.1866) has -0.00149 due to exact redundancy with e.",
            styles,
            content_w,
            bg=WARN_BG,
            border=WARN_TEXT,
        )
    )
    mw_rows = [
        [r["feature"], f"{r['median_non_defective']:g}", f"{r['median_defective']:g}", f"{r['rank_biserial_r']:+.4f}", f"{r['fdr_q_value']:.2e}"]
        for _, r in bundle["eda_mann_whitney"].head(12).iterrows()
    ]
    story.append(Paragraph("Table 5: Top 12 Features by |Rank-Biserial r| (Mann-Whitney U, Benjamini-Hochberg FDR)", styles["table_title"]))
    story.append(
        _styled_table(
            ["Feature", "Median (Non-def.)", "Median (Def.)", "Rank-Biserial r", "FDR q-value"],
            mw_rows,
            [4.2 * cm, 3.2 * cm, 3.0 * cm, 3.4 * cm, content_w - 13.8 * cm],
            styles,
            align_right_cols={1, 2, 3, 4},
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(_fit_figure(FIGURES_DIR / "05_correlation_heatmap.png", "Figure 5: Spearman correlation matrix across all 21 JM1 software metrics.", styles, content_w * 0.92, 9.6 * cm))
    story.append(_fit_figure(FIGURES_DIR / "06_univariate_effect_sizes.png", "Figure 6: Univariate Mann-Whitney rank-biserial effect sizes vs. defects.", styles, content_w * 0.92, 8.2 * cm))

    # ---------------- Section 8: Model Descriptions & Methodology ----------------
    story.extend(_section_heading(8, "Model Descriptions and Methodology", styles))
    for bullet in [
        "DummyClassifier (strategy='most_frequent'): Always predicts non-defective; exposes why raw accuracy is deceptive on imbalanced defect data.",
        "Logistic Regression: Pipeline of FunctionTransformer(np.log1p) -> StandardScaler() -> L2-regularized LogisticRegression(max_iter=2000, random_state=42). Tuned alpha over {0.1, 1.0, 10.0, 100.0}; best alpha = 1.0 (CV ROC-AUC 0.7027).",
        "Random Forest Classifier: Ensemble of decision trees without scaling. Compared unweighted vs. balanced defaults (300 trees, max_depth=12, min_samples_leaf=5) and tuned balanced (GridSearchCV with 300 trees over max_depth in {8, 12, 20, None}, min_samples_leaf in {2, 5, 10} -> max_depth=8, min_samples_leaf=10, CV AUC 0.7055; refit with 400 trees -> 0.7054).",
        "Imbalance & Threshold Handling: Compared unadjusted vs. class_weight='balanced', plus F1-maximizing threshold selection strictly from training out-of-fold (OOF) probabilities (never from the holdout test set).",
    ]:
        story.append(Paragraph(f"- {_safe(bullet)}", styles["bullet"]))

    # ---------------- Section 9: Cross-Validation & Holdout Evaluation ----------------
    story.extend(_section_heading(9, "Cross-Validation and Holdout Evaluation", styles))
    story.append(
        Paragraph(
            _safe(
                f"The primary dataset ({pri['n_rows']:,} rows, {pri['n_unique_feature_groups']:,} groups) was split "
                f"using StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), holding out fold 0 "
                f"({si['n_test']:,} rows, {si['test_positive_count']} defective / {si['test_positive_pct']:.2f}%) "
                f"and training on {si['n_train']:,} rows ({si['train_positive_count']} defective / {si['train_positive_pct']:.2f}%). "
                f"Overlapping feature-vector groups between train and test: {si['overlapping_groups']}. "
                "Metrics reported: Precision, Recall, F1-score, ROC-AUC, PR-AUC (Average Precision), "
                "False Alarm Rate (PF), Confusion Matrix, and Accuracy (contextualized against the dummy baseline)."
            ),
            styles["body"],
        )
    )

    # ---------------- Section 10: Model Comparison Tables ----------------
    story.extend(_section_heading(10, "Model Comparison Tables", styles))
    cv_rows = [
        [
            r["model"],
            f"{r['accuracy_mean']:.4f} +/- {r['accuracy_std']:.4f}",
            f"{r['precision_mean']:.4f}",
            f"{r['recall_mean']:.4f}",
            f"{r['f1_mean']:.4f}",
            f"{r['roc_auc_mean']:.4f} +/- {r['roc_auc_std']:.4f}",
            f"{r['pr_auc_mean']:.4f}",
            f"{r['false_alarm_rate_pf_mean']:.4f}",
        ]
        for _, r in bundle["cv_results"].iterrows()
    ]
    story.append(Paragraph("Table 6: 5-Fold Group-Aware Cross-Validation Results (Training Set, n = 7,123)", styles["table_title"]))
    story.append(
        _styled_table(
            ["Model", "Accuracy", "Prec.", "Recall", "F1", "ROC-AUC", "PR-AUC", "PF"],
            cv_rows,
            [4.8 * cm, 2.75 * cm, 1.45 * cm, 1.45 * cm, 1.35 * cm, 2.75 * cm, 1.45 * cm, content_w - 16.0 * cm],
            styles,
            cell_style_key="td_small",
            align_right_cols={1, 2, 3, 4, 5, 6, 7},
        )
    )
    ho_rows = [
        [
            r["model"],
            f"{r['threshold']:.2f} ({'def' if r['threshold_mode']=='default_0.50' else 'oof'})",
            f"{r['accuracy']:.4f}",
            f"{r['precision']:.4f}",
            f"{r['recall']:.4f}",
            f"{r['f1']:.4f}",
            f"{r['roc_auc']:.4f}",
            f"{r['pr_auc']:.4f}",
            f"{int(r['tn'])}/{int(r['fp'])}/{int(r['fn'])}/{int(r['tp'])}",
        ]
        for _, r in bundle["holdout_results"].iterrows()
    ]
    story.append(Paragraph("Table 7: Untouched Group-Aware Holdout Test Results (n = 1,782, 401 Defective)", styles["table_title"]))
    story.append(
        _styled_table(
            ["Model", "Threshold", "Acc.", "Prec.", "Recall", "F1", "ROC-AUC", "PR-AUC", "TN/FP/FN/TP"],
            ho_rows,
            [4.3 * cm, 2.0 * cm, 1.25 * cm, 1.25 * cm, 1.25 * cm, 1.2 * cm, 1.55 * cm, 1.5 * cm, content_w - 14.3 * cm],
            styles,
            cell_style_key="td_small",
            align_right_cols={2, 3, 4, 5, 6, 7, 8},
        )
    )
    story.append(Spacer(1, 0.15 * cm))
    story.append(
        Paragraph(
            f"Note on served models: The live Streamlit app serves the two persisted pipelines "
            f"(rf_tuned_balanced.joblib and lr_balanced.joblib). Random Forest (Unweighted) @ 0.25 "
            f"achieved the best overall holdout F1 (0.4598) in benchmark evaluation.",
            styles["caption"],
        )
    )

    # ---------------- Section 11: ROC & PR Curves ----------------
    story.extend(_section_heading(11, "ROC and Precision-Recall Curves", styles))
    story.append(_fit_figure(FIGURES_DIR / "07_roc_curves.png", "Figure 7: Holdout ROC curves on the untouched group-aware test split.", styles, content_w * 0.88, 8.6 * cm))
    story.append(_fit_figure(FIGURES_DIR / "08_pr_curves.png", "Figure 8: Holdout Precision-Recall curves vs. the 0.2250 no-skill baseline.", styles, content_w * 0.88, 8.6 * cm))

    # ---------------- Section 12: Confusion Matrices ----------------
    story.extend(_section_heading(12, "Confusion Matrices and Threshold Trade-off", styles))
    story.append(_fit_figure(FIGURES_DIR / "09_confusion_matrices.png", "Figure 9: Holdout confusion matrices comparing unweighted RF (0.50), balanced LR (0.50), and OOF-tuned RF (0.25).", styles, content_w, 7.2 * cm))
    story.append(_fit_figure(FIGURES_DIR / "10_threshold_tradeoff_rf.png", "Figure 10: Precision, Recall, and F1 vs. decision threshold on training OOF predictions (RF Unweighted).", styles, content_w * 0.9, 8.0 * cm))

    # ---------------- Section 13: Feature Importance & Interpretation ----------------
    story.extend(_section_heading(13, "Feature Importance and Model Interpretation", styles))
    rf_rows = [
        [r["feature"], f"{r['perm_auc_mean']:.5f} +/- {r['perm_auc_std']:.5f}", f"{r['gini_importance']:.5f}"]
        for _, r in bundle["rf_importance"].head(10).iterrows()
    ]
    story.append(Paragraph("Table 8: Random Forest (Tuned, Balanced) Top 10 Features by Holdout Permutation Importance", styles["table_title"]))
    story.append(
        _styled_table(
            ["Feature", "Holdout Permutation AUC Drop", "Training Gini Impurity"],
            rf_rows,
            [5.0 * cm, 6.2 * cm, content_w - 11.2 * cm],
            styles,
            align_right_cols={1, 2},
        )
    )
    story.append(_fit_figure(FIGURES_DIR / "13_rf_feature_importance.png", "Figure 11: Random Forest holdout permutation importance vs. training Gini impurity.", styles, content_w, 8.2 * cm))

    lr_rows = [
        [r["feature"], f"{r['std_coef']:+.4f}", f"{r['odds_ratio_per_1sd']:.4f}"]
        for _, r in bundle["lr_coefficients"].head(10).iterrows()
    ]
    story.append(Paragraph("Table 9: Logistic Regression (Balanced, 19 Non-Redundant Features) Top 10 Standardized Coefficients", styles["table_title"]))
    story.append(
        _styled_table(
            ["Feature", "Standardized Coefficient", "Odds Ratio (per +1 SD)"],
            lr_rows,
            [5.0 * cm, 6.0 * cm, content_w - 11.0 * cm],
            styles,
            align_right_cols={1, 2},
        )
    )
    story.append(_fit_figure(FIGURES_DIR / "12_lr_coefficients.png", "Figure 12: Standardized Logistic Regression coefficients (exact redundant t and b removed).", styles, content_w * 0.9, 8.2 * cm))

    # ---------------- Section 14: Sensitivity & Ablation Analysis ----------------
    story.extend(_section_heading(14, "Sensitivity and Ablation Analysis", styles))
    sens_rows = [
        [
            r["variant_key"],
            f"{int(r['n_rows']):,}",
            "Yes" if bool(r["use_group_cv"]) else "No",
            r["model"].replace(" (Balanced)", ""),
            f"{r['roc_auc_mean']:.4f} +/- {r['roc_auc_std']:.4f}",
            f"{r['pr_auc_mean']:.4f} +/- {r['pr_auc_std']:.4f}",
        ]
        for _, r in bundle["sensitivity"].iterrows()
    ]
    story.append(Paragraph("Table 10: 5-Fold CV Sensitivity Across Cleaning and Splitting Strategies (Full Variants)", styles["table_title"]))
    story.append(
        _styled_table(
            ["Variant", "Rows", "Group CV", "Model", "ROC-AUC (Mean+/-SD)", "PR-AUC (Mean+/-SD)"],
            sens_rows,
            [2.8 * cm, 1.6 * cm, 1.8 * cm, 3.3 * cm, 4.0 * cm, content_w - 13.5 * cm],
            styles,
            cell_style_key="td_small",
            align_right_cols={1, 4, 5},
        )
    )
    story.append(_fit_figure(FIGURES_DIR / "11_sensitivity_comparison.png", "Figure 13: Sensitivity comparison of ROC-AUC and PR-AUC across 5 strategies.", styles, content_w, 7.2 * cm))
    ab_rows = [
        [r["ablation"], f"{r['recall_mean']:.4f}", f"{r['f1_mean']:.4f}", f"{r['roc_auc_mean']:.4f} +/- {r['roc_auc_std']:.4f}", f"{r['pr_auc_mean']:.4f}"]
        for _, r in bundle["feature_ablations"].iterrows()
    ]
    story.append(Paragraph("Table 11: Primary-Dataset Feature Ablations (5-Fold Group-Aware CV)", styles["table_title"]))
    story.append(
        _styled_table(
            ["Ablation", "Recall", "F1", "ROC-AUC (Mean+/-SD)", "PR-AUC"],
            ab_rows,
            [6.4 * cm, 1.9 * cm, 1.9 * cm, 4.2 * cm, content_w - 14.4 * cm],
            styles,
            cell_style_key="td_small",
            align_right_cols={1, 2, 3, 4},
        )
    )

    # ---------------- Section 15: Key Findings & Observations ----------------
    story.extend(_section_heading(15, "Key Findings and Observations", styles))
    for item in [
        "Accuracy is deceptive under imbalance: unweighted LR (0.7817) and RF (0.7811) beat the majority-class dummy (0.7750) by less than 0.7 percentage points while missing 85%-88% of defective modules.",
        "Imbalance handling substantially improves utility: class_weight='balanced' or training-OOF threshold tuning lifts recall to 52%-58% and roughly doubles F1-score (0.20-0.23 -> 0.43-0.46), at the cost of higher false alarms (PF 0.24-0.32).",
        "Linear and ensemble models reach a similar ceiling (CV AUC 0.7027 vs. 0.7054; holdout AUC 0.6831 vs. 0.6975), confirming that feature/label signal limits performance more than model complexity.",
        "Sensitivity experiments show keeping duplicate multiplicity inflates ROC-AUC (+0.027 to +0.030), removing conflicting labels raises ROC-AUC by +0.015, and ungrouped CV after exact deduplication produced no inflation because only conflicting pairs remained shared.",
        "Module size (loc, +0.03344) and blank lines (lOBlank, +0.02373) dominate Random Forest holdout permutation importance; raw Gini scores over-credit correlated Halstead features, and multicollinearity flips conditional LR coefficient signs.",
    ]:
        story.append(Paragraph(f"- {_safe(item)}", styles["bullet"]))

    # ---------------- Section 16: Limitations & Technical Caveats ----------------
    story.extend(_section_heading(16, "Limitations and Technical Caveats", styles))
    for item in [
        "Moderate predictive performance: holdout ROC-AUC (~0.683-0.698) and PR-AUC (~0.406-0.425) support review prioritization only; models are not production-ready automated bug detectors.",
        "Single legacy C codebase: JM1 captures one NASA real-time ground system written in C and may not generalize to modern object-oriented, web, or distributed systems.",
        "Missing process metrics: commit churn, developer experience, review history, and test coverage are unavailable.",
        "Conflicting-label ambiguity: 88 identical feature vectors carry both labels; exact deduplication collapses each to a 1:1 pair.",
        "All-zero Halstead block: 971 deduplicated rows (1,332 raw) have all 16 Halstead/line columns equal to zero despite positive loc and McCabe metrics.",
        "Severe multicollinearity: 31 feature pairs meet |r| or |rho| >= 0.95.",
        "Minor non-nested CV reuse: inside the training set, tuned hyperparameters were evaluated on the same 5-fold CV splits used by GridSearchCV (zero holdout test leakage).",
        "Redistribution posture: raw/processed CSVs and .joblib binaries are excluded from Git; fresh clones re-download jm1.arff automatically with MD5 verification.",
    ]:
        story.append(Paragraph(f"- {_safe(item)}", styles["bullet"]))

    # ---------------- Section 17: Conclusion & Future Scope ----------------
    story.extend(_section_heading(17, "Conclusion and Future Scope", styles))
    story.append(
        Paragraph(
            "This project delivered an audited, reproducible, leakage-safe machine learning pipeline and "
            "an interactive Software Quality Analytics & Defect Prediction Platform on NASA PROMISE JM1. "
            "By inspecting raw files rather than relying on published summaries, the study documented "
            "critical data-quality anomalies and quantified their exact impact on evaluation. "
            "Future work includes cross-project validation (e.g., KC1, CM1, PC1), integrating commit/churn "
            "process metrics, effort-aware evaluation (Popt), probability calibration, and lightweight CLI scoring.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("Primary References", styles["h2"]))
    for ref in [
        "Sayyad Shirabad, J., & Menzies, T. J. (2005). The PROMISE Repository of Software Engineering Databases. University of Ottawa.",
        "Menzies, T., DiStefano, J., Orrego, A., & Chapman, R. (2004). Assessing Predictors of Software Defects. Workshop on Predictive Software Models.",
        "Shepperd, M., Song, Q., Sun, Z., & Mair, C. (2013). Data Quality: Some Comments on the NASA Software Defect Datasets. IEEE TSE, 39(9), 1208-1215.",
        "McCabe, T. J. (1976). A Complexity Measure. IEEE TSE, SE-2(4), 308-320. | Halstead, M. H. (1977). Elements of Software Science. Elsevier.",
    ]:
        story.append(Paragraph(f"- {_safe(ref)}", styles["bullet"]))

    def _canvas_factory(*args, **kwargs):
        return NumberedCanvas(
            *args,
            report_label="Software Quality Analytics & Defect Prediction - Full Analysis Report",
            skip_first_page=True,
            **kwargs,
        )

    doc.build(story, canvasmaker=_canvas_factory)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 2) Batch Prediction Report (PDF)
# ---------------------------------------------------------------------------
def _make_batch_charts_drawing(
    n_clean: int,
    n_defective: int,
    probs: np.ndarray,
    threshold: float,
    total_width: float,
) -> Drawing:
    """Create crisp vector side-by-side charts: Prediction Counts + Probability Histogram."""
    h = 3.55 * cm
    d = Drawing(total_width, h)

    # Left chart: Prediction counts
    left_w = total_width * 0.36
    c1 = VerticalBarChart()
    c1.x = 1.0 * cm
    c1.y = 0.75 * cm
    c1.height = h - 1.55 * cm
    c1.width = left_w - 1.3 * cm
    c1.data = [[n_clean, n_defective]]
    c1.valueAxis.valueMin = 0
    c1.valueAxis.valueMax = max(n_clean, n_defective, 1) * 1.25
    c1.valueAxis.labels.fontName = "Helvetica"
    c1.valueAxis.labels.fontSize = 6.8
    c1.valueAxis.strokeColor = BORDER_TEAL
    c1.categoryAxis.categoryNames = ["Non-defective", "Defective"]
    c1.categoryAxis.labels.fontName = "Helvetica"
    c1.categoryAxis.labels.fontSize = 7.0
    c1.categoryAxis.strokeColor = BORDER_TEAL
    c1.bars[0].fillColor = ACCENT_TEAL
    c1.bars[(0, 1)].fillColor = CORAL
    c1.bars.strokeWidth = 0
    d.add(String(left_w * 0.52, h - 0.42 * cm, "Prediction Counts", fontName="Helvetica-Bold", fontSize=8.5, fillColor=DEEP_TEAL, textAnchor="middle"))
    d.add(c1)

    # Right chart: 5-bin Probability distribution
    right_x = total_width * 0.43
    right_w = total_width * 0.55
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    counts = [int(((probs >= edges[i]) & (probs < edges[i + 1])).sum()) for i in range(5)] if len(probs) else [0] * 5
    c2 = VerticalBarChart()
    c2.x = right_x + 0.75 * cm
    c2.y = 0.75 * cm
    c2.height = h - 1.55 * cm
    c2.width = right_w - 1.0 * cm
    c2.data = [counts]
    c2.valueAxis.valueMin = 0
    c2.valueAxis.valueMax = max(counts + [1]) * 1.25
    c2.valueAxis.labels.fontName = "Helvetica"
    c2.valueAxis.labels.fontSize = 6.8
    c2.valueAxis.strokeColor = BORDER_TEAL
    c2.categoryAxis.categoryNames = ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
    c2.categoryAxis.labels.fontName = "Helvetica"
    c2.categoryAxis.labels.fontSize = 6.6
    c2.categoryAxis.strokeColor = BORDER_TEAL
    c2.bars[0].fillColor = DEEP_TEAL
    c2.bars.strokeWidth = 0
    d.add(
        String(
            right_x + right_w * 0.52,
            h - 0.42 * cm,
            f"Probability Distribution (threshold = {threshold:.2f})",
            fontName="Helvetica-Bold",
            fontSize=8.5,
            fillColor=DEEP_TEAL,
            textAnchor="middle",
        )
    )
    d.add(c2)
    return d


def generate_batch_prediction_pdf(
    outcome: dict[str, Any],
    filename: str,
    model_spec: ModelSpec,
    threshold: float,
    id_column: str | None = None,
    generated_at: datetime | None = None,
) -> bytes:
    """Build a multi-page Batch Prediction PDF strictly from the current batch results.

    - Includes ALL valid predictions and ALL invalid-row explanations by default
      (never silently truncates records).
    - Never includes predictions for invalid rows.
    - Repeats table headers across pages.
    """
    if not isinstance(outcome, dict):
        raise ValueError("Batch outcome dictionary is required.")

    ts = _format_timestamp(generated_at)
    buf = io.BytesIO()
    page_w, _ = A4
    margin_x = 1.6 * cm
    content_w = page_w - 2 * margin_x

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=1.55 * cm,
        bottomMargin=1.45 * cm,
        title=f"Batch Defect Prediction Report - {filename}",
        author="Software Quality Analytics & Defect Prediction Platform",
    )

    styles = _build_styles()
    story: list[Any] = []

    # Header banner
    banner = Table(
        [
            [Paragraph("BATCH DEFECT PREDICTION REPORT", styles["cover_eyebrow"])],
            [Paragraph(_safe(f"File: {filename}"), ParagraphStyle("bt", parent=styles["cover_title"], fontSize=16.5, leading=21))],
            [
                Paragraph(
                    _safe(f"Model: {model_spec.display_name}  |  Threshold: {threshold:.2f}  |  Generated: {ts}"),
                    ParagraphStyle("bs", parent=styles["cover_sub"], fontSize=9.2, leading=12.5),
                )
            ],
        ],
        colWidths=[content_w],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), DEEP_TEAL),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                ("TOPPADDING", (0, 0), (0, 0), 10),
                ("BOTTOMPADDING", (0, 0), (0, 0), 2),
                ("TOPPADDING", (0, 1), (0, 1), 1),
                ("BOTTOMPADDING", (0, 1), (0, 1), 3),
                ("TOPPADDING", (0, 2), (0, 2), 1),
                ("BOTTOMPADDING", (0, 2), (0, 2), 10),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 0.28 * cm))

    total_rows = int(outcome.get("total_rows", 0))
    valid_rows = int(outcome.get("valid_rows", 0))
    invalid_rows = int(outcome.get("invalid_rows", 0))
    n_def = int(outcome.get("predicted_defective", 0))
    n_clean = int(outcome.get("predicted_non_defective", 0))
    zh_count = int(outcome.get("halstead_zero_count", 0))
    mean_prob = outcome.get("mean_probability")
    def_rate = float(outcome.get("defective_rate_pct", 0.0))

    story.append(
        _kpi_strip(
            [
                ("Total Submitted", f"{total_rows:,}", "CSV data rows"),
                ("Valid Scored", f"{valid_rows:,}", "Strict 21-col check"),
                ("Invalid Rows", f"{invalid_rows:,}", "Excluded from scoring"),
                ("Defective Pred.", f"{n_def:,}", f"{def_rate:.1f}% of valid"),
                ("Non-defective", f"{n_clean:,}", f"Mean P={mean_prob:.3f}" if mean_prob is not None else "Mean P=N/A"),
            ],
            content_w,
        )
    )
    story.append(Spacer(1, 0.22 * cm))

    # Disclosure box
    meta_rows = [
        ["Uploaded File", filename],
        ["Generated On", ts],
        ["Selected Model", model_spec.display_name],
        ["Decision Threshold", f"{threshold:.2f} (Defective if P(defect) >= {threshold:.2f})"],
        ["Preprocessing", model_spec.preprocessing_note],
        ["Identifier Column", id_column if id_column else "(None selected)"],
    ]
    story.append(_styled_table(["Run Detail", "Value"], meta_rows, [4.6 * cm, content_w - 4.6 * cm], styles))
    story.append(Spacer(1, 0.18 * cm))

    # Warnings & schema notes
    schema = outcome.get("schema", {})
    warnings_list: list[str] = []
    if not outcome.get("ok", True):
        warnings_list.append(f"Batch failed schema/content validation: {outcome.get('error', 'Unknown error')}")
    if schema.get("extra_columns"):
        warnings_list.append(
            f"Unexpected extra columns detected and NOT passed to the model: {', '.join(schema['extra_columns'])}."
        )
    if schema.get("has_target_column"):
        warnings_list.append("Uploaded column 'defects' was ignored during inference to avoid target leakage.")
    if zh_count > 0:
        warnings_list.append(
            f"{zh_count:,} valid row(s) had all 16 Halstead/line-count metrics equal to 0 "
            "(flagged 'Yes' below; JM1 exhibits a 31.10% defect rate on such probable extractor-failure rows)."
        )
    if warnings_list:
        story.append(Paragraph("Validation Notes &amp; Warnings", styles["h2"]))
        warn_html = "<br/>".join(f"- {_safe(w)}" for w in warnings_list)
        story.append(_callout(warn_html, styles, content_w, bg=WARN_BG, border=WARN_TEXT))
        story.append(Spacer(1, 0.15 * cm))

    # Charts (only if valid scored rows exist)
    results_df: pd.DataFrame = outcome.get("results_df", pd.DataFrame())
    invalid_df: pd.DataFrame = outcome.get("invalid_df", pd.DataFrame())

    if not results_df.empty:
        story.append(Paragraph("Prediction Distribution", styles["h2"]))
        chart_drawing = _make_batch_charts_drawing(
            n_clean,
            n_def,
            results_df["defect_probability"].to_numpy(dtype=float),
            threshold,
            content_w,
        )
        story.append(KeepTogether([chart_drawing, Spacer(1, 0.15 * cm)]))

        # Valid predictions table (ALL rows included, sorted descending by risk probability)
        story.append(Paragraph(f"Valid-Row Predictions - All {len(results_df):,} Records (Sorted by Probability)", styles["h1"]))
        story.append(HRFlowable(width="100%", thickness=0.8, color=PALE_TEAL, spaceAfter=4))
        shown_res = results_df.sort_values("defect_probability", ascending=False).reset_index(drop=True)

        has_id = id_column is not None and id_column in shown_res.columns
        if has_id:
            headers = ["CSV Row", str(id_column), "Prediction", "Prob.", "Zero Hal.", "loc", "v(g)", "branchCount"]
            widths = [1.4 * cm, 3.6 * cm, 2.5 * cm, 1.55 * cm, 1.75 * cm, 1.8 * cm, 1.8 * cm, content_w - 14.4 * cm]
            right_cols = {0, 3, 5, 6, 7}
        else:
            headers = ["CSV Row", "Prediction", "Prob.", "Zero Hal.", "loc", "v(g)", "branchCount"]
            widths = [1.7 * cm, 3.0 * cm, 2.0 * cm, 2.1 * cm, 2.5 * cm, 2.5 * cm, content_w - 13.8 * cm]
            right_cols = {0, 2, 4, 5, 6}

        rows_data: list[list[Any]] = []
        for _, r in shown_res.iterrows():
            entry: list[Any] = [int(r["csv_row"])]
            if has_id:
                entry.append(str(r[id_column])[:32])
            entry.extend([
                str(r["predicted_label"]),
                f"{float(r['defect_probability']):.4f}",
                "Yes" if bool(r["halstead_all_zero"]) else "No",
                f"{float(r['loc']):g}",
                f"{float(r['v(g)']):g}",
                f"{float(r['branchCount']):g}",
            ])
            rows_data.append(entry)

        story.append(
            _styled_table(headers, rows_data, widths, styles, cell_style_key="td_small", align_right_cols=right_cols)
        )
    else:
        story.append(Paragraph("Valid-Row Predictions", styles["h1"]))
        story.append(
            _callout(
                "No valid rows were available for prediction. Invalid rows are never scored.",
                styles,
                content_w,
                bg=CORAL_BG,
                border=CORAL,
            )
        )

    # Invalid rows table (ALL invalid rows included, never scored!)
    story.append(Spacer(1, 0.22 * cm))
    story.append(Paragraph(f"Invalid-Row Validation Errors - All {len(invalid_df):,} Excluded Records", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=PALE_TEAL, spaceAfter=4))
    if not invalid_df.empty:
        shown_inv = invalid_df
        has_inv_id = id_column is not None and id_column in shown_inv.columns
        if has_inv_id:
            ih = ["CSV Row", str(id_column), "Errors", "Validation Error Details"]
            iw = [1.5 * cm, 3.0 * cm, 1.3 * cm, content_w - 5.8 * cm]
            i_right = {0, 2}
        else:
            ih = ["CSV Row", "Errors", "Validation Error Details"]
            iw = [1.6 * cm, 1.5 * cm, content_w - 3.1 * cm]
            i_right = {0, 1}
        i_rows: list[list[Any]] = []
        for _, r in shown_inv.iterrows():
            entry = [int(r["csv_row"])]
            if has_inv_id:
                entry.append(str(r[id_column])[:32])
            entry.extend([int(r["error_count"]), str(r["validation_errors"])])
            i_rows.append(entry)
        story.append(
            _styled_table(ih, i_rows, iw, styles, cell_style_key="td_small", align_right_cols=i_right)
        )
    else:
        story.append(
            Paragraph("All submitted rows passed strict 21-feature numeric validation (0 invalid rows).", styles["body_left"])
        )

    story.append(Spacer(1, 0.22 * cm))
    story.append(
        _callout(
            f"<b>Disclosure &amp; Disclaimer:</b> Predictions were generated exclusively using "
            f"<b>{_safe(model_spec.display_name)}</b> at decision threshold <b>{threshold:.2f}</b> "
            f"with the exact training feature schema and preprocessing. Estimates reflect historical NASA JM1 "
            f"static code metrics (moderate holdout ROC-AUC ~0.683-0.685) and are <b>not</b> bug guarantees.",
            styles,
            content_w,
            bg=SOFT_BG,
            border=DEEP_TEAL,
        )
    )

    def _canvas_factory(*args, **kwargs):
        return NumberedCanvas(
            *args,
            report_label=f"Batch Prediction Report - {filename[:42]}",
            skip_first_page=False,
            **kwargs,
        )

    doc.build(story, canvasmaker=_canvas_factory)
    return buf.getvalue()
