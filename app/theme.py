"""Design system tokens, responsive CSS, and light-always Altair chart theming."""

from __future__ import annotations

from typing import Any

LIGHT_THEME: dict[str, str] = {
    "mode": "light",
    "bg": "#F3F8F7",
    "surface": "#FFFFFF",
    "surface_alt": "#D9EFEC",
    "sidebar_bg": "#FFFFFF",
    "border": "#CFE3E0",
    "border_strong": "#9AC4BE",
    "primary": "#005961",
    "primary_hover": "#00444A",
    "accent": "#168C89",
    "accent_soft": "#E5F4F2",
    "text": "#243B3D",
    "text_muted": "#526D70",
    "text_on_primary": "#FFFFFF",
    "grid": "#D8E8E6",
    "defective": "#C94A4A",
    "defective_bg": "#FDF2F2",
    "defective_border": "#F2C6C6",
    "defective_text": "#991B1B",
    "clean": "#168C89",
    "clean_bg": "#ECF7F5",
    "clean_border": "#B8DFDA",
    "clean_text": "#005961",
    "warn": "#B7791F",
    "warn_bg": "#FEFAEE",
    "warn_border": "#ECD8A6",
    "warn_text": "#7C5210",
    "shadow": "0 2px 10px rgba(0, 89, 97, 0.06)",
    "shadow_hover": "0 6px 18px rgba(0, 89, 97, 0.11)",
}

DARK_THEME: dict[str, str] = {
    "mode": "dark",
    "bg": "#0C181A",
    "surface": "#132629",
    "surface_alt": "#1A3539",
    "sidebar_bg": "#102023",
    "border": "#244348",
    "border_strong": "#326066",
    "primary": "#0E8A86",
    "primary_hover": "#13A39E",
    "accent": "#168C89",
    "accent_soft": "#173438",
    "text": "#E7F2F1",
    "text_muted": "#9AB7B6",
    "text_on_primary": "#FFFFFF",
    "grid": "#203B3F",
    "defective": "#E86F6F",
    "defective_bg": "#2B181A",
    "defective_border": "#683337",
    "defective_text": "#FFB3B3",
    "clean": "#26B2AE",
    "clean_bg": "#112D2E",
    "clean_border": "#246161",
    "clean_text": "#8FE3DF",
    "warn": "#E0A94B",
    "warn_bg": "#2A2213",
    "warn_border": "#665023",
    "warn_text": "#F7D996",
    "shadow": "0 2px 12px rgba(0, 0, 0, 0.28)",
    "shadow_hover": "0 6px 20px rgba(0, 0, 0, 0.40)",
}


def get_theme_tokens(mode: str) -> dict[str, str]:
    """Return design tokens for 'light' or 'dark' mode."""
    normalized = (mode or "light").strip().lower()
    if normalized == "dark":
        return DARK_THEME
    if normalized == "light":
        return LIGHT_THEME
    raise ValueError(f"Unsupported theme mode '{mode}'. Use 'light' or 'dark'.")


def build_css(mode: str = "light") -> str:
    """Build cohesive responsive CSS implementing the teal visual identity.

    - Main layout spacing stays comfortable.
    - Sidebar spacing is compact without crowding.
    - Sidebar navigation uses native text-only buttons (no radio circles, no emojis).
    - Sidebar collapse/expand chevron buttons have clear contrast & 36x36px hit area.
    - Charts always render inside crisp light surfaces even in dark mode.
    """
    t = get_theme_tokens(mode)
    header_bg = "#005961" if t["mode"] == "light" else "#102B2F"
    header_border = "#00464D" if t["mode"] == "light" else "#244D52"
    header_sub = "#D9EFEC" if t["mode"] == "light" else "#B4D6D4"
    active_nav_bg = "#D9EFEC" if t["mode"] == "light" else "#1A3C40"
    active_nav_text = "#005961" if t["mode"] == "light" else "#7DE0DC"
    active_nav_bar = "#005961" if t["mode"] == "light" else "#26B2AE"
    brand_mark_bg = "#005961" if t["mode"] == "light" else "#168C89"
    collapse_bg = "#E5F4F2" if t["mode"] == "light" else "#1A3539"
    collapse_fg = "#005961" if t["mode"] == "light" else "#E7F2F1"

    return f"""
<style>
    /* ---------- Base App Surface ---------- */
    .stApp {{
        background-color: {t["bg"]};
        color: {t["text"]};
        transition: background-color 0.22s ease, color 0.22s ease;
    }}
    header[data-testid="stHeader"] {{
        background-color: {t["bg"]};
    }}
    [data-testid="stMain"] .block-container {{
        padding-top: 4.35rem;
        padding-bottom: 2.6rem;
        max-width: 1320px;
    }}
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {{
        color: {t["text"]};
    }}
    .stApp div[data-testid="stMarkdownContainer"] p,
    .stApp div[data-testid="stMarkdownContainer"] li,
    .stApp label[data-testid="stWidgetLabel"] p {{
        color: {t["text"]};
    }}
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    .stCaption {{
        color: {t["text_muted"]} !important;
    }}
    .stApp code {{
        background-color: {t["surface_alt"]} !important;
        color: {t["primary"] if t["mode"] == "light" else "#8FE3DF"} !important;
        border-radius: 4px;
        padding: 0.08rem 0.32rem;
    }}

    /* ---------- Sidebar Collapse / Expand Chevron Visibility ---------- */
    button[data-testid="stSidebarCollapseButton"],
    button[data-testid="stExpandSidebarButton"],
    div[data-testid="stSidebarCollapseButton"],
    div[data-testid="stSidebarCollapseButton"] > button,
    div[data-testid="collapsedControl"],
    div[data-testid="collapsedControl"] > button {{
        visibility: visible !important;
        opacity: 1 !important;
    }}
    button[data-testid="stSidebarCollapseButton"],
    button[data-testid="stExpandSidebarButton"],
    div[data-testid="stSidebarCollapseButton"] > button,
    div[data-testid="collapsedControl"] > button {{
        background-color: {collapse_bg} !important;
        border: 1px solid {t["border_strong"]} !important;
        border-radius: 8px !important;
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        min-height: 36px !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        color: {collapse_fg} !important;
        box-shadow: 0 1px 3px rgba(0, 89, 97, 0.14) !important;
        transition: background-color 0.16s ease, border-color 0.16s ease, transform 0.14s ease !important;
    }}
    button[data-testid="stSidebarCollapseButton"] *,
    button[data-testid="stExpandSidebarButton"] *,
    div[data-testid="stSidebarCollapseButton"] > button *,
    div[data-testid="collapsedControl"] > button * {{
        color: {collapse_fg} !important;
        fill: {collapse_fg} !important;
        stroke: {collapse_fg} !important;
        opacity: 1 !important;
    }}
    button[data-testid="stSidebarCollapseButton"]:hover,
    button[data-testid="stExpandSidebarButton"]:hover,
    div[data-testid="stSidebarCollapseButton"] > button:hover,
    div[data-testid="collapsedControl"] > button:hover {{
        background-color: {active_nav_bg} !important;
        border-color: {t["primary"]} !important;
        transform: scale(1.04);
    }}
    button[data-testid="stSidebarCollapseButton"]:focus-visible,
    button[data-testid="stExpandSidebarButton"]:focus-visible,
    div[data-testid="collapsedControl"] > button:focus-visible {{
        outline: 2px solid {t["primary"]} !important;
        outline-offset: 2px !important;
    }}

    /* ---------- Balanced, Breathable Sidebar Spacing (sidebar ONLY — main spacing preserved) ---------- */
    section[data-testid="stSidebar"] {{
        background-color: {t["sidebar_bg"]};
        border-right: 1px solid {t["border"]};
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 1.0rem !important;
        padding-bottom: 1.4rem !important;
        padding-left: 1.0rem !important;
        padding-right: 1.0rem !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
        gap: 0.72rem !important;
    }}
    section[data-testid="stSidebar"] hr {{
        margin: 0.85rem 0 !important;
        border-color: {t["border"]} !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"] {{
        margin-bottom: 0 !important;
    }}
    .sidebar-brand-card {{
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding: 0.72rem 0.82rem;
        border-radius: 10px;
        background-color: {t["accent_soft"]};
        border: 1px solid {t["border"]};
        margin-bottom: 0.5rem;
    }}
    .sidebar-brand-icon {{
        flex-shrink: 0;
        width: 34px;
        height: 34px;
        border-radius: 8px;
        background-color: {brand_mark_bg};
        color: #FFFFFF !important;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.86rem;
        letter-spacing: 0.02em;
    }}
    .sidebar-brand-title {{
        font-size: 0.89rem;
        font-weight: 700;
        color: {t["primary"] if t["mode"] == "light" else t["text"]} !important;
        line-height: 1.2;
    }}
    .sidebar-brand-sub {{
        font-size: 0.71rem;
        color: {t["text_muted"]} !important;
        margin-top: 0.1rem;
    }}
    .sidebar-section-label {{
        display: block;
        position: relative;
        font-size: 0.69rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {t["text_muted"]} !important;
        margin: 0.45rem 0 0.35rem 0.15rem;
        padding-bottom: 0.15rem;
        line-height: 1.3;
    }}

    /* Native Text-Only Sidebar Navigation Buttons (no radio circles, no icons) */
    section[data-testid="stSidebar"] .stButton > button {{
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.44rem 0.72rem !important;
        min-height: 38px !important;
        border-radius: 8px !important;
        font-size: 0.88rem !important;
        box-shadow: none !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"],
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {{
        background-color: transparent !important;
        border: 1px solid transparent !important;
        border-left: 3px solid transparent !important;
        color: {t["text"]} !important;
        font-weight: 500 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] *,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] * {{
        color: {t["text"]} !important;
        font-weight: 500 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {{
        background-color: {t["accent_soft"]} !important;
        border-color: {t["border"]} !important;
        transform: translateX(2px);
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"],
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {{
        background-color: {active_nav_bg} !important;
        border: 1px solid {t["border_strong"]} !important;
        border-left: 3px solid {active_nav_bar} !important;
        color: {active_nav_text} !important;
        font-weight: 700 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] *,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] * {{
        background-color: transparent !important;
        color: {active_nav_text} !important;
        font-weight: 700 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {{
        background-color: {active_nav_bg} !important;
        border-color: {t["primary"]} !important;
        transform: none !important;
        box-shadow: none !important;
    }}

    .status-pill-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 0.79rem;
        padding: 0.28rem 0.15rem;
        line-height: 1.35;
        color: {t["text"]} !important;
    }}
    .status-dot {{
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        margin-right: 0.42rem;
    }}
    .status-dot.ok {{ background-color: #168C89; }}
    .status-dot.missing {{ background-color: #94A3B8; }}
    .status-tag {{
        font-size: 0.66rem;
        font-weight: 600;
        padding: 0.05rem 0.4rem;
        border-radius: 999px;
        background: {t["accent_soft"]};
        color: {active_nav_text} !important;
    }}
    .status-tag.missing {{
        background: {t["warn_bg"]};
        color: {t["warn_text"]} !important;
    }}

    /* ---------- Hero Header ---------- */
    .page-header {{
        background-color: {header_bg};
        border: 1px solid {header_border};
        border-radius: 14px;
        padding: 1.4rem 1.7rem;
        margin-bottom: 1.35rem;
        box-shadow: {t["shadow"]};
        animation: fadeSlideIn 0.26s ease-out;
    }}
    .page-eyebrow {{
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {header_sub} !important;
        margin-bottom: 0.35rem;
    }}
    .page-header h1,
    .page-header h1 * {{
        color: #FFFFFF !important;
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.32rem 0;
        letter-spacing: -0.015em;
        line-height: 1.2;
    }}
    .page-header p,
    .page-header p * {{
        color: {header_sub} !important;
        font-size: 0.94rem;
        margin: 0;
        line-height: 1.48;
        max-width: 820px;
    }}

    /* ---------- KPI Cards ---------- */
    .kpi-card {{
        background-color: {t["surface"]};
        border: 1px solid {t["border"]};
        border-top: 3px solid {t["primary"]};
        border-radius: 12px;
        padding: 1.0rem 1.15rem;
        box-shadow: {t["shadow"]};
        min-height: 118px;
        height: 100%;
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
        box-shadow: {t["shadow_hover"]};
        border-color: {t["border_strong"]};
    }}
    .kpi-card.accent {{ border-top-color: {t["accent"]}; }}
    .kpi-card.coral  {{ border-top-color: {t["defective"]}; }}
    .kpi-card.warn   {{ border-top-color: {t["warn"]}; }}
    .kpi-label {{
        font-size: 0.72rem;
        font-weight: 700;
        color: {t["text_muted"]} !important;
        text-transform: uppercase;
        letter-spacing: 0.055em;
        margin-bottom: 0.35rem;
    }}
    .kpi-value {{
        font-size: 1.62rem;
        font-weight: 700;
        color: {t["text"]} !important;
        line-height: 1.18;
        letter-spacing: -0.02em;
    }}
    .kpi-sub {{
        font-size: 0.79rem;
        color: {t["text_muted"]} !important;
        margin-top: 0.28rem;
        line-height: 1.35;
    }}

    /* ---------- Light Chart Card Frame (single border, uniform radius, clipped overflow) ---------- */
    div[data-testid="stVegaLiteChart"] {{
        background-color: #FFFFFF !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 12px !important;
        padding: 0.75rem 0.75rem 0.55rem 0.75rem !important;
        box-shadow: {t["shadow"]} !important;
        box-sizing: border-box !important;
        width: 100% !important;
        max-width: 100% !important;
        overflow: hidden !important;
    }}
    div[data-testid="stVegaLiteChart"] > div,
    div[data-testid="stVegaLiteChart"] canvas,
    div[data-testid="stVegaLiteChart"] svg {{
        max-width: 100% !important;
        box-sizing: border-box !important;
        border: none !important;
    }}
    /* Matplotlib PNG figures already carry their own plotting border; wrap once cleanly with zero nested border */
    div[data-testid="stImage"] {{
        background-color: #FFFFFF !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 12px !important;
        padding: 0.45rem 0.45rem 0.35rem 0.45rem !important;
        box-shadow: {t["shadow"]} !important;
        box-sizing: border-box !important;
        overflow: hidden !important;
    }}
    div[data-testid="stImage"] img {{
        display: block !important;
        width: 100% !important;
        max-width: 100% !important;
        height: auto !important;
        background-color: #FFFFFF !important;
        border: none !important;
        border-radius: 6px !important;
        padding: 0 !important;
    }}
    div[data-testid="stImage"] div[data-testid="stImageCaption"] {{
        color: #526D70 !important;
        font-size: 0.8rem !important;
        padding-top: 0.25rem !important;
    }}

    /* ---------- Model Intelligence Note Box & PDF Button (exact equal height, vertically centered) ---------- */
    .st-key-intel_header_row div[data-testid="stHorizontalBlock"] {{
        display: flex !important;
        align-items: stretch !important;
        gap: 0.9rem !important;
    }}
    .st-key-intel_header_row div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
        display: flex !important;
        flex-direction: column !important;
        align-self: stretch !important;
    }}
    .st-key-intel_header_row div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"],
    .st-key-intel_header_row div[data-testid="stColumn"] div[data-testid="stLayoutWrapper"],
    .st-key-intel_header_row div[data-testid="stColumn"] .st-key-intel_pdf_btn,
    .st-key-intel_header_row div[data-testid="stColumn"] .st-key-intel_pdf_btn > div[data-testid="stVerticalBlock"],
    .st-key-intel_header_row div[data-testid="stColumn"] div[data-testid="stElementContainer"],
    .st-key-intel_header_row div[data-testid="stColumn"] [data-testid="stDownloadButton"],
    .st-key-intel_header_row div[data-testid="stColumn"] .stDownloadButton,
    .st-key-intel_header_row div[data-testid="stColumn"] .stMarkdown,
    .st-key-intel_header_row div[data-testid="stColumn"] div[data-testid="stMarkdownContainer"] {{
        display: flex !important;
        flex-direction: column !important;
        flex: 1 0 auto !important;
        min-height: 0 !important;
        margin-bottom: 0 !important;
    }}
    .st-key-intel_header_row [data-testid="stDownloadButton"] > button,
    .st-key-intel_header_row .stDownloadButton > button {{
        flex: 1 0 auto !important;
        width: 100% !important;
        min-height: 82px !important;
        height: auto !important;
    }}
    .intel-note-box {{
        background-color: {t["surface_alt"]};
        border: 1px solid {t["border_strong"]};
        border-left: 4px solid {t["primary"]};
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        font-size: 0.85rem;
        color: {t["text"]} !important;
        line-height: 1.46;
        min-height: 82px;
        flex: 1 0 auto;
        box-sizing: border-box;
        display: flex;
        align-items: center;
        margin: 0;
    }}
    .intel-note-box strong {{
        color: {t["text"]} !important;
    }}

    /* ---------- Surface Panels, Upload Hint & Badges ---------- */
    .surface-panel {{
        background-color: {t["surface"]};
        border: 1px solid {t["border"]};
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        box-shadow: {t["shadow"]};
        margin-bottom: 0.9rem;
    }}
    .upload-limit-note {{
        background-color: {t["accent_soft"]};
        border: 1px solid {t["border_strong"]};
        border-radius: 8px;
        padding: 0.5rem 0.85rem;
        font-size: 0.85rem;
        font-weight: 600;
        color: {t["primary"] if t["mode"] == "light" else "#9BE6E2"} !important;
        margin: 0.25rem 0 0.55rem 0;
        display: inline-block;
    }}
    .metric-group-heading {{
        font-size: 1.02rem;
        font-weight: 700;
        color: {t["primary"] if t["mode"] == "light" else "#7DE0DC"} !important;
        border-bottom: 1.5px solid {t["border"]};
        padding-bottom: 0.3rem;
        margin: 0.95rem 0 0.55rem 0;
    }}
    .result-card {{
        background-color: {t["surface"]};
        border: 1px solid {t["border"]};
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        box-shadow: {t["shadow"]};
        margin: 0.65rem 0 0.85rem 0;
        animation: fadeSlideIn 0.24s ease-out;
    }}
    .result-card.defective {{
        border-color: {t["defective_border"]};
        border-left: 6px solid {t["defective"]};
        background-color: {t["defective_bg"]};
    }}
    .result-card.clean {{
        border-color: {t["clean_border"]};
        border-left: 6px solid {t["clean"]};
        background-color: {t["clean_bg"]};
    }}
    .result-title {{
        margin: 0.6rem 0 0.25rem 0;
        font-size: 1.35rem;
        font-weight: 700;
        color: {t["text"]} !important;
    }}
    .result-prob {{
        font-size: 2.05rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0.15rem 0;
    }}
    .result-prob.defective {{ color: {t["defective_text"]} !important; }}
    .result-prob.clean     {{ color: {t["clean_text"]} !important; }}

    .badge-pill {{
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-right: 0.35rem;
    }}
    .badge-defective {{
        background-color: {t["defective_bg"]};
        color: {t["defective_text"]} !important;
        border: 1px solid {t["defective_border"]};
    }}
    .badge-clean {{
        background-color: {t["clean_bg"]};
        color: {t["clean_text"]} !important;
        border: 1px solid {t["clean_border"]};
    }}
    .badge-teal {{
        background-color: {t["surface_alt"]};
        color: {active_nav_text} !important;
        border: 1px solid {t["border_strong"]};
    }}

    .disclaimer-box {{
        background-color: {t["surface"]};
        border: 1px solid {t["border"]};
        border-left: 4px solid {t["accent"]};
        border-radius: 10px;
        padding: 0.82rem 1.05rem;
        font-size: 0.84rem;
        color: {t["text_muted"]} !important;
        margin-top: 0.9rem;
        line-height: 1.48;
    }}
    .disclaimer-box strong {{
        color: {t["text"]} !important;
    }}

    .valid-banner {{
        background-color: {t["clean_bg"]};
        border: 1px solid {t["clean_border"]};
        border-radius: 10px;
        padding: 0.65rem 0.95rem;
        font-size: 0.86rem;
        color: {t["clean_text"]} !important;
        margin: 0.35rem 0 0.7rem 0;
    }}
    .invalid-banner {{
        background-color: {t["defective_bg"]};
        border: 1px solid {t["defective_border"]};
        border-radius: 10px;
        padding: 0.65rem 0.95rem;
        font-size: 0.86rem;
        color: {t["defective_text"]} !important;
        margin: 0.35rem 0 0.7rem 0;
    }}

    /* ---------- Main-Content Buttons (uses Streamlit 1.69 [data-testid="stMain"] + full states!) ---------- */
    [data-testid="stMain"] .stButton > button,
    [data-testid="stMain"] .stDownloadButton > button,
    [data-testid="stMain"] div[data-testid="stFormSubmitButton"] > button,
    [data-testid="stMain"] div[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {{
        border-radius: 9px !important;
        font-weight: 600 !important;
        transition: transform 0.14s ease, box-shadow 0.16s ease, background-color 0.16s ease, border-color 0.16s ease !important;
    }}

    /* PRIMARY: white text on deep contrasting teal in BOTH themes */
    [data-testid="stMain"] button[kind="primary"],
    [data-testid="stMain"] button[data-testid="stBaseButton-primary"],
    [data-testid="stMain"] button[data-testid="stBaseButton-primaryFormSubmit"] {{
        background-color: {t["primary"]} !important;
        border: 1px solid {t["primary"]} !important;
        color: #FFFFFF !important;
    }}
    [data-testid="stMain"] button[kind="primary"] *,
    [data-testid="stMain"] button[data-testid="stBaseButton-primary"] *,
    [data-testid="stMain"] button[data-testid="stBaseButton-primaryFormSubmit"] * {{
        background-color: transparent !important;
        color: #FFFFFF !important;
    }}
    [data-testid="stMain"] button[kind="primary"]:hover:not(:disabled),
    [data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
    [data-testid="stMain"] button[data-testid="stBaseButton-primaryFormSubmit"]:hover:not(:disabled) {{
        background-color: {t["primary_hover"]} !important;
        border-color: {t["primary_hover"]} !important;
        transform: translateY(-1px);
        box-shadow: {t["shadow_hover"]} !important;
    }}
    [data-testid="stMain"] button[kind="primary"]:active:not(:disabled),
    [data-testid="stMain"] button[data-testid="stBaseButton-primary"]:active:not(:disabled),
    [data-testid="stMain"] button[data-testid="stBaseButton-primaryFormSubmit"]:active:not(:disabled) {{
        transform: translateY(0) !important;
        box-shadow: none !important;
    }}
    [data-testid="stMain"] button[kind="primary"]:focus-visible,
    [data-testid="stMain"] button[data-testid="stBaseButton-primary"]:focus-visible,
    [data-testid="stMain"] button[data-testid="stBaseButton-primaryFormSubmit"]:focus-visible {{
        outline: 2px solid {t["accent"]} !important;
        outline-offset: 2px !important;
    }}

    /* SECONDARY (Reset to medians, Clear to 0.0, Download CSV, File Uploader Upload button): explicit contrast */
    [data-testid="stMain"] button[kind="secondary"],
    [data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
    [data-testid="stMain"] div[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {{
        background-color: {"#EBF4F3" if t["mode"] == "light" else "#1A3539"} !important;
        border: 1px solid {t["border_strong"]} !important;
        color: {"#005961" if t["mode"] == "light" else "#E7F2F1"} !important;
    }}
    [data-testid="stMain"] button[kind="secondary"] *,
    [data-testid="stMain"] button[data-testid="stBaseButton-secondary"] *,
    [data-testid="stMain"] div[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] * {{
        background-color: transparent !important;
        color: {"#005961" if t["mode"] == "light" else "#E7F2F1"} !important;
    }}
    [data-testid="stMain"] button[kind="secondary"]:hover:not(:disabled),
    [data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
    [data-testid="stMain"] div[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {{
        background-color: {"#D9EFEC" if t["mode"] == "light" else "#23474C"} !important;
        border-color: {t["primary"]} !important;
        color: {"#00444A" if t["mode"] == "light" else "#FFFFFF"} !important;
    }}
    [data-testid="stMain"] button[kind="secondary"]:hover:not(:disabled) *,
    [data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) *,
    [data-testid="stMain"] div[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) * {{
        color: {"#00444A" if t["mode"] == "light" else "#FFFFFF"} !important;
    }}
    [data-testid="stMain"] button[kind="secondary"]:active:not(:disabled),
    [data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:active:not(:disabled) {{
        background-color: {"#C8E6E2" if t["mode"] == "light" else "#2B565C"} !important;
    }}
    [data-testid="stMain"] button[kind="secondary"]:focus-visible,
    [data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:focus-visible,
    [data-testid="stMain"] div[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:focus-visible {{
        outline: 2px solid {t["primary"]} !important;
        outline-offset: 2px !important;
    }}

    /* DISABLED controls: visibly muted but legible in both themes */
    [data-testid="stMain"] button:disabled,
    [data-testid="stMain"] input:disabled,
    [data-testid="stMain"] div[data-baseweb="select"][aria-disabled="true"] > div,
    [data-testid="stMain"] div[data-testid="stSelectbox"] .react-aria-ComboBox[aria-disabled="true"] [role="group"],
    [data-testid="stMain"] div[data-testid="stSelectbox"] .react-aria-ComboBox [role="group"]:has(input:disabled) {{
        opacity: 0.72 !important;
        cursor: not-allowed !important;
        color: {t["text_muted"]} !important;
        background-color: {t["accent_soft"]} !important;
        border-color: {t["border"]} !important;
    }}
    [data-testid="stMain"] button:disabled * {{
        color: {t["text_muted"]} !important;
    }}

    /* Match Model Intelligence PDF button dynamically to neighbouring info box height */
    .st-key-intel_pdf_btn .stDownloadButton > button {{
        min-height: 82px !important;
        width: 100% !important;
        margin: 0 !important;
        padding: 0.85rem 1.15rem !important;
        border-radius: 10px !important;
        box-sizing: border-box !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
    }}

    /* ---------- Tooltip '?' Indicators (Sidebar & Main, Light & Dark) ---------- */
    span[data-testid="stTooltipIcon"] button {{
        width: 20px !important;
        height: 20px !important;
        min-width: 20px !important;
        min-height: 20px !important;
        border-radius: 999px !important;
        padding: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        background-color: transparent !important;
        border: none !important;
        color: {"#426669" if t["mode"] == "light" else "#A9C8C7"} !important;
        opacity: 1 !important;
        transition: color 0.15s ease, background-color 0.15s ease !important;
    }}
    span[data-testid="stTooltipIcon"] button svg {{
        stroke: currentColor !important;
        color: currentColor !important;
        opacity: 1 !important;
        width: 16px !important;
        height: 16px !important;
    }}
    span[data-testid="stTooltipIcon"] button:hover,
    span[data-testid="stTooltipIcon"] button:focus-visible {{
        background-color: {"#D9EFEC" if t["mode"] == "light" else "#1F474B"} !important;
        color: {"#005961" if t["mode"] == "light" else "#FFFFFF"} !important;
    }}
    span[data-testid="stTooltipIcon"] button:focus-visible {{
        outline: 2px solid {t["accent"]} !important;
        outline-offset: 2px !important;
    }}

    /* ---------- Unified Number-Input Container & Steppers (ALL 21 metrics, Light & Dark) ---------- */
    [data-testid="stMain"] div[data-testid="stNumberInputContainer"] {{
        background-color: {t["surface"]} !important;
        border: 1px solid {t["border_strong"]} !important;
        border-radius: 9px !important;
        overflow: hidden !important;
        box-sizing: border-box !important;
    }}
    [data-testid="stMain"] div[data-testid="stNumberInputContainer"]:focus-within {{
        border-color: {t["primary"]} !important;
        box-shadow: 0 0 0 1px {t["primary"]} !important;
    }}
    [data-testid="stMain"] input[data-testid="stNumberInputField"] {{
        background-color: transparent !important;
        color: {t["text"]} !important;
        border: none !important;
    }}
    [data-testid="stMain"] button[data-testid="stNumberInputStepDown"],
    [data-testid="stMain"] button[data-testid="stNumberInputStepUp"] {{
        background-color: {"#F1F7F6" if t["mode"] == "light" else "#183337"} !important;
        border: none !important;
        border-left: 1px solid {t["border"]} !important;
        border-radius: 0 !important;
        color: {t["text"]} !important;
        opacity: 1 !important;
        box-shadow: none !important;
        transform: none !important;
        transition: background-color 0.14s ease, color 0.14s ease !important;
    }}
    [data-testid="stMain"] button[data-testid="stNumberInputStepDown"] svg,
    [data-testid="stMain"] button[data-testid="stNumberInputStepUp"] svg {{
        fill: currentColor !important;
        color: currentColor !important;
        opacity: 1 !important;
    }}
    [data-testid="stMain"] button[data-testid="stNumberInputStepDown"]:hover:not(:disabled),
    [data-testid="stMain"] button[data-testid="stNumberInputStepUp"]:hover:not(:disabled) {{
        background-color: {"#D9EFEC" if t["mode"] == "light" else "#23474C"} !important;
        color: {"#00444A" if t["mode"] == "light" else "#FFFFFF"} !important;
        transform: none !important;
        box-shadow: none !important;
    }}
    [data-testid="stMain"] button[data-testid="stNumberInputStepDown"]:active:not(:disabled),
    [data-testid="stMain"] button[data-testid="stNumberInputStepUp"]:active:not(:disabled) {{
        background-color: {"#C8E6E2" if t["mode"] == "light" else "#2B565C"} !important;
    }}
    [data-testid="stMain"] button[data-testid="stNumberInputStepDown"]:focus-visible,
    [data-testid="stMain"] button[data-testid="stNumberInputStepUp"]:focus-visible {{
        outline: 2px solid {t["accent"]} !important;
        outline-offset: -2px !important;
    }}
    /* Disabled steppers (e.g. lOComment / locCodeAndComment at 0.00): uniform muted surface, never mismatched */
    [data-testid="stMain"] button[data-testid="stNumberInputStepDown"]:disabled,
    [data-testid="stMain"] button[data-testid="stNumberInputStepUp"]:disabled {{
        background-color: {"#F1F7F6" if t["mode"] == "light" else "#183337"} !important;
        border: none !important;
        border-left: 1px solid {t["border"]} !important;
        border-radius: 0 !important;
        color: {t["text_muted"]} !important;
        opacity: 0.42 !important;
        cursor: not-allowed !important;
    }}
    [data-testid="stMain"] button[data-testid="stNumberInputStepDown"]:disabled svg,
    [data-testid="stMain"] button[data-testid="stNumberInputStepUp"]:disabled svg {{
        fill: {t["text_muted"]} !important;
        color: {t["text_muted"]} !important;
        opacity: 1 !important;
    }}

    /* ---------- Inputs, React Aria Selectbox (Streamlit 1.69), File Uploader & Chips ---------- */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-testid="stSelectbox"] .react-aria-ComboBox [role="group"],
    div[data-testid="stFileUploaderDropzone"],
    div[data-testid="stFileUploader"] section {{
        background-color: {t["surface"]} !important;
        color: {t["text"]} !important;
        border-color: {t["border_strong"]} !important;
        border-radius: 10px !important;
    }}
    div[data-testid="stSelectbox"] .react-aria-ComboBox input[role="combobox"] {{
        background-color: transparent !important;
        color: {t["text"]} !important;
    }}
    div[data-testid="stSelectbox"] .react-aria-ComboBox button[aria-label="Open"] {{
        background-color: transparent !important;
        border: none !important;
        color: {t["text_muted"]} !important;
    }}
    div[data-testid="stSelectbox"] .react-aria-ComboBox button[aria-label="Open"] svg {{
        fill: currentColor !important;
        color: currentColor !important;
    }}
    div[data-testid="stSelectbox"] .react-aria-ComboBox input:disabled {{
        color: {t["text_muted"]} !important;
        background-color: transparent !important;
    }}
    div[data-rac][role="listbox"] {{
        background-color: {t["surface"]} !important;
        color: {t["text"]} !important;
        border: 1px solid {t["border_strong"]} !important;
        border-radius: 10px !important;
    }}
    div[data-rac][role="listbox"] [role="option"] {{
        color: {t["text"]} !important;
    }}
    div[data-rac][role="listbox"] [role="option"][data-focused],
    div[data-rac][role="listbox"] [role="option"][data-hovered] {{
        background-color: {t["accent_soft"]} !important;
        color: {t["text"]} !important;
    }}

    /* File Uploader Dropzone & Uploaded File Chip */
    div[data-testid="stFileUploaderDropzone"] {{
        pointer-events: auto !important;
        transition: border-color 0.16s ease, background-color 0.16s ease !important;
    }}
    div[data-testid="stFileUploaderDropzone"]:hover {{
        border-color: {t["primary"]} !important;
    }}
    div[data-testid="stFileUploaderDropzone"] input[type="file"] {{
        pointer-events: auto !important;
    }}
    div[data-testid="stFileChip"] {{
        background-color: {t["accent_soft"]} !important;
        border: 1px solid {t["border_strong"]} !important;
        border-radius: 8px !important;
        color: {t["text"]} !important;
    }}
    div[data-testid="stFileChipName"],
    div[data-testid="stFileChip"] div {{
        color: {t["text"]} !important;
    }}
    div[data-testid="stFileChip"] button[data-testid="stBaseButton-minimal"] {{
        background-color: transparent !important;
        border: none !important;
        color: {t["text_muted"]} !important;
    }}
    div[data-testid="stFileChip"] button[data-testid="stBaseButton-minimal"]:hover {{
        color: {t["defective"]} !important;
        background-color: transparent !important;
    }}
    div[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-borderlessIcon"] {{
        background-color: transparent !important;
        border: 1px solid {t["border_strong"]} !important;
        color: {t["text"]} !important;
        border-radius: 999px !important;
    }}
    div[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-borderlessIcon"]:hover {{
        background-color: {t["accent_soft"]} !important;
        border-color: {t["primary"]} !important;
    }}
    div[data-testid="stFileUploaderDropzoneInstructions"] span,
    div[data-testid="stFileUploaderDropzoneInstructions"] small,
    div[data-testid="stFileUploader"] small,
    div[data-testid="stFileUploader"] span {{
        color: {t["text_muted"]} !important;
    }}
    div[data-testid="stFileUploaderDropzoneInstructions"] div > span:first-child {{
        color: {t["text"]} !important;
        font-weight: 500 !important;
    }}
    div[data-testid="stFileUploader"] svg {{
        fill: {t["primary"]} !important;
        color: {t["primary"]} !important;
    }}
    div[data-baseweb="tab-list"] {{
        gap: 0.3rem;
        border-bottom: 1px solid {t["border"]};
    }}
    button[data-baseweb="tab"] {{
        border-radius: 8px 8px 0 0 !important;
        padding: 0.5rem 0.9rem !important;
        color: {t["text_muted"]} !important;
        font-weight: 600 !important;
        transition: background-color 0.16s ease, color 0.16s ease;
    }}
    button[data-baseweb="tab"]:hover {{
        background-color: {t["accent_soft"]} !important;
        color: {t["text"]} !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {t["primary"]} !important;
        border-bottom-color: {t["primary"]} !important;
    }}
    div[data-testid="stExpander"] {{
        background-color: {t["surface"]};
        border: 1px solid {t["border"]} !important;
        border-radius: 10px !important;
    }}
    div[data-testid="stProgress"] > div > div > div {{
        background-color: {t["primary"]} !important;
    }}
    div[data-testid="stAlert"] > div,
    div[data-testid="stAlertContainer"] {{
        background-color: {t["surface_alt"]} !important;
        border: 1px solid {t["border_strong"]} !important;
        border-radius: 10px !important;
    }}
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] li,
    div[data-testid="stAlert"] span,
    div[data-testid="stAlert"] div[data-testid="stMarkdownContainer"] {{
        color: {t["text"]} !important;
    }}
    div[data-testid="stForm"] {{
        background-color: {t["surface"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 12px !important;
        overflow: hidden !important;
    }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {t["surface"]};
        border-color: {t["border"]} !important;
        border-radius: 12px !important;
        overflow: hidden;
    }}
    div[data-baseweb="popover"] ul,
    div[data-baseweb="menu"] {{
        background-color: {t["surface"]} !important;
        color: {t["text"]} !important;
    }}
    div[data-baseweb="menu"] li:hover {{
        background-color: {t["accent_soft"]} !important;
    }}
    div[data-testid="stDataFrame"] {{
        border: 1px solid {t["border"]};
        border-radius: 10px;
        overflow: hidden;
    }}

    /* ---------- Subtle Motion ---------- */
    @keyframes fadeSlideIn {{
        from {{ opacity: 0; transform: translateY(5px); }}
        to   {{ opacity: 1; transform: translateY(0); }}
    }}

    /* ---------- Responsive Breakpoints ---------- */
    @media (max-width: 1024px) {{
        .block-container {{
            padding-left: 1.1rem;
            padding-right: 1.1rem;
        }}
        .page-header h1, .page-header h1 * {{ font-size: 1.42rem; }}
        .kpi-value {{ font-size: 1.42rem; }}
        /* Wrap 3-column metric grid gracefully to 2 columns on tablet */
        div[data-testid="stForm"] div[data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap !important;
        }}
        div[data-testid="stForm"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
            flex: 1 1 46% !important;
            min-width: 220px !important;
        }}
    }}
    @media (max-width: 680px) {{
        [data-testid="stMain"] .block-container {{ padding-top: 4.1rem; }}
        .page-header {{ padding: 1.05rem 1.15rem; }}
        .page-header h1, .page-header h1 * {{ font-size: 1.24rem; }}
        .kpi-card {{ min-height: 98px; margin-bottom: 0.45rem; }}
        .kpi-value {{ font-size: 1.28rem; }}
        .result-prob {{ font-size: 1.65rem; }}
        .intel-note-box {{ min-height: auto; flex: 0 0 auto; margin-bottom: 0.25rem; }}
        .st-key-intel_header_row [data-testid="stDownloadButton"] > button,
        .st-key-intel_header_row .stDownloadButton > button,
        .st-key-intel_pdf_btn .stDownloadButton > button {{ min-height: 50px !important; height: auto !important; flex: 0 0 auto !important; }}
        div[data-testid="stForm"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }}
    }}
</style>
"""


def configure_altair_chart(chart: Any, mode: str = "light") -> Any:
    """Apply cohesive light-background teal styling to ALL Altair charts.

    Per project design specification, charts and visualisations ALWAYS retain a
    crisp white/light canvas with dark readable text regardless of whether the
    surrounding application theme is light or dark.
    """
    del mode  # Charts intentionally stay light in both light and dark modes
    t = LIGHT_THEME
    return (
        chart.configure(background="#FFFFFF")
        .configure_view(strokeWidth=0, fill="#FFFFFF")
        .configure_axis(
            domainColor=t["border_strong"],
            tickColor=t["border_strong"],
            gridColor=t["grid"],
            gridOpacity=0.85,
            labelColor=t["text_muted"],
            titleColor=t["text"],
            labelFontSize=11.5,
            titleFontSize=12.5,
            titleFontWeight=600,
        )
        .configure_legend(
            labelColor=t["text"],
            titleColor=t["text"],
            labelFontSize=11.5,
            titleFontSize=12,
        )
        .configure_title(
            color=t["text"],
            fontSize=13.5,
            fontWeight=700,
            anchor="start",
        )
    )
