"""Sistem tema Hijau-Krem-Putih (Light default independen dari sistem browser + Dark adaptif penuh)."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

FONT_STACK = "'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, sans-serif"

PALETTES: dict[str, dict] = {
    "light": {
        "mode": "light",
        "bg_canvas": "#FAFBFA",
        "bg_surface": "#FFFFFF",
        "bg_cream": "#F5F1E6",
        "bg_cream_hover": "#EBE5D5",
        "bg_sidebar_top": "#133124",
        "bg_sidebar_bot": "#0D241A",
        "sidebar_surface": "rgba(255, 255, 255, 0.11)",
        "sidebar_active": "#2A7A58",
        "sidebar_text": "#FFFFFF",
        "sidebar_muted": "#E5E2D6",
        "sidebar_border": "rgba(255, 255, 255, 0.18)",
        "cover_bg": "linear-gradient(135deg, #133124 0%, #1E543D 58%, #286A4D 100%)",
        "cover_border": "#1B4A36",
        "cover_title": "#FFFFFF",
        "cover_sub": "#ECEAE0",
        "cover_eyebrow": "#F2DA9B",
        "cover_badge_bg": "rgba(255, 255, 255, 0.16)",
        "cover_badge_border": "rgba(255, 255, 255, 0.30)",
        "cover_badge_text": "#FFFFFF",
        "border": "#D8E0D7",
        "border_strong": "#BCC8BC",
        "primary": "#1F6347",
        "primary_hover": "#164D36",
        "primary_ink": "#17543B",
        "primary_text": "#FFFFFF",
        "primary_soft": "#E4F2EA",
        "accent": "#9A711D",
        "accent_soft": "#F6EDD8",
        "teal": "#1E6B6A",
        "teal_soft": "#E3F1F0",
        "olive": "#48693E",
        "olive_soft": "#EAF2E3",
        "text_primary": "#0F241B",
        "text_secondary": "#243D32",
        "text_muted": "#3B5348",
        "positive": "#1A5D41",
        "positive_bg": "#E1F2E8",
        "warning": "#8A5F0F",
        "warning_bg": "#FAF0D7",
        "danger": "#A82D24",
        "danger_bg": "#FDE9E8",
        "grid": "rgba(15, 36, 27, 0.11)",
        "hover_bg": "#FFFFFF",
        "shadow": "0 1px 2px rgba(15, 36, 27, 0.05), 0 8px 24px -18px rgba(15, 36, 27, 0.22)",
        "series": ["#1F6347", "#A47A22", "#1F6E6D", "#4F7552", "#8C4A43", "#3B5E82"],
        "seq": ["#F4F7F4", "#D8E8DD", "#A6CBB4", "#63A07F", "#256B49", "#113324"],
        "map_style": "carto-positron",
        "input_bg": "#FFFFFF",
        "input_text": "#0F241B",
    },
    "dark": {
        "mode": "dark",
        "bg_canvas": "#0C1411",
        "bg_surface": "#131F1A",
        "bg_cream": "#1B2B24",
        "bg_cream_hover": "#23372E",
        "bg_sidebar_top": "#08100D",
        "bg_sidebar_bot": "#0D1A14",
        "sidebar_surface": "rgba(255, 255, 255, 0.09)",
        "sidebar_active": "#247251",
        "sidebar_text": "#FFFFFF",
        "sidebar_muted": "#DCE6DF",
        "sidebar_border": "rgba(255, 255, 255, 0.16)",
        "cover_bg": "linear-gradient(135deg, #10241C 0%, #193C2D 58%, #22543F 100%)",
        "cover_border": "#2E604B",
        "cover_title": "#FFFFFF",
        "cover_sub": "#E6ECE8",
        "cover_eyebrow": "#F2DA9B",
        "cover_badge_bg": "rgba(255, 255, 255, 0.14)",
        "cover_badge_border": "rgba(255, 255, 255, 0.26)",
        "cover_badge_text": "#FFFFFF",
        "border": "#2A3F36",
        "border_strong": "#3B564B",
        "primary": "#267A56",
        "primary_hover": "#2F9268",
        "primary_ink": "#74DEA9",
        "primary_text": "#FFFFFF",
        "primary_soft": "rgba(73, 182, 133, 0.20)",
        "accent": "#E6CA82",
        "accent_soft": "rgba(230, 202, 130, 0.20)",
        "teal": "#5CCBC1",
        "teal_soft": "rgba(92, 203, 193, 0.18)",
        "olive": "#A6CE94",
        "olive_soft": "rgba(166, 206, 148, 0.18)",
        "text_primary": "#F7F5EE",
        "text_secondary": "#DCE6DF",
        "text_muted": "#B6C9BE",
        "positive": "#6FD4A4",
        "positive_bg": "rgba(73, 182, 133, 0.20)",
        "warning": "#F0CE78",
        "warning_bg": "rgba(240, 206, 120, 0.20)",
        "danger": "#F5867D",
        "danger_bg": "rgba(245, 134, 125, 0.20)",
        "grid": "rgba(247, 245, 238, 0.12)",
        "hover_bg": "#1B2A23",
        "shadow": "0 1px 3px rgba(0, 0, 0, 0.32), 0 12px 28px -18px rgba(0, 0, 0, 0.72)",
        "series": ["#55C492", "#E6CA82", "#5CCBC1", "#A6CE94", "#E29587", "#84B5DF"],
        "seq": ["#131F1A", "#1B352B", "#255240", "#357A5E", "#55C492", "#B8EBD2"],
        "map_style": "carto-darkmatter",
        "input_bg": "#1A2922",
        "input_text": "#F7F5EE",
    },
}

PLOTLY_CONFIG = {"displayModeBar": "hover", "displaylogo": False, "responsive": True}


def get_mode() -> str:
    """Kembalikan mode tema aktif ('light' default) tanpa terpengaruh preferensi sistem browser."""
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "light"
    return st.session_state["theme_mode"]


def get_tokens(mode: str | None = None) -> dict:
    """Kembalikan kamus token warna untuk mode aktif."""
    active = mode or get_mode()
    return PALETTES["dark" if active == "dark" else "light"]


def inject_theme_css(mode: str | None = None) -> dict:
    """Suntikkan CSS global berkontras tinggi untuk Light dan Dark Mode (independen dari browser)."""
    t = get_tokens(mode)
    is_dark = t["mode"] == "dark"
    df_canvas_override = (
        """
.stApp [data-testid="stDataFrame"] {
  filter: invert(0.91) hue-rotate(180deg) contrast(0.98);
  border-radius: 12px;
  overflow: hidden;
}"""
        if is_dark
        else ""
    )
    css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {{
  color-scheme: {"dark" if is_dark else "light"};
  --bg-canvas: {t['bg_canvas']};
  --bg-surface: {t['bg_surface']};
  --bg-cream: {t['bg_cream']};
  --bg-cream-hover: {t['bg_cream_hover']};
  --border: {t['border']};
  --border-strong: {t['border_strong']};
  --primary: {t['primary']};
  --primary-hover: {t['primary_hover']};
  --primary-text: {t['primary_text']};
  --primary-soft: {t['primary_soft']};
  --accent: {t['accent']};
  --accent-soft: {t['accent_soft']};
  --teal: {t['teal']};
  --teal-soft: {t['teal_soft']};
  --olive: {t['olive']};
  --olive-soft: {t['olive_soft']};
  --text-primary: {t['text_primary']};
  --text-secondary: {t['text_secondary']};
  --text-muted: {t['text_muted']};
  --positive: {t['positive']};
  --positive-bg: {t['positive_bg']};
  --warning: {t['warning']};
  --warning-bg: {t['warning_bg']};
  --danger: {t['danger']};
  --danger-bg: {t['danger_bg']};
  --shadow: {t['shadow']};
  --font-ui: {FONT_STACK};
}}

html, body, .stApp, [data-testid="stAppViewContainer"] {{
  font-family: var(--font-ui) !important;
  background-color: var(--bg-canvas) !important;
  color: var(--text-primary) !important;
}}

[data-testid="stHeader"] {{
  background: transparent !important;
}}
[data-testid="stToolbar"],
[data-testid="stHeader"] button,
[data-testid="stHeader"] svg {{
  color: var(--text-primary) !important;
}}
#MainMenu, footer, [data-testid="stDecoration"] {{
  visibility: hidden;
}}

/* High-contrast base typography */
.stApp h1:not(.adl-title), .stApp h2, .stApp h3, .stApp h4 {{
  font-family: var(--font-ui) !important;
  color: var(--text-primary) !important;
  letter-spacing: -0.02em;
}}
.stApp .stMarkdown p,
.stApp .stMarkdown li {{
  color: var(--text-secondary);
  line-height: 1.58;
}}
.stApp .stMarkdown strong,
.stApp .stMarkdown b {{
  color: var(--text-primary);
}}
.stApp [data-testid="stCaptionContainer"] p,
.stApp .stCaption {{
  color: var(--text-muted) !important;
  font-size: 0.84rem !important;
}}

/* Sidebar shell: razor-sharp white & warm cream typography on deep forest green */
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, {t['bg_sidebar_top']} 0%, {t['bg_sidebar_bot']} 100%) !important;
  border-right: 1px solid {t['sidebar_border']} !important;
}}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{
  border-radius: 10px !important;
  padding: 0.50rem 0.80rem !important;
  margin-bottom: 3px !important;
  transition: background-color 150ms ease;
}}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {{
  background: rgba(255, 255, 255, 0.12) !important;
}}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p,
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] span,
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] svg {{
  color: #F4F1E8 !important;
  font-weight: 500 !important;
  font-size: 0.93rem !important;
}}
section[data-testid="stSidebar"] .stButton button {{
  background: {t['sidebar_surface']} !important;
  border: 1px solid rgba(255, 255, 255, 0.28) !important;
  color: #FFFFFF !important;
  border-radius: 10px !important;
}}
section[data-testid="stSidebar"] .stButton button,
section[data-testid="stSidebar"] .stButton button * {{
  color: #FFFFFF !important;
  font-weight: 600 !important;
}}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] * {{
  color: #F4F1E8 !important;
}}
section[data-testid="stSidebar"] .stButton button:hover {{
  background: rgba(255, 255, 255, 0.20) !important;
  border-color: #F2DA9B !important;
}}

/* Bordered card containers */
[data-testid="stVerticalBlockBorderWrapper"] {{
  background: var(--bg-surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 16px !important;
  box-shadow: var(--shadow) !important;
}}

/* Native Streamlit controls & guaranteed contrast inside green buttons / pills / tabs */
.stApp .stTabs [data-baseweb="tab-list"] {{
  gap: 6px;
  border-bottom: 1px solid var(--border);
}}
.stApp .stTabs [data-baseweb="tab"] {{
  background: transparent !important;
  color: var(--text-muted) !important;
  font-weight: 600 !important;
  font-size: 0.91rem !important;
}}
.stApp .stTabs [aria-selected="true"] {{
  color: {"#6FD4A4" if is_dark else t["primary"]} !important;
  border-bottom-color: {"#6FD4A4" if is_dark else t["primary"]} !important;
}}
.stApp [data-baseweb="input"],
.stApp [data-baseweb="base-input"],
.stApp [data-baseweb="select"] > div,
.stApp .stNumberInput input,
.stApp .stTextInput input,
.stApp .stDateInput input {{
  background-color: {t['input_bg']} !important;
  color: {t['input_text']} !important;
  border-color: var(--border-strong) !important;
  border-radius: 10px !important;
}}
.stApp input::placeholder {{
  color: var(--text-muted) !important;
  opacity: 0.85 !important;
}}
.stApp [data-baseweb="select"] span,
.stApp [data-baseweb="select"] svg,
.stApp label,
.stApp [data-testid="stWidgetLabel"] p {{
  color: var(--text-primary) !important;
  font-weight: 600 !important;
}}
.stApp [data-baseweb="popover"] > div,
.stApp [data-baseweb="menu"],
.stApp ul[role="listbox"] {{
  background-color: var(--bg-surface) !important;
  color: var(--text-primary) !important;
  border: 1px solid var(--border-strong) !important;
}}
.stApp ul[role="listbox"] li {{
  color: var(--text-primary) !important;
}}
.stApp ul[role="listbox"] li:hover {{
  background-color: var(--bg-cream) !important;
}}
.stApp [data-testid="stExpander"] {{
  background: var(--bg-surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
}}
.stApp [data-testid="stExpander"] summary p,
.stApp [data-testid="stExpander"] summary span,
.stApp [data-testid="stExpander"] summary svg {{
  color: var(--text-primary) !important;
  font-weight: 600 !important;
}}
.stApp [data-testid="stMetric"] {{
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 0.9rem 1rem;
}}
.stApp [data-testid="stMetricLabel"] p {{
  color: var(--text-muted) !important;
  font-size: 0.83rem !important;
  font-weight: 600 !important;
}}
.stApp [data-testid="stMetricValue"] {{
  color: var(--text-primary) !important;
  font-variant-numeric: tabular-nums !important;
}}
.stApp [data-testid="stMetricDelta"] svg,
.stApp [data-testid="stMetricDelta"] div {{
  font-weight: 600 !important;
  {"filter: brightness(1.38);" if is_dark else ""}
}}

/* Segmented controls & pills: crisp inactive + guaranteed pure white text on active green */
.stApp [data-testid="stSegmentedControl"] button,
.stApp [data-testid="stButtonGroup"] button,
.stApp button[data-testid="stBaseButton-pills"],
.stApp button[data-testid="stBaseButton-segmented_control"] {{
  background: var(--bg-cream) !important;
  border-color: var(--border-strong) !important;
}}
.stApp [data-testid="stSegmentedControl"] button *,
.stApp [data-testid="stButtonGroup"] button *,
.stApp button[data-testid="stBaseButton-pills"] *,
.stApp button[data-testid="stBaseButton-segmented_control"] * {{
  color: var(--text-primary) !important;
  font-weight: 600 !important;
}}
.stApp [data-testid="stSegmentedControl"] button[aria-checked="true"],
.stApp [data-testid="stButtonGroup"] button[aria-pressed="true"],
.stApp [data-testid="stButtonGroup"] button[aria-checked="true"],
.stApp [data-testid="stButtonGroup"] button[kind="pillsActive"],
.stApp [data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
.stApp button[data-testid="stBaseButton-pillsActive"],
.stApp button[data-testid="stBaseButton-segmented_controlActive"] {{
  background: var(--primary) !important;
  border-color: var(--primary) !important;
}}
.stApp [data-testid="stSegmentedControl"] button[aria-checked="true"] *,
.stApp [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
.stApp [data-testid="stButtonGroup"] button[aria-checked="true"] *,
.stApp [data-testid="stButtonGroup"] button[kind="pillsActive"] *,
.stApp [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] *,
.stApp button[data-testid="stBaseButton-pillsActive"],
.stApp button[data-testid="stBaseButton-pillsActive"] *,
.stApp button[data-testid="stBaseButton-segmented_controlActive"],
.stApp button[data-testid="stBaseButton-segmented_controlActive"] * {{
  color: #FFFFFF !important;
  font-weight: 700 !important;
}}

/* Primary green buttons: pure white text & icon always */
.stApp button[kind="primary"],
.stApp button[data-testid="stBaseButton-primary"] {{
  background-color: var(--primary) !important;
  border: none !important;
}}
.stApp button[kind="primary"],
.stApp button[kind="primary"] *,
.stApp button[data-testid="stBaseButton-primary"],
.stApp button[data-testid="stBaseButton-primary"] * {{
  color: #FFFFFF !important;
  font-weight: 700 !important;
}}
.stApp button[kind="primary"]:hover,
.stApp button[data-testid="stBaseButton-primary"]:hover {{
  background-color: var(--primary-hover) !important;
}}

/* Secondary & download buttons */
.stApp button[kind="secondary"],
.stApp button[data-testid="stBaseButton-secondary"],
.stApp [data-testid="stDownloadButton"] button {{
  background-color: var(--bg-surface) !important;
  border: 1px solid var(--border-strong) !important;
}}
.stApp button[kind="secondary"],
.stApp button[kind="secondary"] *,
.stApp button[data-testid="stBaseButton-secondary"],
.stApp button[data-testid="stBaseButton-secondary"] *,
.stApp [data-testid="stDownloadButton"] button,
.stApp [data-testid="stDownloadButton"] button * {{
  color: var(--text-primary) !important;
  font-weight: 600 !important;
}}
.stApp button[kind="secondary"]:hover,
.stApp button[data-testid="stBaseButton-secondary"]:hover,
.stApp [data-testid="stDownloadButton"] button:hover {{
  background-color: var(--bg-cream) !important;
  border-color: var(--primary) !important;
}}

/* File uploader, multiselect tags, dialogs, alerts, slider ticks */
.stApp [data-testid="stFileUploaderDropzone"] {{
  background: var(--bg-cream) !important;
  border: 1.5px dashed var(--border-strong) !important;
  border-radius: 14px !important;
}}
.stApp [data-testid="stFileUploaderDropzone"] * {{
  color: var(--text-primary) !important;
}}
.stApp [data-baseweb="tag"] {{
  background-color: var(--primary) !important;
  border: none !important;
}}
.stApp [data-baseweb="tag"] span,
.stApp [data-baseweb="tag"] svg {{
  color: #FFFFFF !important;
  font-weight: 600 !important;
}}
.stApp [data-testid="stSlider"] [data-testid="stTickBarMin"],
.stApp [data-testid="stSlider"] [data-testid="stTickBarMax"],
.stApp [data-testid="stSlider"] [data-testid="stThumbValue"] {{
  color: var(--text-primary) !important;
  font-weight: 600 !important;
}}
[data-testid="stDialog"] [role="dialog"] {{
  background-color: var(--bg-surface) !important;
  color: var(--text-primary) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 18px !important;
}}
[data-testid="stDialog"] [role="dialog"] h1,
[data-testid="stDialog"] [role="dialog"] h2,
[data-testid="stDialog"] [role="dialog"] h3,
[data-testid="stDialog"] [role="dialog"] button[aria-label="Close"],
[data-testid="stDialog"] [role="dialog"] button[aria-label="Close"] svg {{
  color: var(--text-primary) !important;
}}
.stApp [data-testid="stAlert"] {{
  background-color: var(--bg-cream) !important;
  border: 1px solid var(--border-strong) !important;
  color: var(--text-primary) !important;
  border-radius: 12px !important;
}}
.stApp [data-testid="stAlert"] p,
.stApp [data-testid="stAlert"] span {{
  color: var(--text-primary) !important;
}}
.stApp code {{
  background: var(--bg-cream) !important;
  color: {"#7EE2B2" if is_dark else "#134731"} !important;
  padding: 0.14rem 0.38rem;
  border-radius: 6px;
  font-weight: 600;
}}
.stApp a {{
  color: {"#7EE2B2" if is_dark else t["primary"]};
}}
{df_canvas_override}

/* Cover Banner Header (Large title + botanical forest cover background) */
.adl-cover {{
  position: relative;
  overflow: hidden;
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1.5rem;
  padding: 1.75rem 2.1rem 1.7rem;
  border-radius: 20px;
  background: {t['cover_bg']};
  border: 1px solid {t['cover_border']};
  box-shadow: 0 14px 32px -20px rgba(13, 36, 26, 0.55);
  margin-bottom: 1.35rem;
}}
.adl-cover::before {{
  content: "";
  position: absolute;
  inset: 0;
  background:
    radial-gradient(560px 260px at 92% -10%, rgba(242, 218, 155, 0.22), transparent 65%),
    radial-gradient(420px 220px at 12% 115%, rgba(73, 182, 133, 0.20), transparent 65%);
  pointer-events: none;
}}
.adl-cover-left {{
  position: relative;
  z-index: 1;
  min-width: 0;
}}
.stApp .adl-cover .adl-eyebrow {{
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.14em;
  color: {t['cover_eyebrow']} !important;
  margin-bottom: 0.4rem;
}}
.stApp .adl-cover h1.adl-title,
.stApp .adl-cover .adl-title {{
  font-size: 2.35rem !important;
  font-weight: 800 !important;
  color: #FFFFFF !important;
  line-height: 1.12 !important;
  margin: 0 !important;
  letter-spacing: -0.03em;
}}
.stApp .adl-cover p.adl-subtitle,
.stApp .adl-cover .adl-subtitle {{
  font-size: 0.98rem !important;
  color: {t['cover_sub']} !important;
  margin: 0.52rem 0 0 !important;
  max-width: 72ch;
  line-height: 1.5;
}}
.stApp .adl-cover .adl-badge {{
  position: relative;
  z-index: 1;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 0.44rem 0.92rem;
  border-radius: 999px;
  background: {t['cover_badge_bg']};
  border: 1px solid {t['cover_badge_border']};
  color: {t['cover_badge_text']} !important;
  font-size: 0.80rem;
  font-weight: 700;
  white-space: nowrap;
  flex-shrink: 0;
}}

/* KPI Strip */
.adl-kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
  gap: 0.95rem;
  margin-bottom: 1.25rem;
}}
.adl-kpi-card {{
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.05rem 1.15rem;
  box-shadow: var(--shadow);
  display: flex;
  align-items: flex-start;
  gap: 0.9rem;
}}
.adl-kpi-icon {{
  width: 42px;
  height: 42px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}}
.adl-kpi-body {{
  min-width: 0;
  flex: 1;
}}
.adl-kpi-label {{
  font-size: 0.81rem;
  font-weight: 700;
  color: var(--text-muted);
  margin-bottom: 0.2rem;
}}
.adl-kpi-value-row {{
  display: flex;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 0.45rem;
}}
.adl-kpi-value {{
  font-size: 1.58rem;
  font-weight: 800;
  color: var(--text-primary);
  font-variant-numeric: tabular-nums;
  line-height: 1.15;
  letter-spacing: -0.02em;
}}
.adl-kpi-delta {{
  font-size: 0.74rem;
  font-weight: 700;
  padding: 0.16rem 0.52rem;
  border-radius: 999px;
  font-variant-numeric: tabular-nums;
}}
.adl-kpi-sub {{
  font-size: 0.80rem;
  color: var(--text-secondary);
  margin-top: 0.25rem;
  line-height: 1.38;
}}

/* Section headers, insight boxes, step cards, bar cards */
.adl-section {{
  margin: 1.25rem 0 0.72rem;
}}
.adl-section-title {{
  font-size: 1.16rem;
  font-weight: 700;
  color: var(--text-primary);
  margin: 0;
  letter-spacing: -0.015em;
}}
.adl-section-sub {{
  font-size: 0.87rem;
  color: var(--text-muted);
  margin: 0.18rem 0 0;
}}

.adl-insight {{
  background: var(--bg-cream);
  border: 1px solid var(--border);
  border-left: 4px solid var(--primary);
  border-radius: 12px;
  padding: 0.90rem 1.08rem;
  margin-top: 0.65rem;
  margin-bottom: 0.55rem;
  font-size: 0.90rem;
  line-height: 1.58;
  color: var(--text-secondary);
}}
.adl-insight.accent {{ border-left-color: var(--accent); }}
.adl-insight.danger {{ border-left-color: var(--danger); }}
.adl-insight b, .adl-insight strong {{ color: var(--text-primary); }}

.adl-step-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 0.9rem;
  margin: 0.5rem 0 1.05rem;
}}
.adl-step-card {{
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-top: 3.5px solid var(--primary);
  border-radius: 14px;
  padding: 1.0rem 1.1rem;
  box-shadow: var(--shadow);
}}
.adl-step-card.accent {{ border-top-color: var(--accent); }}
.adl-step-num {{
  font-size: 0.74rem;
  font-weight: 800;
  letter-spacing: 0.10em;
  text-transform: uppercase;
  color: {"#7EE2B2" if is_dark else t["primary"]};
  margin-bottom: 0.3rem;
}}
.adl-step-title {{
  font-size: 0.98rem;
  font-weight: 700;
  color: var(--text-primary);
  margin-bottom: 0.28rem;
}}
.adl-step-desc {{
  font-size: 0.84rem;
  color: var(--text-secondary);
  line-height: 1.5;
  margin: 0;
}}

.adl-bar-card {{
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 0.9rem 1.05rem;
  box-shadow: var(--shadow);
}}
.adl-bar-row {{
  display: grid;
  grid-template-columns: minmax(145px, 1.15fr) 2.2fr 4.8rem;
  align-items: center;
  gap: 0.85rem;
  padding: 0.44rem 0.55rem;
  border-radius: 8px;
}}
.adl-bar-row:hover {{
  background: var(--bg-cream);
}}
.adl-bar-label {{
  font-size: 0.88rem;
  font-weight: 700;
  color: var(--text-primary);
  line-height: 1.24;
}}
.adl-bar-sub {{
  display: block;
  font-size: 0.76rem;
  font-weight: 500;
  color: var(--text-muted);
}}
.adl-bar-track {{
  height: 11px;
  background: var(--bg-cream);
  border-radius: 999px;
  overflow: hidden;
}}
.adl-bar-fill {{
  height: 100%;
  border-radius: 999px;
}}
.adl-bar-val {{
  text-align: right;
  font-size: 0.88rem;
  font-weight: 700;
  color: var(--text-primary);
  font-variant-numeric: tabular-nums;
}}

/* Sidebar brand & summary box */
.adl-sb-brand {{
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 0.25rem 0.35rem 0.95rem;
  margin-bottom: 0.45rem;
  border-bottom: 1px solid {t['sidebar_border']};
}}
.adl-sb-name {{
  font-size: 1.24rem;
  font-weight: 800;
  color: #FFFFFF !important;
  letter-spacing: -0.02em;
  line-height: 1.1;
}}
.adl-sb-tag {{
  font-size: 0.77rem;
  color: {t['sidebar_muted']} !important;
  margin-top: 2px;
  font-weight: 500;
}}
.adl-sb-panel {{
  background: {t['sidebar_surface']};
  border: 1px solid {t['sidebar_border']};
  border-radius: 14px;
  padding: 0.90rem 0.95rem;
  margin-top: 0.95rem;
  margin-bottom: 0.80rem;
}}
.adl-sb-panel-title {{
  font-size: 0.74rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.10em;
  color: #F2DA9B !important;
  margin-bottom: 0.40rem;
}}
.adl-sb-panel-body {{
  font-size: 0.81rem;
  line-height: 1.55;
  color: #F2EFE6 !important;
}}
</style>
"""
    st.html(css)
    return t


def style_plotly(
    fig: go.Figure,
    mode: str | None = None,
    height: int = 350,
    show_legend: bool = False,
    x_title: str | None = None,
    y_title: str | None = None,
    unified_hover: bool = False,
) -> go.Figure:
    """Terapkan palet warna, tipografi, dan kontras tinggi adaptif Light/Dark pada grafik Plotly."""
    t = get_tokens(mode)
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_STACK, size=12.5, color=t["text_primary"]),
        colorway=t["series"],
        margin=dict(l=14, r=14, t=22, b=16),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, color=t["text_primary"]),
        ),
        hovermode="x unified" if unified_hover else "closest",
        hoverlabel=dict(
            bgcolor=t["hover_bg"],
            bordercolor=t["border_strong"],
            font=dict(family=FONT_STACK, size=12.5, color=t["text_primary"]),
        ),
    )
    fig.update_xaxes(
        title_text=x_title,
        title_font=dict(size=12.5, color=t["text_secondary"]),
        tickfont=dict(size=12, color=t["text_secondary"]),
        gridcolor=t["grid"],
        linecolor=t["border_strong"],
        zerolinecolor=t["border_strong"],
    )
    fig.update_yaxes(
        title_text=y_title,
        title_font=dict(size=12.5, color=t["text_secondary"]),
        tickfont=dict(size=12, color=t["text_secondary"]),
        gridcolor=t["grid"],
        linecolor=t["border_strong"],
        zerolinecolor=t["border_strong"],
    )
    return fig


def fmt_id(value: float | int, decimals: int = 0) -> str:
    """Format angka dengan pemisah ribuan titik dan desimal koma."""
    if value is None or (isinstance(value, float) and (value != value)):
        return "–"
    raw = f"{value:,.{decimals}f}"
    return raw.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_short(value: float | int) -> str:
    """Format angka besar secara ringkas (rb / jt)."""
    if value >= 1_000_000:
        return f"{fmt_id(value / 1_000_000, 2)} jt"
    if value >= 1_000:
        return f"{fmt_id(value / 1_000, 1)} rb"
    return fmt_id(value, 0)
