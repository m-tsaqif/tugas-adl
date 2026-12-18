"""Komponen antarmuka terpadu untuk keempat dashboard ADL Analytics Suite."""
from __future__ import annotations

import html
import streamlit as st

from shared.icons import brand_mark_data_uri, svg_icon
from shared.theme import get_mode, get_tokens, inject_theme_css

_TONE_MAP = {
    "green": ("primary_soft", "primary_ink"),
    "cream": ("accent_soft", "accent"),
    "teal": ("teal_soft", "teal"),
    "olive": ("olive_soft", "olive"),
    "danger": ("danger_bg", "danger"),
}


def setup_dashboard_shell(
    brand_key: str,
    brand_name: str,
    brand_tagline: str,
    pages: list,
    active_page,
    footer_title: str,
    footer_lines: list[str],
) -> dict:
    """Terapkan tema aktif, bangun sidebar navigasi modern, dan sediakan toggle Light/Dark."""
    mode = get_mode()
    tokens = inject_theme_css(mode)

    mark_uri = brand_mark_data_uri(brand_key)
    with st.sidebar:
        st.html(
            f'<div class="adl-sb-brand">'
            f'<img src="{mark_uri}" alt="{html.escape(brand_name)}" width="36" height="36" style="border-radius:10px;flex-shrink:0">'
            f'<div><div class="adl-sb-name">{html.escape(brand_name)}</div>'
            f'<div class="adl-sb-tag">{html.escape(brand_tagline)}</div></div>'
            f"</div>"
        )
        for pg in pages:
            st.page_link(pg, label=pg.title, icon=pg.icon, width="stretch")

        lines_html = "<br>".join(footer_lines)
        st.html(
            f'<div class="adl-sb-panel">'
            f'<div class="adl-sb-panel-title">{html.escape(footer_title)}</div>'
            f'<div class="adl-sb-panel-body">{lines_html}</div>'
            f"</div>"
        )

        next_mode = "dark" if mode == "light" else "light"
        btn_label = "Mode gelap" if mode == "light" else "Mode terang"
        btn_icon = ":material/dark_mode:" if mode == "light" else ":material/light_mode:"
        if st.button(btn_label, key=f"theme_toggle_{brand_key}", icon=btn_icon, width="stretch"):
            st.session_state["theme_mode"] = next_mode
            st.rerun()

    # Sorot tautan halaman aktif di sidebar (termasuk halaman default yang href-nya '/' atau '')
    active_selectors = [
        f'section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"]',
        f'section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href="{active_page.url_path}"]',
        f'section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href="/{active_page.url_path}"]',
    ]
    if getattr(active_page, "is_default", False) or active_page.url_path == "":
        active_selectors.extend([
            'section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href="/"]',
            'section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href=""]',
        ])
    sel_box = ",\n".join(active_selectors)
    sel_txt = ",\n".join(f"{s} p, {s} span" for s in active_selectors)
    st.html(
        f"""<style>
{sel_box} {{
  background: {tokens['sidebar_active']} !important;
  box-shadow: 0 4px 14px -6px rgba(0, 0, 0, 0.45);
}}
{sel_txt} {{
  color: #FFFFFF !important;
  font-weight: 700 !important;
}}
</style>"""
    )
    return tokens


def page_header(title: str, subtitle: str, eyebrow: str = "", badge: str = "") -> None:
    """Tampilkan banner cover judul berukuran besar berkontras tinggi pada bagian atas halaman."""
    eyebrow_html = f'<div class="adl-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    badge_html = f'<div class="adl-badge">{html.escape(badge)}</div>' if badge else ""
    st.html(
        f'<div class="adl-cover">'
        f'<div class="adl-cover-left">{eyebrow_html}'
        f'<h1 class="adl-title" style="color:#FFFFFF !important">{html.escape(title)}</h1>'
        f'<p class="adl-subtitle">{html.escape(subtitle)}</p></div>'
        f"{badge_html}</div>"
    )


def kpi_row(cards: list[dict]) -> None:
    """Render baris kartu KPI bergaya SaaS modern dengan ikon monokrom pastel dan angka tabular.

    Setiap item dict mendukung kunci: ``label``, ``value``, ``sub`` (opsional),
    ``icon`` (nama ikon di shared.icons), ``tone`` ('green'|'cream'|'teal'|'olive'|'danger'),
    ``delta`` (opsional), dan ``delta_tone`` ('positive'|'warning'|'danger').
    """
    t = get_tokens()
    chunks = []
    for item in cards:
        bg_key, fg_key = _TONE_MAP.get(item.get("tone", "green"), ("primary_soft", "primary"))
        ic_html = svg_icon(item.get("icon", "chart"), color=t[fg_key], size=20)
        delta_html = ""
        if item.get("delta"):
            dtone = item.get("delta_tone", "positive")
            d_fg = t.get(dtone, t["positive"])
            d_bg = t.get(f"{dtone}_bg", t["positive_bg"])
            delta_html = (
                f'<span class="adl-kpi-delta" style="color:{d_fg};background:{d_bg}">'
                f'{html.escape(str(item["delta"]))}</span>'
            )
        sub_html = f'<div class="adl-kpi-sub">{html.escape(str(item["sub"]))}</div>' if item.get("sub") else ""
        chunks.append(
            f'<div class="adl-kpi-card">'
            f'<div class="adl-kpi-icon" style="background:{t[bg_key]}">{ic_html}</div>'
            f'<div class="adl-kpi-body">'
            f'<div class="adl-kpi-label">{html.escape(str(item["label"]))}</div>'
            f'<div class="adl-kpi-value-row">'
            f'<span class="adl-kpi-value">{html.escape(str(item["value"]))}</span>{delta_html}'
            f"</div>{sub_html}</div></div>"
        )
    st.html(f'<div class="adl-kpi-grid">{"".join(chunks)}</div>')


def section_header(title: str, subtitle: str = "") -> None:
    """Tampilkan judul subbagian analitik yang ringkas."""
    sub_html = f'<p class="adl-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.html(f'<div class="adl-section"><h2 class="adl-section-title">{html.escape(title)}</h2>{sub_html}</div>')


def insight_box(body: str, title: str = "Interpretasi", tone: str = "green") -> None:
    """Kotak interpretasi ringkas beraksen kiri hijau, krem-emas, atau merah."""
    cls = "adl-insight" + (f" {tone}" if tone in ("accent", "danger") else "")
    st.html(f'<div class="{cls}"><b>{html.escape(title)}.</b> {body}</div>')


def step_cards(items: list[tuple[str, str, str]], accent_indices: set[int] | None = None) -> None:
    """Render kartu langkah/temuan 3–5 kolom secara responsif."""
    accent_indices = accent_indices or set()
    parts = []
    for idx, (num_label, title, desc) in enumerate(items):
        cls = "adl-step-card accent" if idx in accent_indices else "adl-step-card"
        parts.append(
            f'<div class="{cls}">'
            f'<div class="adl-step-num">{html.escape(num_label)}</div>'
            f'<div class="adl-step-title">{html.escape(title)}</div>'
            f'<p class="adl-step-desc">{desc}</p>'
            f"</div>"
        )
    st.html(f'<div class="adl-step-grid">{"".join(parts)}</div>')


def horizontal_bar_card(
    rows: list[dict],
    max_val: float | None = None,
    caption: str = "",
) -> None:
    """Render daftar batang horizontal rapi dalam kartu adaptif Light/Dark.

    Tiap baris: ``label``, ``value`` (float), ``text`` (string tampilan),
    opsional ``sub``, ``highlight`` (bool), ``color`` (hex).
    """
    t = get_tokens()
    peak = max_val or max((float(r["value"]) for r in rows), default=1.0) or 1.0
    html_rows = []
    for r in rows:
        pct = max(2.0, min(100.0, 100.0 * float(r["value"]) / peak))
        col = r.get("color") or (t["primary"] if r.get("highlight", True) else t["accent"])
        sub = f'<span class="adl-bar-sub">{html.escape(str(r["sub"]))}</span>' if r.get("sub") else ""
        html_rows.append(
            f'<div class="adl-bar-row">'
            f'<div class="adl-bar-label">{html.escape(str(r["label"]))}{sub}</div>'
            f'<div class="adl-bar-track"><div class="adl-bar-fill" style="width:{pct:.1f}%;background:{col}"></div></div>'
            f'<div class="adl-bar-val">{html.escape(str(r["text"]))}</div>'
            f"</div>"
        )
    cap_html = f'<div style="font-size:0.76rem;color:var(--text-muted);padding:0.45rem 0.55rem 0">{html.escape(caption)}</div>' if caption else ""
    st.html(f'<div class="adl-bar-card">{"".join(html_rows)}{cap_html}</div>')
