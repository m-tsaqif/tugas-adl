"""Titik masuk dashboard Strata — Klasterisasi Pola Penjualan Produk (FastDTW)."""
from __future__ import annotations

import sys
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parent
for p in (str(REPO_ROOT), str(DASHBOARD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st

import config
from shared.components import setup_dashboard_shell
from shared.theme import fmt_id
from utils.dashboard_loader import load_strata_bundle

st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=":material/layers:",
    layout="wide",
    initial_sidebar_state="expanded",
)

bundle = load_strata_bundle()
meta = bundle["res"]["metadata"]

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Ringkasan",
        icon=":material/dashboard:",
        url_path="ringkasan",
        default=True,
        help="KPI volume 52 minggu, 3 model terbaik per representasi, tren mingguan, dan profil klaster aktif.",
    ),
    st.Page(
        "app_pages/exploration.py",
        title="Eksplorasi Data",
        icon=":material/analytics:",
        url_path="eksplorasi",
        help="Peta panas 811 produk, pembanding seri penjualan pada tiga representasi, dan sebaran aktivitas.",
    ),
    st.Page(
        "app_pages/distance_analysis.py",
        title="Analisis Jarak",
        icon=":material/compare_arrows:",
        url_path="jarak",
        help="Perbandingan Euclidean, DTW, dan FastDTW beserta jalur penyejajaran minggu antar produk.",
    ),
    st.Page(
        "app_pages/clustering.py",
        title="Klasterisasi",
        icon=":material/scatter_plot:",
        url_path="klasterisasi",
        help="Eksplorasi interaktif 105 konfigurasi model, peta MDS, Silhouette, dendrogram, dan profil anggota.",
    ),
    st.Page(
        "app_pages/recommendations.py",
        title="Rekomendasi Model",
        icon=":material/workspace_premium:",
        url_path="rekomendasi",
        help="Peringkat model berbasis guardrail, kesamaan partisi ARI antar representasi, dan unduhan metrik.",
    ),
    st.Page(
        "app_pages/methodology.py",
        title="Metodologi",
        icon=":material/menu_book:",
        url_path="metodologi",
        help="Alur eksperimen FastDTW, definisi metrik evaluasi, guardrail pemilihan, dan spesifikasi konfigurasi.",
    ),
]
st.session_state["strata_pages"] = {pg.url_path: pg for pg in pages}

active_page = st.navigation(pages, position="hidden")
setup_dashboard_shell(
    brand_key=config.BRAND_KEY,
    brand_name=config.BRAND_NAME,
    brand_tagline=config.BRAND_TAGLINE,
    pages=pages,
    active_page=active_page,
    footer_title="Eksperimen FastDTW",
    footer_lines=[
        f"{fmt_id(meta['n_products'])} produk · {meta['n_weeks']} minggu",
        f"{fmt_id(len(bundle['res']['runs']))} model · 3 representasi",
        f"Jarak: {meta['distance']['name']} (r={meta['distance']['radius']})",
    ],
)
active_page.run()
