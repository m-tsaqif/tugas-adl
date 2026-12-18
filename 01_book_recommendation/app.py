"""Titik masuk dashboard Folio — Analitik & Rekomendasi Buku Hybrid."""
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
from utils.data_loader import load_bundle
from utils.recommender import inject_folio_book_css

st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=":material/auto_stories:",
    layout="wide",
    initial_sidebar_state="expanded",
)

bundle = load_bundle()
if "folio_user" not in st.session_state:
    st.session_state["folio_user"] = bundle["uids"][0]

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Ringkasan",
        icon=":material/dashboard:",
        url_path="ringkasan",
        default=True,
        help="Ringkasan katalog Book-Crossing, pencarian cepat, buku populer, dan penulis teratas.",
    ),
    st.Page(
        "app_pages/recommendations.py",
        title="Rekomendasi",
        icon=":material/recommend:",
        url_path="rekomendasi",
        help="Rekomendasi personal hybrid CF+CBF berbasis User-ID dan jalur pengguna baru K-Prototypes.",
    ),
    st.Page(
        "app_pages/catalog.py",
        title="Katalog",
        icon=":material/menu_book:",
        url_path="katalog",
        help="Eksplorasi katalog buku dengan filter penulis, penerbit, dekade, dan rating minimum.",
    ),
    st.Page(
        "app_pages/exploration.py",
        title="Eksplorasi Data",
        icon=":material/analytics:",
        url_path="eksplorasi",
        help="Audit dataset Book-Crossing mentah vs data model: distribusi rating, Lorenz, dan profil pembaca.",
    ),
    st.Page(
        "app_pages/evaluation.py",
        title="Evaluasi & Segmentasi",
        icon=":material/track_changes:",
        url_path="evaluasi",
        help="Perbandingan model CF (SVD vs KNNWithMeans), kurva bobot alpha hybrid, dan klaster K-Prototypes.",
    ),
]
st.session_state["folio_pages"] = {pg.url_path: pg for pg in pages}

active_page = st.navigation(pages, position="hidden")
meta = bundle["meta"]
best_alpha = float(meta.get("best_alpha", config.DEFAULT_ALPHA))
setup_dashboard_shell(
    brand_key=config.BRAND_KEY,
    brand_name=config.BRAND_NAME,
    brand_tagline=config.BRAND_TAGLINE,
    pages=pages,
    active_page=active_page,
    footer_title="Mesin Rekomendasi",
    footer_lines=[
        f"Hybrid = {best_alpha:.1f} CF (SVD) + {1 - best_alpha:.1f} CBF (TF-IDF)",
        f"{fmt_id(len(bundle['books']))} buku · {fmt_id(len(bundle['uids']))} pembaca",
        "Cold-start: K-Prototypes + konten",
    ],
)
inject_folio_book_css()
active_page.run()
