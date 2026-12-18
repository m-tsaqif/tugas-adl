"""Titik masuk dashboard Avesonic — Klasifikasi Akustik Spesies Burung Indonesia."""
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
from utils.audio_engine import load_results_json

st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=":material/graphic_eq:",
    layout="wide",
    initial_sidebar_state="expanded",
)

hasil = load_results_json()

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Ringkasan",
        icon=":material/dashboard:",
        url_path="ringkasan",
        default=True,
        help="KPI akurasi BirdNET 2.4 + regresi logistik, tiga temuan kunci, dan papan peringkat 7 metode.",
    ),
    st.Page(
        "app_pages/dataset.py",
        title="Eksplorasi Data",
        icon=":material/library_music:",
        url_path="data",
        help="Galeri audio dan spektrogram 10 spesies, audit data Xeno-Canto, peta persebaran, dan tabel metadata.",
    ),
    st.Page(
        "app_pages/predict.py",
        title="Prediksi Audio",
        icon=":material/mic:",
        url_path="prediksi",
        help="Uji klasifikasi spesies dari 30 klip uji contoh, unggahan berkas audio, atau rekaman mikrofon langsung.",
    ),
    st.Page(
        "app_pages/evaluation.py",
        title="Evaluasi Model",
        icon=":material/leaderboard:",
        url_path="evaluasi",
        help="Peringkat 7 metode, matriks kebingungan per spesies, kalibrasi keyakinan, dan peragaan DTW.",
    ),
    st.Page(
        "app_pages/notes.py",
        title="Catatan & Sumber",
        icon=":material/menu_book:",
        url_path="catatan",
        help="Batasan eksperimen, kamus metrik, kredit perekam Xeno-Canto, lisensi, dan ringkasan metode.",
    ),
]
st.session_state["avesonic_pages"] = {pg.url_path: pg for pg in pages}

active_page = st.navigation(pages, position="hidden")
setup_dashboard_shell(
    brand_key=config.BRAND_KEY,
    brand_name=config.BRAND_NAME,
    brand_tagline=config.BRAND_TAGLINE,
    pages=pages,
    active_page=active_page,
    footer_title="Model Produksi",
    footer_lines=[
        "BirdNET 2.4 + Regresi Logistik",
        f"{fmt_id(hasil['n_klip'])} klip · 10 spesies Indonesia",
        f"Akurasi rekaman uji: {100 * hasil['model_dashboard']['rekaman_akurasi']:.1f}%",
    ],
)
active_page.run()
