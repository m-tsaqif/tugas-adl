"""Titik masuk dashboard Arus — Peramalan Beban Listrik & Cadangan Daya Panama."""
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
from utils.data_loader import load_arus_bundle

st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=":material/bolt:",
    layout="wide",
    initial_sidebar_state="expanded",
)

bundle = load_arus_bundle()

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Ringkasan",
        icon=":material/dashboard:",
        url_path="ringkasan",
        default=True,
        help="KPI MAPE terbaik, perbandingan terhadap baseline, tiga temuan utama, dan pratinjau kurva 24 jam.",
    ),
    st.Page(
        "app_pages/exploration.py",
        title="Eksplorasi Data",
        icon=":material/monitoring:",
        url_path="eksplorasi",
        help="Profil beban harian, musiman mingguan, pergeseran struktural COVID-19, dan hubungan suhu.",
    ),
    st.Page(
        "app_pages/model_comparison.py",
        title="Perbandingan Model",
        icon=":material/leaderboard:",
        url_path="perbandingan",
        help="Papan peringkat 29 model, uji Diebold-Mariano, duel dua model, dan panduan pemilihan model.",
    ),
    st.Page(
        "app_pages/forecast_vs_actual.py",
        title="Ramalan vs Aktual",
        icon=":material/history:",
        url_path="ramalan-aktual",
        help="Kalender MAPE harian interaktif dan overlay kurva 24 jam beserta selang prediksi 80%.",
    ),
    st.Page(
        "app_pages/reserve_simulator.py",
        title="Simulator Cadangan",
        icon=":material/tune:",
        url_path="simulator",
        help="Terjemahan distribusi galat ramalan menjadi cadangan pembangkit optimal dan biaya harian.",
    ),
    st.Page(
        "app_pages/forecast_lab.py",
        title="Lab Ramalan",
        icon=":material/science:",
        url_path="lab",
        help="Uji ramalan 24 jam interaktif pada data Panama atau unggahan CSV/Excel sendiri.",
    ),
    st.Page(
        "app_pages/methodology.py",
        title="Metodologi",
        icon=":material/menu_book:",
        url_path="metodologi",
        help="Studi ablasi fitur, dekomposisi sinyal, uji kontaminasi TimesFM, transfer learning, dan AIC/BIC.",
    ),
]
st.session_state["arus_pages"] = {pg.url_path: pg for pg in pages}

active_page = st.navigation(pages, position="hidden")
setup_dashboard_shell(
    brand_key=config.BRAND_KEY,
    brand_name=config.BRAND_NAME,
    brand_tagline=config.BRAND_TAGLINE,
    pages=pages,
    active_page=active_page,
    footer_title="Benchmark Panama",
    footer_lines=[
        "2015–2020 · data per jam",
        f"{len(bundle['model'])} model · {len(bundle['dates'])} hari uji",
        "Target: nat_demand · horizon 24 jam",
    ],
)
active_page.run()
