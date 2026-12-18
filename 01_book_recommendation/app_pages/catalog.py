"""Halaman Katalog — Penjelajah dan filter katalog Book-Crossing."""
from __future__ import annotations

import numpy as np
import streamlit as st

from shared.components import page_header, section_header
from shared.theme import fmt_id
from utils.data_loader import load_bundle
from utils.recommender import decade_of, render_book_grid, search_catalog

bundle = load_bundle()
base = bundle["cat"].copy()
base["Dekade"] = base["Year-Of-Publication"].map(decade_of)

page_header(
    title="Katalog buku",
    subtitle="Telusuri katalog berdasarkan judul, penulis, penerbit, atau ISBN serta saring menurut dekade dan rating minimum.",
    eyebrow="Folio · Katalog",
    badge=f"{fmt_id(len(base))} judul",
)

if "folio_cat_q" not in st.session_state:
    st.session_state["folio_cat_q"] = ""

with st.container(border=True):
    r1a, r1b, r1c = st.columns([2.3, 1.3, 1.3])
    query = r1a.text_input("Kata kunci katalog", placeholder="Judul, penulis, penerbit, atau ISBN...", key="folio_cat_q")
    author = r1b.selectbox("Penulis", ["Semua penulis"] + base["Book-Author"].value_counts().index.tolist())
    publisher = r1c.selectbox("Penerbit", ["Semua penerbit"] + base["Publisher"].astype(str).value_counts().index.tolist())

    r2a, r2b, r2c = st.columns([2.3, 1.3, 1.3])
    decades = r2a.multiselect("Dekade terbit", sorted(base["Dekade"].unique()), placeholder="Semua dekade")
    min_star = r2b.select_slider(
        "Rating minimal (skala 5)",
        [0.0, 3.0, 3.5, 4.0, 4.5],
        value=0.0,
        format_func=lambda v: "Semua rating" if v == 0 else f">= {v:.1f} / 5",
    )
    sort_by = r2c.selectbox("Urutkan", ["Terpopuler", "Skor Bayesian tertinggi", "Terbaru", "Judul A–Z"])

filtered = search_catalog(base, query) if query.strip() else base
if author != "Semua penulis":
    filtered = filtered[filtered["Book-Author"] == author]
if publisher != "Semua penerbit":
    filtered = filtered[filtered["Publisher"].astype(str) == publisher]
if decades:
    filtered = filtered[filtered["Dekade"].isin(decades)]
if min_star > 0:
    filtered = filtered[(filtered["avg"] / 2.0) >= min_star]

filtered = {
    "Terpopuler": filtered.sort_values("n", ascending=False),
    "Skor Bayesian tertinggi": filtered.sort_values("bayes", ascending=False),
    "Terbaru": filtered.sort_values("Year-Of-Publication", ascending=False),
    "Judul A–Z": filtered.sort_values("Book-Title"),
}[sort_by]

per_page = 15
total_pages = max(1, int(np.ceil(len(filtered) / per_page)))
c_info, c_page = st.columns([3.2, 1.0], vertical_alignment="bottom")
with c_info:
    section_header(f"{fmt_id(len(filtered))} buku ditemukan", f"Menampilkan {per_page} buku per halaman.")
page_num = int(c_page.number_input("Halaman", min_value=1, max_value=total_pages, value=1, key=f"cat_pg_{len(filtered)}_{sort_by}")) if total_pages > 1 else 1

if filtered.empty:
    st.warning("Tidak ada buku yang memenuhi kombinasi filter saat ini.", icon=":material/filter_alt_off:")
else:
    chunk = filtered.iloc[(page_num - 1) * per_page: page_num * per_page]
    render_book_grid(chunk, key_prefix=f"cat_p{page_num}", ncols=5)
