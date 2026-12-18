"""Halaman Ringkasan — Folio Book Recommendation Dashboard."""
from __future__ import annotations

import html
import streamlit as st

import config
from shared.components import insight_box, kpi_row, page_header, section_header, step_cards
from shared.theme import fmt_id, fmt_short, get_tokens
from utils.data_loader import load_bundle
from utils.recommender import (
    compute_model_eda,
    dedupe_books,
    rating_stars_row,
    recommend_hybrid,
    render_book_grid,
    search_catalog,
    show_author_books_dialog,
    show_book_dialog,
)

bundle = load_bundle()
meta = bundle["meta"]
cat = bundle["cat"]
ratings = bundle["ratings"]
best_alpha = float(meta.get("best_alpha", config.DEFAULT_ALPHA))
like_thr = int(meta.get("like_threshold", config.LIKE_THRESHOLD))
tokens = get_tokens()

page_header(
    title="Ringkasan rekomendasi buku",
    subtitle="Sistem rekomendasi hybrid menggabungkan Collaborative Filtering (SVD) dan Content-Based Filtering (TF-IDF) pada katalog Book-Crossing.",
    eyebrow="Folio · Book-Crossing Analytics",
    badge=f"Hybrid α = {best_alpha:.1f}",
)

kpi_row([
    {
        "label": "Buku kandidat model",
        "value": fmt_id(len(bundle["books"])),
        "sub": f"dari {fmt_id(len(cat))} ISBN di katalog",
        "icon": "book",
        "tone": "green",
    },
    {
        "label": "Pembaca aktif latih",
        "value": fmt_id(ratings["User-ID"].nunique()),
        "sub": f"minimal {meta.get('min_user_ratings', 20)} rating eksplisit",
        "icon": "users",
        "tone": "cream",
    },
    {
        "label": "Rating eksplisit latih",
        "value": fmt_short(len(ratings)),
        "sub": f"rata-rata {fmt_id(ratings['Book-Rating'].mean(), 2)} / 10",
        "icon": "star",
        "tone": "teal",
    },
    {
        "label": "Model CF terpilih",
        "value": str(meta.get("selected_cf_model", "SVD")),
        "delta": f"α = {best_alpha:.1f}",
        "delta_tone": "positive",
        "sub": f"CF {int(best_alpha * 100)}% · CBF {int((1 - best_alpha) * 100)}%",
        "icon": "target",
        "tone": "olive",
    },
])

section_header("Pencarian cepat katalog", "Cari judul, penulis, penerbit, atau nomor ISBN secara langsung.")
q = st.text_input(
    "Cari katalog buku",
    placeholder="Ketik judul, penulis, penerbit, atau ISBN (mis. Harry Potter, Grisham, Penguin)...",
    key="folio_home_search",
    label_visibility="collapsed",
)
if q.strip():
    hits = search_catalog(cat, q).sort_values("n", ascending=False)
    if hits.empty:
        st.warning("Tidak ada buku yang cocok dengan kata kunci tersebut.", icon=":material/search_off:")
    else:
        st.caption(f"{fmt_id(len(hits))} buku ditemukan · menampilkan 5 teratas.")
        render_book_grid(hits.head(5), key_prefix="home_hit", ncols=5)
        if st.button("Buka semua hasil di Katalog", icon=":material/arrow_forward:", key="home_to_cat"):
            st.session_state["folio_cat_q"] = q
            st.switch_page(st.session_state["folio_pages"]["katalog"])

section_header("Arsitektur mesin rekomendasi", "Satu jalur hybrid untuk pembaca aktif dan jalur segmentasi untuk pengguna baru.")
step_cards(
    [
        ("01 · Collaborative", "Faktorisasi matriks SVD", "Mempelajari pola rating ribuan pembaca untuk memprediksi skor buku yang belum dibaca."),
        ("02 · Content-Based", "Kemiripan teks TF-IDF", "Menghitung kemiripan kosinus judul, penulis, penerbit, dan tahun terbit terhadap favorit pengguna."),
        ("03 · Hybrid Score", f"Kombinasi α = {best_alpha:.1f}", "Menggabungkan skor CF ternormalisasi dan kemiripan CBF berdasarkan evaluasi NDCG@10."),
        ("04 · Cold-Start", "K-Prototypes + Preferensi", "Memetakan usia dan negara pembaca baru ke segmen pembaca disertai filter preferensi konten."),
    ],
    accent_indices={1, 3},
)

section_header("Pratinjau rekomendasi personal", "Pilih salah satu pembaca aktif untuk melihat empat rekomendasi hybrid teratas.")
left_col, right_col = st.columns([1.15, 3.0], gap="medium")
with left_col, st.container(border=True):
    selected_uid = st.selectbox(
        "Pilih pembaca aktif",
        bundle["uids"][:250],
        index=bundle["uids"][:250].index(st.session_state["folio_user"]) if st.session_state["folio_user"] in bundle["uids"][:250] else 0,
        format_func=lambda u: f"User {u} · {bundle['ucount'].get(u, 0)} rating",
        key="folio_home_uid",
    )
    st.session_state["folio_user"] = int(selected_uid)
    hist = ratings[ratings["User-ID"] == int(selected_uid)]
    insight_box(
        f"Pembaca <b>{selected_uid}</b> memiliki <b>{fmt_id(len(hist))}</b> riwayat rating eksplisit dengan rata-rata "
        f"<b>{fmt_id(hist['Book-Rating'].mean(), 2)}/10</b>.",
        title="Profil singkat",
    )
    if st.button("Buka halaman Rekomendasi", type="primary", icon=":material/arrow_forward:", width="stretch"):
        st.switch_page(st.session_state["folio_pages"]["rekomendasi"])

with right_col:
    recs = recommend_hybrid(int(selected_uid), best_alpha, 4, like_thr)
    if recs.empty:
        st.info("Belum tersedia rekomendasi untuk pembaca ini.")
    else:
        render_book_grid(recs, key_prefix="home_rec", ncols=4, score_col="Skor Hybrid", score_label="Skor hybrid", show_rank=True)

section_header("Buku populer di katalog", "Disusun dari seluruh rating eksplisit Book-Crossing.")
c_mode, c_num = st.columns([3, 1], vertical_alignment="center")
sort_mode = c_mode.segmented_control(
    "Urutkan buku populer",
    ["Paling banyak dinilai", "Rating Bayesian tertinggi"],
    default="Paling banyak dinilai",
    label_visibility="collapsed",
) or "Paling banyak dinilai"
n_pop = c_num.select_slider("Jumlah tampil", [5, 10], value=5, label_visibility="collapsed")
pop_pool = cat[cat["in_model"]]
if sort_mode == "Paling banyak dinilai":
    pop_df = pop_pool.sort_values("n", ascending=False)
else:
    pop_df = pop_pool[pop_pool["n"] >= 30].sort_values("bayes", ascending=False)
    st.caption("Menggunakan Bayesian Weighted Rating (minimal 30 rating eksplisit).")
render_book_grid(dedupe_books(pop_df, limit=n_pop), key_prefix="home_pop", ncols=5, show_rank=True)

eda = bundle["eda"] or compute_model_eda()[0]
if eda and eda.get("authors"):
    section_header("Penulis teratas", "Berdasarkan jumlah pembaca unik yang memberikan rating eksplisit. Klik tombol untuk melihat katalog lengkap dalam pop-up.")
    cols = st.columns(5, gap="medium")
    for rank, (col, author_row) in enumerate(zip(cols, eda["authors"][:5]), 1):
        with col, st.container(border=True):
            stars_html = rating_stars_row(float(author_row["avg"]), n_ratings=None, scale="10", size=13)
            st.html(
                f'<div style="font-size:0.76rem;font-weight:800;color:{tokens["primary_ink"]}">#{rank}</div>'
                f'<div style="font-size:0.95rem;font-weight:700;color:{tokens["text_primary"]};margin:0.2rem 0">'
                f'{html.escape(str(author_row["author"]))}</div>'
                f'<div style="font-size:0.80rem;color:{tokens["text_secondary"]};margin-bottom:0.28rem">{fmt_id(author_row["readers"])} pembaca unik</div>'
                f'<div style="font-size:0.78rem">{stars_html}</div>'
            )
            if st.button("Lihat buku", key=f"home_au_{rank}", width="stretch"):
                st.session_state.pop("folio_return_author", None)
                show_author_books_dialog(str(author_row["author"]))

# Transisi mulus antara pop-up Katalog karya penulis <-> pop-up Detail buku
pending_isbn = st.session_state.pop("folio_pending_book_isbn", None)
pending_author = st.session_state.pop("folio_pending_author", None)
if pending_isbn:
    show_book_dialog(pending_isbn)
elif pending_author:
    show_author_books_dialog(pending_author)
