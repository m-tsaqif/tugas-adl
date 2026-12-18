"""Halaman Rekomendasi — Personal User-ID (Hybrid) & Pengguna Baru (K-Prototypes)."""
from __future__ import annotations

import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from shared.components import insight_box, kpi_row, page_header, section_header
from shared.theme import PLOTLY_CONFIG, fmt_id, fmt_short, get_tokens, style_plotly
from utils.data_loader import load_bundle
from utils.recommender import (
    country_options,
    decade_of,
    enrich_books,
    liked_books,
    lookup_user,
    recommend_hybrid,
    recommend_new_user,
    render_book_grid,
    segment_books,
)

bundle = load_bundle()
meta = bundle["meta"]
ratings = bundle["ratings"]
cat = bundle["cat"]
best_alpha = float(meta.get("best_alpha", config.DEFAULT_ALPHA))
like_thr = int(meta.get("like_threshold", config.LIKE_THRESHOLD))
tokens = get_tokens()

page_header(
    title="Rekomendasi buku",
    subtitle="Masukkan User-ID untuk rekomendasi hybrid personal atau isi profil pengguna baru berbasis segmentasi K-Prototypes.",
    eyebrow="Folio · Mesin Rekomendasi",
    badge="SVD + TF-IDF + K-Prototypes",
)

mode_tab = st.segmented_control(
    "Jalur rekomendasi",
    ["Pembaca terdaftar (User-ID)", "Pengguna baru (Cold-start)"],
    default="Pembaca terdaftar (User-ID)",
    label_visibility="collapsed",
) or "Pembaca terdaftar (User-ID)"

if mode_tab == "Pembaca terdaftar (User-ID)":
    if "folio_uid_in" not in st.session_state:
        st.session_state["folio_uid_in"] = int(st.session_state.get("folio_user", bundle["uids"][0]))

    def _sync_quick_uid() -> None:
        st.session_state["folio_uid_in"] = int(st.session_state["folio_quick_uid"])

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.1, 1.4, 0.9, 1.1, 1.0])
        uid = int(c1.number_input("User-ID", min_value=1, step=1, key="folio_uid_in"))
        c2.selectbox(
            "Pilih pembaca aktif",
            bundle["uids"][:300],
            key="folio_quick_uid",
            on_change=_sync_quick_uid,
            index=bundle["uids"][:300].index(uid) if uid in bundle["uids"][:300] else 0,
            format_func=lambda u: f"{u} · {bundle['ucount'].get(u, 0)} rating",
        )
        top_n = c3.select_slider("Jumlah rekomendasi", [5, 10, 15, 20], value=10)
        alpha = c4.slider(
            "Bobot CF (α)",
            0.0,
            1.0,
            float(np.clip(best_alpha, 0.0, 1.0)),
            0.05,
            help=f"0 = murni konten (CBF), 1 = murni pola rating (CF). Nilai optimum: {best_alpha:.1f}.",
        )
        thr = c5.slider("Ambang disukai", 1, 10, like_thr, help="Rating minimal pembentuk profil konten.")

    status, urow = lookup_user(uid)
    if status == "none":
        st.warning(f"User-ID {uid} tidak terdaftar di Book-Crossing. Gunakan jalur Pengguna baru atau pilih pembaca aktif.")
    elif status == "known":
        age_txt = f"{urow['Age']:.0f} tahun" if pd.notna(urow.get("Age")) else "usia tidak tercatat"
        cl = int(urow["Cluster"])
        insight_box(
            f"User-ID <b>{uid}</b> terdaftar ({age_txt}, {html.escape(str(urow.get('Country', '–')))}), namun memiliki kurang dari "
            f"{meta.get('min_user_ratings', 20)} rating eksplisit sehingga belum masuk model SVD. Rekomendasi dialihkan ke "
            f"<b>Cluster {cl} (K-Prototypes)</b>.",
            title="Jalur cold-start segmen",
            tone="accent",
        )
        seg_df = segment_books(cl, top_n)
        if seg_df.empty:
            st.info("Belum tersedia buku untuk segmen ini.")
        else:
            render_book_grid(seg_df, key_prefix="rec_known", ncols=5, score_col="Skor_Buku", score_label="Skor segmen", show_rank=True)
    else:
        st.session_state["folio_user"] = uid
        hist = ratings[ratings["User-ID"] == uid].sort_values("Book-Rating", ascending=False)
        liked = liked_books(hist, thr)
        top_authors = enrich_books(hist)["Book-Author"].value_counts()

        kpi_row([
            {"label": "Buku dinilai", "value": fmt_id(len(hist)), "sub": "riwayat di data latih", "icon": "book", "tone": "green"},
            {"label": "Rata-rata rating", "value": f"{fmt_id(hist['Book-Rating'].mean(), 1)}/10", "sub": f"setara {fmt_id(hist['Book-Rating'].mean() / 2, 1)}/5", "icon": "star", "tone": "cream"},
            {"label": "Buku disukai", "value": fmt_id(len(liked)), "sub": f"rating >= {thr} pembentuk profil", "icon": "check", "tone": "teal"},
            {"label": "Penulis terbanyak", "value": str(top_authors.index[0])[:20] if len(top_authors) else "–", "sub": f"{top_authors.iloc[0]} buku dinilai" if len(top_authors) else "", "icon": "users", "tone": "olive"},
        ])

        recs = recommend_hybrid(uid, alpha, top_n, thr)
        section_header(f"Top {top_n} rekomendasi untuk pembaca {uid}", "Urutan berdasarkan skor hybrid α·CF + (1−α)·CBF.")
        if recs.empty:
            st.warning("Tidak ada buku kandidat baru yang tersisa untuk pembaca ini.")
        else:
            render_book_grid(recs, key_prefix="rec_hy", ncols=5, score_col="Skor Hybrid", score_label="Skor hybrid", show_rank=True, show_reason=True)

            left_c, right_c = st.columns([1.45, 1.0], gap="medium")
            with left_c, st.container(border=True):
                st.markdown("**Komposisi skor rekomendasi (CF vs CBF)**")
                st.caption(f"Proporsi aktif: {alpha * 100:.0f}% CF + {(1 - alpha) * 100:.0f}% CBF.")
                labels = [f"{i + 1}. {str(title)[:32]}" for i, title in enumerate(recs["Book-Title"])]
                fig = go.Figure()
                fig.add_bar(y=labels, x=alpha * recs["Skor CF"], name=f"CF (α={alpha:.2f})", orientation="h", marker=dict(color=tokens["primary"], cornerradius=4))
                fig.add_bar(y=labels, x=(1.0 - alpha) * recs["Skor CBF"], name=f"CBF (1−α={1 - alpha:.2f})", orientation="h", marker=dict(color=tokens["accent"], cornerradius=4))
                fig.update_layout(barmode="stack")
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(
                    style_plotly(fig, height=max(320, 29 * len(recs)), show_legend=True, x_title="Kontribusi skor hybrid"),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    alt="Komposisi kontribusi skor Collaborative Filtering dan Content-Based Filtering pada rekomendasi teratas",
                )
            with right_c, st.container(border=True):
                st.markdown("**Peta kecocokan konten vs prediksi rating SVD**")
                st.caption("Kuadran kanan atas menunjukkan kecocokan tinggi dari kedua sisi.")
                fig2 = go.Figure(
                    go.Scatter(
                        x=recs["Skor CBF"],
                        y=recs["Prediksi CF"],
                        mode="markers+text",
                        text=[str(i + 1) for i in range(len(recs))],
                        textposition="middle center",
                        textfont=dict(color="#FFFFFF", size=10),
                        marker=dict(size=22, color=tokens["primary"], line=dict(color=tokens["accent"], width=1.6)),
                        customdata=recs["Book-Title"],
                        hovertemplate="%{customdata}<br>CBF: %{x:.3f} · Prediksi CF: %{y:.2f}/10<extra></extra>",
                    )
                )
                st.plotly_chart(
                    style_plotly(fig2, height=max(320, 29 * len(recs)), x_title="Kemiripan konten (CBF)", y_title="Prediksi rating SVD (1–10)"),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    alt="Peta sebaran kemiripan konten terhadap prediksi rating SVD untuk rekomendasi teratas",
                )

            st.download_button(
                "Unduh daftar rekomendasi (CSV)",
                recs[["ISBN", "Book-Title", "Book-Author", "Prediksi CF", "Skor CF", "Skor CBF", "Skor Hybrid"]].to_csv(index=False).encode("utf-8-sig"),
                f"rekomendasi_user_{uid}.csv",
                "text/csv",
                icon=":material/download:",
            )

else:
    insight_box(
        "Isi <b>usia dan negara</b> untuk pemetaan segmen K-Prototypes. Penulis, penerbit, dekade, dan buku favorit bersifat "
        "opsional untuk memperhalus bobot kemiripan konten TF-IDF (70% preferensi konten + 30% popularitas segmen).",
        title="Cara kerja cold-start",
    )
    pool = cat[cat["in_model"]]
    ctry_opts = country_options()
    author_opts = pool["Book-Author"].value_counts().index.tolist()
    pub_opts = pool["Publisher"].astype(str).value_counts().index.tolist()
    dec_opts = sorted(d for d in pool["Year-Of-Publication"].map(decade_of).unique() if d != "Tidak diketahui")
    pop_books = pool.sort_values("n", ascending=False)
    book_labels = dict(zip(pop_books["ISBN"], pop_books["Book-Title"].str.slice(0, 56) + " — " + pop_books["Book-Author"].astype(str)))

    with st.form("folio_new_user_form", border=True):
        st.markdown("**Profil pembaca baru**")
        a, b, c = st.columns([1.4, 0.8, 1.2])
        name_in = a.text_input("Nama (opsional)", placeholder="Mis. Raka")
        age_in = b.number_input("Usia", min_value=5, max_value=100, value=25)
        country_in = c.selectbox("Negara", ctry_opts + ["Lainnya"], index=ctry_opts.index("USA") if "USA" in ctry_opts else 0)

        a2, b2, c2 = st.columns(3)
        authors_in = a2.multiselect("Penulis favorit", author_opts, max_selections=5, placeholder="Pilih maksimal 5 penulis")
        pubs_in = b2.multiselect("Penerbit favorit", pub_opts, max_selections=5, placeholder="Pilih maksimal 5 penerbit")
        decs_in = c2.multiselect("Dekade terbit", dec_opts, placeholder="Semua dekade")

        a3, b3 = st.columns([3, 1])
        favs_in = a3.multiselect("Buku yang pernah disukai", list(book_labels), format_func=book_labels.get, max_selections=5, placeholder="Cari judul buku...")
        n_new = b3.select_slider("Jumlah buku", [5, 10, 15, 20], value=10)
        submitted = st.form_submit_button("Tampilkan rekomendasi", type="primary", icon=":material/recommend:", width="stretch")

    if submitted:
        st.session_state["folio_new_user_req"] = {
            "nama": name_in.strip(),
            "age": int(age_in),
            "country": country_in,
            "authors": tuple(authors_in),
            "pubs": tuple(pubs_in),
            "decs": tuple(decs_in),
            "favs": tuple(favs_in),
            "n": n_new,
        }

    req = st.session_state.get("folio_new_user_req")
    if not req:
        st.caption("Lengkapi profil di atas lalu tekan Tampilkan rekomendasi.")
    else:
        cl, top_df, has_pref, relaxed = recommend_new_user(
            req["age"], req["country"], req["authors"], req["pubs"], req["decs"], req["favs"], req["n"]
        )
        cu = bundle["cu"]
        seg_df = cu[pd.to_numeric(cu["Cluster"], errors="coerce") == cl] if cu is not None else pd.DataFrame()
        n_pref = len(req["authors"]) + len(req["pubs"]) + len(req["favs"])

        kpi_row([
            {"label": "Segmen K-Prototypes", "value": f"Cluster {cl}", "sub": f"usia {req['age']} th · {req['country']}", "icon": "compass", "tone": "green"},
            {"label": "Ukuran segmen", "value": fmt_short(len(seg_df)), "sub": f"rata-rata usia {pd.to_numeric(seg_df['Age'], errors='coerce').mean():.0f} th" if len(seg_df) else "", "icon": "users", "tone": "cream"},
            {"label": "Preferensi aktif", "value": fmt_id(n_pref), "sub": "penulis · penerbit · buku", "icon": "sliders", "tone": "teal"},
            {"label": "Filter dekade", "value": ", ".join(req["decs"]) if req["decs"] else "Semua", "sub": "rentang tahun terbit", "icon": "clock", "tone": "olive"},
        ])
        if relaxed:
            st.warning("Tidak ada buku pada dekade terpilih sehingga filter dekade dilonggarkan.", icon=":material/info:")
        heading = f"Rekomendasi untuk {req['nama']}" if req["nama"] else f"Rekomendasi pengguna baru · Cluster {cl}"
        sub = "Gabungan 70% kecocokan konten + 30% popularitas segmen." if has_pref else "Diurutkan berdasarkan popularitas Bayesian pada segmen Anda."
        section_header(heading, sub)
        render_book_grid(top_df, key_prefix="rec_nu", ncols=5, score_col="Skor akhir", score_label="Skor akhir", show_rank=True, show_reason=True)
