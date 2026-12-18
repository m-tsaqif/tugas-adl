"""Halaman Eksplorasi Data — Audit dataset mentah Book-Crossing vs data model."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from shared.components import horizontal_bar_card, insight_box, kpi_row, page_header, section_header, step_cards
from shared.theme import PLOTLY_CONFIG, fmt_id, fmt_short, get_tokens, style_plotly
from utils.charts import bar_chart, donut_chart, hbar_chart, lorenz_figure
from utils.data_loader import load_bundle
from utils.recommender import compute_model_eda

bundle = load_bundle()
raw_eda = bundle["eda"]
meta = bundle["meta"]
tokens = get_tokens()

page_header(
    title="Eksplorasi data Book-Crossing",
    subtitle="Audit kualitas dataset mentah dibandingkan dengan himpunan data terfilter yang digunakan melatih model.",
    eyebrow="Folio · Analisis Data Eksploratif",
    badge="Raw vs Model Scope",
)

scopes = (["Seluruh dataset Book-Crossing"] if raw_eda else []) + ["Data terfilter model"]
scope = st.segmented_control("Cakupan data", scopes, default=scopes[0], label_visibility="collapsed") or scopes[0]
is_raw = scope == "Seluruh dataset Book-Crossing"
if is_raw:
    E, bm = raw_eda, bundle["eda_books"]
    st.caption("Ringkasan menyeluruh dari 1,15 juta interaksi mentah Book-Crossing.")
else:
    E, bm = compute_model_eda()
    st.caption(
        f"Data latih model: pembaca >= {meta.get('min_user_ratings', 20)} rating dan buku >= {meta.get('min_book_ratings', 10)} rating eksplisit."
    )

kpi_row([
    {"label": "ISBN katalog", "value": fmt_short(E["n_books"]), "sub": f"{fmt_short(E['n_books_explicit'])} punya rating eksplisit", "icon": "book", "tone": "green"},
    {"label": "Profil pembaca", "value": fmt_short(E["n_users"]), "sub": f"{fmt_short(E['n_users_explicit'])} aktif memberi rating", "icon": "users", "tone": "cream"},
    {"label": "Interaksi valid", "value": fmt_short(E["n_ratings"]), "sub": f"{E['n_explicit'] / max(E['n_ratings'], 1) * 100:.0f}% eksplisit (1–10)", "icon": "database", "tone": "teal"},
    {"label": "Rata-rata rating", "value": f"{fmt_id(E['mean_rating'], 2)}/10", "sub": f"kepadatan matriks {E['density']:.4f}%", "icon": "star", "tone": "olive"},
])

view_sec = st.segmented_control(
    "Bagian EDA",
    ["Ringkasan & aktivitas", "Jelajahi buku", "Profil pembaca", "Kualitas & cakupan"],
    default="Ringkasan & aktivitas",
    label_visibility="collapsed",
) or "Ringkasan & aktivitas"

if view_sec == "Ringkasan & aktivitas":
    c1, c2 = st.columns([1.0, 1.5], gap="medium")
    with c1, st.container(border=True):
        st.markdown("**Komposisi umpan balik**")
        if E["n_implicit"]:
            exp_pct = 100.0 * E["n_explicit"] / max(E["n_ratings"], 1)
            fig = donut_chart(["Implisit (0)", "Eksplisit (1–10)"], [E["n_implicit"], E["n_explicit"]], f"<b>{exp_pct:.0f}%</b><br>eksplisit")
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, alt="Komposisi rating implisit nol versus rating eksplisit satu hingga sepuluh")
            insight_box(
                f"Sebanyak <b>{100 - exp_pct:.0f}%</b> interaksi bernilai 0 (implisit). Nilai nol bukan penilaian buruk sehingga dipisahkan dari pelatihan SVD.",
                title="Temuan",
            )
        else:
            st.caption("Seluruh interaksi pada cakupan model adalah rating eksplisit (1–10).")
            rd = E["rating_dist"]
            s5 = {f"{k} bintang": 0 for k in range(5, 0, -1)}
            for score_s, cnt in rd.items():
                star_idx = int((int(score_s) + 1) // 2)
                s5[f"{star_idx} bintang"] += cnt
            tot = max(sum(s5.values()), 1)
            horizontal_bar_card(
                [{"label": k, "value": v, "text": f"{100 * v / tot:.1f}%"} for k, v in s5.items()],
                max_val=tot,
                caption="Konversi skala 1–10 ke rentang 1–5.",
            )

    with c2, st.container(border=True):
        st.markdown("**Sebaran skor rating eksplisit (1–10)**")
        rd = E["rating_dist"]
        peak_score = max(rd, key=rd.get)
        hi_share = 100.0 * sum(v for k, v in rd.items() if int(k) >= 7) / max(sum(rd.values()), 1)
        st.plotly_chart(
            bar_chart(list(rd.keys()), list(rd.values()), highlight=peak_score, height=295, x_title="Nilai rating", y_title="Jumlah"),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Distribusi frekuensi rating eksplisit skala satu sampai sepuluh yang didominasi skor tujuh ke atas",
        )
        insight_box(
            f"Skor <b>{peak_score}</b> paling dominan dan <b>{hi_share:.0f}%</b> rating bernilai >= 7, menunjukkan kecenderungan <i>positivity bias</i>.",
            title="Distribusi",
            tone="accent",
        )

    c3, c4 = st.columns(2, gap="medium")
    with c3, st.container(border=True):
        st.markdown("**Distribusi aktivitas per profil pembaca**")
        act = E["activity"]
        st.plotly_chart(
            bar_chart(list(act.keys()), list(act.values()), highlight=max(act, key=act.get), height=300, x_title="Jumlah interaksi", y_title="Profil"),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Jumlah profil pembaca menurut kelompok banyaknya interaksi",
        )
    with c4, st.container(border=True):
        st.markdown("**Kurva Lorenz konsentrasi aktivitas**")
        st.plotly_chart(
            lorenz_figure(E.get("lorenz", []), height=300),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Kurva Lorenz yang menunjukkan satu persen pembaca teraktif menyumbang porsi interaksi sangat besar",
        )
        insight_box(f"Hanya <b>1%</b> pembaca teraktif menyumbang <b>{E['top1_share']:.0f}%</b> total interaksi.", title="Konsentrasi")

    c5, c6 = st.columns(2, gap="medium")
    with c5, st.container(border=True):
        st.markdown("**Long-tail rating eksplisit per buku**")
        bb = E["book_bins"]
        st.plotly_chart(
            bar_chart(list(bb.keys()), list(bb.values()), highlight=max(bb, key=bb.get), height=295, x_title="Rating per buku", y_title="Jumlah ISBN"),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Distribusi long-tail banyaknya rating eksplisit per judul buku",
        )
    with c6, st.container(border=True):
        st.markdown("**Corong penyaringan ke data model**")
        fig_f = go.Figure(
            go.Funnel(
                y=["Semua interaksi", "Rating eksplisit", "Data latih model"],
                x=[E["n_ratings"], E["n_explicit"], int(meta.get("n_model_ratings", len(bundle["ratings"])))],
                textinfo="value+percent initial",
                marker=dict(color=[tokens["olive"], tokens["primary"], tokens["accent"]]),
            )
        )
        st.plotly_chart(
            style_plotly(fig_f, height=295),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Corong penyaringan dari seluruh interaksi mentah menuju data eksplisit dan data latih model",
        )

elif view_sec == "Jelajahi buku":
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([2.0, 1.0, 1.0, 1.3])
        q = f1.text_input("Filter buku", placeholder="Judul, penulis, atau penerbit...", key="folio_eda_q")
        min_r = f2.selectbox("Minimal rating", [10, 30, 50, 100] if is_raw else [0, 10, 30, 50, 100], index=1)
        top_k = f3.selectbox("Jumlah di grafik", [5, 10, 15], index=1)
        order = f4.selectbox("Urutkan menurut", ["Skor berbobot", "Rating eksplisit", "Interaksi", "Rata-rata"])

    view = bm[bm["Rating eksplisit"] >= min_r].copy()
    if q.strip():
        kw = q.strip()
        view = view[
            view["Book-Title"].astype(str).str.contains(kw, case=False, regex=False, na=False)
            | view["Book-Author"].astype(str).str.contains(kw, case=False, regex=False, na=False)
            | view["Publisher"].astype(str).str.contains(kw, case=False, regex=False, na=False)
        ]
    view = view.sort_values([order, "Rating eksplisit"], ascending=[False, False])
    if view.empty:
        st.info("Tidak ada buku yang memenuhi filter saat ini.")
    else:
        top_v = view.dropna(subset=[order]).head(top_k)
        lbl = (top_v["Book-Title"].astype(str).str.slice(0, 36) + " · " + top_v["ISBN"].str[-4:]).tolist()
        fmt_fn = (lambda v: f"{v:,.0f}") if order in ("Interaksi", "Rating eksplisit") else (lambda v: f"{v:.2f}")
        with st.container(border=True):
            st.markdown(f"**Top {len(top_v)} buku berdasarkan {order.lower()}**")
            st.plotly_chart(
                hbar_chart(lbl, top_v[order].round(2).tolist(), fmt_fn=fmt_fn),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt=f"Peringkat buku teratas berdasarkan {order.lower()}",
            )
        cols = [c for c in ["ISBN", "Book-Title", "Book-Author", "Publisher", "Year-Of-Publication", "Interaksi", "Rating eksplisit", "Rata-rata", "Skor berbobot"] if c in view.columns]
        st.dataframe(view[cols].head(400), hide_index=True, width="stretch", height=340, alt="Tabel eksplorasi metrik rating katalog buku")

    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True):
        st.markdown("**Penulis dengan pembaca unik terbanyak**")
        au = E["authors"]
        st.plotly_chart(
            hbar_chart([r["author"] for r in au], [r["readers"] for r in au]),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Sepuluh penulis dengan jumlah pembaca unik terbanyak",
        )
    with c2, st.container(border=True):
        st.markdown("**Penerbit dengan pembaca unik terbanyak**")
        pub = E["publishers"]
        st.plotly_chart(
            hbar_chart([r["publisher"] for r in pub], [r["readers"] for r in pub]),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Sepuluh penerbit dengan jumlah pembaca unik terbanyak",
        )

elif view_sec == "Profil pembaca":
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True):
        st.markdown("**Distribusi usia pembaca (5–100 tahun)**")
        ah = E["age_hist"]
        if sum(ah.values()):
            xs = [int(k) + 2.5 for k in ah]
            ys = list(ah.values())
            fig = go.Figure(
                go.Bar(
                    x=xs, y=ys, width=4.4,
                    marker=dict(color=[tokens["accent"] if 25 <= int(k) < 40 else tokens["primary"] for k in ah], cornerradius=4),
                    hovertemplate="Usia %{x:.0f}<br><b>%{y:,.0f}</b> profil<extra></extra>",
                )
            )
            fig.add_vline(x=E["age_median"], line_dash="dot", line_color=tokens["danger"], annotation_text=f"Median {E['age_median']:.0f} th")
            st.plotly_chart(
                style_plotly(fig, height=320, x_title="Usia (tahun)", y_title="Jumlah profil"),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Histogram distribusi usia pembaca pada rentang lima hingga seratus tahun",
            )
            insight_box(f"Usia kosong pada <b>{E['age_missing'] * 100:.0f}%</b> profil dan {fmt_id(E['age_out'])} baris di luar rentang wajar.", title="Kualitas usia")
        else:
            st.info("Data usia tidak tersedia pada cakupan ini.")
    with c2, st.container(border=True):
        st.markdown("**Negara asal pembaca terbanyak**")
        cc = E["countries"]
        st.plotly_chart(
            hbar_chart(list(cc.keys()), list(cc.values()), height=320),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Distribusi negara asal pembaca terbanyak dengan dominasi Amerika Serikat",
        )
        insight_box(f"{fmt_id(E['country_unknown'])} profil tidak mencantumkan negara yang jelas dan dikelompokkan sebagai Other saat klasterisasi.", title="Sebaran geografis", tone="accent")

else:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        section_header("Cakupan data", "Persentase kecocokan interaksi dan ketersediaan rating eksplisit.")
        horizontal_bar_card(
            [{"label": k, "value": v, "text": f"{v:.1f}%"} for k, v in E["coverage"].items()],
            max_val=100.0,
            caption=f"Kepadatan matriks eksplisit: {E['density']:.4f}%.",
        )
    with c2:
        section_header("Audit anomali preprocessing", "Temuan anomali yang ditangani sebelum pelatihan model.")
        audit_rows = [{"Pemeriksaan": k, "Jumlah": int(v), "Status": "Bersih" if v == 0 else "Ditangani"} for k, v in E["audit"].items()]
        st.dataframe(audit_rows, hide_index=True, width="stretch", alt="Ringkasan hasil audit kebersihan data Book-Crossing")

    section_header("Implikasi terhadap desain sistem")
    step_cards([
        ("01", "Pisahkan sinyal implisit", "Rating 0 diperlakukan sebagai interaksi implisit dan dikeluarkan dari pelatihan prediksi rating SVD."),
        ("02", "Skor Bayesian", "Peringkat buku menyertakan jumlah penilai agar judul dengan sedikit rating tidak mendominasi."),
        ("03", "Jalur cold-start", "Pengguna tanpa riwayat dilayani oleh segmentasi K-Prototypes dan preferensi konten TF-IDF."),
        ("04", "Hibridisasi CF + CBF", "Filter aktivitas memadatkan matriks SVD, sementara CBF menutup celah buku long-tail."),
    ])
