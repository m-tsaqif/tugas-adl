"""Halaman Evaluasi & Segmentasi — Perbandingan CF, tuning alpha hybrid, dan K-Prototypes."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from shared.components import insight_box, kpi_row, page_header, section_header
from shared.theme import PLOTLY_CONFIG, fmt_id, fmt_short, get_tokens, style_plotly
from utils.charts import alpha_curve_figure, cf_comparison_figure, donut_chart
from utils.data_loader import load_bundle
from utils.recommender import render_book_grid

bundle = load_bundle()
tokens = get_tokens()

page_header(
    title="Evaluasi model & segmentasi pembaca",
    subtitle="Evaluasi kualitas prediksi rating SVD, penentuan bobot hybrid alpha (NDCG@10), dan profil klaster K-Prototypes.",
    eyebrow="Folio · Evaluasi & Klasterisasi",
    badge="SVD · Hybrid · K-Prototypes",
)

section = st.segmented_control(
    "Fokus evaluasi",
    ["Evaluasi model hybrid", "Segmentasi K-Prototypes"],
    default="Evaluasi model hybrid",
    label_visibility="collapsed",
) or "Evaluasi model hybrid"

if section == "Evaluasi model hybrid":
    cmp_df = bundle["cmp"]
    alpha_df = bundle["alpha"].sort_values("alpha")
    best_cf = cmp_df.sort_values("RMSE").iloc[0]
    best_alpha_row = alpha_df.loc[alpha_df["NDCG@10"].idxmax()] if "NDCG@10" in alpha_df.columns else alpha_df.iloc[0]

    kpi_row([
        {"label": "Model CF terpilih", "value": str(best_cf["Model"]), "sub": f"RMSE {best_cf['RMSE']:.3f} · MAE {best_cf['MAE']:.3f}", "icon": "award", "tone": "green"},
        {"label": "Bobot α optimum", "value": fmt_id(float(best_alpha_row["alpha"]), 1), "sub": f"CF {best_alpha_row['alpha'] * 100:.0f}% · CBF {(1 - best_alpha_row['alpha']) * 100:.0f}%", "icon": "sliders", "tone": "cream"},
        {"label": "NDCG@10 puncak", "value": f"{best_alpha_row.get('NDCG@10', 0):.3f}", "sub": "kualitas urutan Top-10", "icon": "target", "tone": "teal"},
        {"label": "HitRate@10", "value": f"{best_alpha_row.get('HitRate@10', 0) * 100:.1f}%", "sub": f"{int(best_alpha_row.get('Evaluated Users', 0))} pengguna uji", "icon": "check", "tone": "olive"},
    ])

    c1, c2 = st.columns([1.0, 1.45], gap="medium")
    with c1, st.container(border=True):
        st.markdown("**Perbandingan model Collaborative Filtering**")
        st.caption("Galat prediksi pada skala rating 1–10 (semakin rendah semakin akurat).")
        st.plotly_chart(
            cf_comparison_figure(cmp_df),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Perbandingan RMSE dan MAE antara model SVD dan KNNWithMeans",
        )
        insight_box(
            f"<b>{best_cf['Model']}</b> menghasilkan galat lebih rendah dengan rata-rata selisih prediksi sekitar <b>{best_cf['MAE']:.2f}</b> poin.",
            title="Keputusan CF",
        )

    with c2, st.container(border=True):
        st.markdown("**Kurva evaluasi bobot hybrid (α)**")
        metric_opts = [m for m in ["NDCG@10", "HitRate@10", "Precision@10", "Recall@10"] if m in alpha_df.columns]
        chosen_metric = st.segmented_control("Metrik ranking", metric_opts, default=metric_opts[0], label_visibility="collapsed") or metric_opts[0]
        st.plotly_chart(
            alpha_curve_figure(alpha_df, chosen_metric),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt=f"Perubahan nilai {chosen_metric} pada berbagai kombinasi bobot hybrid alpha",
        )
        insight_box(
            f"Nilai <b>α = {best_alpha_row['alpha']:.1f}</b> memaksimalkan <b>NDCG@10 ({best_alpha_row['NDCG@10']:.3f})</b>, menegaskan peran dominan kemiripan konten saat dikombinasikan dengan CF.",
            title="Penyetelan bobot",
            tone="accent",
        )

    section_header("Tabel evaluasi lengkap setiap bobot α")
    st.dataframe(alpha_df, hide_index=True, width="stretch", alt="Tabel hasil evaluasi metrik Top-10 untuk setiap bobot alpha hybrid")

else:
    cu = bundle["cu"]
    pb = bundle["pb"]
    if cu is None or pb is None:
        st.info("Berkas segmentasi K-Prototypes (`cluster_users.csv` dan `popular_books.csv`) belum ditemukan di folder dataset/.")
    else:
        cu_valid = cu.copy()
        cu_valid["Cluster"] = pd.to_numeric(cu_valid["Cluster"], errors="coerce")
        cu_valid["Age"] = pd.to_numeric(cu_valid["Age"], errors="coerce")
        cu_valid = cu_valid.dropna(subset=["Cluster"])
        prof = cu_valid.groupby("Cluster").agg(
            n=("User-ID", "size"),
            age=("Age", "mean"),
            ctry=("Country_Cluster", lambda s: s.mode().iloc[0] if len(s.mode()) else "–"),
        )
        kpi_cards = []
        tones = ["green", "cream", "teal", "olive"]
        for idx, (cid, row) in enumerate(prof.iterrows()):
            kpi_cards.append({
                "label": f"Cluster {int(cid)}",
                "value": fmt_short(int(row["n"])),
                "sub": f"usia rata-rata {row['age']:.0f} th · dominan {row['ctry']}",
                "icon": "users",
                "tone": tones[idx % len(tones)],
            })
        kpi_row(kpi_cards)

        c1, c2 = st.columns([1.0, 1.45], gap="medium")
        with c1, st.container(border=True):
            st.markdown("**Proporsi anggota tiap segmen**")
            st.plotly_chart(
                donut_chart([f"Cluster {int(c)}" for c in prof.index], prof["n"].tolist(), f"<b>{fmt_short(len(cu_valid))}</b><br>pengguna"),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Proporsi jumlah pengguna pada setiap klaster K-Prototypes",
            )
        with c2, st.container(border=True):
            st.markdown("**Sebaran usia per segmen**")
            fig_age = go.Figure()
            for idx, cid in enumerate(prof.index):
                ages = cu_valid.loc[(cu_valid["Cluster"] == cid) & cu_valid["Age"].between(5, 100), "Age"]
                fig_age.add_histogram(
                    x=ages, name=f"Cluster {int(cid)}",
                    xbins=dict(start=5, end=100, size=5),
                    marker=dict(color=tokens["series"][idx % len(tokens["series"])]),
                    opacity=0.78,
                )
            fig_age.update_layout(barmode="overlay")
            st.plotly_chart(
                style_plotly(fig_age, height=290, show_legend=True, x_title="Usia (tahun)", y_title="Pengguna"),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Histogram distribusi usia pembaca yang membedakan segmen klaster K-Prototypes",
            )
            insight_box("Usia menjadi pembeda utama antar klaster K-Prototypes karena sebaran negara didominasi Amerika Serikat di seluruh segmen.", title="Karakteristik segmen")

        with st.container(border=True):
            st.markdown("**Komposisi negara per segmen (%)**")
            top_c = (
                cu_valid[~cu_valid["Country_Cluster"].isin(["Unknown"])]
                .groupby(["Cluster", "Country_Cluster"]).size()
                .groupby(level=0, group_keys=False).apply(lambda s: s / s.sum() * 100.0)
                .rename("pct").reset_index()
            )
            keep = top_c.groupby("Country_Cluster")["pct"].mean().nlargest(7).index.tolist()
            fig_c = go.Figure()
            for idx, cid in enumerate(prof.index):
                sub_c = top_c[(top_c["Cluster"] == cid) & top_c["Country_Cluster"].isin(keep)].set_index("Country_Cluster").reindex(keep)
                fig_c.add_bar(x=keep, y=sub_c["pct"], name=f"Cluster {int(cid)}", marker=dict(color=tokens["series"][idx % len(tokens["series"])], cornerradius=5))
            fig_c.update_layout(barmode="group")
            fig_c.update_yaxes(ticksuffix="%")
            st.plotly_chart(
                style_plotly(fig_c, height=300, show_legend=True, y_title="Persentase anggota (%)"),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Perbandingan persentase tujuh negara terbanyak pada setiap klaster pengguna",
            )

        section_header("Top 5 buku favorit per segmen", "Berdasarkan Bayesian Weighted Rating di dalam masing-masing klaster.")
        for cid in prof.index:
            st.markdown(f"**Cluster {int(cid)}** · rata-rata usia {prof.loc[cid, 'age']:.0f} tahun")
            seg_top = pb[pd.to_numeric(pb["Cluster"], errors="coerce") == cid].sort_values("Skor_Buku", ascending=False).head(5)
            render_book_grid(seg_top, key_prefix=f"eval_seg_{int(cid)}", ncols=5, score_col="Skor_Buku", score_label="Skor segmen", show_rank=True)
