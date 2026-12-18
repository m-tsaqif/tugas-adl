"""Halaman Ringkasan — Strata Product Sales Clustering."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import adjusted_rand_score

from shared.components import insight_box, kpi_row, page_header, section_header
from shared.theme import PLOTLY_CONFIG, fmt_id, get_tokens
from utils import charts as ch, clustering_engine as ce, data_loader as dl, model_store as ms
from utils.dashboard_loader import cluster_name, get_active_key, get_result, load_strata_bundle, product_cluster_table

bundle = load_strata_bundle()
W, weekly, stats, res, codes = bundle["W"], bundle["weekly"], bundle["stats"], bundle["res"], bundle["codes"]
totals = weekly["Total_Penjualan"].to_numpy()
sorted_totals = np.sort(W.sum(axis=1))[::-1]
top20 = 100.0 * sorted_totals[: round(0.2 * len(sorted_totals))].sum() / sorted_totals.sum()
half = 100.0 * (totals[26:].sum() - totals[:26].sum()) / totals[:26].sum()
story = dl.compute_drop_story(totals)
tokens = get_tokens()

page_header(
    title="Ringkasan pola penjualan 52 minggu",
    subtitle="Klasterisasi deret waktu 811 produk berbasis FastDTW pada tiga representasi data dan enam algoritma.",
    eyebrow="Strata · Sales Transactions W0–W51",
    badge=f"{len(res['runs'])} model dievaluasi",
)

kpi_row([
    {"label": "Total unit terjual", "value": fmt_id(W.sum()), "sub": f"{fmt_id(len(W))} produk · 52 minggu", "icon": "package", "tone": "green"},
    {"label": "Rata-rata per minggu", "value": fmt_id(totals.mean()), "sub": f"puncak W{story['peak']}: {fmt_id(totals.max())} unit", "icon": "chart", "tone": "cream"},
    {"label": "Paruh ke-2 vs ke-1", "value": f"{'+' if half > 0 else '−'}{fmt_id(abs(half), 1)}%", "delta": "W26–W51", "delta_tone": "danger" if half < 0 else "positive", "sub": "dibanding W0–W25", "icon": "bars", "tone": "teal"},
    {"label": "Konsentrasi Pareto", "value": f"{fmt_id(top20, 1)}%", "sub": f"dari 20% produk teratas · {fmt_id(100 * (W == 0).mean(), 1)}% sel nol", "icon": "layers", "tone": "olive"},
])

best_keys = {rep: k for rep, k in res["best"].items() if k}
if best_keys:
    section_header("Model terbaik per representasi", "Dipilih berdasarkan guardrail (Balance >= 0,50, noise <= 30%) dan peringkat rata-rata Silhouette, DBI, CHI.")
    cols = st.columns(len(best_keys), gap="medium")
    for col, (rep, bkey) in zip(cols, best_keys.items()):
        m = res["runs"][bkey]["metrics"]
        with col, st.container(border=True):
            st.caption(ce.REPRESENTATIONS[rep].upper())
            st.markdown(f"**{ms.key_label(bkey).split(' · ')[0]}**")
            st.markdown(f"Silhouette `{m['Silhouette']:.3f}` · Balance `{m['Balance']:.2f}` · `{int(m['Cluster'])}` klaster")
            if st.button("Aktifkan model ini", key=f"ov_pick_{rep}", width="stretch"):
                st.session_state["strata_active_key"] = bkey
                st.session_state["strata_shown_key"] = bkey
                st.rerun()

left_col, right_col = st.columns([1.5, 1.0], gap="medium")
with left_col, st.container(border=True):
    st.markdown("**Perjalanan penjualan mingguan**")
    st.caption("Total seluruh produk disertai rata-rata bergerak 4 minggu; area krem menandai penurunan terdalam.")
    st.plotly_chart(
        ch.weekly_sales_figure(weekly, story["peak"], story["trough"]),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Tren volume penjualan mingguan 811 produk sepanjang minggu nol hingga lima puluh satu",
    )
    insight_box(
        f"Penjualan turun <b>{fmt_id(abs(story['drop']), 1)}%</b> dari W{story['peak']} ke W{story['trough']}, lalu pulih menjadi "
        f"<b>{fmt_id(story['last'])}</b> unit di W51 ({fmt_id(story['recover'], 0)}% dari puncak).",
        title="Dinamika periode",
    )

with right_col, st.container(border=True):
    st.markdown("**Konsentrasi volume (kurva Pareto)**")
    st.caption("Produk diurutkan dari kontribusi volume tertinggi.")
    st.plotly_chart(
        ch.pareto_figure(stats),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Kurva Pareto yang menunjukkan dua puluh persen produk teratas menyumbang sebagian besar volume penjualan",
    )
    insight_box(f"Kelompok <b>20% produk teratas</b> menyumbang <b>{fmt_id(top20, 1)}%</b> dari total unit terjual.", title="Efek Pareto", tone="accent")

active_key = get_active_key(bundle)
res_obj = get_result(bundle, active_key)
labels = res_obj.labels
prof_df = pd.DataFrame(ce.cluster_profile_rows(res_obj, W, codes))

section_header("Profil klaster model aktif", f"Model aktif: {ms.key_label(active_key)}")
c_cols = st.columns(len(prof_df), gap="medium")
for col, row in zip(c_cols, prof_df.to_dict("records")):
    with col, st.container(border=True):
        st.caption(f"{cluster_name(row['Cluster'])} · {row['Persona']}")
        st.metric(
            f"{fmt_id(row['Jumlah_Produk'])} produk",
            f"{fmt_id(row['Porsi_Volume_%'], 1)}% volume",
            f"{row['Tren']}",
        )
        st.caption(f"Rata-rata {fmt_id(row['Rata2_Mingguan'], 2)}/mg · Medoid: {row['Produk_Representatif']}")

a_col, b_col = st.columns(2, gap="medium")
with a_col, st.container(border=True):
    st.markdown("**Pola rata-rata mingguan per klaster**")
    if len(res_obj.cluster_ids):
        centers = np.stack([W[labels == cid].mean(axis=0) for cid in res_obj.cluster_ids])
        st.plotly_chart(
            ch.centroid_overlay_figure(centers, res_obj.cluster_ids, "Unit terjual rata-rata"),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Kurva rata-rata penjualan mingguan untuk setiap klaster pada model aktif",
        )
with b_col, st.container(border=True):
    st.markdown("**Rata-rata penjualan vs variasi (CV)**")
    st.plotly_chart(
        ch.mean_cv_figure(W, codes, labels),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Sebaran rata-rata penjualan mingguan terhadap koefisien variasi produk per klaster",
    )

with st.container(border=True):
    st.markdown("**Inspeksi produk teratas per klaster**")
    cl_options = {f"{cluster_name(r['Cluster'])} · {r['Persona']}": int(r["Cluster"]) for r in prof_df.to_dict("records")}
    c_tbl, c_plot = st.columns([1.05, 1.2], gap="medium")
    with c_tbl:
        picked_cl = st.selectbox("Pilih klaster", list(cl_options), key="ov_cl_pick")
        cid = cl_options[picked_cl]
        tbl = product_cluster_table(W, codes, labels == cid)
        st.dataframe(
            tbl.head(15),
            hide_index=True,
            width="stretch",
            height=300,
            column_config={
                "Rata-rata/minggu": st.column_config.NumberColumn(format="%.2f"),
                "Variasi (CV)": st.column_config.NumberColumn(format="%.2f"),
                "Tren/minggu": st.column_config.NumberColumn(format="%+.2f"),
                "Pola": st.column_config.LineChartColumn(width="small"),
            },
            alt="Lima belas produk teratas pada klaster terpilih beserta sparkline pola mingguan",
        )
    with c_plot:
        prod_opts = tbl["Produk"].tolist()
        picked_prod = st.selectbox("Lihat deret mingguan produk", prod_opts, key=f"ov_prod_{cid}")
        if picked_prod in prod_opts:
            idx_p = int(np.flatnonzero(codes == picked_prod)[0])
            st.plotly_chart(
                ch.product_series_figure(W[idx_p], picked_prod, ch.cluster_color(cid, tokens)),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt=f"Deret penjualan mingguan produk {picked_prod} selama lima puluh dua minggu",
            )

c_top, c_ari = st.columns([1.35, 1.0], gap="medium")
with c_top, st.container(border=True):
    st.markdown("**10 produk dengan volume tertinggi**")
    st.plotly_chart(
        ch.top_products_figure(stats, dict(zip(codes, labels)), 10),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Sepuluh produk dengan total volume penjualan tertinggi diwarnai berdasarkan klaster",
    )
with c_ari, st.container(border=True):
    st.markdown("**Kesamaan partisi antar representasi (ARI)**")
    if len(best_keys) >= 2:
        rnames = [ce.REPRESENTATIONS[x].split(" (")[0] for x in best_keys]
        ari_df = pd.DataFrame(
            [[adjusted_rand_score(res["runs"][best_keys[x]]["labels"], res["runs"][best_keys[y]]["labels"]) for y in best_keys] for x in best_keys],
            index=rnames,
            columns=rnames,
        )
        st.plotly_chart(
            ch.similarity_heatmap(ari_df, "ARI", height=330),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Matriks Adjusted Rand Index yang membandingkan kesamaan partisi model terbaik antar tiga representasi",
        )
