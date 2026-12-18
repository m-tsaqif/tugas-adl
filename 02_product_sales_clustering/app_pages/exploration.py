"""Halaman Eksplorasi Data — Peta panas 811 produk dan pembanding skala representasi."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from shared.components import page_header
from shared.theme import PLOTLY_CONFIG, fmt_id, get_tokens
from utils import charts as ch, clustering_engine as ce, model_store as ms
from utils.dashboard_loader import cluster_name, get_active_key, load_strata_bundle

bundle = load_strata_bundle()
W, stats, codes, res = bundle["W"], bundle["stats"], bundle["codes"], bundle["res"]
active_key = get_active_key(bundle)
labels = np.asarray(res["runs"][active_key]["labels"])
tokens = get_tokens()

page_header(
    title="Eksplorasi data penjualan produk",
    subtitle="Inspeksi peta panas seluruh 811 produk, perbandingan antar skala representasi, dan hubungan aktivitas terhadap volume.",
    eyebrow="Strata · Eksplorasi Data",
    badge=ms.key_label(active_key).split(" · ")[0],
)

with st.container(border=True):
    h1, h2 = st.columns([2.6, 1.4], vertical_alignment="center")
    h1.markdown(f"**Peta panas {len(codes)} produk × 52 minggu**")
    h1.caption(f"Diurutkan berdasarkan klaster model aktif ({ms.key_label(active_key)}) dan total volume.")
    heat_choice = h2.segmented_control(
        "Skala warna peta panas",
        ["Min-Max", "Scale (z-score)", "Log data asli"],
        default="Min-Max",
        label_visibility="collapsed",
    ) or "Min-Max"
    heat_key = {"Min-Max": "minmax", "Scale (z-score)": "zscore"}.get(heat_choice, "log")
    st.plotly_chart(
        ch.sales_heatmap_figure(W, bundle["X"]["zscore" if heat_key == "zscore" else "minmax"], labels, codes, heat_key),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Peta panas penjualan 811 produk sepanjang lima puluh dua minggu yang dikelompokkan berdasarkan klaster",
    )

left_c, right_c = st.columns([1.55, 1.0], gap="medium")
with left_c, st.container(border=True):
    c1, c2, c3 = st.columns([1.0, 1.0, 1.35])
    code_list = codes.tolist()
    prod = c1.selectbox("Produk utama", code_list, key="ex_prod")
    cmp_prod = c2.selectbox("Produk pembanding", ["Tidak ada", *code_list], key="ex_cmp")
    scale_label = c3.segmented_control(
        "Representasi seri",
        ["Data asli", "Min-Max", "Scale"],
        default="Data asli",
        label_visibility="collapsed",
    ) or "Data asli"
    rep_key = {"Data asli": "original", "Min-Max": "minmax", "Scale": "zscore"}[scale_label]

    idx_p = code_list.index(prod)
    series_main = bundle["X"][rep_key][idx_p]
    compare_pair = None
    if cmp_prod != "Tidak ada":
        compare_pair = (cmp_prod, bundle["X"][rep_key][code_list.index(cmp_prod)])
    st.plotly_chart(
        ch.product_series_figure(series_main, prod, tokens["primary"], compare=compare_pair, y_title=ce.Y_AXIS_TITLE[rep_key]),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt=f"Deret mingguan produk {prod} pada representasi {scale_label}",
    )

with right_c, st.container(border=True):
    st.markdown(f"**Keanggotaan klaster · {prod}**")
    st.caption("Posisi produk pada model terbaik dari masing-masing representasi.")
    rows = []
    for rep, bkey in res["best"].items():
        if bkey:
            run = res["runs"][bkey]
            rows.append({
                "Representasi": ce.REPRESENTATIONS[rep],
                "Model": ms.key_label(bkey).split(" · ")[0],
                "Klaster": cluster_name(run["labels"][idx_p]),
                "Silhouette": run["silhouette"][idx_p],
            })
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={"Silhouette": st.column_config.NumberColumn(format="%.3f")},
        alt=f"Ringkasan penetapan klaster untuk produk {prod} pada ketiga representasi",
    )
    stat_row = stats.iloc[idx_p]
    m1, m2 = st.columns(2)
    m1.metric("Total volume", fmt_id(stat_row["Total volume"]))
    m2.metric("Minggu nol", f"{int(stat_row['Minggu nol'])} / 52")

a_col, b_col = st.columns(2, gap="medium")
with a_col, st.container(border=True):
    st.markdown("**Aktivitas mingguan vs total volume**")
    st.plotly_chart(
        ch.activity_volume_scatter(stats, labels),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Sebaran persentase minggu aktif terhadap total volume penjualan berskala logaritmik",
    )
with b_col, st.container(border=True):
    st.markdown("**Distribusi total volume (skala log10)**")
    st.plotly_chart(
        ch.volume_hist_figure(stats),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Histogram logaritmik distribusi total volume lima puluh dua minggu seluruh produk",
    )
