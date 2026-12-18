"""Halaman Analisis Jarak — Perbandingan Euclidean, DTW, dan FastDTW antar produk."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from shared.components import kpi_row, page_header
from shared.theme import PLOTLY_CONFIG, fmt_id
from utils import charts as ch, clustering_engine as ce
from utils.dashboard_loader import load_strata_bundle

bundle = load_strata_bundle()
codes = bundle["codes"].tolist()
radius = int(bundle["res"]["metadata"]["distance"]["radius"])

page_header(
    title="Analisis jarak & penyejajaran FastDTW",
    subtitle="Bandingkan jarak Euclidean, DTW penuh, dan FastDTW pada dua produk pilihan beserta jalur pergeseran minggunya.",
    eyebrow="Strata · Metrik Jarak",
    badge=f"FastDTW radius = {radius}",
)

with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    rep = c1.selectbox("Representasi data", list(bundle["X"]), format_func=ce.REPRESENTATIONS.get, key="dj_rep")
    pa = c2.selectbox("Produk A", codes, index=0, key="dj_a")
    pb = c3.selectbox("Produk B", codes, index=1, key="dj_b")

X = bundle["X"][rep]
ia, ib = codes.index(pa), codes.index(pb)
eu = float(np.sqrt(((X[ia] - X[ib]) ** 2).sum()))
d_dtw, _, cost = ce.dtw_pair(X[ia], X[ib], None)
d_fast, path_fast, engine_name = ce.fastdtw_pair(X[ia], X[ib], radius)
shifted = int((path_fast[:, 0] != path_fast[:, 1]).sum())

kpi_row([
    {"label": "Jarak Euclidean", "value": fmt_id(eu, 3), "sub": "pasangan minggu 1-ke-1 kaku", "icon": "sliders", "tone": "olive"},
    {"label": "DTW eksak penuh", "value": fmt_id(d_dtw, 3), "sub": "jalur optimal tanpa batas pita", "icon": "wave", "tone": "green"},
    {"label": f"FastDTW (r = {radius})", "value": fmt_id(d_fast, 3), "sub": engine_name, "icon": "target", "tone": "cream"},
    {"label": "Langkah bergeser", "value": f"{shifted} / {len(path_fast)}", "sub": "pasangan minggu di luar diagonal", "icon": "chart", "tone": "teal"},
])

left_c, right_c = st.columns([1.3, 1.0], gap="medium")
with left_c, st.container(border=True):
    st.markdown(f"**Penyejajaran minggu FastDTW ({pa} vs {pb})**")
    st.caption("Garis penghubung miring menandakan pergeseran fase waktu yang ditoleransi oleh FastDTW.")
    st.plotly_chart(
        ch.dtw_alignment_figure(X[ia], X[ib], path_fast, pa, pb, ce.Y_AXIS_TITLE[rep]),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt=f"Visualisasi penyejajaran minggu FastDTW antara produk {pa} dan produk {pb}",
    )
with right_c, st.container(border=True):
    st.markdown("**Matriks biaya kumulatif & lintasan jalur**")
    st.caption("Garis krem adalah lintasan FastDTW; garis putus merah adalah diagonal Euclidean.")
    st.plotly_chart(
        ch.dtw_cost_figure(cost, path_fast, pa, pb),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt=f"Matriks biaya kumulatif DTW dengan jalur FastDTW antara produk {pa} dan produk {pb}",
    )

with st.container(border=True):
    st.markdown(f"**10 produk paling mirip dengan {pa}**")
    st.caption(f"Dihitung menggunakan FastDTW (r={radius}) pada representasi {ce.REPRESENTATIONS[rep]}.")
    dists = np.array([ce.fastdtw_pair(X[ia], X[j], radius)[0] for j in range(len(X))])
    eu_all = np.sqrt(((X - X[ia]) ** 2).sum(axis=1))
    top_sim = (
        pd.DataFrame({
            "Produk": codes,
            "FastDTW": dists,
            "Euclidean": eu_all,
            "Total volume": bundle["W"].sum(axis=1),
            "Pola": [row.tolist() for row in X],
        })
        .drop(index=ia)
        .nsmallest(10, "FastDTW")
    )
    st.dataframe(
        top_sim,
        hide_index=True,
        width="stretch",
        column_config={
            "FastDTW": st.column_config.NumberColumn(format="%.3f"),
            "Euclidean": st.column_config.NumberColumn(format="%.3f"),
            "Pola": st.column_config.LineChartColumn(width="medium"),
        },
        alt=f"Sepuluh produk dengan jarak FastDTW terkecil terhadap produk {pa}",
    )
