"""Halaman Klasterisasi — Eksplorasi penuh 105 konfigurasi model FastDTW."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import config
from shared.components import insight_box, kpi_row, page_header, section_header
from shared.theme import PLOTLY_CONFIG, fmt_id
from utils import charts as ch, clustering_engine as ce, model_store as ms
from utils.dashboard_loader import cluster_name, get_active_key, get_result, load_strata_bundle, silhouette_quality

bundle = load_strata_bundle()
res = bundle["res"]
meta = res["metadata"]
cfg = meta["config"]
best = res["best"]
W, codes = bundle["W"], bundle["codes"]

page_header(
    title="Eksplorasi 105 model klasterisasi",
    subtitle="Pilih preset model terbaik atau atur kombinasi representasi, algoritma, dan parameter untuk menginspeksi diagnostik klaster.",
    eyebrow="Strata · Klasterisasi Interaktif",
    badge="6 Algoritma · 3 Representasi",
)

if "strata_shown_key" not in st.session_state:
    st.session_state["strata_shown_key"] = get_active_key(bundle)

active_init = st.session_state["strata_shown_key"]
init_rep, init_algo, init_k, init_extra = active_init.split("|")
st.session_state.setdefault("st_rep", init_rep)
st.session_state.setdefault("st_algo", init_algo)
st.session_state.setdefault("st_k", int(init_k) if init_k and int(init_k) in cfg["K_GRID"] else 3)
st.session_state.setdefault("st_link", init_extra if init_extra in cfg["LINKAGES"] else cfg["LINKAGES"][0])
st.session_state.setdefault("st_eps", int(init_extra) if init_algo == "dbscan" and init_extra else cfg["DBSCAN_EPS_PERCENTILES"][2])


def _apply_preset() -> None:
    choice = st.session_state.get("st_preset")
    if not choice or choice == "Kustom":
        return
    rep_p, algo_p, k_p, extra_p = best[choice].split("|")
    st.session_state["st_rep"] = rep_p
    st.session_state["st_algo"] = algo_p
    if algo_p == "dbscan":
        st.session_state["st_eps"] = int(extra_p)
    else:
        st.session_state["st_k"] = int(k_p)
    if algo_p == "agglomerative":
        st.session_state["st_link"] = extra_p
    st.session_state["strata_shown_key"] = best[choice]
    st.session_state["strata_active_key"] = best[choice]


with st.container(border=True):
    st.selectbox(
        "Preset model terbaik",
        ["Kustom", *[r for r, k in best.items() if k]],
        key="st_preset",
        on_change=_apply_preset,
        format_func=lambda r: "Kustom (atur manual)" if r == "Kustom" else f"Terbaik · {ce.REPRESENTATIONS[r]} ({ms.key_label(best[r]).split(' · ')[0]})",
    )
    c1, c2, c3, c4 = st.columns(4)
    rep = c1.selectbox("Representasi data", list(res["spaces"]), format_func=ce.REPRESENTATIONS.get, key="st_rep")
    algo = c2.selectbox("Algoritma", ms.ALGORITHMS, format_func=ce.ALGORITHMS.get, key="st_algo")
    if algo == "dbscan":
        extra = c3.selectbox("eps (persentil k-dist)", cfg["DBSCAN_EPS_PERCENTILES"], format_func=lambda p: f"Persentil {p}", key="st_eps")
        selected_key = ms.run_key(rep, algo, 0, extra)
    else:
        k_val = c3.select_slider("Jumlah klaster (K)", cfg["K_GRID"], key="st_k")
        extra = c4.selectbox("Linkage", cfg["LINKAGES"], key="st_link") if algo == "agglomerative" else None
        selected_key = ms.run_key(rep, algo, k_val, extra)

    if st.button("Tampilkan hasil konfigurasi", type="primary", icon=":material/play_arrow:"):
        st.session_state["strata_shown_key"] = selected_key
        st.session_state["strata_active_key"] = selected_key

shown_key = st.session_state["strata_shown_key"]
s_rep, s_algo, s_k, s_extra = shown_key.split("|")
r_obj = get_result(bundle, shown_key)
space = res["spaces"][s_rep]
X = bundle["X"][s_rep]
m = r_obj.metrics

kpi_row([
    {"label": "Silhouette (↑)", "value": fmt_id(m["Silhouette"], 3), "sub": silhouette_quality(m["Silhouette"]), "icon": "target", "tone": "green"},
    {"label": "Davies-Bouldin (↓)", "value": fmt_id(m["DBI_MDS"], 3), "sub": "semakin kecil semakin terpisah", "icon": "sliders", "tone": "cream"},
    {"label": "Calinski-Harabasz (↑)", "value": fmt_id(m["CHI_MDS"], 0), "sub": "semakin besar semakin padat", "icon": "bars", "tone": "teal"},
    {"label": "Balance & Klaster", "value": f"{fmt_id(m['Balance'], 2)} · {int(m['Cluster'])}K", "sub": f"cakupan {fmt_id(100 * m['Coverage'], 1)}% · {int(m['Noise'])} noise", "icon": "layers", "tone": "olive"},
])

st.caption(f"Konfigurasi aktif: {ms.key_label(shown_key)} · Pusat: {ce.CENTER_KIND[r_obj.center_kind]}")
if m["Cluster"] < 2:
    st.warning("Konfigurasi ini hanya membentuk satu klaster padat. Pilih persentil eps atau algoritma lain.", icon=":material/info:")

view_tab = st.segmented_control(
    "Panel hasil klasterisasi",
    ["Peta MDS & centroid", "Diagnostik kualitas", "Profil bisnis & anggota", "Peta panas anggota"],
    default="Peta MDS & centroid",
    label_visibility="collapsed",
) or "Peta MDS & centroid"

if view_tab == "Peta MDS & centroid":
    c_opt1, c_opt2 = st.columns([1.2, 1.0], vertical_alignment="center")
    boundary = c_opt1.segmented_control("Batas klaster", ["hull", "none"], default="hull", format_func={"hull": "Convex hull", "none": "Tanpa batas"}.get) or "hull"
    spider = c_opt2.toggle("Tampilkan garis ke pusat klaster", value=False)
    with st.container(border=True):
        st.markdown("**Proyeksi MDS 2D dari matriks FastDTW**")
        st.plotly_chart(
            ch.mds_cluster_figure(
                np.array(space["xy"], dtype=float),
                np.array(space["explained"], dtype=float),
                r_obj.labels,
                codes,
                r_obj.center_xy,
                r_obj.cluster_ids,
                r_obj.medoids,
                boundary=boundary,
                spider=spider,
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Peta proyeksi MDS dua dimensi yang menampilkan persebaran klaster produk dan posisi pusatnya",
        )
    a_c, b_c = st.columns([1.45, 1.0], gap="medium")
    with a_c, st.container(border=True):
        st.markdown("**Kurva seluruh centroid / medoid**")
        if len(r_obj.cluster_ids):
            st.plotly_chart(
                ch.centroid_overlay_figure(r_obj.centers, r_obj.cluster_ids, ce.Y_AXIS_TITLE[s_rep], height=310),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Perbandingan bentuk pola mingguan seluruh pusat klaster dalam satu grafik",
            )
    with b_c, st.container(border=True):
        st.markdown("**Jarak FastDTW antar-pusat klaster**")
        if len(r_obj.cluster_ids) >= 2:
            cnames = [cluster_name(int(c)) for c in r_obj.cluster_ids]
            cdm_df = pd.DataFrame(r_obj.center_dm, index=cnames, columns=cnames)
            st.plotly_chart(
                ch.similarity_heatmap(cdm_df, "Jarak", height=310),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Matriks jarak FastDTW antar pusat klaster",
            )

elif view_tab == "Diagnostik kualitas":
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True):
        st.markdown("**Plot Silhouette per produk**")
        if np.isfinite(m["Silhouette"]):
            st.plotly_chart(
                ch.silhouette_figure(r_obj.silhouette, r_obj.labels, codes),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Diagram batang nilai Silhouette per produk yang diurutkan menurut klaster",
            )
            neg_pct = 100.0 * float(np.nanmean(r_obj.silhouette[r_obj.labels != -1] < 0))
            st.caption(f"{neg_pct:.1f}% produk memiliki Silhouette negatif (berada di perbatasan klaster).")
    with c2, st.container(border=True):
        st.markdown("**Distribusi jarak anggota ke pusat**")
        st.plotly_chart(
            ch.distance_to_center_figure(r_obj.dist_to_center, r_obj.labels),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Sebaran jarak setiap produk terhadap pusat klasternya",
        )

    if s_algo == "agglomerative" and r_obj.linkage is not None:
        with st.container(border=True):
            st.markdown(f"**Dendrogram Hierarchical (linkage {s_extra})**")
            st.plotly_chart(
                ch.dendrogram_figure(r_obj.linkage, int(s_k)),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Dendrogram penggabungan klaster hierarkis beserta garis pemotongan jumlah klaster",
            )
    if s_algo == "dbscan":
        with st.container(border=True):
            st.markdown("**Kurva kNN-distance (diagnostik eps DBSCAN)**")
            st.plotly_chart(
                ch.knn_distance_figure(np.array(space["kdist"], dtype=float), r_obj.eps, cfg["DBSCAN_MIN_SAMPLES"]),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Kurva jarak tetangga terdekat untuk menentukan ambang eps DBSCAN",
            )
    if s_algo != "dbscan":
        with st.container(border=True):
            st.markdown("**Perbandingan jumlah klaster K = 2 sampai 6**")
            nb_rows = [
                {"k": kk, **res["runs"][ms.run_key(s_rep, s_algo, kk, s_extra or None)]["metrics"]}
                for kk in cfg["K_GRID"]
            ]
            st.plotly_chart(
                ch.nbclust_figure(nb_rows, int(s_k)),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Kurva perbandingan Silhouette dan total jarak dalam klaster untuk nilai K dua sampai enam",
            )

elif view_tab == "Profil bisnis & anggota":
    prof = pd.DataFrame(ce.cluster_profile_rows(r_obj, W, codes))
    prof.insert(0, "Nama", prof["Cluster"].map(cluster_name))
    section_header("Ringkasan profil dan aksi bisnis")
    st.dataframe(
        prof[["Nama", "Persona", "Tren", "Jumlah_Produk", "Porsi_Volume_%", "Rata2_Mingguan", "Median_Minggu_Nol", "Perubahan_13mg_%", "Produk_Representatif"]],
        hide_index=True,
        width="stretch",
        column_config={
            "Porsi_Volume_%": st.column_config.ProgressColumn("Porsi volume", format="%.1f%%", min_value=0, max_value=100),
            "Rata2_Mingguan": st.column_config.NumberColumn(format="%.2f"),
            "Perubahan_13mg_%": st.column_config.NumberColumn("Perubahan 13 mg", format="%+.1f%%"),
        },
        alt="Tabel ringkasan profil bisnis dan statistik volume tiap klaster",
    )
    for row in prof.to_dict("records"):
        insight_box(
            f"<b>{row['Persona']} ({row['Jumlah_Produk']} produk · {row['Tren']})</b> — {row['Rekomendasi']}",
            title=row["Nama"],
            tone="accent" if row["Cluster"] % 2 == 1 else "green",
        )

    members = pd.DataFrame({
        "Product_Code": codes,
        "Klaster": [cluster_name(c) for c in r_obj.labels],
        "Total_Volume": W.sum(axis=1),
        "Minggu_Nol": (W == 0).sum(axis=1),
        "Silhouette": r_obj.silhouette,
        "Jarak_ke_Pusat": r_obj.dist_to_center,
    })
    pick_cl = st.selectbox("Saring anggota klaster", sorted(members["Klaster"].unique()))
    st.dataframe(
        members[members["Klaster"] == pick_cl].sort_values("Total_Volume", ascending=False),
        hide_index=True,
        width="stretch",
        height=310,
        alt=f"Daftar produk anggota {pick_cl} beserta volume dan nilai Silhouette",
    )
    st.download_button(
        "Unduh label seluruh produk (CSV)",
        members.to_csv(index=False).encode("utf-8-sig"),
        f"label_{shown_key.replace('|', '_')}.csv",
        "text/csv",
        icon=":material/download:",
    )

else:
    with st.container(border=True):
        st.markdown("**Peta panas anggota klaster**")
        st.caption("Produk dikelompokkan per klaster dan diurutkan berdasarkan volume.")
        st.plotly_chart(
            ch.sales_heatmap_figure(W, X, r_obj.labels, codes, "minmax" if s_rep == "minmax" else ("zscore" if s_rep == "zscore" else "log")),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Peta panas intensitas penjualan mingguan seluruh anggota berdasarkan konfigurasi klaster aktif",
        )
