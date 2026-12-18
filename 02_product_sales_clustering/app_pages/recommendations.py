"""Halaman Rekomendasi Model — Perbandingan guardrail dan seluruh 105 konfigurasi."""
from __future__ import annotations

import pandas as pd
import streamlit as st
from sklearn.metrics import adjusted_rand_score

import config
from shared.components import page_header, section_header
from shared.theme import PLOTLY_CONFIG
from utils import charts as ch, clustering_engine as ce, model_store as ms
from utils.dashboard_loader import load_strata_bundle

bundle = load_strata_bundle()
res = bundle["res"]
meta = res["metadata"]
cfg = meta["config"]
best_keys = {rep: k for rep, k in res["best"].items() if k}

page_header(
    title="Rekomendasi & peringkat model",
    subtitle="Pemilihan model terbaik per representasi berbasis guardrail keseimbangan dan peringkat gabungan Silhouette, DBI, serta CHI.",
    eyebrow="Strata · Evaluasi Model",
    badge=f"Balance >= {cfg['MIN_BALANCE']} · Noise <= {int(100 * cfg['MAX_NOISE_SHARE'])}%",
)

tab_view = st.segmented_control(
    "Tampilan peringkat",
    ["Terbaik per representasi", "Peringkat per representasi", "Semua 105 model"],
    default="Terbaik per representasi",
    label_visibility="collapsed",
) or "Terbaik per representasi"

if tab_view == "Terbaik per representasi":
    rows = []
    for rep, key in best_keys.items():
        m = res["runs"][key]["metrics"]
        rows.append({
            "Representasi": ce.REPRESENTATIONS[rep],
            "Model terbaik": ms.key_label(key).split(" · ")[0],
            "Silhouette": m["Silhouette"],
            "DBI_MDS": m["DBI_MDS"],
            "CHI_MDS": m["CHI_MDS"],
            "Balance": m["Balance"],
            "Cluster": m["Cluster"],
            "Eta2_nol": m["Eta2_nol"],
            "Stabilitas seed": meta.get("stability", {}).get(rep, {}).get("status", "–"),
        })
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Silhouette": st.column_config.NumberColumn(format="%.3f"),
            "DBI_MDS": st.column_config.NumberColumn(format="%.3f"),
            "Balance": st.column_config.NumberColumn(format="%.3f"),
            "Eta2_nol": st.column_config.NumberColumn(format="%.3f"),
            "CHI_MDS": st.column_config.NumberColumn(format="%.0f"),
        },
        alt="Ringkasan metrik tiga model klasterisasi terbaik untuk setiap representasi data",
    )

    if len(best_keys) >= 2:
        section_header("Kesamaan pembagian antar representasi (ARI)", "Nilai ARI rendah menunjukkan representasi data secara langsung menentukan struktur segmen.")
        names = [ce.REPRESENTATIONS[r].split(" (")[0] for r in best_keys]
        ari_df = pd.DataFrame(
            [[adjusted_rand_score(res["runs"][best_keys[a]]["labels"], res["runs"][best_keys[b]]["labels"]) for b in best_keys] for a in best_keys],
            index=names,
            columns=names,
        )
        with st.container(border=True):
            st.plotly_chart(
                ch.similarity_heatmap(ari_df, "ARI", height=320),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Matriks Adjusted Rand Index antar model terbaik pada ketiga representasi",
            )

    if st.button("Buka model terbaik default di halaman Klasterisasi", type="primary", icon=":material/arrow_forward:"):
        default_best = best_keys.get(config.DEFAULT_REPRESENTATION) or next(iter(best_keys.values()))
        st.session_state["strata_shown_key"] = default_best
        st.session_state["strata_active_key"] = default_best
        st.switch_page(st.session_state["strata_pages"]["klasterisasi"])

elif tab_view == "Peringkat per representasi":
    rep_pick = st.segmented_control(
        "Pilih representasi",
        list(res["spaces"]),
        default=config.DEFAULT_REPRESENTATION,
        format_func=ce.REPRESENTATIONS.get,
        label_visibility="collapsed",
    ) or config.DEFAULT_REPRESENTATION
    table = bundle["table"][bundle["table"]["Kunci"].str.startswith(rep_pick + "|")].copy()
    _, ranked = ms.select_best(res["runs"], rep_pick, meta["n_products"], type("Cfg", (), cfg)())
    rank_map = dict(zip(ranked["Kunci"], ranked["Skor_Ranking"])) if "Skor_Ranking" in ranked.columns else {}
    table["Skor ranking"] = table["Kunci"].map(rank_map)
    table["Lolos guardrail"] = table["Kunci"].isin(rank_map)
    table = table.sort_values(["Lolos guardrail", "Skor ranking", "Silhouette"], ascending=[False, True, False])
    st.dataframe(
        table[["Algoritma", "K", "Parameter", "Lolos guardrail", "Skor ranking", "Silhouette", "DBI_MDS", "CHI_MDS", "Balance", "Cluster", "Noise", "Terbaik"]],
        hide_index=True,
        width="stretch",
        height=480,
        column_config={
            "Silhouette": st.column_config.ProgressColumn(format="%.3f", min_value=-1, max_value=1),
            "Balance": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
            "Skor ranking": st.column_config.NumberColumn(format="%.2f"),
            "DBI_MDS": st.column_config.NumberColumn(format="%.3f"),
            "CHI_MDS": st.column_config.NumberColumn(format="%.0f"),
        },
        alt=f"Peringkat lengkap seluruh model klasterisasi pada representasi {ce.REPRESENTATIONS[rep_pick]}",
    )

else:
    st.dataframe(
        bundle["table"].drop(columns=["Kunci"]),
        hide_index=True,
        width="stretch",
        height=500,
        alt="Tabel lengkap metrik evaluasi untuk seratus lima konfigurasi model klasterisasi",
    )
    st.download_button(
        "Unduh seluruh metrik model (CSV)",
        bundle["table"].to_csv(index=False).encode("utf-8-sig"),
        "metrik_semua_model.csv",
        "text/csv",
        icon=":material/download:",
    )
