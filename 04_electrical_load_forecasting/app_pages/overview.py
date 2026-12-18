"""Halaman Ringkasan — Arus Electrical Load Forecasting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from shared.components import horizontal_bar_card, kpi_row, page_header, section_header, step_cards
from shared.theme import PLOTLY_CONFIG, fmt_id, get_tokens
from utils import charts as ch
from utils.data_loader import compute_condition_report, format_date_id, load_arus_bundle

bundle = load_arus_bundle()
model_df = bundle["model"]
rep_all = compute_condition_report("Semua hari")
rep_norm = compute_condition_report("Hari normal")
rep_cov = compute_condition_report("Masa COVID")
rep_hol = compute_condition_report("Hari libur")

best = rep_all.iloc[0]
naive = rep_all[rep_all["Model"] == "Naif musiman"].iloc[0]
gain_pct = 100.0 * (1.0 - best["mape"] / naive["mape"])
tokens = get_tokens()

page_header(
    title="Ringkasan peramalan beban listrik Panama",
    subtitle="Evaluasi terstandar 29 model statistik, machine learning, deep learning, dan foundation models pada 362 hari uji (horizon 24 jam).",
    eyebrow="Arus · National Electricity Demand",
    badge=f"Juara: {best['Model']}",
)

kpi_row([
    {"label": "MAPE uji terkecil", "value": f"{fmt_id(best['mape'], 2)}%", "delta": f"−{fmt_id(gain_pct, 0)}% vs baseline", "delta_tone": "positive", "sub": f"{best['Model']} · MAE {fmt_id(best['mae'], 1)} MWh", "icon": "bolt", "tone": "green"},
    {"label": "Baseline naif musiman", "value": f"{fmt_id(naive['mape'], 2)}%", "sub": "ramalan = jam yang sama minggu lalu", "icon": "clock", "tone": "cream"},
    {"label": "Model dibandingkan", "value": str(len(model_df)), "sub": "4 keluarga metode + 2 patokan", "icon": "cpu", "tone": "teal"},
    {"label": "Hari uji out-of-sample", "value": str(len(bundle["dates"])), "sub": f"{bundle['n_normal']} hari normal · {len(bundle['dates']) - bundle['n_normal']} hari COVID", "icon": "chart", "tone": "olive"},
])

c2_cov = rep_cov[rep_cov["Model"] == "Chronos-2"].iloc[0]
lg_norm = rep_norm[rep_norm["Model"] == "LightGBM"].iloc[0]
lg_cov = rep_cov[rep_cov["Model"] == "LightGBM"].iloc[0]
best_hol = rep_hol[rep_hol["Model"] == best["Model"]].iloc[0]
rf_hol = rep_hol[rep_hol["Model"] == "Random Forest"].iloc[0]
n_tied = int(((model_df["dm_p"] > 0.05) & (model_df["peringkat"] > 1)).sum())

section_header("Tiga temuan utama out-of-sample", "Dihitung pada 362 hari uji (Juli 2019 – Juni 2020) yang tidak digunakan dalam pelatihan.")
step_cards(
    [
        ("01 · Zero-Shot", f"MAPE {fmt_id(best['mape'], 2)}%", f"{best['Model']} meraih MAPE terendah tanpa pelatihan lokal, meski uji Diebold-Mariano setara dengan {n_tied} model teratas lain (p > 0,05)."),
        ("02 · Pergeseran COVID", f"{fmt_id(lg_norm['mape'], 2)}% → {fmt_id(lg_cov['mape'], 2)}%", f"MAPE LightGBM terbaik di hari normal, namun naik hampir dua kali lipat saat COVID; Chronos-2 bertahan di {fmt_id(c2_cov['mape'], 2)}%."),
        ("03 · Hari Libur", f"{fmt_id(best_hol['mape'], 2)}% vs {fmt_id(rf_hol['mape'], 2)}%", "Model zero-shot kurang peka terhadap hari libur nasional Panama dibanding Random Forest yang belajar dari kalender lokal."),
    ],
    accent_indices={1},
)

left_c, right_c = st.columns([1.45, 1.0], gap="medium")
with left_c, st.container(border=True):
    sample_ts = pd.Timestamp("2019-10-15")
    idx_s = int(np.where(bundle["dates"] == sample_ts)[0][0])
    st.markdown(f"**Pratinjau ramalan 24 jam · {format_date_id(sample_ts)}**")
    st.caption("Kurva aktual dibandingkan dengan ramalan sehari sebelumnya (dibuat pukul 00.00).")
    st.plotly_chart(
        ch.sample_day_preview_figure(bundle["actual"][idx_s], bundle["ram"][best["Model"]][idx_s], best["Model"], format_date_id(sample_ts)),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Kurva perbandingan beban listrik aktual dan ramalan dua puluh empat jam pada lima belas Oktober dua ribu sembilan belas",
    )

with right_c:
    section_header("Juara per keluarga metode", "Model dengan MAPE terendah di masing-masing keluarga.")
    fam_best = rep_all.groupby("Keluarga", as_index=False).first().sort_values("mape")
    horizontal_bar_card(
        [
            {
                "label": r["Model"],
                "sub": r["Keluarga"],
                "value": float(r["mape"]),
                "text": f"{fmt_id(r['mape'], 2)}%",
                "color": ch.family_color(r["Keluarga"], tokens),
            }
            for _, r in fam_best.iterrows()
        ],
        max_val=float(fam_best["mape"].max()) * 1.1,
        caption="Semakin pendek batang MAPE (%), semakin akurat model.",
    )

b1, b2, b3, b4 = st.columns(4, gap="medium")
if b1.button("Perbandingan 29 model", type="primary", icon=":material/leaderboard:", width="stretch"):
    st.switch_page(st.session_state["arus_pages"]["perbandingan"])
if b2.button("Ramalan vs aktual harian", icon=":material/history:", width="stretch"):
    st.switch_page(st.session_state["arus_pages"]["ramalan-aktual"])
if b3.button("Simulator cadangan", icon=":material/tune:", width="stretch"):
    st.switch_page(st.session_state["arus_pages"]["simulator"])
if b4.button("Buka Lab Ramalan", icon=":material/science:", width="stretch"):
    st.switch_page(st.session_state["arus_pages"]["lab"])
