"""Halaman Eksplorasi Data — Musiman harian, mingguan, pergeseran COVID-19, dan suhu."""
from __future__ import annotations

import streamlit as st

from shared.components import insight_box, kpi_row, page_header
from shared.theme import PLOTLY_CONFIG, fmt_id
from utils import charts as ch
from utils.data_loader import load_arus_bundle

bundle = load_arus_bundle()
h = bundle["beban"].set_index("waktu")
pre = h[h.index < "2020-03-01"]
feb20 = float(h.loc["2020-02", "beban"].mean())
apr20 = float(h.loc["2020-04", "beban"].mean())
corr_temp = float(pre["suhu_toc"].corr(pre["beban"]))

page_header(
    title="Eksplorasi data beban listrik per jam",
    subtitle="Pola musiman harian dan mingguan, perubahan struktur karantina COVID-19, serta pengaruh suhu pada beban nasional Panama (2015–2020).",
    eyebrow="Arus · Eksplorasi Data",
    badge=f"{fmt_id(len(h))} observasi jam",
)

kpi_row([
    {"label": "Rata-rata beban", "value": f"{fmt_id(h['beban'].mean(), 0)} MWh", "sub": f"rentang {fmt_id(h['beban'].min(), 0)}–{fmt_id(h['beban'].max(), 0)} MWh", "icon": "bolt", "tone": "green"},
    {"label": "Pergeseran COVID-19", "value": f"−{fmt_id((1 - apr20 / feb20) * 100, 1)}%", "delta": "Feb → Apr 2020", "delta_tone": "danger", "sub": f"{fmt_id(feb20, 0)} → {fmt_id(apr20, 0)} MWh", "icon": "alert", "tone": "cream"},
    {"label": "Autokorelasi lag 168", "value": fmt_id(float(pre["beban"].autocorr(168)), 2), "sub": f"vs lag 24: {fmt_id(float(pre['beban'].autocorr(24)), 2)}", "icon": "clock", "tone": "teal"},
    {"label": "Korelasi suhu–beban", "value": fmt_id(corr_temp, 2), "sub": "Pearson marginal Kota Panama", "icon": "sliders", "tone": "olive"},
])

with st.container(border=True):
    st.markdown("**1. Profil harian rata-rata per jam**")
    cmp_type = st.segmented_control(
        "Kelompok perbandingan harian",
        ["Hari kerja vs akhir pekan", "Hari biasa vs hari libur", "Sebelum vs saat COVID"],
        default="Hari kerja vs akhir pekan",
        label_visibility="collapsed",
    ) or "Hari kerja vs akhir pekan"

    if cmp_type == "Hari biasa vs hari libur":
        wk = pre[pre.index.dayofweek < 5]
        groups = {"Hari kerja biasa": wk[wk["libur"] == 0], "Hari libur nasional": wk[wk["libur"] == 1]}
    elif cmp_type == "Sebelum vs saat COVID":
        groups = {"April–Juni 2019": h["2019-04-01":"2019-06-26"], "April–Juni 2020 (karantina)": h["2020-04-01":"2020-06-26"]}
    else:
        groups = {"Senin–Jumat": pre[pre.index.dayofweek < 5], "Sabtu": pre[pre.index.dayofweek == 5], "Minggu": pre[pre.index.dayofweek == 6]}

    st.plotly_chart(
        ch.daily_profile_figure(groups),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt=f"Perbandingan kurva beban listrik rata-rata per jam untuk skenario {cmp_type}",
    )
    keys = list(groups)
    diff = groups[keys[0]].groupby(groups[keys[0]].index.hour)["beban"].mean() - groups[keys[-1]].groupby(groups[keys[-1]].index.hour)["beban"].mean()
    insight_box(
        f"Selisih terbesar terjadi pukul <b>{int(diff.idxmax()):02d}.00</b>, di mana '{keys[0]}' rata-rata <b>{fmt_id(diff.max(), 0)} MWh</b> lebih tinggi dibanding '{keys[-1]}'.",
        title="Musiman 24 jam",
    )

c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True):
    st.markdown("**2. Musiman mingguan (hari × jam)**")
    st.plotly_chart(
        ch.weekly_seasonality_heatmap(pre),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Peta panas beban listrik rata-rata menurut hari dalam seminggu dan jam",
    )
    insight_box("Senin–Jumat memiliki profil beban hampir identik, Sabtu menurun moderat, dan Minggu terendah; autokorelasi lag 168 menjadi prediktor terkuat.", title="Pola mingguan")

with c2, st.container(border=True):
    st.markdown("**3. Pergeseran struktural karantina COVID-19**")
    st.plotly_chart(
        ch.covid_shift_figure(h),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Grafik tren beban listrik mingguan yang memperlihatkan penurunan tajam sejak karantina dua puluh lima Maret dua ribu dua puluh",
    )
    insight_box(
        f"Rata-rata mingguan turun dari <b>{fmt_id(feb20, 0)} MWh</b> (Feb 2020) menjadi <b>{fmt_id(apr20, 0)} MWh</b> (Apr 2020), menciptakan <i>level shift</i> non-stasioner.",
        title="Dampak pandemi",
        tone="accent",
    )

c3, c4 = st.columns([1.4, 1.0], gap="medium")
with c3, st.container(border=True):
    st.markdown("**4. Hubungan suhu Kota Panama terhadap beban listrik**")
    st.plotly_chart(
        ch.temp_load_scatter(pre),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Sebaran suhu Kota Panama terhadap beban listrik per jam yang diwarnai menurut jam hari",
    )
with c4, st.container(border=True):
    st.metric("Korelasi Pearson suhu–beban", fmt_id(corr_temp, 2))
    insight_box(
        "Korelasi marginal tampak kuat karena <b>jam merupakan variabel perancu</b>: suhu tinggi terjadi di siang hari ketika aktivitas industri dan kantor juga memuncak. Setelah fitur jam dan lag beban masuk ke model, kontribusi tambahan suhu sangat kecil.",
        title="Catatan kausalitas",
    )
