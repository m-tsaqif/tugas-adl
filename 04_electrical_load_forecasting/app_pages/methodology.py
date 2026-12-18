"""Halaman Metodologi — Studi ablasi input, dekomposisi, kontaminasi TimesFM, dan AIC/BIC."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from shared.components import insight_box, kpi_row, page_header, step_cards
from shared.theme import PLOTLY_CONFIG, fmt_id, get_tokens, style_plotly
from utils.data_loader import compute_condition_report, load_arus_bundle

bundle = load_arus_bundle()
studi = bundle["studi"]
kont = bundle["kont"]
info = bundle["info"]
tokens = get_tokens()

page_header(
    title="Metodologi & studi validitas eksperimen",
    subtitle="Protokol evaluasi kronologis, studi ablasi fitur, audit kebocoran VMD, uji kontaminasi TimesFM 2.5, serta transfer learning Chronos-2.",
    eyebrow="Arus · Metodologi & Audit",
    badge="Protokol Bebas Kebocoran",
)

step_cards(
    [
        ("01 · Data", "48.048 jam Panama", "Beban listrik nasional 2015–2020 disertai suhu tiga kota, hari libur nasional, dan jadwal sekolah."),
        ("02 · Split", "Kronologis murni", "Latih 2015–2018, validasi Jan–Jun 2019, uji Jul 2019–Jun 2020 tanpa pengacakan."),
        ("03 · Model", "29 model terstandar", "Mencakup statistik klasik, machine learning, deep learning, dan foundation models."),
        ("04 · Validitas", "Audit ketat", "Pengujian kebocoran dekomposisi VMD dan kontaminasi data pralatih TimesFM 2.5."),
    ],
    accent_indices={1, 3},
)

sub = st.segmented_control(
    "Studi metodologi",
    ["Ablasi input", "Dekomposisi sinyal", "Uji kontaminasi", "Transfer learning", "Definisi & AIC/BIC"],
    default="Ablasi input",
    label_visibility="collapsed",
) or "Ablasi input"

if sub == "Ablasi input":
    si = studi[studi["studi"] == "input"].sort_values("nama").copy()
    labels_clean = [
        "Lag target", "+ lag musiman", "+ statistik bergulir", "+ selisih", "+ kalender",
        "+ Fourier", "+ hari libur", "+ cuaca kemarin", "+ cuaca jam target (oracle)", "+ dekomposisi VMD",
    ]
    si["label"] = labels_clean[: len(si)]
    drops = [0.0] + list(si["mape_normal"].to_numpy()[:-1] - si["mape_normal"].to_numpy()[1:])
    colors = [tokens["text_muted"] if "oracle" in l else (tokens["accent"] if d > 0.3 else tokens["primary"]) for l, d in zip(si["label"], drops)]

    fig = go.Figure(
        go.Bar(
            y=si["label"], x=si["mape_normal"], orientation="h",
            marker=dict(color=colors, cornerradius=5),
            text=[f"{fmt_id(v, 2)}%" for v in si["mape_normal"]], textposition="outside", cliponaxis=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    with st.container(border=True):
        st.markdown("**Kontribusi kumulatif kelompok fitur pada LightGBM (MAPE hari normal)**")
        st.plotly_chart(
            style_plotly(fig, height=390, x_title="MAPE uji periode normal (%)"),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Penurunan MAPE kumulatif LightGBM saat tiap kelompok fitur ditambahkan secara bertahap",
        )
        insight_box(
            f"Penurunan MAPE paling besar berasal dari <b>lag musiman</b> ({fmt_id(si['mape_normal'].iloc[0], 2)}% → {fmt_id(si['mape_normal'].iloc[1], 2)}%) "
            f"dan <b>indikator hari libur</b> ({fmt_id(si['mape_normal'].iloc[5], 2)}% → {fmt_id(si['mape_normal'].iloc[6], 2)}%).",
            title="Hasil ablasi",
        )

elif sub == "Dekomposisi sinyal":
    sd = studi[studi["studi"] == "dekomp"]
    order_v = ["tanpa", "VMD", "EMD", "CEEMDAN", "VMD-bocor"]
    col_map = {
        "tanpa": tokens["text_muted"],
        "VMD": tokens["primary"],
        "EMD": tokens["accent"],
        "CEEMDAN": tokens["teal"],
        "VMD-bocor": tokens["danger"],
    }
    fig = go.Figure()
    for v in order_v:
        s_v = sd[sd["varian"] == v]
        if len(s_v):
            fig.add_bar(
                x=s_v["model"], y=s_v["mape_normal"],
                name={"tanpa": "Tanpa dekomposisi", "VMD-bocor": "VMD seluruh deret (bocor)"}.get(v, v),
                marker=dict(color=col_map[v], cornerradius=4),
                text=[fmt_id(x, 2) for x in s_v["mape_normal"]], textposition="outside", cliponaxis=False,
            )
    fig.update_layout(barmode="group")
    with st.container(border=True):
        st.markdown("**Dampak dekomposisi VMD, EMD, CEEMDAN & bukti kebocoran data**")
        st.plotly_chart(
            style_plotly(fig, height=390, show_legend=True, y_title="MAPE periode normal (%)"),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Perbandingan MAPE berbagai metode dekomposisi sinyal termasuk efek kebocoran VMD seluruh deret",
        )
        insight_box(
            "Dekomposisi yang sah (dihitung per jendela historis) hampir tidak menurunkan galat. Sebaliknya, batang merah (<b>VMD-bocor</b>) "
            "menunjukkan ilusi akurasi semu akibat menghitung VMD sekaligus di atas seluruh deret termasuk masa depan.",
            title="Audit kebocoran data",
            tone="danger",
        )

elif sub == "Uji kontaminasi":
    fig = go.Figure()
    for idx_m, m_name in enumerate(kont["model"].unique()):
        s_k = kont[kont["model"] == m_name].sort_values("jam")
        is_tf = "TimesFM" in m_name
        fig.add_scatter(
            x=s_k["jam"], y=s_k["mape"], mode="lines", name=m_name,
            line=dict(color=tokens["danger"] if is_tf else tokens["series"][idx_m % len(tokens["series"])], width=3.5 if is_tf else 2.4),
        )
    with st.container(border=True):
        st.markdown("**Profil galat per horizon (jam ke-1 sampai ke-24) — Audit TimesFM 2.5**")
        st.plotly_chart(
            style_plotly(fig, height=340, show_legend=True, x_title="Horizon ramalan (jam ke-)", y_title="MAPE (%)", unified_hover=True),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Kurva MAPE menurut horizon jam pertama hingga kedua puluh empat yang membandingkan TimesFM dengan Chronos",
        )
    kt = kont.groupby("model", sort=False).agg(asli=("mape_asli", "first"), derau=("mape_berderau", "first"))
    kpi_row([
        {
            "label": m_name,
            "value": f"{fmt_id(r['derau'] / r['asli'], 2)}×",
            "sub": f"MAPE {fmt_id(r['asli'], 2)}% → {fmt_id(r['derau'], 2)}% (derau 3%)",
            "icon": "alert" if "TimesFM" in m_name else "check",
            "tone": "danger" if "TimesFM" in m_name else "green",
        }
        for m_name, r in kt.iterrows()
    ])
    insight_box(
        "MAPE TimesFM 2.5 tetap datar hingga jam ke-24 dan melonjak >2× saat riwayat diberi derau acak 3%, mengindikasikan pola data Panama kemungkinan "
        "sudah terekam di korpus pralatihnya. Oleh karena itu TimesFM 2.5 dikeluarkan dari peringkat utama.",
        title="Kesimpulan audit",
        tone="danger",
    )

elif sub == "Transfer learning":
    r_all = compute_condition_report("Semua hari").set_index("Model")
    r_n = compute_condition_report("Hari normal").set_index("Model")
    r_c = compute_condition_report("Masa COVID").set_index("Model")
    tl_rows = [
        ("Chronos-2", "Zero-shot (tanpa pelatihan lokal)"),
        ("Chronos-2 FT-LoRA", "LoRA · 100 langkah · konteks 512 jam"),
        ("Chronos-2 FT-penuh", "Full fine-tuning · 100 langkah · 512 jam"),
        ("Chronos-2 FT-LoRA+", "LoRA · 200 langkah · konteks 1.008 jam"),
    ]
    tl_df = pd.DataFrame([
        {
            "Model": m,
            "Skema": desc,
            "MAPE Normal (%)": round(float(r_n.loc[m, "mape"]), 2),
            "MAPE COVID (%)": round(float(r_c.loc[m, "mape"]), 2),
            "MAPE Semua (%)": round(float(r_all.loc[m, "mape"]), 2),
        }
        for m, desc in tl_rows if m in r_all.index
    ])
    st.dataframe(tl_df, hide_index=True, width="stretch", alt="Perbandingan kinerja zero-shot dan berbagai skema fine-tuning Chronos-2")
    insight_box("Pada anggaran komputasi terbatas, fine-tuning singkat belum mengungguli zero-shot Chronos-2 secara keseluruhan.", title="Efisiensi transfer learning")

else:
    defs = pd.DataFrame([
        ("MAPE", "(100/n) Σ |y − ŷ| / y", "Galat relatif rata-rata dalam persen; semakin kecil semakin baik."),
        ("MAE", "(1/n) Σ |y − ŷ|", "Rata-rata galat absolut dalam MWh."),
        ("RMSE", "√[(1/n) Σ (y − ŷ)²]", "Memberi penalti lebih berat pada galat ekstrem."),
        ("MASE", "MAE / MAE naif musiman latih", "Di bawah 1 berarti lebih unggul dari baseline naif musiman."),
        ("Uji Diebold-Mariano", "H₀: akurasi kedua model setara", "p < 0,05 menunjukkan selisih akurasi signifikan (koreksi HLN)."),
        ("Selang prediksi 80%", "Kuantil 10% – 90%", "Terkalibrasi bila memuat nilai aktual sekitar 80% jam."),
    ], columns=["Istilah", "Rumus / Definisi", "Interpretasi"])
    st.dataframe(defs, hide_index=True, width="stretch", alt="Kamus definisi metrik evaluasi peramalan deret waktu")

    if "stat" in info:
        stt = pd.DataFrame(info["stat"]).T.reset_index()
        stt.columns = ["Model", "Spesifikasi", "AIC", "BIC", "Parameter"]
        stt["AIC"] = stt["AIC"].astype(float).round(0)
        stt["BIC"] = stt["BIC"].astype(float).round(0)
        st.markdown("**Kriteria informasi AIC & BIC (khusus model statistik)**")
        st.dataframe(stt, hide_index=True, width="stretch", alt="Nilai AIC dan BIC untuk model peramalan statistik klasik")
