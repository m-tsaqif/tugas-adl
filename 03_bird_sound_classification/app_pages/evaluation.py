"""Halaman Evaluasi Model — Peringkat 7 metode, confusion matrix, kalibrasi, dan DTW."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from shared.components import horizontal_bar_card, insight_box, kpi_row, page_header, section_header
from shared.theme import PLOTLY_CONFIG, fmt_id, get_tokens
from utils import audio_engine as ae, charts as ch

hasil = ae.load_results_json()
met = hasil["metode"]
labels = hasil["labels"]
md = hasil["model_dashboard"]
tokens = get_tokens()

SHORT_NAMES = {
    "fusi": "Fusi BirdNET + Perch",
    "perch2": "Perch v2",
    "birdnet24": "BirdNET 2.4",
    "cnn": "CNN dari nol",
    "klasik": "Fitur ringkasan",
    "dtw": "DTW",
    "euclid": "Euclidean",
}

page_header(
    title="Evaluasi komparatif 7 metode akustik",
    subtitle=f"Seluruh metode diuji pada {fmt_id(hasil['n_uji'])} klip uji dari {hasil['n_rekaman_uji']} rekaman yang terisolasi dari pelatihan.",
    eyebrow="Avesonic · Evaluasi & Diagnostik",
    badge="Bootstrap 2.000×",
)

best_m = met[0]
app_m = next(m for m in met if m["model"].startswith("birdnet24"))
kpi_row([
    {"label": "Akurasi klip terbaik", "value": f"{100 * best_m['uji_akurasi']:.1f}%", "sub": SHORT_NAMES[best_m["model"].split("_")[0]], "icon": "award", "tone": "green"},
    {"label": "Akurasi klip BirdNET", "value": f"{100 * app_m['uji_akurasi']:.1f}%", "sub": "model aktif di Prediksi Audio", "icon": "wave", "tone": "cream"},
    {"label": "Akurasi per rekaman", "value": f"{100 * app_m['rekaman_akurasi']:.1f}%", "sub": "agregasi log-probabilitas", "icon": "check", "tone": "teal"},
    {"label": "Macro-F1 perekam baru", "value": fmt_id(md["cv_perekam"], 2), "sub": f"vs {fmt_id(md['cv_sesi'], 2)} per sesi", "icon": "shield", "tone": "olive"},
])

tab = st.segmented_control(
    "Dimensi evaluasi",
    ["Papan peringkat", "Per spesies & matriks", "Kalibrasi & reliabilitas", "Peragaan DTW"],
    default="Papan peringkat",
    label_visibility="collapsed",
) or "Papan peringkat"

if tab == "Papan peringkat":
    metric_mode = st.segmented_control(
        "Ukuran kinerja",
        ["Macro-F1", "Akurasi per klip", "Akurasi per rekaman"],
        default="Macro-F1",
        label_visibility="collapsed",
    ) or "Macro-F1"

    rows = []
    for m in met:
        k = m["model"].split("_")[0]
        if metric_mode == "Macro-F1":
            val, txt = float(m["uji_f1"]), fmt_id(m["uji_f1"], 3)
        elif metric_mode == "Akurasi per klip":
            val, txt = float(m["uji_akurasi"]), f"{100 * m['uji_akurasi']:.1f}%"
        else:
            val, txt = float(m["rekaman_akurasi"]), f"{100 * m['rekaman_akurasi']:.1f}%"
        rows.append({
            "label": SHORT_NAMES[k],
            "sub": m["keluarga"],
            "value": val,
            "text": txt,
            "color": tokens["primary"] if m["keluarga"] == "Model suara burung terlatih" else tokens["accent"],
        })
    rows.sort(key=lambda r: -r["value"])
    horizontal_bar_card(rows, max_val=1.0, caption=f"Peringkat tujuh metode menurut {metric_mode}.")

    tbl = pd.DataFrame([
        {
            "Metode": SHORT_NAMES[m["model"].split("_")[0]],
            "Keluarga": m["keluarga"],
            "Macro-F1": round(m["uji_f1"], 3),
            "CI 95%": f"{m['lo']:.2f} – {m['hi']:.2f}",
            "Akurasi klip (%)": round(100 * m["uji_akurasi"], 1),
            "Akurasi rekaman (%)": round(100 * m["rekaman_akurasi"], 1),
        }
        for m in met
    ])
    st.dataframe(tbl, hide_index=True, width="stretch", alt="Tabel perbandingan metrik uji tujuh metode klasifikasi suara burung")

elif tab == "Per spesies & matriks":
    names_m = [m["nama"] for m in met]
    idx_bn = next(i for i, m in enumerate(met) if m["model"].startswith("birdnet24"))
    picked = st.selectbox("Pilih metode", names_m, index=idx_bn)
    m = next(x for x in met if x["nama"] == picked)
    cm = np.array(m["confusion"])
    f1_arr = np.array(m["f1_spesies"])
    order = np.argsort(-f1_arr)

    c1, c2 = st.columns([1.0, 1.35], gap="medium")
    with c1:
        section_header("Skor F1 per spesies")
        horizontal_bar_card(
            [
                {
                    "label": ae.species_id_name(labels[i]),
                    "sub": f"{int(cm[i, i])}/{hasil['klip_uji_per_spesies'][i]} klip benar",
                    "value": float(f1_arr[i]),
                    "text": fmt_id(f1_arr[i], 2),
                }
                for i in order
            ],
            max_val=1.0,
        )
    with c2, st.container(border=True):
        st.markdown("**Matriks kebingungan (Confusion Matrix)**")
        st.plotly_chart(
            ch.confusion_matrix_figure(cm, labels),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt=f"Matriks kebingungan sepuluh spesies burung untuk metode {picked}",
        )

    qual = m["kualitas"]
    kpi_row([
        {"label": "Akurasi klip jelas", "value": f"{100 * qual['aktivitas']['akurasi']:.1f}%", "sub": f"{fmt_id(qual['aktivitas']['n'])} klip uji aktif", "icon": "check", "tone": "green"},
        {"label": "Akurasi klip cadangan", "value": f"{100 * qual['cadangan']['akurasi']:.1f}%", "sub": f"{fmt_id(qual['cadangan']['n'])} klip di luar filter", "icon": "alert", "tone": "cream"},
        {"label": "Selisih kualitas", "value": f"{100 * (qual['aktivitas']['akurasi'] - qual['cadangan']['akurasi']):.1f} poin", "sub": "dampak kejernihan rekaman", "icon": "sliders", "tone": "teal"},
    ])

elif tab == "Kalibrasi & reliabilitas":
    c1, c2 = st.columns([1.0, 1.25], gap="medium")
    with c1:
        section_header("Kalibrasi tingkat keyakinan", "Akurasi empiris menurut rentang probabilitas model.")
        kal = hasil.get("kalibrasi", [])
        if kal:
            horizontal_bar_card(
                [
                    {
                        "label": f"{100 * k['lo']:.0f}%–{100 * min(k['hi'], 1.0):.0f}%",
                        "sub": f"{fmt_id(k['n'])} klip uji",
                        "value": float(k["akurasi"]),
                        "text": f"{100 * k['akurasi']:.1f}% benar",
                    }
                    for k in kal
                ],
                max_val=1.0,
            )
        insight_box(
            f"Validasi silang per sesi mencapai Macro-F1 <b>{fmt_id(md['cv_sesi'], 2)}</b>, sedangkan per perekam baru "
            f"<b>{fmt_id(md['cv_perekam'], 2)}</b>. Pengujian lintas perekam mencerminkan skenario lapangan sebenarnya.",
            title="Generalisasi perekam baru",
            tone="accent",
        )
    with c2, st.container(border=True):
        st.markdown("**Selisih Macro-F1 antar peringkat berurutan (CI 95%)**")
        st.caption("Rentang yang menyentuh garis vertikal nol berarti selisih kedua metode belum signifikan secara statistik.")
        st.plotly_chart(
            ch.confidence_diff_figure(hasil["selisih"], SHORT_NAMES),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Interval kepercayaan sembilan puluh lima persen untuk selisih Macro-F1 antar peringkat metode",
        )

else:
    samples, _ = ae.load_sample_clips()
    idx_opts = list(range(len(samples)))
    fmt_clip = lambda i: f"{ae.species_id_name(samples[i]['label'])} · klip {samples[i]['berkas'].rsplit('_', 1)[1][0]}"
    init_a = next((i for i, c in enumerate(samples) if c["label"] == "pygmy_cupwing"), 0)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        ia = st.selectbox("Klip A", idx_opts, index=init_a, format_func=fmt_clip)
        st.audio(str(ae.sample_clip_path(samples[ia]["berkas"])))
    with c2:
        ib = st.selectbox("Klip B", idx_opts, index=min(init_a + 1, len(samples) - 1), format_func=fmt_clip)
        st.audio(str(ae.sample_clip_path(samples[ib]["berkas"])))

    D, path, d_dtw, d_euc = ae.compute_sample_dtw(samples[ia]["berkas"], samples[ib]["berkas"])
    g1, g2 = st.columns([1.35, 1.0], gap="medium")
    with g1, st.container(border=True):
        st.markdown("**Lintasan penyejajaran waktu MFCC (DTW vs Euclidean)**")
        st.plotly_chart(
            ch.dtw_alignment_heatmap(D, path),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt="Peta panas matriks jarak MFCC dengan jalur pelengkungan DTW optimal dan garis Euclidean",
        )
    with g2:
        same_sp = samples[ia]["label"] == samples[ib]["label"]
        kpi_row([
            {"label": "Jarak Euclidean", "value": fmt_id(d_euc, 2), "sub": "tanpa pelengkungan waktu", "icon": "sliders", "tone": "olive"},
            {"label": "Jarak DTW optimal", "value": fmt_id(d_dtw, 2), "sub": "dengan pelengkungan tempo", "icon": "wave", "tone": "green"},
        ])
        insight_box(
            f"Kedua klip berasal dari <b>spesies yang {'sama' if same_sp else 'berbeda'}</b>. Area gelap pada matriks menandai "
            "frame akustik yang mirip; kurva krem menunjukkan lintasan penyejajaran tempo terbaik menurut DTW.",
            title="Cara membaca DTW",
        )
