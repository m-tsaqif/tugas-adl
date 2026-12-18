"""Halaman Ringkasan — Avesonic Bird Sound Classification."""
from __future__ import annotations

import streamlit as st

from shared.components import horizontal_bar_card, insight_box, kpi_row, page_header, section_header, step_cards
from shared.theme import fmt_id, get_tokens
from utils.audio_engine import load_results_json

hasil = load_results_json()
met = hasil["metode"]
md = hasil["model_dashboard"]
tokens = get_tokens()

SHORT_NAMES = {
    "fusi": "Fusi BirdNET + Perch",
    "perch2": "Perch v2",
    "birdnet24": "BirdNET 2.4 + LR",
    "cnn": "CNN dari nol",
    "klasik": "Fitur akustik klasik",
    "dtw": "DTW MFCC",
    "euclid": "Euclidean MFCC",
}

page_header(
    title="Ringkasan klasifikasi suara burung",
    subtitle="Pengenalan 10 spesies burung Indonesia dari rekaman lapangan Xeno-Canto menggunakan BirdNET 2.4 dan regresi logistik terkalibrasi.",
    eyebrow="Avesonic · Avian Bioacoustics",
    badge="10 Spesies · Xeno-Canto",
)

kpi_row([
    {"label": "Akurasi per rekaman", "value": f"{100 * md['rekaman_akurasi']:.1f}%", "delta": "Uji out-of-sample", "delta_tone": "positive", "sub": "gabungan potongan 3 detik", "icon": "award", "tone": "green"},
    {"label": "Akurasi per klip 3 dtk", "value": f"{100 * md['akurasi']:.1f}%", "sub": f"Top-3 akurasi: {100 * md['top3']:.1f}%", "icon": "wave", "tone": "cream"},
    {"label": "Macro-F1 perekam baru", "value": fmt_id(md["cv_perekam"], 2), "sub": f"vs {fmt_id(md['cv_sesi'], 2)} pada perekam dikenal", "icon": "shield", "tone": "teal"},
    {"label": "Korpus klip audio", "value": fmt_id(hasil["n_klip"]), "sub": f"{fmt_id(hasil['n_rekaman'])} rekaman · {hasil['n_perekam']} perekam", "icon": "mic", "tone": "olive"},
])

section_header("Tiga temuan utama eksperimen", "Dievaluasi pada data uji yang dipisahkan berdasarkan sesi rekaman.")
best_m = met[0]
app_m = next(m for m in met if m["model"].startswith("birdnet24"))
classic_m = next(m for m in met if m["model"].startswith("klasik"))
step_cards(
    [
        ("01 · Foundation Model", f"Macro-F1 {fmt_id(best_m['uji_f1'], 2)}", "Model akustik pralatih (Fusi, Perch v2, BirdNET 2.4) melampaui fitur klasik dan CNN dari nol secara jauh."),
        ("02 · Efisiensi Produksi", f"Akurasi rekaman {100 * app_m['rekaman_akurasi']:.1f}%", "BirdNET 2.4 + regresi logistik mendekati fusi dua model dengan biaya inferensi jauh lebih ringkas."),
        ("03 · Generalisasi", f"CV Perekam {fmt_id(md['cv_perekam'], 2)}", "Saat diuji pada perekam baru yang belum pernah terdengar saat latih, performa turun moderat dibanding uji per sesi."),
    ],
    accent_indices={1},
)

left_col, right_col = st.columns([1.55, 1.0], gap="medium")
with left_col:
    section_header(f"Papan peringkat {len(met)} metode", "Skor Macro-F1 uji (0 sampai 1) pada seluruh klip uji.")
    rows = []
    for m in met:
        key = m["model"].split("_")[0]
        is_foundation = m["keluarga"] == "Model suara burung terlatih"
        rows.append({
            "label": SHORT_NAMES.get(key, m["nama"]),
            "sub": m["keluarga"] + (" · Dipakai di Prediksi Audio" if key == "birdnet24" else ""),
            "value": float(m["uji_f1"]),
            "text": fmt_id(m["uji_f1"], 3),
            "color": tokens["primary"] if is_foundation else tokens["accent"],
        })
    horizontal_bar_card(rows, max_val=1.0, caption="Macro-F1 memberi bobot setara bagi spesies berdata sedikit.")

with right_col:
    section_header("Alur inferensi audio", "Dari rekaman lapangan menjadi probabilitas terkalibrasi.")
    with st.container(border=True):
        st.markdown(
            "1. **Resampling 16 kHz & seleksi jendela** — Rekaman dipotong per 3 detik; maksimal 8 potongan dengan energi pita 1–7,5 kHz tertinggi dipilih.\n"
            "2. **Ekstraksi fitur BirdNET 2.4** — Setiap potongan diubah menjadi embedding 1.024 dimensi.\n"
            "3. **Regresi logistik terkalibrasi** — Probabilitas dihitung langsung di NumPy dengan kalibrasi suhu ($T$) dan opsi prior wilayah.\n"
            "4. **Agregasi rekaman** — Rata-rata log-probabilitas menggabungkan beberapa potongan menjadi satu prediksi utuh."
        )
        insight_box(
            "Uji langsung pada 30 klip uji contoh atau unggah rekaman suara burung Anda di halaman <b>Prediksi Audio</b>.",
            title="Siap dicoba",
            tone="accent",
        )
        c_b1, c_b2 = st.columns(2)
        if c_b1.button("Buka Prediksi Audio", type="primary", icon=":material/mic:", width="stretch"):
            st.switch_page(st.session_state["avesonic_pages"]["prediksi"])
        if c_b2.button("Lihat Evaluasi Model", icon=":material/leaderboard:", width="stretch"):
            st.switch_page(st.session_state["avesonic_pages"]["evaluasi"])
