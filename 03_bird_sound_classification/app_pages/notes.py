"""Halaman Catatan & Sumber — Batasan eksperimen, kamus istilah, dan kredit Xeno-Canto."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from shared.components import page_header, section_header, step_cards
from shared.theme import fmt_id
from utils import audio_engine as ae

hasil = ae.load_results_json()
meta = ae.load_metadata()
md = hasil["model_dashboard"]

page_header(
    title="Catatan metodologi, batasan & sumber",
    subtitle="Transparansi keterbatasan eksperimen, definisi metrik evaluasi, dan kredit para perekam lapangan Xeno-Canto.",
    eyebrow="Avesonic · Dokumentasi",
    badge="Creative Commons · Xeno-Canto",
)

section_header("Batasan utama yang perlu diperhatikan")
step_cards(
    [
        ("01 · Lingkup", "Hanya 10 spesies", "Indonesia memiliki lebih dari 1.700 spesies burung; audio di luar 10 spesies tetap dipetakan ke kelas terdekat."),
        ("02 · Perekam", f"{100 * hasil['eda']['uji_dari_perekam_dikenal']:.0f}% perekam dikenal", "Mayoritas klip uji berasal dari perekam yang juga muncul di data latih; evaluasi lintas perekam menunjukkan skor lebih rendah."),
        ("03 · Pralatih", "Korpus Xeno-Canto", "BirdNET 2.4 dan Perch v2 dilatih pada arsip bioakustik global yang mencakup Xeno-Canto."),
        ("04 · Frekuensi", "Batas 8 kHz (16 kHz SR)", "Klip disimpan pada 16 kHz sehingga harmonik di atas 8 kHz tidak tertangkap."),
    ],
    accent_indices={1, 3},
)

c1, c2 = st.columns([1.3, 1.0], gap="medium")
with c1:
    section_header("Daftar kontributor perekam Xeno-Canto", f"Total {fmt_id(hasil['n_rekaman'])} rekaman dari {hasil['n_perekam']} perekam.")
    rec_tbl = (
        meta.drop_duplicates("id_rekaman")
        .groupby("perekam", as_index=False)
        .agg(Rekaman=("id_rekaman", "size"), Spesies=("label", "nunique"))
        .sort_values("Rekaman", ascending=False)
        .rename(columns={"perekam": "Perekam"})
    )
    st.dataframe(rec_tbl, hide_index=True, width="stretch", height=320, alt="Daftar perekam lapangan Xeno-Canto beserta jumlah rekaman dan spesies")

with c2:
    section_header("Kamus metrik & lisensi")
    glossary = pd.DataFrame([
        ("Akurasi", "Proporsi klip yang ditebak benar; dapat bias bila kelas tidak seimbang."),
        ("Macro-F1", "Rata-rata F1 tiap spesies dengan bobot setara; metrik utama evaluasi ini."),
        ("CI 95%", "Rentang kepercayaan dari bootstrap 2.000 kali berbasis tingkat rekaman."),
        ("Kalibrasi suhu", "Penyesuaian skala logit validasi agar probabilitas mencerminkan akurasi nyata."),
    ], columns=["Istilah", "Definisi"])
    st.dataframe(glossary, hide_index=True, width="stretch", alt="Kamus ringkas metrik evaluasi klasifikasi bioakustik")

    lis_counts = meta.drop_duplicates("id_rekaman")["lisensi"].str.extract(r"licenses/([a-z\-]+)")[0].str.upper().value_counts()
    st.caption("Distribusi lisensi Creative Commons: " + ", ".join(f"{k} ({fmt_id(v)})" for k, v in lis_counts.items()))

with st.expander("Ringkasan protokol eksperimen", icon=":material/menu_book:"):
    st.markdown(
        f"- **Data:** {fmt_id(hasil['n_klip'])} klip 3 detik (16 kHz mono) dari 10 spesies Indonesia di Xeno-Canto.\n"
        f"- **Split berbasis sesi:** Latih {fmt_id(hasil['n_latih'])}, validasi {fmt_id(hasil['n_validasi'])}, uji {fmt_id(hasil['n_uji'])} klip.\n"
        f"- **Model produksi:** BirdNET 2.4 + Regresi Logistik (C = {md['C']:.3f}), dilatih pada latih + validasi dengan kalibrasi suhu.\n"
        "- **Lisensi model:** BirdNET 2.4 berlisensi CC BY-NC-SA 4.0; klip contoh hanya diambil dari rekaman tanpa klausul ND."
    )
