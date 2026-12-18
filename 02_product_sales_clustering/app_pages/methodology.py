"""Halaman Metodologi — Alur pemodelan FastDTW, definisi metrik, dan spesifikasi."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from shared.components import page_header, section_header, step_cards
from shared.theme import fmt_id
from utils.dashboard_loader import load_strata_bundle

bundle = load_strata_bundle()
res = bundle["res"]
meta = res["metadata"]
cfg = meta["config"]

page_header(
    title="Metodologi klasterisasi FastDTW",
    subtitle="Alur transformasi data penjualan mingguan menjadi segmen produk tervalidasi beserta aturan guardrail.",
    eyebrow="Strata · Metodologi",
    badge=f"Radius FastDTW = {meta['distance']['radius']}",
)

section_header("Lima tahap eksperimen")
step_cards(
    [
        ("01 · Dataset", f"{fmt_id(meta['n_products'])} produk × {meta['n_weeks']} minggu", "Validasi kelengkapan ID unik, ketiadaan nilai negatif, dan deteksi minggu tanpa transaksi."),
        ("02 · Representasi", "3 skala komplementer", "Data asli mempertahankan level volume; Min-Max (0–1) dan Scale (z-score) mengisolasi bentuk pola."),
        ("03 · Matriks jarak", f"FastDTW radius {meta['distance']['radius']}", "Mengukur kesamaan dua deret waktu sambil menoleransi pergeseran fase antar minggu."),
        ("04 · Klasterisasi", f"{len(res['runs'])} model dievaluasi", "Enam algoritma (K-Means DBA, PAM, Hierarchical, DBSCAN, FCM, FCMdd) lintas K=2..6 dan eps."),
        ("05 · Guardrail", "Seleksi objektif", "Menolak partisi timpang lalu memilih peringkat rata-rata terbaik pada Silhouette, DBI, dan CHI."),
    ],
    accent_indices={1, 3},
)

c1, c2 = st.columns([1.4, 1.0], gap="medium")
with c1:
    section_header("Definisi metrik evaluasi")
    metrics_tbl = pd.DataFrame([
        ("Silhouette", "Makin tinggi makin baik (↑)", "Mengukur kekompakan internal dan keterpisahan antar klaster (−1 hingga 1)."),
        ("Davies-Bouldin (DBI)", "Makin kecil makin baik (↓)", "Rasio sebaran dalam klaster terhadap jarak antar pusat pada ruang MDS."),
        ("Calinski-Harabasz (CHI)", "Makin tinggi makin baik (↑)", "Rasio dispersi antar-klaster terhadap dispersi dalam klaster."),
        ("Balance", "Makin tinggi makin baik (↑)", "Entropi ukuran klaster ternormalisasi (0–1); mencegah satu klaster raksasa."),
        ("Eta-squared minggu nol", "Kontekstual (↓)", "Proporsi varians frekuensi minggu nol yang dijelaskan klaster."),
        ("Adjusted Rand Index (ARI)", "Makin tinggi makin baik (↑)", "Kesamaan dua partisi (0 = acak, 1 = identik) untuk uji stabilitas seed dan antar representasi."),
    ], columns=["Metrik", "Arah optimal", "Interpretasi"])
    st.dataframe(metrics_tbl, hide_index=True, width="stretch", alt="Ringkasan definisi enam metrik evaluasi klasterisasi")

with c2:
    section_header("Aturan guardrail seleksi")
    rules_tbl = pd.DataFrame([
        ("1", f"Minimal {cfg['MIN_CLUSTERS']} klaster non-noise terbentuk"),
        ("2", f"Skor Balance minimal {fmt_id(cfg['MIN_BALANCE'], 2)}"),
        ("3", f"Proporsi produk noise maksimal {int(100 * cfg['MAX_NOISE_SHARE'])}%"),
        ("4", "Peringkat rata-rata setara: Silhouette (↑), DBI (↓), CHI (↑)"),
    ], columns=["Aturan", "Kriteria"])
    st.dataframe(rules_tbl, hide_index=True, width="stretch", alt="Daftar empat aturan guardrail pemilihan model klasterisasi terbaik")

with st.expander("Metadata teknis eksperimen", icon=":material/settings:"):
    st.json(
        {
            "created_at_utc": meta.get("created_at_utc"),
            "runtime_s": meta.get("runtime_s"),
            "distance": meta.get("distance"),
            "best_models": res.get("best"),
            "stability": meta.get("stability"),
            "config": cfg,
        },
        expanded=False,
    )
st.caption("Klasterisasi bersifat deskriptif terhadap riwayat transaksi 52 minggu, bukan peramalan permintaan masa depan.")
