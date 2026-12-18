"""Halaman Eksplorasi Data — Galeri 10 spesies, audit Xeno-Canto, dan peta Indonesia."""
from __future__ import annotations

import streamlit as st

from shared.components import horizontal_bar_card, insight_box, kpi_row, page_header, section_header, step_cards
from shared.theme import PLOTLY_CONFIG, fmt_id, get_mode
from utils import audio_engine as ae, charts as ch

hasil = ae.load_results_json()
meta = ae.load_metadata()
samples, _ = ae.load_sample_clips()
per_sp = meta.groupby("label").agg(klip=("label", "size"), rekaman=("id_rekaman", "nunique"))
ordered = per_sp.sort_values("klip", ascending=False).index.tolist()
is_dark = get_mode() == "dark"

page_header(
    title="Eksplorasi dataset suara burung Indonesia",
    subtitle="Klip 3 detik (16 kHz) dari arsip terbuka Xeno-Canto untuk sepuluh spesies dengan cakupan rekaman Indonesia terbanyak.",
    eyebrow="Avesonic · Eksplorasi Data",
    badge=f"{fmt_id(hasil['n_klip'])} klip · {hasil['n_rekaman']} rekaman",
)

kpi_row([
    {"label": "Total klip audio", "value": fmt_id(hasil["n_klip"]), "sub": "durasi 3 detik · 16 kHz mono", "icon": "wave", "tone": "green"},
    {"label": "Rekaman lapangan", "value": fmt_id(hasil["n_rekaman"]), "sub": f"rata-rata {fmt_id(hasil['n_klip'] / hasil['n_rekaman'], 1)} klip/rekaman", "icon": "mic", "tone": "cream"},
    {"label": "Kontributor perekam", "value": fmt_id(hasil["n_perekam"]), "sub": "tersebar di seluruh Indonesia", "icon": "users", "tone": "teal"},
    {"label": "Median SNR", "value": f"{fmt_id(meta['snr_db'].median(), 1)} dB", "sub": "rasio kekuatan sinyal terhadap derau", "icon": "sliders", "tone": "olive"},
])

section_header("Galeri suara & spektrogram 10 spesies", "Dengarkan satu contoh klip uji dari setiap spesies beserta spektrogram frekuensinya.")
for row_labels in (ordered[:5], ordered[5:]):
    cols = st.columns(5, gap="medium")
    for col, lab in zip(cols, row_labels):
        idn, _, latin = ae.SPECIES_MAP[lab]
        clip = next(c for c in samples if c["label"] == lab)
        with col, st.container(border=True):
            st.markdown(f"**{idn}**")
            st.caption(f"*{latin}* · {fmt_id(per_sp.loc[lab, 'klip'])} klip")
            st.image(
                ae.sample_spectrogram_png(clip["berkas"], dark_mode=is_dark),
                width="stretch",
                alt=f"Spektrogram suara burung {idn}",
            )
            st.audio(str(ae.sample_clip_path(clip["berkas"])))
            st.caption(f"{clip['perekam']} · {clip['id_rekaman']}")

backup_pct = 100.0 * float((meta["seleksi"] == "cadangan").mean())
top_rec_sp, top_rec_share = max(hasil["eda"]["porsi_perekam_teratas"].items(), key=lambda kv: kv[1])
section_header("Tiga temuan audit kualitas data")
step_cards(
    [
        ("Audit 01", f"{hasil['n_duplikat_pasang']} rekaman ganda", f"Teridentifikasi unggahan ganda lintas split; {hasil['n_duplikat_klip']} klip salinan dibersihkan dari latih/validasi."),
        ("Audit 02", f"{100 * top_rec_share:.0f}% satu perekam", f"Rekaman {ae.species_id_name(top_rec_sp)} didominasi satu perekam, sehingga evaluasi perekam baru diukur terpisah."),
        ("Audit 03", f"{backup_pct:.1f}% klip cadangan", "Sebagian klip tidak lolos filter pita energi (sunyi atau frekuensi ekstrem seperti paok halmahera)."),
    ],
    accent_indices={1},
)

section_header("Penjelajah data terperinci")
sub_view = st.segmented_control(
    "Pilih tab eksplorasi",
    ["Profil spesies", "Jumlah per spesies", "Peta & wilayah", "Pembagian data", "Tabel metadata"],
    default="Profil spesies",
    label_visibility="collapsed",
) or "Profil spesies"

if sub_view == "Profil spesies":
    app_m = next(m for m in hasil["metode"] if m["model"].startswith("birdnet24"))
    lab = st.selectbox("Pilih spesies", ordered, format_func=ae.species_id_name)
    idn, eng, latin = ae.SPECIES_MAP[lab]
    sub_df = meta[meta["label"] == lab]
    rek_df = sub_df.drop_duplicates("id_rekaman")
    f1_sp = app_m["f1_spesies"][hasil["labels"].index(lab)]

    c1, c2 = st.columns([1.0, 1.35], gap="medium")
    with c1, st.container(border=True):
        st.markdown(f"### {idn}")
        st.caption(f"{eng} · *{latin}*")
        m1, m2 = st.columns(2)
        m1.metric("Jumlah klip", fmt_id(len(sub_df)), f"{len(rek_df)} rekaman")
        m2.metric("F1 BirdNET 2.4", fmt_id(f1_sp, 2), f"{rek_df['perekam'].nunique()} perekam")
        reg_counts = {w: n for w, n in hasil["eda"]["wilayah"][lab].items() if n}
        horizontal_bar_card(
            [{"label": w, "value": float(n), "text": f"{n} rek"} for w, n in sorted(reg_counts.items(), key=lambda kv: -kv[1])],
            caption="Sebaran wilayah perekaman.",
        )
    with c2, st.container(border=True):
        st.markdown("**Tiga klip uji pilihan**")
        for clip in [c for c in samples if c["label"] == lab]:
            ca, cb = st.columns([1.2, 1.0], gap="small")
            with ca:
                st.image(ae.sample_spectrogram_png(clip["berkas"], dark_mode=is_dark), width="stretch", alt=f"Spektrogram klip {clip['id_rekaman']} {idn}")
            with cb:
                st.audio(str(ae.sample_clip_path(clip["berkas"])))
                st.caption(f"{clip['perekam']} · {clip['lokasi'].split(',')[0]} · {clip['id_rekaman']}")

elif sub_view == "Jumlah per spesies":
    unit = st.segmented_control("Satuan hitung", ["Klip", "Rekaman"], default="Klip", label_visibility="collapsed") or "Klip"
    col_key = "klip" if unit == "Klip" else "rekaman"
    sorted_df = per_sp.sort_values(col_key, ascending=False)
    horizontal_bar_card(
        [{"label": ae.species_id_name(l), "sub": ae.SPECIES_MAP[l][2], "value": float(sorted_df.loc[l, col_key]), "text": fmt_id(sorted_df.loc[l, col_key])} for l in sorted_df.index],
        caption=f"Rasio spesies terbanyak terhadap tersedikit adalah {sorted_df['klip'].max() / sorted_df['klip'].min():.1f}x.",
    )

elif sub_view == "Peta & wilayah":
    map_mode = st.segmented_control("Visualisasi lokasi", ["Peta Indonesia", "Matriks spesies × wilayah"], default="Peta Indonesia", label_visibility="collapsed") or "Peta Indonesia"
    if map_mode == "Peta Indonesia":
        sp_opts = ["Semua spesies"] + ordered
        pick = st.selectbox("Saring spesies di peta", sp_opts, format_func=lambda x: x if x == "Semua spesies" else ae.species_id_name(x))
        with st.container(border=True):
            st.plotly_chart(
                ch.indonesia_recording_map(meta, None if pick == "Semua spesies" else pick),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Peta sebaran lokasi perekaman suara sepuluh spesies burung di kepulauan Indonesia",
            )
    else:
        with st.container(border=True):
            st.plotly_chart(
                ch.region_species_matrix(hasil["eda"]["wilayah"], ordered),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Matriks jumlah rekaman tiap spesies berdasarkan wilayah geografis Indonesia",
            )
            insight_box("Dua spesies srigunting hampir tidak pernah tumpang-tindih wilayahnya, sehingga informasi wilayah opsional membantu membedakan keduanya.", title="Manfaat prior wilayah")

elif sub_view == "Pembagian data":
    total_n = hasil["n_latih"] + hasil["n_validasi"] + hasil["n_uji"]
    horizontal_bar_card(
        [
            {"label": "Latih (Train)", "sub": "Bahan belajar parameter model", "value": float(hasil["n_latih"]), "text": f"{fmt_id(hasil['n_latih'])} ({100 * hasil['n_latih'] / total_n:.1f}%)"},
            {"label": "Validasi", "sub": "Penyetelan hiperparameter & kalibrasi suhu", "value": float(hasil["n_validasi"]), "text": f"{fmt_id(hasil['n_validasi'])} ({100 * hasil['n_validasi'] / total_n:.1f}%)"},
            {"label": "Uji (Test)", "sub": "Evaluasi akhir terisolasi per sesi rekaman", "value": float(hasil["n_uji"]), "text": f"{fmt_id(hasil['n_uji'])} ({100 * hasil['n_uji'] / total_n:.1f}%)"},
        ],
        max_val=float(total_n),
        caption="Klip dari satu sesi rekaman (perekam, tanggal, lokasi sama) tidak pernah dipisah lintas split.",
    )

else:
    cols_show = ["spesies", "nama_ilmiah", "bagian", "id_rekaman", "seleksi", "snr_db", "jenis_suara", "perekam", "lokasi", "tanggal"]
    st.dataframe(meta[cols_show], hide_index=True, width="stretch", height=420, alt="Tabel metadata lengkap rekaman suara burung Xeno-Canto Indonesia")
