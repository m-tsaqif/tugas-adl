"""Halaman Prediksi Audio — Uji klip contoh, unggah berkas, atau rekam langsung."""
from __future__ import annotations

import hashlib
import numpy as np
import streamlit as st

import config
from shared.components import horizontal_bar_card, insight_box, page_header
from shared.theme import PLOTLY_CONFIG, fmt_id, get_tokens
from utils import audio_engine as ae, charts as ch

hasil = ae.load_results_json()
samples, sample_embs = ae.load_sample_clips()
tokens = get_tokens()

page_header(
    title="Prediksi spesies dari rekaman suara",
    subtitle="Uji pengklasifikasi BirdNET 2.4 + regresi logistik pada klip contoh data uji, unggahan audio, atau rekaman mikrofon.",
    eyebrow="Avesonic · Inferensi Interaktif",
    badge="BirdNET 2.4 + Kalibrasi Suhu",
)


def _confidence_tier(prob: float) -> str:
    if prob >= 0.80:
        return "Keyakinan tinggi"
    if prob >= 0.50:
        return "Keyakinan sedang"
    return "Keyakinan rendah"


def _render_prediction_result(probs: np.ndarray, labels: list[str], audio_arr=None, windows=None, truth=None, region=None) -> None:
    order = np.argsort(-probs)
    top_idx = int(order[0])
    top_lab = labels[top_idx]
    idn, eng, latin = ae.SPECIES_MAP[top_lab]
    conf = float(probs[top_idx])

    with st.container(border=True):
        st.caption("HASIL PREDIKSI MODEL")
        st.markdown(f"### {idn}")
        st.caption(f"{eng} · *{latin}*")
        m1, m2 = st.columns(2)
        m1.metric("Probabilitas terkalibrasi", f"{100 * conf:.1f}%", _confidence_tier(conf))
        if truth is not None:
            truth_name = ae.species_id_name(truth)
            if truth == top_lab:
                m2.metric("Verifikasi label uji", "Tepat", truth_name)
            else:
                rank_true = int(np.where(np.array(labels)[order] == truth)[0][0]) + 1
                m2.metric("Verifikasi label uji", f"Peringkat #{rank_true}", f"Aktual: {truth_name}")
        elif region:
            m2.metric("Prior wilayah aktif", region, "pembobotan geografis")

        cal_bins = hasil.get("kalibrasi", [])
        cal_match = next((b for b in cal_bins if b["lo"] <= conf < b["hi"]), None)
        if cal_match:
            insight_box(
                f"Pada data uji, prediksi dengan rentang keyakinan {100 * cal_match['lo']:.0f}%–{100 * min(cal_match['hi'], 1.0):.0f}% "
                f"terbukti benar pada <b>{100 * cal_match['akurasi']:.1f}%</b> dari {fmt_id(cal_match['n'])} klip.",
                title="Keandalan keyakinan",
                tone="green" if conf >= 0.5 else "accent",
            )

    st.markdown("**Lima kandidat spesies teratas**")
    horizontal_bar_card(
        [
            {
                "label": ae.species_id_name(labels[i]),
                "sub": ae.SPECIES_MAP[labels[i]][2],
                "value": float(probs[i]),
                "text": f"{100 * probs[i]:.1f}%",
                "color": tokens["primary"] if idx == 0 else tokens["accent"],
            }
            for idx, i in enumerate(order[:5])
        ],
        max_val=1.0,
    )

    if audio_arr is not None:
        with st.container(border=True):
            st.markdown("**Spektrogram sinyal audio**")
            st.plotly_chart(
                ch.spectrogram_figure(audio_arr, windows),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Spektrogram frekuensi waktu untuk klip audio yang dianalisis",
            )


def _run_uploaded_audio(raw_bytes: bytes, region: str | None) -> None:
    cache_key = "ave_upload_" + hashlib.md5(raw_bytes).hexdigest()
    if cache_key not in st.session_state:
        try:
            x, sr = ae.decode_audio_bytes(raw_bytes)
        except Exception as exc:
            st.error(str(exc))
            return
        x = ae.resample_to_16k(x, sr)
        truncated = len(x) > config.MAX_SECONDS * config.SAMPLE_RATE
        x = x[: config.MAX_SECONDS * config.SAMPLE_RATE]
        if len(x) < config.SAMPLE_RATE // 2 or float(np.abs(x).max()) < 1e-4:
            st.error("Rekaman terlalu pendek atau nyaris tanpa sinyal suara.")
            return
        msg = "Mengekstrak embedding BirdNET 2.4..." if ae.birdnet_ready() else "Mengunduh model BirdNET 2.4 (~77 MB, sekali saja) lalu menganalisis..."
        try:
            with st.spinner(msg):
                embs, windows = ae.infer_uploaded_audio(x)
        except Exception as exc:
            st.error(f"Inferensi audio unggahan gagal ({type(exc).__name__}): {exc}")
            return
        st.session_state[cache_key] = (embs, windows, x, truncated)

    embs, windows, x, truncated = st.session_state[cache_key]
    probs_win, labels = ae.predict_probabilities(embs, region)
    if truncated:
        st.caption(f"Rekaman melebihi {config.MAX_SECONDS} detik; hanya {config.MAX_SECONDS} detik pertama yang dianalisis.")
    _render_prediction_result(ae.combine_window_probs(probs_win), labels, audio_arr=x, windows=windows, region=region)


left_c, right_c = st.columns([1.0, 1.35], gap="large")
with left_c, st.container(border=True):
    source = st.segmented_control(
        "Sumber audio",
        ["Klip contoh", "Unggah berkas", "Rekam mikrofon"],
        default="Klip contoh",
        label_visibility="collapsed",
    ) or "Klip contoh"

    uploaded_data = None
    chosen_idx = None
    if source == "Klip contoh":
        shuffled = np.random.default_rng(7).permutation(len(samples)).tolist()
        chosen_idx = st.selectbox("Pilih klip misteri (data uji)", shuffled, format_func=lambda k: f"Klip uji #{shuffled.index(k) + 1:02d}")
        clip = samples[chosen_idx]
        st.audio(str(ae.sample_clip_path(clip["berkas"])))
        st.caption(f"Perekam: {clip['perekam']} · {clip['lokasi']} · {clip['id_rekaman']}")
        if st.button("Jalankan prediksi spesies", type="primary", icon=":material/play_arrow:", width="stretch"):
            st.session_state["ave_revealed_clip"] = chosen_idx
    elif source == "Unggah berkas":
        up = st.file_uploader("Unggah audio suara burung", type=["wav", "mp3", "flac", "ogg", "m4a"])
        if up is not None:
            st.audio(up)
            uploaded_data = up.getvalue()
    else:
        rec = st.audio_input("Rekam suara burung dari mikrofon")
        if rec is not None:
            uploaded_data = rec.getvalue()

    reg_opts = ["Tidak ditentukan"] + ae.region_options()
    picked_reg = st.selectbox("Wilayah perekaman (opsional)", reg_opts, index=0)
    region_val = None if picked_reg == "Tidak ditentukan" else picked_reg
    insight_box(
        "Model hanya dilatih untuk <b>10 spesies Indonesia</b>. Suara lain tetap akan dipetakan ke salah satu dari sepuluh kelas; perhatikan skor keyakinan.",
        title="Batasan lingkup",
        tone="accent",
    )

with right_c:
    if source == "Klip contoh":
        if st.session_state.get("ave_revealed_clip") == chosen_idx:
            probs, labels = ae.predict_probabilities(sample_embs[chosen_idx], region_val)
            clip = samples[chosen_idx]
            _render_prediction_result(
                probs[0], labels, audio_arr=ae.read_sample_wav(clip["berkas"]), truth=clip["label"], region=region_val
            )
        else:
            with st.container(border=True):
                st.markdown("**Menunggu konfirmasi prediksi**")
                st.caption("Putar klip contoh di panel kiri, lalu tekan tombol Jalankan prediksi spesies untuk melihat distribusi probabilitas dan spektrogramnya.")
    elif uploaded_data is not None:
        _run_uploaded_audio(uploaded_data, region_val)
    else:
        with st.container(border=True):
            st.markdown("**Belum ada berkas audio**")
            st.caption("Unggah rekaman berdurasi 3–60 detik atau rekam langsung melalui mikrofon pada panel kiri.")
