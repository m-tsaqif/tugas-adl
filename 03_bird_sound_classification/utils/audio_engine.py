"""Pengolahan audio, ekstraksi spektrogram, inferensi BirdNET 2.4 + LR, dan DTW untuk Avesonic."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import urllib.request
import warnings
import zipfile
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import config

SPECIES_MAP: dict[str, tuple[str, str, str]] = {
    "common_paradise_kingfisher": ("Cekakak-pita biasa", "Common Paradise Kingfisher", "Tanysiptera galatea"),
    "hair_crested_drongo": ("Srigunting jambul-rambut", "Hair-crested Drongo", "Dicrurus hottentottus"),
    "ivory_breasted_pitta": ("Paok halmahera", "Ivory-breasted Pitta", "Pitta maxima"),
    "mountain_tailorbird": ("Cinenen gunung", "Mountain Tailorbird", "Phyllergates cucullatus"),
    "olive_backed_sunbird": ("Burung-madu sriganti", "Olive-backed Sunbird", "Cinnyris jugularis"),
    "pygmy_cupwing": ("Berencet kerdil", "Pygmy Cupwing", "Pnoepyga pusilla"),
    "red_cheeked_parrot": ("Nuri pipi-merah", "Red-cheeked Parrot", "Geoffroyus geoffroyi"),
    "rusty_breasted_cuckoo": ("Wiwik uncuing", "Rusty-breasted Cuckoo", "Cacomantis sepulcralis"),
    "spangled_drongo": ("Srigunting lencana", "Spangled Drongo", "Dicrurus bracteatus"),
    "sulawesi_bush_warbler": ("Ceret sulawesi", "Sulawesi Bush Warbler", "Locustella castanea"),
}


def species_id_name(label: str) -> str:
    """Kembalikan nama umum bahasa Indonesia untuk label spesies."""
    return SPECIES_MAP.get(label, (label, label, label))[0]


@st.cache_data(show_spinner=False)
def load_results_json() -> dict:
    """Muat ringkasan hasil benchmark 7 metode dari ``model/hasil.json``."""
    return json.loads(config.RESULTS_JSON_FILE.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_metadata() -> pd.DataFrame:
    """Muat tabel metadata 7.172 klip dari ``dataset/metadata.csv``."""
    return pd.read_csv(config.METADATA_FILE)


@st.cache_data(show_spinner=False)
def load_sample_clips() -> tuple[list[dict], np.ndarray]:
    """Muat 30 metadata klip contoh beserta embedding BirdNET 2.4 terhitung."""
    entries = json.loads((config.SAMPLE_CLIPS_DIR / "contoh.json").read_text(encoding="utf-8"))
    emb = np.load(config.SAMPLE_CLIPS_DIR / "embedding.npy")
    return entries, emb


def sample_clip_path(filename: str) -> Path:
    """Kembalikan jalur absolut berkas WAV klip contoh."""
    return config.SAMPLE_CLIPS_DIR / filename


@st.cache_data(show_spinner=False)
def read_sample_wav(filename: str) -> np.ndarray:
    """Baca sinyal audio klip contoh sebagai larik float32 mono."""
    import soundfile as sf

    x, _ = sf.read(sample_clip_path(filename), dtype="float32")
    return x


@st.cache_resource(show_spinner=False)
def load_classifier() -> dict:
    """Muat bobot regresi logistik terkalibrasi dari ``model/model_birdnet_lr.npz``."""
    d = np.load(config.MODEL_LR_FILE)
    return {
        "W": d["W"].astype(np.float64),
        "b": d["b"].astype(np.float64),
        "suhu": float(d["suhu"]),
        "prior": d["prior"].astype(np.float64),
        "beta": float(d["beta"]),
        "wilayah": [str(w) for w in d["wilayah"]],
        "labels": [str(l) for l in d["labels"]],
    }


def region_options() -> list[str]:
    """Daftar wilayah Indonesia yang memiliki tabel prior lokasi."""
    return load_classifier()["wilayah"]


def decode_audio_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Baca unggahan audio (WAV/FLAC/OGG/MP3, fallback ffmpeg untuk M4A) ke mono float32."""
    import soundfile as sf

    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return x.mean(axis=1), int(sr)
    except Exception:
        ff = shutil.which("ffmpeg")
        if not ff:
            raise ValueError("Format berkas ini tidak dapat dibaca. Gunakan WAV, MP3, FLAC, atau OGG.")
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            proc = subprocess.run(
                [ff, "-v", "error", "-i", tmp_path, "-ac", "1", "-ar", str(config.SAMPLE_RATE), "-f", "f32le", "-"],
                capture_output=True,
                check=False,
            )
        finally:
            os.remove(tmp_path)
        if proc.returncode != 0 or len(proc.stdout) < 4:
            raise ValueError("Berkas audio tidak valid atau rusak.")
        return np.frombuffer(proc.stdout, dtype=np.float32).copy(), config.SAMPLE_RATE


def resample_to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    """Ubah laju cuplik audio menjadi 16 kHz secara rasional."""
    if sr == config.SAMPLE_RATE:
        return x.astype(np.float32)
    from scipy.signal import resample_poly

    g = gcd(int(sr), config.SAMPLE_RATE)
    return resample_poly(x, config.SAMPLE_RATE // g, int(sr) // g).astype(np.float32)


def band_energy_db(x: np.ndarray, lo: int = 1000, hi: int = 7500, n: int = 400, hop: int = 160) -> tuple[np.ndarray, int]:
    """Hitung energi (dB) pada pita suara burung 1–7,5 kHz per frame 25 ms."""
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    nfr = 1 + (len(x) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(nfr)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(n), axis=1)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / config.SAMPLE_RATE)
    return 10.0 * np.log10(spec[:, (freqs >= lo) & (freqs <= hi)].sum(axis=1) + 1e-12), hop


def select_active_windows(x: np.ndarray) -> list[dict]:
    """Potong audio 16 kHz menjadi jendela 3 detik dan pilih maksimal 8 jendela paling aktif."""
    clip_len = config.CLIP_SAMPLES
    if len(x) < clip_len:
        x = np.pad(x, (0, clip_len - len(x)))
    e, hop = band_energy_db(x)
    floor = np.percentile(e, 20)
    fpw = clip_len // hop
    windows = []
    for w in range(len(x) // clip_len):
        seg = e[w * fpw:(w + 1) * fpw]
        windows.append({
            "mulai": w * 3.0,
            "aktif": float((seg > floor + 10.0).mean()) if len(seg) else 0.0,
            "puncak": float(np.percentile(seg, 90)) if len(seg) else -120.0,
            "klip": x[w * clip_len:(w + 1) * clip_len],
        })
    active = [w for w in windows if w["aktif"] >= 0.15]
    key_fn = (lambda w: w["aktif"]) if active else (lambda w: w["puncak"])
    chosen = sorted(active or windows, key=key_fn, reverse=True)[: config.MAX_WINDOWS]
    for w in windows:
        w["dipakai"] = any(w is c for c in chosen)
    return windows


def compute_spectrogram(x: np.ndarray, n: int = 512, hop: int = 128, fmax: int = 8000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hitung spektrogram log (dB), sumbu waktu (detik), dan frekuensi (kHz)."""
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    nfr = 1 + (len(x) - n) // hop
    step = max(1, nfr // 900)
    idx = np.arange(n)[None, :] + (hop * step) * np.arange(nfr // step)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(n), axis=1)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / config.SAMPLE_RATE)
    S = S[:, freqs <= fmax]
    db = 10.0 * np.log10(S + 1e-10).T
    top_db = np.percentile(db, 99.7)
    db = np.clip(db, top_db - 62.0, top_db)
    return db, np.arange(db.shape[1]) * hop * step / config.SAMPLE_RATE, freqs[freqs <= fmax] / 1000.0


@st.cache_data(show_spinner=False)
def sample_spectrogram_png(filename: str, dark_mode: bool = False) -> bytes:
    """Bangun gambar PNG spektrogram adaptif Light/Dark untuk kartu galeri spesies."""
    from PIL import Image

    db, _, _ = compute_spectrogram(read_sample_wav(filename), n=256, hop=160)
    db = db[::-1]
    z = (db - db.min()) / max(1e-9, db.max() - db.min())
    if dark_mode:
        ramp = np.array([[20, 31, 26], [28, 53, 43], [38, 82, 64], [53, 120, 93], [73, 182, 133], [223, 194, 125]], dtype=np.float32)
    else:
        ramp = np.array([[250, 251, 250], [221, 234, 225], [178, 210, 190], [110, 168, 136], [36, 107, 79], [21, 52, 39]], dtype=np.float32)
    pos = z * (len(ramp) - 1)
    i0 = np.floor(pos).astype(int).clip(0, len(ramp) - 2)
    frac = (pos - i0)[..., None]
    rgb = (ramp[i0] * (1.0 - frac) + ramp[i0 + 1] * frac).astype(np.uint8)
    img = Image.fromarray(rgb).resize((rgb.shape[1], 110), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _birdnet_tflite_path() -> Path:
    return config.BIRDNET_DIR / "audio-model.tflite"


def birdnet_ready() -> bool:
    """Periksa apakah model TFLite BirdNET 2.4 sudah terunduh lokal."""
    return _birdnet_tflite_path().exists()


def download_birdnet() -> Path:
    """Unduh BirdNET 2.4 TFLite (~77 MB, sekali saja) ke ``model/birdnet/``."""
    target = _birdnet_tflite_path()
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        with urllib.request.urlopen(config.BIRDNET_URL, timeout=120) as resp:
            shutil.copyfileobj(resp, tmp)
        zip_path = tmp.name
    try:
        with zipfile.ZipFile(zip_path) as zf:
            member = next(m for m in zf.namelist() if m.endswith("audio-model.tflite"))
            tmp_out = target.with_suffix(".tmp")
            with zf.open(member) as src, open(tmp_out, "wb") as dst:
                shutil.copyfileobj(src, dst)
        os.replace(tmp_out, target)
    finally:
        os.remove(zip_path)
    return target


@st.cache_resource(show_spinner=False)
def _birdnet_interpreter():
    from ai_edge_litert.interpreter import Interpreter

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        interp = Interpreter(model_path=str(download_birdnet()), num_threads=2, experimental_preserve_all_tensors=True)
    interp.allocate_tensors()
    return interp, interp.get_input_details()[0]["index"], threading.Lock()


def extract_birdnet_embedding(clip_16k: np.ndarray) -> np.ndarray:
    """Ekstrak vektor embedding 1.024 dimensi BirdNET 2.4 dari satu klip 3 detik (16 kHz -> 48 kHz)."""
    from scipy.signal import resample

    interp, inp_idx, lock = _birdnet_interpreter()
    x48 = resample(clip_16k.astype(np.float32), 144000).astype(np.float32)[None, :]
    with lock:
        interp.set_tensor(inp_idx, x48)
        interp.invoke()
        return interp.get_tensor(config.BIRDNET_EMB_TENSOR)[0].copy()


def predict_probabilities(emb: np.ndarray, region: str | None = None) -> tuple[np.ndarray, list[str]]:
    """Hitung distribusi probabilitas terkalibrasi (opsional berbobot prior wilayah)."""
    clf = load_classifier()
    z = (np.atleast_2d(emb).astype(np.float64) @ clf["W"].T + clf["b"]) / clf["suhu"]
    z -= z.max(axis=1, keepdims=True)
    probs = np.exp(z)
    probs /= probs.sum(axis=1, keepdims=True)
    if region in clf["wilayah"]:
        probs = probs * (clf["prior"][clf["wilayah"].index(region)] ** clf["beta"])
        probs /= probs.sum(axis=1, keepdims=True)
    return probs, clf["labels"]


def combine_window_probs(probs: np.ndarray) -> np.ndarray:
    """Gabungkan probabilitas beberapa potongan 3 detik dengan rata-rata log-probabilitas."""
    g = np.exp(np.log(np.atleast_2d(probs) + 1e-9).mean(axis=0))
    return g / g.sum()


def infer_uploaded_audio(x16k: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Pilih jendela aktif dan ekstrak embedding BirdNET untuk seluruh potongan terpilih."""
    windows = select_active_windows(x16k)
    chosen = [w for w in windows if w["dipakai"]]
    return np.stack([extract_birdnet_embedding(w["klip"]) for w in chosen]), windows


@st.cache_data(show_spinner=False)
def sample_mfcc(filename: str, n_fft: int = 400, hop: int = 320, n_mel: int = 26, n_mfcc: int = 13) -> np.ndarray:
    """Hitung matriks MFCC 13 koefisien (CMN) untuk peragaan DTW."""
    from scipy.fft import dct

    x = read_sample_wav(filename)
    nfr = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(nfr)[:, None]
    power = np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / config.SAMPLE_RATE)
    mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    edges = 700.0 * (10.0 ** (np.linspace(mel(0), mel(config.SAMPLE_RATE / 2), n_mel + 2) / 2595.0) - 1.0)
    bank = np.maximum(
        0.0,
        np.minimum(
            (freqs[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
            (edges[2:, None] - freqs[None, :]) / (edges[2:, None] - edges[1:-1, None]),
        ),
    )
    M = dct(10.0 * np.log10(power @ bank.T + 1e-10), type=2, axis=1, norm="ortho")[:, :n_mfcc]
    return (M - M.mean(axis=0, keepdims=True)).astype(np.float32)


@st.cache_data(show_spinner=False)
def compute_sample_dtw(file_a: str, file_b: str, band: int = 30) -> tuple[np.ndarray, list[tuple[int, int]], float, float]:
    """Hitung matriks jarak MFCC, jalur optimal DTW, serta jarak DTW vs Euclidean."""
    A, B = sample_mfcc(file_a), sample_mfcc(file_b)
    n, m = len(A), len(B)
    D = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=-1))
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            acc[i, j] = D[i - 1, j - 1] + min(acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        choice = int(np.argmin([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]]))
        i, j = (i - 1, j - 1) if choice == 0 else ((i - 1, j) if choice == 1 else (i, j - 1))
    path = path[::-1]
    dtw_dist = float(acc[n, m] / len(path))
    euc_dist = float(np.mean(np.diag(D[: min(n, m), : min(n, m)])))
    return D, path, dtw_dist, euc_dist
