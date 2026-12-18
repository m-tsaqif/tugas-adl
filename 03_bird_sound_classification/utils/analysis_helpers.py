"""Helper EDA, training Logistic Regression terkalibrasi (load-or-train), dan ekspor output Avesonic."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from shared.runtime import load_or_train, resolve_device


def load_classifier_npz(path: Path) -> dict:
    """Muat bobot model regresi logistik terkalibrasi dari berkas ``.npz``."""
    d = np.load(path)
    return {
        "W": d["W"].astype(np.float64),
        "b": d["b"].astype(np.float64),
        "suhu": float(d["suhu"]),
        "prior": d["prior"].astype(np.float64),
        "beta": float(d["beta"]),
        "wilayah": [str(w) for w in d["wilayah"]],
        "labels": [str(l) for l in d["labels"]],
    }


def save_classifier_npz(artifact: dict, path: Path) -> None:
    """Simpan bobot model regresi logistik terkalibrasi ke berkas ``.npz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        W=artifact["W"].astype(np.float32),
        b=artifact["b"].astype(np.float32),
        suhu=np.array(artifact["suhu"], dtype=np.float64),
        prior=artifact["prior"].astype(np.float32),
        beta=np.array(artifact["beta"], dtype=np.float64),
        wilayah=np.array(artifact["wilayah"]),
        labels=np.array(artifact["labels"]),
    )


def fit_temperature_scaling(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Kalibrasi suhu skalar T > 0 dengan meminimalkan negative log-likelihood validasi."""
    def nll(temp_arr):
        t = max(float(temp_arr[0]), 0.05)
        z = logits / t
        z -= z.max(axis=1, keepdims=True)
        log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-log_probs[np.arange(len(y_true)), y_true].mean())

    res = minimize(nll, x0=[1.0], bounds=[(0.1, 10.0)], method="L-BFGS-B")
    return float(res.x[0])


def train_birdnet_lr_classifier(
    embeddings: np.ndarray,
    labels_str: np.ndarray,
    splits: np.ndarray,
    regions: np.ndarray | None = None,
    c_reg: float = 0.1,
    random_state: int = 42,
) -> dict:
    """Latih regresi logistik ber-regularisasi di atas embedding BirdNET 2.4 beserta kalibrasi suhu."""
    classes = sorted(set(labels_str.tolist()))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([class_to_idx[c] for c in labels_str], dtype=int)

    train_mask = np.isin(splits, ["latih", "validasi"])
    val_mask = splits == "validasi"
    if not train_mask.any():
        train_mask = np.ones(len(y), dtype=bool)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(embeddings[train_mask])
    clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=random_state)
    clf.fit(X_train, y[train_mask])

    # Lebur standardisasi ke bobot W dan bias b agar inferensi cukup satu operasi matriks NumPy
    scale = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)
    W = clf.coef_ / scale[None, :]
    b = clf.intercept_ - (clf.coef_ * (scaler.mean_ / scale)[None, :]).sum(axis=1)

    cal_mask = val_mask if val_mask.any() else train_mask
    logits = embeddings[cal_mask] @ W.T + b
    temp = fit_temperature_scaling(logits, y[cal_mask])

    if regions is not None:
        reg_list = sorted(r for r in set(regions[train_mask].tolist()) if r and r != "tidak diketahui")
        prior = np.ones((len(reg_list), len(classes)), dtype=np.float64)
        for ri, reg in enumerate(reg_list):
            sub = y[train_mask & (regions == reg)]
            counts = np.bincount(sub, minlength=len(classes)) + 1.0
            prior[ri] = counts / counts.sum()
    else:
        reg_list = []
        prior = np.zeros((0, len(classes)), dtype=np.float64)

    return {
        "W": W,
        "b": b,
        "suhu": temp,
        "prior": prior,
        "beta": 0.25,
        "wilayah": reg_list,
        "labels": classes,
    }


def extract_or_load_raw_embeddings(
    raw_dataset_dir: Path,
    cache_path: Path | None = None,
    force_extract: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Ekstrak embedding BirdNET 2.4 (1.024-dim) dari seluruh 7.171 klip WAV mentah atau muat cache .npy."""
    meta_raw = pd.read_csv(raw_dataset_dir / "metadata.csv")
    emb_file = cache_path or (raw_dataset_dir / "emb_birdnet24.npy")
    if emb_file.exists() and not force_extract:
        emb = np.load(emb_file)
        if len(emb) == len(meta_raw):
            print(f"[CACHE] Embedding BirdNET ({emb.shape}) dimuat dari {emb_file.name}")
            return emb, meta_raw

    import soundfile as sf
    from tqdm import tqdm
    from utils.audio_engine import extract_birdnet_embedding, resample_to_16k

    vectors = []
    for rel_wav in tqdm(meta_raw["berkas"].tolist(), desc="Ekstraksi embedding BirdNET 2.4"):
        wav_path = raw_dataset_dir / rel_wav
        x, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        x16 = resample_to_16k(x.mean(axis=1), int(sr))
        vectors.append(extract_birdnet_embedding(x16))

    emb = np.stack(vectors).astype(np.float32)
    emb_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_file, emb)
    print(f"[SAVED] Embedding BirdNET tersimpan di {emb_file}")
    return emb, meta_raw


def load_or_train_avesonic_classifier(
    model_path: Path,
    raw_dataset_dir: Path,
    use_gpu: bool = True,
    force_retrain: bool = False,
) -> tuple[dict, bool]:
    """Muat ``model_birdnet_lr.npz`` jika sudah ada; latih ulang dari dataset/raw/ bila belum ada."""
    dev = resolve_device(use_gpu=use_gpu)

    def _train():
        if not (raw_dataset_dir / "metadata.csv").exists():
            raise FileNotFoundError(
                f"Dataset audio mentah belum ditemukan di {raw_dataset_dir}. "
                "Pastikan burung_indonesia_10spesies sudah diekstrak ke dataset/raw/."
            )
        emb, meta_raw = extract_or_load_raw_embeddings(raw_dataset_dir, force_extract=False)
        return train_birdnet_lr_classifier(
            embeddings=emb,
            labels_str=meta_raw["label"].to_numpy(),
            splits=meta_raw["bagian"].to_numpy(),
        )

    return load_or_train(
        model_path=model_path,
        loader_fn=load_classifier_npz,
        trainer_fn=_train,
        saver_fn=save_classifier_npz,
        force_retrain=force_retrain,
        label=f"Avesonic BirdNET-LR Classifier ({dev['label']})",
    )


def evaluate_sample_clips(artifact: dict, sample_embeddings: np.ndarray, sample_meta: list[dict]) -> dict[str, float | int]:
    """Evaluasi akurasi dan Macro-F1 model pada 30 klip uji contoh."""
    z = (sample_embeddings.astype(np.float64) @ artifact["W"].T + artifact["b"]) / artifact["suhu"]
    preds = [artifact["labels"][int(i)] for i in z.argmax(axis=1)]
    truths = [c["label"] for c in sample_meta]
    return {
        "n_samples": len(truths),
        "n_correct": int(sum(p == t for p, t in zip(preds, truths))),
        "accuracy": float(accuracy_score(truths, preds)),
        "macro_f1": float(f1_score(truths, preds, average="macro")),
    }


def compute_mfcc_dtw_alignment(path_a: Path, path_b: Path, band: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Hitung matriks jarak antar-frame MFCC dan jalur penyelarasan DTW optimal dua klip WAV."""
    from scipy.fft import dct
    import soundfile as sf

    def _mfcc_frames(path: Path) -> np.ndarray:
        xa, sra = sf.read(path, dtype="float32")
        n_fft, hop, n_mel, n_mfcc = 400, 320, 26, 13
        nfr = 1 + (len(xa) - n_fft) // hop
        idx = np.arange(n_fft)[None, :] + hop * np.arange(nfr)[:, None]
        pw = np.abs(np.fft.rfft(xa[idx] * np.hanning(n_fft), axis=1)) ** 2
        fr = np.fft.rfftfreq(n_fft, 1.0 / sra)
        mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
        edges = 700.0 * (10.0 ** (np.linspace(mel(0), mel(sra / 2), n_mel + 2) / 2595.0) - 1.0)
        bk = np.maximum(
            0.0,
            np.minimum(
                (fr[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
                (edges[2:, None] - fr[None, :]) / (edges[2:, None] - edges[1:-1, None]),
            ),
        )
        m = dct(10.0 * np.log10(pw @ bk.T + 1e-10), type=2, axis=1, norm="ortho")[:, :n_mfcc]
        return (m - m.mean(axis=0, keepdims=True)).astype(np.float32)

    A_m, B_m = _mfcc_frames(path_a), _mfcc_frames(path_b)
    D_m = np.sqrt(((A_m[:, None, :] - B_m[None, :, :]) ** 2).sum(axis=-1))
    n_m, m_m = D_m.shape
    acc = np.full((n_m + 1, m_m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n_m + 1):
        for j in range(max(1, i - band), min(m_m, i + band) + 1):
            acc[i, j] = D_m[i - 1, j - 1] + min(acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])
    pi, pj, path_p = n_m, m_m, []
    while pi > 1 or pj > 1:
        path_p.append((pi - 1, pj - 1))
        _, pi, pj = min(
            [(acc[pi - 1, pj - 1], pi - 1, pj - 1), (acc[pi - 1, pj], pi - 1, pj), (acc[pi, pj - 1], pi, pj - 1)],
            key=lambda z: z[0],
        )
    return D_m, np.array(path_p[::-1])


def evaluate_dtw_pair_demo(sample_meta: list[dict], sample_clips_dir: Path) -> pd.DataFrame:
    """Bandingkan jarak MFCC DTW vs Euclidean pada pasangan spesies sama dan berbeda."""
    from scipy.fft import dct
    import soundfile as sf

    def _mfcc(path: Path) -> np.ndarray:
        x, sr = sf.read(path, dtype="float32")
        n_fft, hop, n_mel, n_mfcc = 400, 320, 26, 13
        nfr = 1 + (len(x) - n_fft) // hop
        idx = np.arange(n_fft)[None, :] + hop * np.arange(nfr)[:, None]
        power = np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1)) ** 2
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
        edges = 700.0 * (10.0 ** (np.linspace(mel(0), mel(sr / 2), n_mel + 2) / 2595.0) - 1.0)
        bank = np.maximum(
            0.0,
            np.minimum(
                (freqs[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
                (edges[2:, None] - freqs[None, :]) / (edges[2:, None] - edges[1:-1, None]),
            ),
        )
        m = dct(10.0 * np.log10(power @ bank.T + 1e-10), type=2, axis=1, norm="ortho")[:, :n_mfcc]
        return (m - m.mean(axis=0, keepdims=True)).astype(np.float32)

    def _pair_dist(fa: str, fb: str, band: int = 30) -> tuple[float, float]:
        A, B = _mfcc(sample_clips_dir / fa), _mfcc(sample_clips_dir / fb)
        n, m = len(A), len(B)
        D = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=-1))
        acc = np.full((n + 1, m + 1), np.inf)
        acc[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(max(1, i - band), min(m, i + band) + 1):
                acc[i, j] = D[i - 1, j - 1] + min(acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])
        return float(acc[n, m] / max(n, m)), float(np.mean(np.diag(D[: min(n, m), : min(n, m)])))

    by_lab: dict[str, list[dict]] = {}
    for item in sample_meta:
        by_lab.setdefault(item["label"], []).append(item)
    labs = sorted(by_lab)
    same_a, same_b = by_lab[labs[0]][0], by_lab[labs[0]][1]
    diff_b = by_lab[labs[1]][0]
    d_same_dtw, d_same_eu = _pair_dist(same_a["berkas"], same_b["berkas"])
    d_diff_dtw, d_diff_eu = _pair_dist(same_a["berkas"], diff_b["berkas"])
    return pd.DataFrame([
        {"Pasangan": f"Spesies sama ({same_a['spesies']})", "Jarak_Euclidean": round(d_same_eu, 2), "Jarak_DTW": round(d_same_dtw, 2)},
        {"Pasangan": f"Spesies berbeda ({same_a['spesies']} vs {diff_b['spesies']})", "Jarak_Euclidean": round(d_diff_eu, 2), "Jarak_DTW": round(d_diff_dtw, 2)},
    ])


def save_avesonic_outputs(
    meta: pd.DataFrame,
    hasil: dict,
    sample_eval: dict,
    output_dir: Path,
    sample_meta: list[dict] | None = None,
    sample_clips_dir: Path | None = None,
    sample_emb: np.ndarray | None = None,
    artifact: dict | None = None,
    show: bool = True,
) -> list[Path]:
    """Simpan dan tampilkan seluruh visualisasi dashboard Avesonic (EDA peta/wilayah/SNR, spektrogram, DTW, 7 metode, CI selisih, confusion, kalibrasi)."""
    import soundfile as sf
    from scipy.fft import dct
    from utils.audio_engine import compute_spectrogram, species_id_name

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    plt.rcParams.update({"axes.edgecolor": "#B8C4BC", "axes.grid": True, "grid.alpha": 0.25})
    c_green, c_gold, c_teal, c_red = "#1F6347", "#A47A22", "#1F6E6D", "#A82D24"

    species_summary = (
        meta.groupby(["spesies", "nama_ilmiah", "label"], as_index=False)
        .agg(
            jumlah_klip=("label", "size"),
            jumlah_rekaman=("id_rekaman", "nunique"),
            jumlah_perekam=("perekam", "nunique"),
            median_snr_db=("snr_db", "median"),
            persen_aktif=("seleksi", lambda s: round(100.0 * (s == "aktivitas").mean(), 1)),
        )
        .sort_values("jumlah_klip", ascending=False)
    )
    p_csv = output_dir / "avesonic_species_summary.csv"
    species_summary.to_csv(p_csv, index=False)
    saved.append(p_csv)

    bench_rows = [
        {
            "Metode": m["nama"],
            "Keluarga": m["keluarga"],
            "Macro_F1_Uji": m["uji_f1"],
            "CI_Lo": m["lo"],
            "CI_Hi": m["hi"],
            "Akurasi_Klip": m["uji_akurasi"],
            "Akurasi_Rekaman": m["rekaman_akurasi"],
            "CV_Sesi": m.get("cv_sesi"),
            "CV_Perekam": m.get("cv_perekam"),
        }
        for m in hasil["metode"]
    ]
    p_bench = output_dir / "avesonic_benchmark_methods.csv"
    pd.DataFrame(bench_rows).to_csv(p_bench, index=False)
    saved.append(p_bench)

    p_eval = output_dir / "avesonic_sample_clip_eval.json"
    p_eval.write_text(json.dumps(sample_eval, indent=2), encoding="utf-8")
    saved.append(p_eval)

    # 1. EDA: Distribusi Klip + Median SNR per Spesies
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=140)
    ordered = species_summary.iloc[::-1]
    ax1.barh(ordered["spesies"], ordered["jumlah_klip"], color=c_green)
    ax1.set_title("Jumlah Klip Audio 3 Detik per Spesies", fontweight="bold")
    ax1.set_xlabel("Jumlah Klip")
    ax2.barh(ordered["spesies"], ordered["median_snr_db"], color=c_gold)
    ax2.set_title("Median Kejernihan Sinyal (SNR dB) per Spesies", fontweight="bold")
    ax2.set_xlabel("Median SNR (dB)")
    fig.tight_layout()
    p_fig1 = output_dir / "avesonic_eda_species_snr.png"
    fig.savefig(p_fig1)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p_fig1)

    # 2. EDA Geografis: Peta Koordinat Rekaman Indonesia + Matriks Wilayah × Spesies
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=140)
    geo = meta.dropna(subset=["lat", "lon"]).groupby(["lat", "lon"], as_index=False).size()
    ax1.scatter(geo["lon"], geo["lat"], s=14 + 4.0 * np.sqrt(geo["size"]), c=c_green, alpha=0.68, edgecolors="#FFFFFF", linewidth=0.5)
    ax1.set_xlim(94, 142)
    ax1.set_ylim(-11.5, 6.5)
    ax1.set_title("Peta Sebaran Titik Perekaman Xeno-Canto di Indonesia", fontweight="bold")
    ax1.set_xlabel("Bujur Timur (°BT)")
    ax1.set_ylabel("Lintang (°LU / °LS)")

    reg_dict = hasil.get("eda", {}).get("wilayah", {})
    if reg_dict:
        regions = [w for w in next(iter(reg_dict.values())) if w != "tidak diketahui"]
        ord_labs = hasil["labels"]
        mat_r = np.array([[reg_dict.get(lab, {}).get(w, 0) for w in regions] for lab in ord_labs], dtype=float)
        im_r = ax2.imshow(mat_r, cmap="Greens", aspect="auto")
        ax2.set_xticks(range(len(regions)))
        ax2.set_xticklabels([w.title() for w in regions], rotation=30, ha="right", fontsize=8.5)
        ax2.set_yticks(range(len(ord_labs)))
        ax2.set_yticklabels([species_id_name(l) for l in ord_labs], fontsize=8.5)
        for i in range(len(ord_labs)):
            for j in range(len(regions)):
                v = int(mat_r[i, j])
                if v > 0:
                    ax2.text(j, i, str(v), ha="center", va="center", color="white" if v > mat_r.max() * 0.5 else "#0F241B", fontsize=8)
        ax2.set_title("Matriks Distribusi Rekaman: Spesies × Wilayah", fontweight="bold")
        fig.colorbar(im_r, ax=ax2, fraction=0.046, pad=0.03, label="Rekaman")
    fig.tight_layout()
    p_fig2 = output_dir / "avesonic_eda_geo_regions.png"
    fig.savefig(p_fig2)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p_fig2)

    # 3. Visualisasi Akustik: Spektrogram Log-dB Klip WAV Nyata + Peta Penyelarasan MFCC-DTW
    if sample_meta and sample_clips_dir and (sample_clips_dir / sample_meta[0]["berkas"]).exists():
        x_wav, sr = sf.read(sample_clips_dir / sample_meta[0]["berkas"], dtype="float32")
        db, times, freqs = compute_spectrogram(x_wav)

        def _mfcc_local(path: Path) -> np.ndarray:
            xa, sra = sf.read(path, dtype="float32")
            n_fft, hop, n_mel, n_mfcc = 400, 320, 26, 13
            nfr = 1 + (len(xa) - n_fft) // hop
            idx = np.arange(n_fft)[None, :] + hop * np.arange(nfr)[:, None]
            pw = np.abs(np.fft.rfft(xa[idx] * np.hanning(n_fft), axis=1)) ** 2
            fr = np.fft.rfftfreq(n_fft, 1.0 / sra)
            mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
            edges = 700.0 * (10.0 ** (np.linspace(mel(0), mel(sra / 2), n_mel + 2) / 2595.0) - 1.0)
            bk = np.maximum(0.0, np.minimum((fr[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
                                            (edges[2:, None] - fr[None, :]) / (edges[2:, None] - edges[1:-1, None])))
            m = dct(10.0 * np.log10(pw @ bk.T + 1e-10), type=2, axis=1, norm="ortho")[:, :n_mfcc]
            return (m - m.mean(axis=0, keepdims=True)).astype(np.float32)

        A_m = _mfcc_local(sample_clips_dir / sample_meta[0]["berkas"])
        B_m = _mfcc_local(sample_clips_dir / sample_meta[1]["berkas"])
        D_m = np.sqrt(((A_m[:, None, :] - B_m[None, :, :]) ** 2).sum(axis=-1))
        n_m, m_m = D_m.shape
        acc = np.full((n_m + 1, m_m + 1), np.inf)
        acc[0, 0] = 0.0
        for i in range(1, n_m + 1):
            for j in range(max(1, i - 30), min(m_m, i + 30) + 1):
                acc[i, j] = D_m[i - 1, j - 1] + min(acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])
        pi, pj, path_p = n_m, m_m, []
        while pi > 1 or pj > 1:
            path_p.append((pi - 1, pj - 1))
            cand = [(acc[pi - 1, pj - 1], pi - 1, pj - 1), (acc[pi - 1, pj], pi - 1, pj), (acc[pi, pj - 1], pi, pj - 1)]
            _, pi, pj = min(cand, key=lambda z: z[0])
        path_arr = np.array(path_p[::-1])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.3), dpi=140)
        ax1.imshow(db, origin="lower", aspect="auto", cmap="Greens", extent=[times[0], times[-1], freqs[0], freqs[-1]])
        ax1.set_title(f"Spektrogram Log-dB: {sample_meta[0]['spesies']}", fontweight="bold")
        ax1.set_xlabel("Waktu (detik)")
        ax1.set_ylabel("Frekuensi (kHz)")

        ax2.imshow(D_m, origin="lower", aspect="auto", cmap="YlGn")
        ax2.plot([0, m_m - 1], [0, n_m - 1], color=c_red, linestyle="--", linewidth=1.4, label="Diagonal Euclidean")
        ax2.plot(path_arr[:, 1], path_arr[:, 0], color=c_gold, linewidth=2.4, label="Jalur DTW optimal")
        ax2.set_title("Penyelarasan Akustik MFCC + DTW (2 Klip Spesies Sama)", fontweight="bold")
        ax2.set_xlabel("Frame Klip B")
        ax2.set_ylabel("Frame Klip A")
        ax2.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        p_fig3 = output_dir / "avesonic_acoustic_spectrogram_dtw.png"
        fig.savefig(p_fig3)
        if show:
            plt.show()
        plt.close(fig)
        saved.append(p_fig3)

    # 4. Benchmark 7 Metode (CI 95%), Selisih Bootstrap CI, CV Sesi vs Perekam Baru, & Voting Multi-Jendela
    df_m = pd.DataFrame(bench_rows).sort_values("Macro_F1_Uji")
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), dpi=140)
    ax1, ax2, ax3, ax4 = axes.ravel()
    errs = np.vstack([df_m["Macro_F1_Uji"] - df_m["CI_Lo"], df_m["CI_Hi"] - df_m["Macro_F1_Uji"]])
    cols = [c_green if k == "Model suara burung terlatih" else c_gold for k in df_m["Keluarga"]]
    ax1.barh(df_m["Metode"], df_m["Macro_F1_Uji"], xerr=errs, color=cols, capsize=3)
    ax1.set_xlim(0, 1.0)
    ax1.set_title("Macro-F1 Uji 7 Metode (Rentang Kepercayaan 95%)", fontweight="bold")
    ax1.set_xlabel("Macro-F1")

    sel = hasil.get("selisih", [])[:6]
    if sel:
        s_lbls = [f"{r['a'].replace('_baru', '')} − {r['b'].replace('_baru', '')}" for r in sel][::-1]
        s_val = [r["selisih"] for r in sel][::-1]
        s_err = np.vstack([[r["selisih"] - r["lo"] for r in sel][::-1], [r["hi"] - r["selisih"] for r in sel][::-1]])
        s_col = [c_green if (r["lo"] > 0 or r["hi"] < 0) else "#7E8C84" for r in sel][::-1]
        ax2.errorbar(s_val, np.arange(len(s_lbls)), xerr=s_err, fmt="o", color=c_green, ecolor="#3B5348", capsize=3)
        for idx_s, (v_s, c_s) in enumerate(zip(s_val, s_col)):
            ax2.scatter([v_s], [idx_s], s=60, color=c_s, zorder=5)
        ax2.axvline(0.0, color=c_red, linestyle="--", linewidth=1.3)
        ax2.set_yticks(range(len(s_lbls)))
        ax2.set_yticklabels(s_lbls, fontsize=8.5)
        ax2.set_title("Uji Selisih Berpasangan Macro-F1 (Bootstrap 95% CI)", fontweight="bold")
        ax2.set_xlabel("Selisih Macro-F1")

    cv_df = df_m.dropna(subset=["CV_Sesi", "CV_Perekam"])
    if not cv_df.empty:
        y_cv = np.arange(len(cv_df))
        ax3.barh(y_cv - 0.17, cv_df["CV_Sesi"], height=0.32, color=c_green, label="CV Sesi")
        ax3.barh(y_cv + 0.17, cv_df["CV_Perekam"], height=0.32, color=c_gold, label="CV Perekam Baru")
        ax3.set_yticks(y_cv)
        ax3.set_yticklabels(cv_df["Metode"], fontsize=8.5)
        ax3.set_xlim(0.4, 1.0)
        ax3.set_title("Generalisasi: CV Sesi vs CV Perekam Baru", fontweight="bold")
        ax3.set_xlabel("Macro-F1")
        ax3.legend(frameon=False)

    pot = hasil.get("potongan", {})
    if pot:
        ks = [int(k) for k in pot]
        vs = [float(pot[str(k)]) for k in ks]
        ax4.plot(ks, vs, marker="o", color=c_green, linewidth=2.3)
        ax4.fill_between(ks, vs, min(vs) - 0.02, color=c_green, alpha=0.12)
        ax4.set_xticks(ks)
        ax4.set_title("Peningkatan Macro-F1 dengan Voting Multi-Jendela", fontweight="bold")
        ax4.set_xlabel("Jumlah Jendela 3 Detik per Rekaman")
        ax4.set_ylabel("Macro-F1 Rekaman")
    fig.tight_layout()
    p_fig4 = output_dir / "avesonic_eval_methods_cv_windows.png"
    fig.savefig(p_fig4)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p_fig4)

    # 5. Confusion Matrix 10×10 + F1 per Spesies + Kalibrasi + Contoh Probabilitas Prediksi Top-5
    bn = next(m for m in hasil["metode"] if m["model"].startswith("birdnet24"))
    cm = np.array(bn["confusion"], dtype=float)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6), dpi=140)
    ax1, ax2, ax3, ax4 = axes.ravel()

    im = ax1.imshow(cm_norm, cmap="Greens", vmin=0, vmax=1)
    short_sp = [species_id_name(l)[:18] for l in hasil["labels"]]
    ax1.set_xticks(range(len(short_sp)))
    ax1.set_yticks(range(len(short_sp)))
    ax1.set_xticklabels(short_sp, rotation=38, ha="right", fontsize=8)
    ax1.set_yticklabels(short_sp, fontsize=8)
    for i in range(len(short_sp)):
        for j in range(len(short_sp)):
            val = int(cm[i, j])
            if val > 0:
                ax1.text(j, i, str(val), ha="center", va="center", color="white" if cm_norm[i, j] > 0.55 else "#0F241B", fontsize=7.5)
    ax1.set_title("Matriks Kebingungan Uji — BirdNET 2.4 + LR", fontweight="bold")
    ax1.set_xlabel("Prediksi")
    ax1.set_ylabel("Aktual")

    sp_order = np.argsort(bn["f1_spesies"])
    ax2.barh([short_sp[i] for i in sp_order], [bn["f1_spesies"][i] for i in sp_order], color=c_teal)
    ax2.set_xlim(0.4, 1.0)
    ax2.set_title("Skor F1 Uji per Spesies (BirdNET 2.4 + LR)", fontweight="bold")
    ax2.set_xlabel("F1 Score")

    kal = hasil.get("kalibrasi", [])
    if kal:
        klbls = [f"{int(100 * k['lo'])}–{int(100 * min(k['hi'], 1.0))}%" for k in kal]
        kaccs = [100.0 * k["akurasi"] for k in kal]
        ax3.bar(klbls, kaccs, color=c_green, width=0.52)
        for ik, kv in enumerate(kaccs):
            ax3.text(ik, kv + 2.0, f"{kv:.1f}%", ha="center", fontweight="bold", fontsize=9)
        ax3.set_ylim(0, 108)
        ax3.set_title("Kalibrasi Suhu: Akurasi Empiris per Rentang Keyakinan", fontweight="bold")
        ax3.set_xlabel("Rentang Keyakinan Model")
        ax3.set_ylabel("Akurasi Empiris (%)")

    if sample_emb is not None and artifact is not None and sample_meta:
        logits0 = (sample_emb[0].astype(np.float64) @ artifact["W"].T + artifact["b"]) / artifact["suhu"]
        logits0 -= logits0.max()
        probs0 = np.exp(logits0) / np.exp(logits0).sum()
        top5 = np.argsort(-probs0)[:5][::-1]
        ax4.barh([species_id_name(artifact["labels"][i])[:22] for i in top5], [100.0 * probs0[i] for i in top5], color=[c_gold if i != top5[-1] else c_green for i in top5])
        ax4.set_xlim(0, 105)
        ax4.set_title(f"Contoh Prediksi Top-5 ({sample_meta[0]['spesies']})", fontweight="bold")
        ax4.set_xlabel("Probabilitas Terkalibrasi (%)")
    fig.tight_layout()
    p_fig5 = output_dir / "avesonic_confusion_calibration_predict.png"
    fig.savefig(p_fig5)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p_fig5)

    return saved
