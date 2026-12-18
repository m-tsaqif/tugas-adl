"""Loader ter-cache untuk dashboard Strata (membaca model_results.json tanpa melatih ulang)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import config
from utils import clustering_engine as ce, data_loader as dl, model_store as ms


@st.cache_resource(show_spinner="Memuat hasil model klasterisasi Strata...")
def load_strata_bundle() -> dict:
    """Muat bundel hasil 105 model FastDTW beserta statistik produk dan mingguan."""
    res = ms.load_results(config.RESULTS_FILE)
    W = np.asarray(res["W"], dtype=float)
    codes = np.asarray(res["codes"], dtype=str)
    weeks = [f"W{i}" for i in range(W.shape[1])]
    df = pd.DataFrame(W, columns=weeks)
    df.insert(0, config.ID_COLUMN, codes)
    stats = dl.build_product_statistics(df, config.ID_COLUMN, weeks)
    weekly = dl.build_weekly_statistics(df, weeks)
    X_map = {rep: ce.represent(W, rep) for rep in res["spaces"]}
    table = ms.metrics_table(res)
    return {
        "res": res,
        "W": W,
        "codes": codes,
        "weeks": weeks,
        "stats": stats,
        "weekly": weekly,
        "X": X_map,
        "table": table,
    }


def get_result(bundle: dict, key: str):
    """Ambil objek hasil klasterisasi terstruktur untuk kunci konfigurasi tertentu."""
    rep, algo, _, extra = key.split("|")
    return ms.run_to_result(
        bundle["res"]["runs"][key],
        bundle["res"]["spaces"][rep],
        extra if algo == "agglomerative" else None,
    )


def get_active_key(bundle: dict) -> str:
    """Kembalikan kunci model aktif pada sesi saat ini (default: model terbaik Data asli)."""
    best = bundle["res"]["best"]
    default_key = best.get(config.DEFAULT_REPRESENTATION) or next(
        (k for k in best.values() if k), next(iter(bundle["res"]["runs"]))
    )
    key = st.session_state.get("strata_active_key") or default_key
    if key not in bundle["res"]["runs"]:
        key = default_key
    st.session_state["strata_active_key"] = key
    return key


def cluster_name(cid: int) -> str:
    """Label manusiawi untuk ID klaster."""
    return "Noise" if int(cid) == -1 else f"Cluster {int(cid)}"


def silhouette_quality(score: float) -> str:
    """Interpretasi ringkas kualitas skor Silhouette."""
    if not np.isfinite(score):
        return "Tidak terdefinisi"
    if score >= 0.5:
        return "Pemisahan kuat"
    if score >= 0.25:
        return "Struktur wajar"
    if score >= 0.1:
        return "Pemisahan lemah"
    return "Tumpang-tindih"


def product_cluster_table(W: np.ndarray, codes: np.ndarray, mask: np.ndarray) -> pd.DataFrame:
    """Susun tabel produk dalam satu klaster lengkap dengan sparkline pola mingguan."""
    G = W[mask]
    c = codes[mask]
    mean = G.mean(axis=1)
    cv = np.where(mean > 0, G.std(axis=1) / np.where(mean > 0, mean, 1.0), 0.0)
    x = np.arange(W.shape[1], dtype=float)
    xc = x - x.mean()
    slope = (G - mean[:, None]) @ xc / (xc @ xc)
    return pd.DataFrame({
        "Produk": c,
        "Total volume": G.sum(axis=1),
        "Rata-rata/minggu": mean,
        "Minggu nol": (G == 0).sum(axis=1),
        "Variasi (CV)": cv,
        "Tren/minggu": slope,
        "Pola": [row.tolist() for row in G],
    }).sort_values("Total volume", ascending=False).reset_index(drop=True)
