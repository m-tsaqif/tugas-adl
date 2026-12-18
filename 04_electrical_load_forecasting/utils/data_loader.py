"""Pemuatan ter-cache seluruh dataset dan hasil benchmark 29 model dashboard Arus."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

import config

DAY_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
MONTH_SHORT = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

FAMILY_ORDER = [
    "Model fondasi (zero-shot)",
    "Model fondasi (fine-tuned)",
    "Deep learning",
    "Machine learning",
    "Statistik",
    "Patokan",
]

FAMILY_DESC = {
    "Model fondasi (zero-shot)": "Model pralatih besar dipakai langsung tanpa pelatihan ulang pada data Panama.",
    "Model fondasi (fine-tuned)": "Model fondasi disesuaikan ulang pada data Panama (LoRA atau seluruh bobot).",
    "Deep learning": "Arsitektur jaringan saraf deret waktu (PatchTST, N-BEATSx, LSTM, GRU, MLP).",
    "Machine learning": "Model tabular (LightGBM, XGBoost, Random Forest, SVR, KNN, Ridge) dengan fitur lag.",
    "Statistik": "Model klasik deret waktu (SARIMAX, SARIMA, ARIMA, MSTL-ARIMA, Holt-Winters, ETS).",
    "Patokan": "Baseline sederhana (Naif musiman 168 jam dan Moving Average).",
}


def format_date_id(ts: pd.Timestamp) -> str:
    """Format tanggal bahasa Indonesia ringkas (mis. 15 Okt 2019)."""
    return f"{ts.day} {MONTH_SHORT[ts.month - 1]} {ts.year}"


@st.cache_data(show_spinner="Memuat data beban listrik dan benchmark 29 model...")
def load_arus_bundle() -> dict:
    """Muat ``beban.parquet``, ``ramalan.npz``, ``model.csv``, serta studi tambahan."""
    model_df = pd.read_csv(config.MODEL_BENCHMARK_CSV)
    z = np.load(config.FORECAST_NPZ_FILE, allow_pickle=False)
    ram = {k[3:]: z[k] for k in z.files if k.startswith("m::")}
    lo = {k[4:]: z[k] for k in z.files if k.startswith("lo::")}
    hi = {k[4:]: z[k] for k in z.files if k.startswith("hi::")}
    dates = pd.to_datetime(z["tanggal"])
    actual = z["aktual"]
    n_normal = int(z["n_normal"])

    beban = pd.read_parquet(config.LOAD_PARQUET_FILE)
    beban["waktu"] = pd.to_datetime(beban["waktu"])
    studi = pd.read_csv(config.STUDIES_CSV_FILE).fillna("")
    kont = pd.read_csv(config.CONTAMINATION_CSV_FILE)
    info = json.loads(config.INFO_JSON_FILE.read_text(encoding="utf-8"))

    holiday_days = set(beban.loc[beban["libur"] == 1, "waktu"].dt.normalize())
    flags = pd.DataFrame(
        {
            "covid": np.arange(len(dates)) >= n_normal,
            "libur": [t in holiday_days for t in dates],
            "akhir_pekan": dates.dayofweek >= 5,
        },
        index=dates,
    )
    daily_mape = pd.DataFrame(
        {name: (np.abs(pred - actual) / actual * 100.0).mean(axis=1) for name, pred in ram.items()},
        index=dates,
    )
    conditions = {
        "Semua hari": np.ones(len(dates), dtype=bool),
        "Hari normal": ~flags["covid"].to_numpy(),
        "Masa COVID": flags["covid"].to_numpy(),
        "Hari libur": flags["libur"].to_numpy(),
        "Akhir pekan": flags["akhir_pekan"].to_numpy() & ~flags["libur"].to_numpy(),
        "Hari kerja": ~flags["akhir_pekan"].to_numpy() & ~flags["libur"].to_numpy(),
    }
    return {
        "model": model_df,
        "family": dict(zip(model_df["model"], model_df["keluarga"])),
        "ram": ram,
        "lo": lo,
        "hi": hi,
        "dates": dates,
        "actual": actual,
        "n_normal": n_normal,
        "beban": beban,
        "studi": studi,
        "kont": kont,
        "info": info,
        "flags": flags,
        "daily_mape": daily_mape,
        "conditions": conditions,
    }


@st.cache_data(show_spinner=False)
def compute_condition_report(condition_name: str) -> pd.DataFrame:
    """Hitung metrik agregat seluruh 29 model untuk subset kondisi hari tertentu."""
    bundle = load_arus_bundle()
    mask = bundle["conditions"][condition_name]
    actual = bundle["actual"][mask]
    rows = []
    for name, pred in bundle["ram"].items():
        p_sub = pred[mask]
        err = p_sub - actual
        rows.append({
            "Model": name,
            "Keluarga": bundle["family"][name],
            "mape": float(np.mean(np.abs(err) / actual) * 100.0),
            "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "bias": float(err.mean()),
            "puncak": float(np.mean(np.abs(p_sub.max(axis=1) - actual.max(axis=1)) / actual.max(axis=1)) * 100.0),
        })
    return pd.DataFrame(rows).sort_values("mape").reset_index(drop=True)
