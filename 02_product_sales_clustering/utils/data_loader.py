"""Pemuatan, validasi, dan ringkasan statistik data penjualan mingguan."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def validate_sales_data(
    data: pd.DataFrame,
    id_column: str = "Product_Code",
    week_columns: list[str] | None = None,
    allow_missing: bool = False,
    allow_negative: bool = False,
) -> pd.DataFrame:
    """Validasi skema dan nilai penjualan mingguan serta kembalikan salinan bersih."""
    week_columns = week_columns or [f"W{i}" for i in range(52)]
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Data penjualan harus berupa DataFrame yang tidak kosong.")

    frame = data.copy()
    frame.columns = frame.columns.astype(str).str.strip()
    missing = [col for col in [id_column, *week_columns] if col not in frame.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    if frame[id_column].isna().any():
        raise ValueError(f"Kolom {id_column} mengandung ID kosong.")
    frame[id_column] = frame[id_column].astype(str).str.strip()
    if frame[id_column].eq("").any() or frame[id_column].duplicated().any():
        raise ValueError(f"{id_column} harus terisi dan unik untuk setiap produk.")

    for col in week_columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    values = frame[week_columns].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Data penjualan mengandung nilai tak hingga.")
    if not allow_missing and np.isnan(values).any():
        raise ValueError("Data penjualan mengandung nilai kosong atau bukan angka.")
    if not allow_negative and np.nanmin(values) < 0:
        raise ValueError("Ditemukan nilai penjualan negatif.")
    if allow_missing and np.isnan(values).any():
        medians = frame[week_columns].median(axis=0)
        frame[week_columns] = frame[week_columns].fillna(medians).fillna(0.0)
    return frame[[id_column, *week_columns]].reset_index(drop=True)


def load_sales_data(
    file_path: str | Path,
    id_column: str = "Product_Code",
    week_columns: list[str] | None = None,
    delimiter: str | None = None,
) -> pd.DataFrame:
    """Baca berkas CSV penjualan (mendeteksi pemisah ',' atau ';' secara otomatis)."""
    path = Path(file_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Dataset penjualan tidak ditemukan: {path.resolve()}")
    if delimiter is None:
        header = path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        delimiter = ";" if header.count(";") > header.count(",") else ","
    frame = pd.read_csv(path, sep=delimiter, dtype={id_column: "string"})
    return validate_sales_data(frame, id_column=id_column, week_columns=week_columns)


def build_product_statistics(
    data: pd.DataFrame,
    id_column: str = "Product_Code",
    week_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Hitung statistik deskriptif per produk pada 52 minggu penjualan."""
    week_columns = week_columns or [f"W{i}" for i in range(52)]
    values = data[week_columns].to_numpy(dtype=float)
    return pd.DataFrame({
        "Produk": data[id_column].astype(str).to_numpy(),
        "Total volume": values.sum(axis=1),
        "Rata-rata / minggu": values.mean(axis=1),
        "Minggu nol": (values == 0).sum(axis=1),
        "Minggu aktif (%)": 100.0 * (values > 0).sum(axis=1) / values.shape[1],
        "Puncak mingguan": values.max(axis=1),
        "Minggu puncak": [f"W{i}" for i in values.argmax(axis=1)],
    })


def build_weekly_statistics(
    data: pd.DataFrame,
    week_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Hitung total volume, median, dan rasio produk aktif per minggu."""
    week_columns = week_columns or [f"W{i}" for i in range(52)]
    values = data[week_columns].to_numpy(dtype=float)
    return pd.DataFrame({
        "Minggu": np.arange(values.shape[1]),
        "Total_Penjualan": values.sum(axis=0),
        "Median_Penjualan_Produk": np.median(values, axis=0),
        "Persen_Produk_Aktif": 100.0 * (values > 0).mean(axis=0),
    })


def compute_drop_story(totals: np.ndarray) -> dict[str, float | int]:
    """Identifikasi puncak, penurunan terdalam, dan pemulihan akhir periode."""
    peak = int(np.argmax(totals))
    trough = peak + int(np.argmin(totals[peak:])) if peak < len(totals) - 1 else peak
    drop = 100.0 * (totals[trough] - totals[peak]) / max(totals[peak], 1e-9)
    recover = 100.0 * totals[-1] / max(totals[peak], 1e-9)
    return {
        "peak": peak,
        "trough": trough,
        "drop": float(drop),
        "last": float(totals[-1]),
        "recover": float(recover),
    }
