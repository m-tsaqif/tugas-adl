"""Konfigurasi terpusat dashboard Arus (Electrical Load Forecasting)."""
from __future__ import annotations

from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parent
DATASET_DIR = DASHBOARD_DIR / "dataset"
MODEL_DIR = DASHBOARD_DIR / "model"
OUTPUT_DIR = DASHBOARD_DIR / "output"

BRAND_KEY = "arus"
BRAND_NAME = "Arus"
BRAND_TAGLINE = "Peramalan Beban Listrik"
PAGE_TITLE = "Arus · Peramalan Beban Listrik Panama"

LOAD_PARQUET_FILE = DATASET_DIR / "beban.parquet"
STUDIES_CSV_FILE = DATASET_DIR / "studi.csv"
CONTAMINATION_CSV_FILE = DATASET_DIR / "kontaminasi.csv"
INFO_JSON_FILE = DATASET_DIR / "info.json"

FORECAST_NPZ_FILE = MODEL_DIR / "ramalan.npz"
MODEL_BENCHMARK_CSV = MODEL_DIR / "model.csv"
LGBM_MODEL_FILE = MODEL_DIR / "lgbm_load_forecaster.joblib"
RIDGE_MODEL_FILE = MODEL_DIR / "ridge_load_forecaster.joblib"

HORIZON_HOURS = 24
TEST_START_DATE = "2019-07-01"
COVID_START_DATE = "2020-03-01"
RANDOM_STATE = 42
USE_GPU_DEFAULT = True
