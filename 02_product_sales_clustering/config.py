"""Konfigurasi terpusat dashboard Strata (Product Sales Clustering)."""
from __future__ import annotations

from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parent
DATASET_DIR = DASHBOARD_DIR / "dataset"
MODEL_DIR = DASHBOARD_DIR / "model"
OUTPUT_DIR = DASHBOARD_DIR / "output"
CACHE_DIR = DASHBOARD_DIR / "cache"

BRAND_KEY = "strata"
BRAND_NAME = "Strata"
BRAND_TAGLINE = "Klasterisasi Pola Penjualan"
PAGE_TITLE = "Strata · Klasterisasi Pola Penjualan FastDTW"

SALES_FILE = DATASET_DIR / "sales.csv"
RESULTS_FILE = MODEL_DIR / "model_results.json"
METADATA_FILE = MODEL_DIR / "metadata.json"
BEST_LABELS_FILE = MODEL_DIR / "label_model_terbaik.csv"
METRICS_CSV_FILE = OUTPUT_DIR / "metrik_semua_model.csv"

ID_COLUMN = "Product_Code"
WEEK_COLUMNS = [f"W{i}" for i in range(52)]

REPRESENTATIONS = ["original", "minmax", "zscore"]
DEFAULT_REPRESENTATION = "original"
DISTANCE = "fastdtw"
FASTDTW_RADIUS = 2
K_GRID = [2, 3, 4, 5, 6]
LINKAGES = ["average", "complete"]
DBSCAN_MIN_SAMPLES = 7
DBSCAN_EPS_PERCENTILES = [30, 50, 70, 85, 95]
FUZZINESS = 2.0
RANDOM_STATE = 42
KMEANS_N_INIT = 1

MIN_BALANCE = 0.50
MAX_NOISE_SHARE = 0.30
MIN_CLUSTERS = 2
USE_GPU_DEFAULT = True
