"""Konfigurasi terpusat dashboard Folio (Book Recommendation)."""
from __future__ import annotations

from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parent
DATASET_DIR = DASHBOARD_DIR / "dataset"
MODEL_DIR = DASHBOARD_DIR / "model"
OUTPUT_DIR = DASHBOARD_DIR / "output"

BRAND_KEY = "folio"
BRAND_NAME = "Folio"
BRAND_TAGLINE = "Analitik & Rekomendasi Buku"
PAGE_TITLE = "Folio · Rekomendasi Buku Hybrid"

RAW_BOOKS_FILE = DATASET_DIR / "BX-Books.csv"
RAW_RATINGS_FILE = DATASET_DIR / "BX-Book-Ratings.csv"
RAW_USERS_FILE = DATASET_DIR / "BX-Users.csv"

MIN_USER_RATINGS = 20
MIN_BOOK_RATINGS = 10
LIKE_THRESHOLD = 8
DEFAULT_ALPHA = 0.1
TOP_K_EVAL = 10
ALPHA_GRID = [round(x * 0.1, 1) for x in range(11)]
RANDOM_STATE = 42
KPROTO_CLUSTERS = 2
USE_GPU_DEFAULT = True
