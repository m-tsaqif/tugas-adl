"""Konfigurasi terpusat dashboard Avesonic (Bird Sound Classification)."""
from __future__ import annotations

from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parent
DATASET_DIR = DASHBOARD_DIR / "dataset"
SAMPLE_CLIPS_DIR = DATASET_DIR / "sample_clips"
RAW_AUDIO_DIR = DATASET_DIR / "raw"
MODEL_DIR = DASHBOARD_DIR / "model"
BIRDNET_DIR = MODEL_DIR / "birdnet"
OUTPUT_DIR = DASHBOARD_DIR / "output"

BRAND_KEY = "avesonic"
BRAND_NAME = "Avesonic"
BRAND_TAGLINE = "Klasifikasi Akustik Burung"
PAGE_TITLE = "Avesonic · Klasifikasi Suara Burung Indonesia"

METADATA_FILE = DATASET_DIR / "metadata.csv"
MODEL_LR_FILE = MODEL_DIR / "model_birdnet_lr.npz"
RESULTS_JSON_FILE = MODEL_DIR / "hasil.json"

SAMPLE_RATE = 16000
CLIP_SECONDS = 3
CLIP_SAMPLES = CLIP_SECONDS * SAMPLE_RATE
MAX_SECONDS = 60
MAX_WINDOWS = 8
BIRDNET_URL = "https://zenodo.org/records/15050749/files/BirdNET_v2.4_tflite.zip"
BIRDNET_EMB_TENSOR = 545
RANDOM_STATE = 42
USE_GPU_DEFAULT = True
