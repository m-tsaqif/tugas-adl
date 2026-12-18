# Arus — Peramalan Beban Listrik & Cadangan Daya Panama

**Live Dashboard:** https://adl-electrical-load-forecasting.streamlit.app/

Dashboard peramalan beban listrik nasional Panama per jam (2015–2020, 48.024 jam) yang membandingkan **29 model** dari lima kelompok (Statistik & Baseline, Machine Learning, Deep Learning, Foundation Zero-Shot, dan Foundation Fine-Tuned) pada 362 hari uji (244 hari normal dan 118 hari masa pandemi COVID-19).

## Halaman Utama (`app_pages/`)

| Modul | Halaman | Ringkasan Fitur |
| :--- | :--- | :--- |
| `app_pages/overview.py` | Ringkasan | KPI MAPE & baseline, 3 temuan utama (zero-shot vs pergeseran distribusi vs hari libur), serta kurva perbandingan 24 jam |
| `app_pages/exploration.py` | Eksplorasi Data | Tren mingguan 2015–2020, profil 24 jam menurut jenis hari & COVID-19, heatmap musiman mingguan (7 hari × 24 jam), dan korelasi suhu Tocumen |
| `app_pages/model_comparison.py` | Perbandingan Model | Papan peringkat 29 model menurut kondisi & keluarga, tabel lengkap + uji Diebold-Mariano HLN, duel dua model, dan panduan pemilihan model |
| `app_pages/forecast_vs_actual.py` | Ramalan vs Aktual | Kalender MAPE harian 362 hari interaktif, kurva ramalan 24 jam vs aktual beserta pita selang prediksi 80%, dan ringkasan beban puncak |
| `app_pages/reserve_simulator.py` | Simulator Cadangan | Simulasi biaya pembangkit siaga vs kekurangan daya (`$20` vs `$300/MWh`), kurva cadangan optimal, dan kuantil 99% galat relatif |
| `app_pages/forecast_lab.py` | Lab Ramalan | Uji ramalan 24 jam pada data Panama atau unggahan CSV/Excel (Naif Musiman, LightGBM lokal terlatih, serta Chronos-Bolt/Chronos-2 opsional berakselerasi GPU) |
| `app_pages/methodology.py` | Metodologi | Studi ablasi fitur bertahap, studi adaptasi latih ulang mingguan, kebocoran dekomposisi VMD/EMD, uji kontaminasi TimesFM 2.5, dan definisi metrik |

## Ringkasan Analisis Notebook (`notebook/analysis_electrical_load_forecasting.ipynb`)

Notebook analisis telah dieksekusi penuh dengan sintaks visualisasi eksplisit (4 figur multi-panel) dan interpretasi di setiap tahap sebelum pembangunan dashboard:
- **EDA:** `48.024` jam (`2015-01-04` s.d. `2020-06-26`), rata-rata `1.183,0 MWh` (`666,8–1.754,9 MWh`), autokorelasi lag 24 jam = `0,811` dan lag 168 jam = `0,898`, korelasi suhu Tocumen `r = 0,682`, penurunan struktural COVID-19 Feb → Apr 2020 sebesar **-16,3%**.
- **Pelatihan Model Lokal (`load_or_train`, `USE_GPU = True`):** 17 fitur bebas kebocoran (`39.000` jam latih / `8.688` jam uji). **LightGBM lokal** (`MAPE 4,56%`, normal `3,84%`, `MASE 0,959`) unggul atas **Ridge** (`4,84%`) dan **Naif Musiman** (`5,90%`); keduanya tersimpan sebagai `.joblib` di `model/`.
- **Benchmark 29 Model, Validitas, & Cadangan:** **Chronos-2 +kalender** peringkat #1 (`MAPE 3,10%`, Normal `3,20%`, COVID **2,89%**, `MASE 0,676`; uji Diebold-Mariano vs LightGBM `p = 0,0348`). Latih ulang mingguan memangkas MAPE COVID LightGBM dari `5,10%` ke `3,79%`. Uji kontaminasi memvalidasi pengecualian **TimesFM-2.5** (rasio galat J24/J1 datar di `1,12×` vs Chronos-2 `2,36×`). Margin cadangan optimal berada di **6,0%** (`$49.729–$50.608/hari`).

## Struktur Folder

- `dataset/` *(seluruhnya dicommit — ringan dan dibutuhkan runtime dashboard)*: `beban.parquet`, `studi.csv`, `kontaminasi.csv`, `info.json`.
- `model/`: `ramalan.npz`, `model.csv`, `lgbm_load_forecaster.joblib`, `ridge_load_forecaster.joblib`.
- `notebook/`: `analysis_electrical_load_forecasting.ipynb` (memanggil helper di `utils/forecaster.py` & `utils/metrics.py` dengan pola `load_or_train` & `USE_GPU = True`).
- `output/`: 4 grafik PNG (`arus_eda_complete_suite.png`, `arus_benchmark_29_and_top12.png`, `arus_duel_calendar_forecast24h.png`, `arus_ablation_contamination_reserve.png`) serta `arus_local_model_metrics.json` dan `arus_benchmark_29_models.csv`.

## Cara Menjalankan

```powershell
# Dari root repository dengan .venv aktif
streamlit run 04_electrical_load_forecasting/app.py
```

Untuk mengaktifkan model fondasi **Chronos** dengan akselerasi GPU RTX pada halaman *Lab Ramalan*, pasang `torch` (CUDA) dan `chronos-forecasting` sesuai petunjuk pada `README.md` root.
