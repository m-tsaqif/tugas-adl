# Avesonic — Klasifikasi Akustik Spesies Burung Indonesia

**Live Dashboard:** https://adl-bird-sound-classification.streamlit.app/

Dashboard klasifikasi 10 spesies burung Indonesia dari rekaman audio lapangan **Xeno-Canto** (7.171 klip 3 detik, 16 kHz; arsip korpus tersedia di [Zenodo 18290494](https://zenodo.org/records/18290494)) menggunakan ekstraktor fitur **BirdNET 2.4** dan pengklasifikasi **Regresi Logistik Terkalibrasi** dengan pembobotan prior wilayah opsional.

## Halaman Utama (`app_pages/`)

| Modul | Halaman | Ringkasan Fitur |
| :--- | :--- | :--- |
| `app_pages/overview.py` | Ringkasan | KPI akurasi & korpus, 3 temuan kunci, papan peringkat 7 metode akustik, dan alur klasifikasi |
| `app_pages/dataset.py` | Eksplorasi Data | Galeri audio & spektrogram 10 spesies, temuan audit data, distribusi klip & SNR, peta sebaran Indonesia, matriks spesies × wilayah, pembagian sesi, dan tabel metadata |
| `app_pages/predict.py` | Prediksi Audio | Uji tebak dari 30 klip contoh, unggah rekaman (WAV/MP3/FLAC/OGG), atau rekam mikrofon langsung dengan prior wilayah opsional dan spektrogram |
| `app_pages/evaluation.py` | Evaluasi Model | Papan peringkat Macro-F1 (95% CI), selisih bootstrap, matriks kebingungan 10×10, F1 per spesies, kalibrasi keyakinan, ketahanan perekam baru, voting multi-jendela, serta peragaan DTW interaktif |
| `app_pages/notes.py` | Catatan & Sumber | Batasan eksperimen, kamus ringkas, daftar kontributor Xeno-Canto & lisensi Creative Commons, dan ringkasan metodologi |

## Ringkasan Analisis Notebook (`notebook/analysis_bird_sound_classification.ipynb`)

Notebook analisis telah dieksekusi penuh dengan sintaks visualisasi eksplisit (5 figur multi-panel) dan interpretasi di setiap tahap sebelum pembangunan dashboard:
- **EDA Korpus:** **7.171 klip WAV 3 detik** terverifikasi lokal (`1.000` rekaman Xeno-Canto, `83` perekam unik), pembagian sesi anti-kebocoran `4.922` latih / `1.123` validasi / `1.126` uji, `74,6%` lolos deteksi aktivitas suara, median **SNR = 18,80 dB** (IQR `11,0–26,5 dB`).
- **Evaluasi 7 Metode (`load_or_train`):** Model bioakustik pra-latih unggul jauh: Fusi BirdNET + Perch (`Macro-F1 0,8295`, akurasi rekaman `91,2%`), Perch v2 (`0,8290`), dan model produksi ringan **BirdNET 2.4 + LR** (**0,8217**, akurasi klip `83,2%`, akurasi rekaman **89,4%**, validasi 30 klip contoh `26/30 = 86,7%`), melampaui fitur klasik (`0,490–0,631`). Voting multi-jendela menaikkan Macro-F1 dari `0,770` (1 jendela) ke `0,845` (8 jendela).
- **Per-Spesies & Kalibrasi:** Tertinggi *Cinenen gunung* (`0,931`) dan *Berencet kerdil* (`0,927`); kebingungan utama antara dua *Dicrurus* (*Srigunting jambul-rambut* vs *lencana*, `23` klip). Pascakalibrasi suhu ($T = 0,700$), bin keyakinan `80–100%` berakurasi empiris **96,8%**.

## Struktur Folder

- `dataset/`:
  - **Dicommit (dipakai runtime dashboard):** `metadata.csv`, `sample_clips/` (30 klip `.wav`, `contoh.json`, `embedding.npy`).
  - **Gitignored (khusus training ulang notebook):** `raw/burung_indonesia_10spesies/` (7.171 berkas `.wav` yang dapat diunduh dari [Zenodo 18290494](https://zenodo.org/records/18290494)).
- `model/`: `model_birdnet_lr.npz`, `hasil.json`, serta `birdnet/` *(model TFLite BirdNET 2.4 yang diunduh otomatis saat inferensi unggahan audio, gitignored)*.
- `notebook/`: `analysis_bird_sound_classification.ipynb` (memanggil helper di `utils/analysis_helpers.py` & `utils/audio_engine.py` dengan pola `load_or_train` & `USE_GPU = True`).
- `output/`: 5 grafik PNG (`avesonic_eda_species_snr.png`, `avesonic_eda_geo_regions.png`, `avesonic_acoustic_spectrogram_dtw.png`, `avesonic_eval_methods_cv_windows.png`, `avesonic_confusion_calibration_predict.png`) dan 3 ringkasan CSV/JSON.

## Cara Menjalankan

```powershell
# Dari root repository dengan .venv aktif
streamlit run 03_bird_sound_classification/app.py
```
