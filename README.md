# ADL Analytics Suite

Repositori terpadu yang menyatukan empat dashboard analitik berbasis **Streamlit 1.68+** dalam satu sistem desain modern **Hijau–Krem–Putih** (banner cover judul hijau botani gelap bertulisan putih, kanvas dominan putih pada *Light Mode* default yang independen dari tema sistem browser, tombol toggle *Dark Mode* adaptif penuh berkontras tinggi, tipografi **Plus Jakarta Sans**, bebas emoji, serta arsitektur multi-halaman modular).

## Daftar Dashboard

| Folder | Brand & Judul | Sorotan Analitik (Hasil Notebook Aktual) | Live Dashboard | Dokumentasi |
| :--- | :--- | :--- | :--- | :--- |
| `01_book_recommendation/` | **Folio** — Analitik & Rekomendasi Buku Hybrid | SVD (`RMSE 1,535`) + TF-IDF Hybrid ($\alpha = 0,1$, `NDCG@10 = 0,2242`) + K-Prototypes Cold-Start | [Buka Folio](https://adl-book-recommendation.streamlit.app/) | [README Folio](01_book_recommendation/README.md) |
| `02_product_sales_clustering/` | **Strata** — Klasterisasi Pola Penjualan Produk | 105 Model FastDTW · Terbaik Data asli: `K-Means K=3` (`Silhouette 0,6857`, `ARI = 0,993`) | [Buka Strata](https://adl-sales-clustering.streamlit.app/) | [README Strata](02_product_sales_clustering/README.md) |
| `03_bird_sound_classification/` | **Avesonic** — Klasifikasi Akustik Spesies Burung | 7.171 klip WAV · `BirdNET 2.4 + LR` (`Macro-F1 0,8217`, rekaman `89,4%`, kalibrasi $T=0,700$) | [Buka Avesonic](https://adl-bird-sound-classification.streamlit.app/) | [README Avesonic](03_bird_sound_classification/README.md) |
| `04_electrical_load_forecasting/` | **Arus** — Peramalan Beban Listrik & Cadangan Daya | Benchmark 29 Model · Juara `Chronos-2 +kalender` (`MAPE 3,10%`, COVID `2,89%`, cadangan `6,0%`) | [Buka Arus](https://adl-electrical-load-forecasting.streamlit.app/) | [README Arus](04_electrical_load_forecasting/README.md) |

## Struktur Repositori

```text
Tugas ADL/
├── .agents/skills/adl-dashboard-suite/SKILL.md   # Blueprint desain & standar rekayasa
├── .streamlit/config.toml                        # Penguncian Light Mode default independen browser
├── .gitignore                                    # Mengecualikan .venv & dataset mentah khusus training
├── requirements.txt                              # Dependensi terpadu (Python 3.12)
├── shared/                                       # Tema kontras tinggi, ikon SVG/bintang, shell sidebar, runtime GPU
│   ├── theme.py
│   ├── icons.py
│   ├── components.py
│   └── runtime.py
├── 01_book_recommendation/
├── 02_product_sales_clustering/
├── 03_bird_sound_classification/
└── 04_electrical_load_forecasting/
```

Setiap folder dashboard mengikuti konvensi modular yang identik:
- `app.py` & `config.py` — titik masuk aplikasi dan konfigurasi jalur/parameter.
- `app_pages/` — modul halaman terpisah berbasis `st.navigation(..., position="hidden")`.
- `utils/` — logika bisnis, loader, pembangun grafik Plotly, dan helper training/analisis untuk notebook.
- `dataset/` — data lokal; berkas yang dibutuhkan saat runtime dashboard tetap dicommit, sedangkan dataset mentah berukuran besar khusus training ulang di-gitignore.
- `model/` — artefak model hasil training (`.joblib`, `.npz`, `.json`, `.csv`).
- `notebook/` — satu notebook analisis `.ipynb` yang telah dieksekusi penuh berisi EDA, sintaks visualisasi eksplisit (manual), interpretasi di setiap grafik, pola **`load_or_train`**, dan default **`USE_GPU = True`**.
- `output/` — seluruh grafik PNG dan tabel metrik CSV/JSON yang diekspor dari notebook.

## Kebijakan `.gitignore` Dataset (Runtime vs Offline Training)

| Dashboard | Tetap Dicommit (Dibutuhkan Saat Dashboard Berjalan) | Dikecualikan via `.gitignore` (Khusus Training Notebook) |
| :--- | :--- | :--- |
| **01 · Folio** | `model_ratings.pkl`, `candidate_books.pkl`, `book_stats.csv`, `eda_books.csv`, `popular_books.csv`, `cluster_users.csv`, `eda_summary.json` | `BX-Books.csv`, `BX-Book-Ratings.csv`, `BX-Users.csv` |
| **02 · Strata** | *(Dashboard memuat matriks & 105 run langsung dari `model/model_results.json`)* | `sales.csv` |
| **03 · Avesonic** | `metadata.csv`, `sample_clips/` (30 klip `.wav`, `contoh.json`, `embedding.npy`) | `dataset/raw/` (7.171 klip WAV korpus penuh dari [Zenodo 18290494](https://zenodo.org/records/18290494)) & `model/birdnet/` |
| **04 · Arus** | `beban.parquet`, `studi.csv`, `kontaminasi.csv`, `info.json` | *(Semua berkas dataset ringan dan dipakai runtime)* |

## Instalasi & Penyiapan Environment (`.venv`)

Gunakan **Python 3.12** pada root folder proyek:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Opsional: Akselerasi GPU NVIDIA (CUDA) untuk Training Notebook & Chronos

Pada komputer training dengan GPU NVIDIA (mis. RTX 3050 8 GB), pasang PyTorch CUDA dan paket fondasi opsional:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install chronos-forecasting xgboost
```

Seluruh notebook disetel dengan `USE_GPU = True` (otomatis fallback aman ke CPU bila GPU tidak terdeteksi) dan menerapkan pola **`load_or_train`**: artefak model yang sudah ada di `model/` dimuat langsung tanpa training ulang; hapus berkas di `model/` atau ubah `FORCE_RETRAIN = True` untuk melatih ulang dari `dataset/`.

## Menjalankan Dashboard

Jalankan salah satu perintah berikut dari root folder (dengan `.venv` aktif):

```powershell
streamlit run 01_book_recommendation/app.py
streamlit run 02_product_sales_clustering/app.py
streamlit run 03_bird_sound_classification/app.py
streamlit run 04_electrical_load_forecasting/app.py
```

Setiap dashboard memulai dalam **Light Mode** secara konsisten tanpa terpengaruh mode gelap sistem browser, dan menyediakan tombol pengalih **Mode gelap / Mode terang** pada bagian bawah sidebar.
