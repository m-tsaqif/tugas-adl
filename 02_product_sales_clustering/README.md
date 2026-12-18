# Strata — Klasterisasi Pola Penjualan Produk (FastDTW)

**Live Dashboard:** https://adl-sales-clustering.streamlit.app/

Dashboard analitik klasterisasi deret waktu penjualan 811 produk selama 52 minggu (`W0`–`W51`) menggunakan jarak **FastDTW** pada tiga representasi (*Data asli*, *Min-Max per produk*, dan *Scale z-score*) serta enam algoritma klasterisasi (**105 konfigurasi model**).

## Halaman Utama (`app_pages/`)

| Modul | Halaman | Ringkasan Fitur |
| :--- | :--- | :--- |
| `app_pages/overview.py` | Ringkasan | KPI volume penjualan & Pareto, 3 kartu model terbaik per representasi, tren mingguan, overlay profil klaster aktif, dan inspeksi produk |
| `app_pages/exploration.py` | Eksplorasi Data | Peta panas produk × 52 minggu, Top 15 produk, pembanding deret antar produk di 3 skala, sebaran aktivitas vs volume, dan distribusi volume |
| `app_pages/distance_analysis.py` | Analisis Jarak | Perbandingan interaktif Euclidean vs DTW vs FastDTW beserta *week alignment*, matriks biaya kumulatif, dan 10 produk paling mirip |
| `app_pages/clustering.py` | Klasterisasi | Pemilih 105 model (preset terbaik + kustom), peta MDS + *convex hull*, pola centroid/medoid, Silhouette per produk, boxplot jarak, dendrogram, kurva kNN-distance, keanggotaan fuzzy, dan unduh label CSV |
| `app_pages/recommendations.py` | Rekomendasi Model | Tabel perbandingan model terbaik per representasi, matriks kesamaan partisi ARI, peringkat guardrail, dan ekspor metrik |
| `app_pages/methodology.py` | Metodologi | Alur 5 tahap pemodelan, definisi metrik, aturan guardrail, dan metadata eksperimen |

## Ringkasan Analisis Notebook (`notebook/analysis_product_sales_clustering.ipynb`)

Notebook analisis telah dieksekusi penuh dengan sintaks visualisasi eksplisit (6 figur multi-panel) dan interpretasi di setiap tahap sebelum pembangunan dashboard:
- **EDA:** Total volume tahunan `375.287` unit (rata-rata `8,90` unit/produk/minggu), puncak di **W24** (`8.245` unit) lalu turun **-31,6%** di **W26** (`5.637` unit), pulih `87,4%` di W51; Pareto Top 20% menyumbang **66,6%** volume; `28,2%` sel bernilai nol.
- **Jarak FastDTW:** Pada uji pasangan `P1` vs `P2`, FastDTW (`radius=2`) menurunkan jarak di ketiga skala (`50,60 → 34,22` Data asli; `2,14 → 1,28` Min-Max; `9,71 → 5,75` Z-Score).
- **Evaluasi 105 Model (`load_or_train`):** Terbaik **Data asli** adalah **K-Means ($K=3$)** (`Silhouette 0,6857`, `DBI 0,4946`, `CHI 4.705,97`, `Balance 0,853`, stabilitas **ARI = 0,993**). ARI lintas-representasi rendah (`0,113–0,235`), menegaskan perbedaan segmentasi volume vs bentuk tren. Cluster 0 (`124` produk / `15,3%`) menyumbang **57,3% volume**, sedangkan Cluster 1 (`488` produk / `60,2%`) adalah *slow-mover* (`11,1%` volume, tren kuartal akhir `+20,0%`).

## Struktur Folder

- `dataset/`: `sales.csv` *(gitignored — khusus training ulang notebook; runtime dashboard membaca matriks & hasil langsung dari `model/model_results.json`)*.
- `model/`: `model_results.json`, `metadata.json`, `label_model_terbaik.csv`.
- `notebook/`: `analysis_product_sales_clustering.ipynb` (memanggil fungsi inti di `utils/data_loader.py`, `utils/distance.py`, `utils/clustering_engine.py`, `utils/model_store.py`, `utils/notebook_helpers.py`).
- `output/`: 6 grafik PNG (`strata_eda_trend_pareto.png`, `strata_eda_products_heatmap.png`, `strata_distance_fastdtw_analysis.png`, `strata_eval_representations_kselect.png`, `strata_clustering_diagnostics.png`, `strata_business_profiles_kdist.png`) dan 3 tabel CSV (`metrik_semua_model.csv`, `strata_representation_ari.csv`, `strata_best_cluster_profiles.csv`).

## Cara Menjalankan

```powershell
# Dari root repository dengan .venv aktif
streamlit run 02_product_sales_clustering/app.py
```

Untuk membangun ulang grid 105 model secara lokal dengan akselerasi Numba multi-thread, letakkan `sales.csv` di `dataset/`, lalu jalankan `notebook/analysis_product_sales_clustering.ipynb` setelah menghapus `model/model_results.json` (atau set `FORCE_RETRAIN = True`).
