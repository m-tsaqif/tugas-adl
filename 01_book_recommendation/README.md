# Folio — Analitik & Rekomendasi Buku Hybrid

**Live Dashboard:** https://adl-book-recommendation.streamlit.app/

Dashboard interaktif sistem rekomendasi buku berbasis dataset **Book-Crossing** yang menggabungkan **Collaborative Filtering (SVD)**, **Content-Based Filtering (TF-IDF)**, dan segmentasi pengguna baru (*cold-start*) menggunakan **K-Prototypes**.

## Halaman Utama (`app_pages/`)

| Modul | Halaman | Ringkasan Fitur |
| :--- | :--- | :--- |
| `app_pages/overview.py` | Ringkasan | KPI katalog & model, pencarian cepat, kartu sampul potret `2:3` dengan animasi tilt & bintang rating proporsional, pratinjau rekomendasi, buku populer, dan pop-up scrollable `Katalog karya penulis` bertombol **Detail buku** |
| `app_pages/recommendations.py` | Rekomendasi | Rekomendasi personal via User-ID (slider bobot $\alpha$, komposisi CF vs CBF, peta CBF vs prediksi SVD, ekspor CSV) dan form pengguna baru (K-Prototypes + preferensi konten) |
| `app_pages/catalog.py` | Katalog | Penjelajah katalog lengkap dengan filter penulis, penerbit, dekade, rating minimum, bintang rating proporsional, dan dialog detail buku |
| `app_pages/exploration.py` | Eksplorasi Data | Audit EDA dua cakupan (dataset mentah Book-Crossing vs dataset model): komposisi umpan balik, distribusi rating, kurva Lorenz, long-tail, demografi, kualitas & cakupan |
| `app_pages/evaluation.py` | Evaluasi & Segmentasi | Perbandingan SVD vs KNNWithMeans, kurva $\alpha$ (`NDCG@10`, `HitRate@10`), serta profil klaster K-Prototypes |

## Ringkasan Analisis Notebook (`notebook/analysis_book_recommendation.ipynb`)

Notebook analisis telah dieksekusi penuh dengan sintaks visualisasi eksplisit (6 figur multi-panel) dan interpretasi di setiap tahapan sebelum pembangunan dashboard:
- **EDA Mentah:** `1.149.780` interaksi (`62,3%` implisit, `37,7%` eksplisit `433.671`), kepadatan matriks `0,0038%`, Top 1% pembaca menyumbang `63,7%` interaksi, `69,7%` buku hanya punya 1 rating, rata-rata rating `7,60/10` (puncak nilai 8 = `23,92%`), median usia `32,0` tahun.
- **Pelatihan (`load_or_train`):** Data terfilter `51.311` rating, `3.140` pembaca aktif, `2.514` buku kandidat, matriks TF-IDF `(2514, 4440)`. **SVD** unggul atas KNNWithMeans (`RMSE 1,535` vs `1,613`; `MAE 1,175` vs `1,207`).
- **Evaluasi Hybrid & Cold-Start:** Bobot optimum **$\alpha = 0,1$** meraih **NDCG@10 = 0,2242** dan **HitRate@10 = 34,2%**. K-Prototypes membagi pembaca ke Cluster 0 (`51.197` pengguna, usia rata-rata `51,8` th) dan Cluster 1 (`227.661` pengguna, `27,2` th).

## Struktur Folder

- `dataset/`:
  - **Dicommit (dipakai runtime dashboard):** `model_ratings.pkl`, `candidate_books.pkl`, `book_stats.csv`, `eda_books.csv`, `popular_books.csv`, `cluster_users.csv`, `eda_summary.json`.
  - **Gitignored (khusus training ulang notebook):** `BX-Books.csv`, `BX-Book-Ratings.csv`, `BX-Users.csv`.
- `model/`: `cf_model.joblib`, `tfidf_vectorizer.joblib`, `tfidf_matrix.npz`, `kproto_final.joblib`, `metadata.json`.
- `notebook/`: `analysis_book_recommendation.ipynb` (memanggil fungsi pemrosesan & `load_or_train` dari `utils/analytics.py`).
- `output/`: 6 grafik PNG (`folio_eda_feedback_ratings.png`, `folio_eda_activity_lorenz_funnel.png`, `folio_eda_catalog_demographics.png`, `folio_eda_publishers_coverage.png`, `folio_cf_and_alpha_eval.png`, `folio_segments_and_recs_viz.png`) dan tabel evaluasi CSV/JSON.

## Cara Menjalankan

```powershell
# Dari root repository dengan .venv aktif
streamlit run 01_book_recommendation/app.py
```

Untuk melatih ulang model dari dataset mentah Book-Crossing, pastikan ketiga berkas `BX-*.csv` tersedia di `dataset/`, lalu jalankan `notebook/analysis_book_recommendation.ipynb` dengan menghapus berkas target di `model/` atau menyetel `FORCE_RETRAIN = True`.
