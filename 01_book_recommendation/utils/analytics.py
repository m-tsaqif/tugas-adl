"""Pipeline EDA, preprocessing Book-Crossing, dan load-or-train model untuk Folio."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from shared.runtime import load_or_train

COUNTRY_ALIAS = {
    "usa": "USA", "us": "USA", "u.s.a.": "USA", "united states": "USA",
    "uk": "United Kingdom", "u.k.": "United Kingdom", "england": "United Kingdom",
    "deutschland": "Germany", "espaa": "Spain", "españa": "Spain", "italia": "Italy",
}


def load_raw_book_crossing(dataset_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Muat berkas mentah Book-Crossing (BX-Books, BX-Book-Ratings, BX-Users)."""
    books = pd.read_csv(
        dataset_dir / "BX-Books.csv",
        sep=";",
        encoding="latin-1",
        on_bad_lines="skip",
        low_memory=False,
        quotechar='"',
        escapechar="\\",
    )
    ratings = pd.read_csv(
        dataset_dir / "BX-Book-Ratings.csv",
        sep=";",
        encoding="latin-1",
        on_bad_lines="skip",
    )
    users = pd.read_csv(
        dataset_dir / "BX-Users.csv",
        sep=";",
        encoding="latin-1",
        on_bad_lines="skip",
        na_values=["NULL", ""],
    )
    return books, ratings, users


def clean_country(series: pd.Series) -> pd.Series:
    """Normalisasi nama negara dari kolom Location atau Country."""
    raw = series.fillna("").astype(str).str.rsplit(",", n=1).str[-1].str.strip()
    low = raw.str.lower().str.strip(' ."')
    mapped = low.map(COUNTRY_ALIAS).fillna(raw.str.title())
    return mapped.where(~low.isin(["", "nan", "n/a", "none", "unknown", "other"]), "Unknown")


def summarize_dataset(books: pd.DataFrame, ratings: pd.DataFrame, users: pd.DataFrame, m: int = 20) -> tuple[dict, pd.DataFrame]:
    """Hitung ringkasan EDA komprehensif dan tabel skor Bayesian katalog buku."""
    B = books.drop_duplicates("ISBN").copy()
    B["ISBN"] = B["ISBN"].astype(str)
    R = ratings.copy()
    R["ISBN"] = R["ISBN"].astype(str)
    R["Book-Rating"] = pd.to_numeric(R["Book-Rating"], errors="coerce")
    R["User-ID"] = pd.to_numeric(R["User-ID"], errors="coerce")
    valid = R["Book-Rating"].between(0, 10) & (R["Book-Rating"] % 1 == 0) & R["User-ID"].notna() & R["ISBN"].ne("")
    invalid = int((~valid).sum())
    R = R[valid]
    E = R[R["Book-Rating"] > 0]

    U = users.copy()
    U["User-ID"] = pd.to_numeric(U["User-ID"], errors="coerce")
    U = U.dropna(subset=["User-ID"]).drop_duplicates("User-ID")

    per_all = R.groupby("User-ID").size().reindex(U["User-ID"], fill_value=0)
    per_u, per_b = E.groupby("User-ID").size(), E.groupby("ISBN").size()
    act = pd.cut(per_all, [-1, 0, 1, 4, 19, 99, np.inf], labels=["0", "1", "2–4", "5–19", "20–99", "100+"]).value_counts(sort=False)
    bb = pd.cut(per_b, [0, 1, 4, 9, 19, 49, np.inf], labels=["1", "2–4", "5–9", "10–19", "20–49", "50+"]).value_counts(sort=False)

    arr = np.sort(per_all.to_numpy())[::-1]
    lorenz, top1 = [], 0.0
    if arr.sum():
        cum = np.r_[0, np.cumsum(arr)] / arr.sum() * 100
        idx = np.unique(np.r_[0, np.linspace(1, len(arr), min(200, len(arr)), dtype=int)])
        lorenz = [[round(i / len(arr) * 100, 3), round(float(cum[i]), 3)] for i in idx]
        top1 = float(arr[:max(1, int(np.ceil(len(arr) * 0.01)))].sum() / arr.sum() * 100)

    age = pd.to_numeric(U["Age"], errors="coerce") if "Age" in U else pd.Series(np.nan, index=U.index)
    va = age[age.between(5, 100)]
    ah = pd.cut(va, range(5, 105, 5), right=False).value_counts().sort_index()
    ctry_src = U["Country"] if "Country" in U else U.get("Location", pd.Series("", index=U.index))
    ctry = clean_country(ctry_src).replace("Unknown", "Tidak diketahui")
    cc = ctry.value_counts()
    known = cc.drop("Tidak diketahui", errors="ignore")
    countries = {k: int(v) for k, v in known.head(8).items()}
    if len(known) > 8:
        countries["Lainnya"] = int(known.iloc[8:].sum())

    yr = pd.to_numeric(B.get("Year-Of-Publication"), errors="coerce")
    vy = yr[yr.between(1950, 2004)]
    dec = (vy // 10 * 10).astype(int).value_counts().sort_index()
    EB = E.merge(B[["ISBN", "Book-Author", "Publisher"]], on="ISBN")
    au = EB.groupby("Book-Author").agg(readers=("User-ID", "nunique"), avg=("Book-Rating", "mean")).sort_values("readers", ascending=False).head(10)
    pub = EB.groupby("Publisher").agg(readers=("User-ID", "nunique")).sort_values("readers", ascending=False).head(10)

    ex_match = E[E["ISBN"].isin(B["ISBN"])]
    pairs = ex_match[["User-ID", "ISBN"]].drop_duplicates()
    possible = pairs["User-ID"].nunique() * pairs["ISBN"].nunique()
    inter = R.groupby("ISBN").size().rename("Interaksi")
    st_ = E.groupby("ISBN")["Book-Rating"].agg(["size", "mean"]).rename(columns={"size": "Rating eksplisit", "mean": "Rata-rata"})
    bm = B.merge(inter, on="ISBN", how="left").merge(st_, on="ISBN", how="left")
    for c in ("Interaksi", "Rating eksplisit"):
        bm[c] = bm[c].fillna(0).astype(int)
    C = float(ex_match["Book-Rating"].mean()) if len(ex_match) else 0.0
    n = bm["Rating eksplisit"]
    bm["Skor berbobot"] = ((n * bm["Rata-rata"].fillna(0) + m * C) / (n + m)).where(n > 0)
    unmatched = int((~R["ISBN"].isin(B["ISBN"])).sum())

    summary = {
        "n_ratings": int(len(R)),
        "n_implicit": int((R["Book-Rating"] == 0).sum()),
        "n_explicit": int(len(E)),
        "n_users": int(len(U)),
        "n_books": int(len(B)),
        "n_users_explicit": int(per_u.size),
        "n_books_explicit": int(per_b.size),
        "mean_rating": float(E["Book-Rating"].mean()) if len(E) else 0.0,
        "catalog_mean": C,
        "median_user": float(per_u.median()) if len(per_u) else 0.0,
        "users_ge5": int((per_u >= 5).sum()),
        "books_ge10": int((per_b >= 10).sum()),
        "books_once": float((per_b == 1).mean()) if len(per_b) else 0.0,
        "isbn_match": float(1 - unmatched / max(len(R), 1)),
        "age_missing": float(age.isna().mean()),
        "age_out": int((age.notna() & ~age.between(5, 100)).sum()),
        "age_valid": int(len(va)),
        "age_median": float(va.median()) if len(va) else 0.0,
        "year_invalid": int((~yr.between(1950, 2004)).sum()),
        "density": float(len(pairs) / possible * 100) if possible else 0.0,
        "top1_share": top1,
        "lorenz": lorenz,
        "weight_m": m,
        "rating_dist": {str(k): int(E["Book-Rating"].astype(int).eq(k).sum()) for k in range(1, 11)},
        "activity": {str(k): int(v) for k, v in act.items()},
        "book_bins": {str(k): int(v) for k, v in bb.items()},
        "age_hist": {f"{int(i.left)}": int(v) for i, v in ah.items()},
        "countries": countries,
        "country_unknown": int(cc.get("Tidak diketahui", 0)),
        "authors": [{"author": k, "readers": int(r.readers), "avg": round(float(r.avg), 2)} for k, r in au.iterrows()],
        "publishers": [{"publisher": k, "readers": int(r.readers)} for k, r in pub.iterrows()],
        "decades": {str(k): int(v) for k, v in dec.items()},
        "coverage": {
            "Interaksi cocok dengan katalog": float(100 - unmatched / max(len(R), 1) * 100),
            "ISBN katalog punya interaksi": float(bm["Interaksi"].gt(0).mean() * 100),
            "ISBN katalog punya rating eksplisit": float(bm["Rating eksplisit"].gt(0).mean() * 100),
        },
        "audit": {
            "Baris rating tidak valid": invalid,
            "Pasangan pengguna–ISBN berulang": int(R.duplicated(["User-ID", "ISBN"]).sum()),
            "Interaksi tanpa metadata buku": unmatched,
            "Interaksi tanpa profil pengguna": int((~R["User-ID"].isin(U["User-ID"])).sum()),
            "ISBN tanpa rating eksplisit": int(bm["Rating eksplisit"].eq(0).sum()),
            "Profil tanpa interaksi": int(per_all.eq(0).sum()),
        },
    }
    cols = ["ISBN", "Book-Title", "Book-Author", "Publisher", "Year-Of-Publication", "Interaksi", "Rating eksplisit", "Rata-rata", "Skor berbobot"]
    return summary, bm[[c for c in cols if c in bm.columns]]


def prepare_model_datasets(
    books: pd.DataFrame,
    ratings: pd.DataFrame,
    min_user_ratings: int = 20,
    min_book_ratings: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter interaksi eksplisit (1–10) untuk membentuk data latih CF dan kandidat CBF."""
    B = books.drop_duplicates("ISBN").copy()
    B["ISBN"] = B["ISBN"].astype(str)
    R = ratings.copy()
    R["ISBN"] = R["ISBN"].astype(str)
    R["Book-Rating"] = pd.to_numeric(R["Book-Rating"], errors="coerce")
    R = R[(R["Book-Rating"] > 0) & R["ISBN"].isin(B["ISBN"])].dropna(subset=["User-ID", "Book-Rating"])
    R["User-ID"] = R["User-ID"].astype(int)

    active_users = R["User-ID"].value_counts()
    active_users = active_users[active_users >= min_user_ratings].index
    R = R[R["User-ID"].isin(active_users)]

    popular_books = R["ISBN"].value_counts()
    popular_books = popular_books[popular_books >= min_book_ratings].index
    R = R[R["ISBN"].isin(popular_books)].reset_index(drop=True)
    candidates = B[B["ISBN"].isin(R["ISBN"].unique())].reset_index(drop=True)
    return R, candidates


def load_or_train_cf_model(
    model_ratings: pd.DataFrame,
    model_dir: Path,
    output_dir: Path,
    force_retrain: bool = False,
    random_state: int = 42,
) -> tuple[Any, pd.DataFrame, bool]:
    """Muat model CF (SVD) dari ``model/`` jika ada, atau evaluasi SVD vs KNNWithMeans dan latih ulang."""
    from surprise import Dataset, KNNWithMeans, Reader, SVD
    from surprise.model_selection import cross_validate

    cf_path = model_dir / "cf_model.joblib"
    cmp_path = output_dir / "cf_comparison.csv"

    def _train():
        reader = Reader(rating_scale=(1, 10))
        data = Dataset.load_from_df(model_ratings[["User-ID", "ISBN", "Book-Rating"]], reader)
        svd_params = {"n_factors": 20, "n_epochs": 20, "lr_all": 0.005, "reg_all": 0.05, "random_state": random_state}
        knn_params = {"k": 20, "min_k": 3, "sim_options": {"name": "msd", "user_based": True, "min_support": 3}}

        cv_svd = cross_validate(SVD(**svd_params), data, measures=["RMSE", "MAE"], cv=3, verbose=False)
        cv_knn = cross_validate(KNNWithMeans(**knn_params), data, measures=["RMSE", "MAE"], cv=3, verbose=False)
        cmp = pd.DataFrame([
            {"Model": "SVD", "RMSE": float(np.mean(cv_svd["test_rmse"])), "MAE": float(np.mean(cv_svd["test_mae"])), "Best Parameters": str(svd_params)},
            {"Model": "KNNWithMeans", "RMSE": float(np.mean(cv_knn["test_rmse"])), "MAE": float(np.mean(cv_knn["test_mae"])), "Best Parameters": str(knn_params)},
        ])
        output_dir.mkdir(parents=True, exist_ok=True)
        cmp.to_csv(cmp_path, index=False)

        best_model = SVD(**svd_params) if cmp.iloc[0]["RMSE"] <= cmp.iloc[1]["RMSE"] else KNNWithMeans(**knn_params)
        best_model.fit(data.build_full_trainset())
        return best_model

    model, trained = load_or_train(
        model_path=cf_path,
        loader_fn=joblib.load,
        trainer_fn=_train,
        saver_fn=joblib.dump,
        force_retrain=force_retrain,
        label="Folio Collaborative Filtering (SVD)",
    )
    cmp_df = pd.read_csv(cmp_path) if cmp_path.exists() else pd.DataFrame()
    return model, cmp_df, trained


def load_or_train_tfidf(
    candidate_books: pd.DataFrame,
    model_dir: Path,
    force_retrain: bool = False,
) -> tuple[TfidfVectorizer, sparse.csr_matrix, bool]:
    """Muat vectorizer dan matriks TF-IDF dari ``model/`` atau bangun dari metadata buku."""
    vec_path = model_dir / "tfidf_vectorizer.joblib"
    mat_path = model_dir / "tfidf_matrix.npz"

    def _load(_: Path):
        return joblib.load(vec_path), sparse.load_npz(mat_path).tocsr()

    def _train():
        corpus = (
            candidate_books["Book-Title"].fillna("").astype(str) + " "
            + candidate_books["Book-Author"].fillna("").astype(str) + " "
            + candidate_books["Publisher"].fillna("").astype(str) + " "
            + candidate_books["Year-Of-Publication"].fillna("").astype(str)
        )
        vectorizer = TfidfVectorizer(stop_words="english", max_features=8000, ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(corpus).tocsr()
        return vectorizer, matrix

    def _save(bundle: tuple[TfidfVectorizer, sparse.csr_matrix], _: Path):
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle[0], vec_path)
        sparse.save_npz(mat_path, bundle[1])

    (vec, mat), trained = load_or_train(
        model_path=vec_path if mat_path.exists() else model_dir / "__missing_tfidf__",
        loader_fn=_load,
        trainer_fn=_train,
        saver_fn=_save,
        force_retrain=force_retrain,
        label="Folio Content-Based TF-IDF",
    )
    return vec, mat, trained


def load_or_train_kprototypes(
    users: pd.DataFrame,
    model_dir: Path,
    n_clusters: int = 2,
    force_retrain: bool = False,
    random_state: int = 42,
) -> tuple[Any, bool]:
    """Muat model segmentasi K-Prototypes dari ``model/`` atau latih ulang paralel multi-core."""
    from kmodes.kprototypes import KPrototypes

    kp_path = model_dir / "kproto_final.joblib"

    def _train():
        df = users.copy()
        age = pd.to_numeric(df["Age"], errors="coerce")
        age = age.where(age.between(5, 100), age[age.between(5, 100)].median())
        country = df["Country_Cluster"] if "Country_Cluster" in df else clean_country(df["Location"])
        top_c = country.value_counts().head(10).index
        country_cl = country.where(country.isin(top_c), "Other")
        X = np.column_stack([age.to_numpy(dtype=float), country_cl.astype(str).to_numpy()]).astype(object)
        kp = KPrototypes(
            n_clusters=n_clusters,
            init="Huang",
            n_init=3,
            n_jobs=max(1, os.cpu_count() or 4),
            random_state=random_state,
        )
        kp.fit(X, categorical=[1])
        return kp

    return load_or_train(
        model_path=kp_path,
        loader_fn=joblib.load,
        trainer_fn=_train,
        saver_fn=joblib.dump,
        force_retrain=force_retrain,
        label="Folio User Segmentation (K-Prototypes)",
    )


def evaluate_hybrid_alpha(
    cf_model: Any,
    tfidf_matrix: sparse.csr_matrix,
    model_ratings: pd.DataFrame,
    candidate_books: pd.DataFrame,
    alphas: list[float],
    like_threshold: int = 8,
    top_k: int = 10,
    max_users: int = 120,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluasi grid bobot hybrid alpha dengan hold-out satu item disukai per pengguna."""
    row_map = {isbn: idx for idx, isbn in enumerate(candidate_books["ISBN"].astype(str))}
    isbns_all = candidate_books["ISBN"].astype(str).tolist()
    liked = model_ratings[model_ratings["Book-Rating"] >= like_threshold]
    eligible = liked.groupby("User-ID").filter(lambda g: len(g) >= 2)["User-ID"].unique()
    rng = np.random.default_rng(random_state)
    sample_users = rng.choice(eligible, size=min(max_users, len(eligible)), replace=False)

    user_scores = []
    for uid in sample_users:
        u_hist = model_ratings[model_ratings["User-ID"] == uid]
        u_liked = u_hist[u_hist["Book-Rating"] >= like_threshold]
        test_isbn = str(u_liked.iloc[-1]["ISBN"])
        train_isbns = set(u_hist["ISBN"].astype(str)) - {test_isbn}
        liked_train = [i for i in u_liked["ISBN"].astype(str) if i != test_isbn and i in row_map]
        if not liked_train or test_isbn not in row_map:
            continue
        cand_idx = [idx for idx, i in enumerate(isbns_all) if i not in train_isbns]
        cand_isbns = [isbns_all[idx] for idx in cand_idx]
        est = np.array([cf_model.predict(int(uid), i).est for i in cand_isbns], dtype=float)
        cf_s = np.clip((est - 1.0) / 9.0, 0.0, 1.0)
        prof = sparse.csr_matrix(tfidf_matrix[[row_map[i] for i in liked_train]].mean(axis=0))
        cbf_s = cosine_similarity(prof, tfidf_matrix[cand_idx]).ravel()
        user_scores.append((cand_isbns, test_isbn, cf_s, cbf_s))

    rows = []
    for alpha in alphas:
        prec, rec, hit, ndcg = [], [], [], []
        for cand_isbns, test_isbn, cf_s, cbf_s in user_scores:
            hybrid = alpha * cf_s + (1.0 - alpha) * cbf_s
            top_idx = np.argsort(-hybrid)[:top_k]
            top_items = [cand_isbns[i] for i in top_idx]
            if test_isbn in top_items:
                rank = top_items.index(test_isbn) + 1
                prec.append(1.0 / top_k)
                rec.append(1.0)
                hit.append(1.0)
                ndcg.append(1.0 / np.log2(rank + 1))
            else:
                prec.append(0.0)
                rec.append(0.0)
                hit.append(0.0)
                ndcg.append(0.0)
        rows.append({
            "alpha": alpha,
            "Precision@10": float(np.mean(prec)) if prec else 0.0,
            "Recall@10": float(np.mean(rec)) if rec else 0.0,
            "HitRate@10": float(np.mean(hit)) if hit else 0.0,
            "NDCG@10": float(np.mean(ndcg)) if ndcg else 0.0,
            "Evaluated Users": len(user_scores),
        })
    return pd.DataFrame(rows)


def profile_kprototypes_clusters(cluster_users: pd.DataFrame) -> pd.DataFrame:
    """Ringkas profil demografi tiap segmen K-Prototypes (jumlah, usia, negara dominan)."""
    df = cluster_users.copy()
    df["Cluster"] = pd.to_numeric(df["Cluster"], errors="coerce")
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df = df.dropna(subset=["Cluster"])
    rows = []
    for cid, grp in df.groupby("Cluster"):
        valid_age = grp.loc[grp["Age"].between(5, 100), "Age"]
        top_country = grp["Country_Cluster"].mode().iloc[0] if len(grp["Country_Cluster"].mode()) else "–"
        top_share = 100.0 * (grp["Country_Cluster"] == top_country).mean()
        rows.append({
            "Cluster": int(cid),
            "Jumlah_Pengguna": int(len(grp)),
            "Proporsi_%": round(100.0 * len(grp) / len(df), 1),
            "Rata2_Usia": round(float(valid_age.mean()), 1) if len(valid_age) else np.nan,
            "Median_Usia": round(float(valid_age.median()), 1) if len(valid_age) else np.nan,
            "Negara_Dominan": f"{top_country} ({top_share:.1f}%)",
        })
    return pd.DataFrame(rows)


def sample_hybrid_recommendations(
    cf_model: Any,
    tfidf_matrix: sparse.csr_matrix,
    model_ratings: pd.DataFrame,
    candidate_books: pd.DataFrame,
    uid: int,
    alpha: float = 0.1,
    top_n: int = 5,
    like_threshold: int = 8,
) -> pd.DataFrame:
    """Hasilkan contoh Top-N rekomendasi hybrid untuk satu pembaca aktif di notebook."""
    books = candidate_books.reset_index(drop=True).copy()
    books["ISBN"] = books["ISBN"].astype(str)
    row_map = {isbn: i for i, isbn in enumerate(books["ISBN"])}
    hist = model_ratings[model_ratings["User-ID"] == int(uid)]
    cand = books[~books["ISBN"].isin(set(hist["ISBN"].astype(str)))].copy()
    isbns = cand["ISBN"].tolist()
    est = np.array([cf_model.predict(int(uid), i).est for i in isbns], dtype=float)
    cf_s = np.clip((est - 1.0) / 9.0, 0.0, 1.0)
    liked = hist[hist["Book-Rating"] >= like_threshold]
    liked_rows = [row_map[i] for i in liked["ISBN"].astype(str) if i in row_map]
    if liked_rows:
        w = liked.loc[liked["ISBN"].astype(str).isin(row_map), "Book-Rating"].to_numpy(dtype=float) / 10.0
        prof = sparse.csr_matrix(tfidf_matrix[liked_rows].multiply(w[:, None]).sum(axis=0) / max(w.sum(), 1e-9))
        cbf_s = cosine_similarity(prof, tfidf_matrix[[row_map[i] for i in isbns]]).ravel()
    else:
        cbf_s = np.zeros(len(isbns))
    cand["Prediksi_CF"] = np.round(est, 2)
    cand["Skor_CF"] = np.round(cf_s, 3)
    cand["Skor_CBF"] = np.round(cbf_s, 3)
    cand["Skor_Hybrid"] = np.round(alpha * cf_s + (1.0 - alpha) * cbf_s, 3)
    return cand.sort_values("Skor_Hybrid", ascending=False)[
        ["ISBN", "Book-Title", "Book-Author", "Prediksi_CF", "Skor_CF", "Skor_CBF", "Skor_Hybrid"]
    ].head(top_n).reset_index(drop=True)


def save_folio_eda_plots(
    summary: dict,
    alpha_df: pd.DataFrame,
    output_dir: Path,
    cmp_df: pd.DataFrame | None = None,
    cluster_prof: pd.DataFrame | None = None,
    catalog_scored: pd.DataFrame | None = None,
    sample_recs: pd.DataFrame | None = None,
    n_model_ratings: int = 51311,
    alpha_used: float = 0.1,
    show: bool = True,
) -> list[Path]:
    """Ekspor dan tampilkan seluruh visualisasi dashboard Folio (EDA, katalog, demografi, evaluasi, & rekomendasi)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    plt.rcParams.update({"axes.edgecolor": "#B8C4BC", "axes.grid": True, "grid.alpha": 0.25})
    c_green, c_gold, c_teal, c_olive = "#1F6347", "#A47A22", "#1F6E6D", "#4F7552"

    # 1. EDA Umpan Balik (Donut Implisit vs Eksplisit) + Distribusi Rating 1-10
    rd = summary.get("rating_dist", {})
    if rd:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), dpi=140)
        n_imp, n_exp = summary.get("n_implicit", 0), summary.get("n_explicit", 0)
        ax1.pie(
            [n_imp, n_exp],
            labels=[f"Implisit (0)\n{n_imp:,}", f"Eksplisit (1–10)\n{n_exp:,}"],
            colors=[c_olive, c_green],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
            textprops=dict(fontsize=9.5, fontweight="bold"),
        )
        ax1.set_title("Komposisi Umpan Balik Book-Crossing", fontweight="bold")

        bars = ax2.bar(list(rd.keys()), list(rd.values()), color=c_green)
        bars[int(np.argmax(list(rd.values())))].set_color(c_gold)
        ax2.set_title("Sebaran Skor Rating Eksplisit (Skala 1–10)", fontweight="bold")
        ax2.set_xlabel("Nilai Rating")
        ax2.set_ylabel("Jumlah Interaksi")
        fig.tight_layout()
        p = output_dir / "folio_eda_feedback_ratings.png"
        fig.savefig(p)
        if show:
            plt.show()
        plt.close(fig)
        saved.append(p)

    # 2. Aktivitas Pengguna + Kurva Lorenz + Long-Tail Buku + Corong Penyaringan
    act = summary.get("activity", {})
    bb = summary.get("book_bins", {})
    lz = np.array(summary.get("lorenz", []))
    if act and bb:
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), dpi=140)
        ax1, ax2, ax3, ax4 = axes.ravel()
        b1 = ax1.bar(list(act.keys()), list(act.values()), color=c_green)
        b1[int(np.argmax(list(act.values())))].set_color(c_gold)
        ax1.set_title("Distribusi Aktivitas per Profil Pembaca", fontweight="bold")
        ax1.set_xlabel("Jumlah Interaksi")
        ax1.set_ylabel("Jumlah Profil")

        ax2.plot([0, 100], [0, 100], linestyle="--", color="#5F7268", label="Merata sempurna")
        if len(lz):
            ax2.plot(lz[:, 0], lz[:, 1], color=c_green, linewidth=2.4, label=f"Aktual (Top 1% = {summary['top1_share']:.1f}%)")
            ax2.fill_between(lz[:, 0], lz[:, 1], alpha=0.14, color=c_green)
        ax2.set_title("Kurva Lorenz Konsentrasi Aktivitas Pembaca", fontweight="bold")
        ax2.set_xlabel("Pembaca Teraktif (%)")
        ax2.set_ylabel("Kumulatif Interaksi (%)")
        ax2.legend(frameon=False)

        b3 = ax3.bar(list(bb.keys()), list(bb.values()), color=c_teal)
        b3[int(np.argmax(list(bb.values())))].set_color(c_gold)
        ax3.set_title("Long-Tail Rating Eksplisit per Buku", fontweight="bold")
        ax3.set_xlabel("Jumlah Rating per Buku")
        ax3.set_ylabel("Jumlah ISBN")

        stages = ["Semua Interaksi", "Rating Eksplisit", "Data Latih Model"]
        vals_f = [summary.get("n_ratings", 0), summary.get("n_explicit", 0), n_model_ratings]
        ax4.barh(stages[::-1], vals_f[::-1], color=[c_gold, c_green, c_olive])
        for i_v, v in enumerate(vals_f[::-1]):
            ax4.text(v + max(vals_f) * 0.015, i_v, f"{v:,}", va="center", fontsize=9, fontweight="bold")
        ax4.set_xlim(0, max(vals_f) * 1.22)
        ax4.set_title("Corong Penyaringan ke Data Latih Model", fontweight="bold")
        ax4.set_xlabel("Jumlah Baris Interaksi")
        fig.tight_layout()
        p = output_dir / "folio_eda_activity_lorenz_funnel.png"
        fig.savefig(p)
        if show:
            plt.show()
        plt.close(fig)
        saved.append(p)

    # 3. Katalog & Demografi: Top Buku Bayesian, Top Penulis, Top Penerbit, Usia & Negara, Cakupan
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=140)
    ax1, ax2, ax3, ax4 = axes.ravel()
    if catalog_scored is not None and not catalog_scored.empty:
        top_b = catalog_scored[catalog_scored["Rating eksplisit"] >= 30].sort_values("Skor berbobot", ascending=False).head(8).iloc[::-1]
        ax1.barh(top_b["Book-Title"].astype(str).str.slice(0, 32), top_b["Skor berbobot"], color=c_green)
        ax1.set_xlim(7.0, 10.0)
        ax1.set_title("Top 8 Buku Skor Bayesian (Min. 30 Rating)", fontweight="bold")
        ax1.set_xlabel("Skor Berbobot (1–10)")

    authors = summary.get("authors", [])[:8][::-1]
    if authors:
        ax2.barh([a["author"][:26] for a in authors], [a["readers"] for a in authors], color=c_gold)
        ax2.set_title("Top 8 Penulis dengan Pembaca Unik Terbanyak", fontweight="bold")
        ax2.set_xlabel("Pembaca Unik")

    ah = summary.get("age_hist", {})
    if ah:
        xs = [int(k) + 2.5 for k in ah]
        ys = list(ah.values())
        cols_age = [c_gold if 25 <= int(k) < 40 else c_green for k in ah]
        ax3.bar(xs, ys, width=4.3, color=cols_age)
        ax3.axvline(summary.get("age_median", 32.0), color="#A82D24", linestyle="--", linewidth=1.8, label=f"Median {summary.get('age_median', 32):.0f} th")
        ax3.set_title("Distribusi Usia Pembaca (5–100 Tahun)", fontweight="bold")
        ax3.set_xlabel("Usia (Tahun)")
        ax3.set_ylabel("Jumlah Profil")
        ax3.legend(frameon=False)

    ctry = summary.get("countries", {})
    if ctry:
        ck = list(ctry.keys())[::-1]
        cv = list(ctry.values())[::-1]
        ax4.barh(ck, cv, color=c_teal)
        ax4.set_title("Negara Asal Pembaca Terbanyak", fontweight="bold")
        ax4.set_xlabel("Jumlah Profil")
    fig.tight_layout()
    p = output_dir / "folio_eda_catalog_demographics.png"
    fig.savefig(p)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p)

    # 4. Top Penerbit & Cakupan Data (Coverage)
    pubs = summary.get("publishers", [])[:8][::-1]
    cov = summary.get("coverage", {})
    if pubs and cov:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.1), dpi=140)
        ax1.barh([x["publisher"][:28] for x in pubs], [x["readers"] for x in pubs], color=c_olive)
        ax1.set_title("Top 8 Penerbit Berdasarkan Pembaca Unik", fontweight="bold")
        ax1.set_xlabel("Pembaca Unik")
        ax2.barh(list(cov.keys())[::-1], list(cov.values())[::-1], color=c_green)
        ax2.set_xlim(0, 108)
        for i_c, v in enumerate(list(cov.values())[::-1]):
            ax2.text(v + 1.5, i_c, f"{v:.1f}%", va="center", fontweight="bold", fontsize=9)
        ax2.set_title("Cakupan Data & Kecocokan Katalog (%)", fontweight="bold")
        ax2.set_xlabel("Persentase (%)")
        fig.tight_layout()
        p = output_dir / "folio_eda_publishers_coverage.png"
        fig.savefig(p)
        if show:
            plt.show()
        plt.close(fig)
        saved.append(p)

    # 5. Evaluasi CF (SVD vs KNNWithMeans) & Kurva Tuning Hybrid Alpha
    if not alpha_df.empty:
        df = alpha_df.sort_values("alpha")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), dpi=140)
        if cmp_df is not None and not cmp_df.empty:
            x = np.arange(len(cmp_df))
            w = 0.34
            ax1.bar(x - w / 2, cmp_df["RMSE"], width=w, color=c_green, label="RMSE")
            ax1.bar(x + w / 2, cmp_df["MAE"], width=w, color=c_gold, label="MAE")
            ax1.set_xticks(x)
            ax1.set_xticklabels(cmp_df["Model"])
            ax1.set_ylabel("Galat Rating (Skala 1–10)")
            ax1.set_title("Perbandingan Model Collaborative Filtering", fontweight="bold")
            ax1.legend(frameon=False)
        ax2.plot(df["alpha"], df["NDCG@10"], marker="o", color=c_green, linewidth=2.3, label="NDCG@10")
        ax2.plot(df["alpha"], df["HitRate@10"], marker="s", color=c_gold, linewidth=2.0, label="HitRate@10")
        best_r = df.loc[df["NDCG@10"].idxmax()]
        ax2.scatter([best_r["alpha"]], [best_r["NDCG@10"]], s=90, color="#A82D24", zorder=5, label=f"Optimum α={best_r['alpha']:.1f}")
        ax2.set_title("Tuning Bobot Hybrid (α · CF + (1−α) · CBF)", fontweight="bold")
        ax2.set_xlabel("Bobot CF (α)")
        ax2.set_ylabel("Skor Top-10")
        ax2.legend(frameon=False)
        fig.tight_layout()
        p = output_dir / "folio_cf_and_alpha_eval.png"
        fig.savefig(p)
        if show:
            plt.show()
        plt.close(fig)
        saved.append(p)

    # 6. Segmentasi K-Prototypes + Komposisi Skor Hybrid & Peta CBF vs Prediksi SVD
    if cluster_prof is not None and not cluster_prof.empty:
        n_cols_fig = 2 if (sample_recs is not None and not sample_recs.empty) else 2
        fig, axes = plt.subplots(2 if (sample_recs is not None and not sample_recs.empty) else 1, n_cols_fig, figsize=(12.2, 7.6 if (sample_recs is not None and not sample_recs.empty) else 3.9), dpi=140)
        axes_flat = np.atleast_1d(axes).ravel()
        lbls = [f"Cluster {c}" for c in cluster_prof["Cluster"]]
        axes_flat[0].bar(lbls, cluster_prof["Jumlah_Pengguna"], color=[c_green, c_gold][:len(lbls)])
        axes_flat[0].set_title("Ukuran Segmen Cold-Start K-Prototypes", fontweight="bold")
        axes_flat[0].set_ylabel("Jumlah Pengguna")
        axes_flat[1].bar(lbls, cluster_prof["Rata2_Usia"], color=[c_teal, c_olive][:len(lbls)])
        axes_flat[1].set_title("Rata-rata Usia Pembaca per Segmen", fontweight="bold")
        axes_flat[1].set_ylabel("Usia (Tahun)")

        if sample_recs is not None and not sample_recs.empty and len(axes_flat) >= 4:
            rec_lbl = [f"{i + 1}. {str(t)[:26]}" for i, t in enumerate(sample_recs["Book-Title"])][::-1]
            cf_part = (alpha_used * sample_recs["Skor_CF"].to_numpy())[::-1]
            cbf_part = ((1.0 - alpha_used) * sample_recs["Skor_CBF"].to_numpy())[::-1]
            axes_flat[2].barh(rec_lbl, cf_part, color=c_green, label=f"CF (α={alpha_used:.1f})")
            axes_flat[2].barh(rec_lbl, cbf_part, left=cf_part, color=c_gold, label=f"CBF (1−α={1 - alpha_used:.1f})")
            axes_flat[2].set_title("Komposisi Skor Rekomendasi Hybrid (CF vs CBF)", fontweight="bold")
            axes_flat[2].set_xlabel("Kontribusi Skor Hybrid")
            axes_flat[2].legend(frameon=False)

            axes_flat[3].scatter(sample_recs["Skor_CBF"], sample_recs["Prediksi_CF"], s=120, color=c_green, edgecolors=c_gold, linewidth=1.6)
            for idx_r, row_r in sample_recs.iterrows():
                axes_flat[3].annotate(f"#{idx_r + 1}", (row_r["Skor_CBF"], row_r["Prediksi_CF"]), xytext=(5, 4), textcoords="offset points", fontsize=9, fontweight="bold")
            axes_flat[3].set_title("Peta Kemiripan Konten (CBF) vs Prediksi SVD", fontweight="bold")
            axes_flat[3].set_xlabel("Skor Kemiripan Konten (CBF)")
            axes_flat[3].set_ylabel("Prediksi Rating SVD (1–10)")

        fig.tight_layout()
        p = output_dir / "folio_segments_and_recs_viz.png"
        fig.savefig(p)
        if show:
            plt.show()
        plt.close(fig)
        saved.append(p)
        cluster_prof.to_csv(output_dir / "folio_kprototypes_profiles.csv", index=False)
        saved.append(output_dir / "folio_kprototypes_profiles.csv")

    return saved
