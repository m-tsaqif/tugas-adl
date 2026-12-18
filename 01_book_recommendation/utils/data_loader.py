"""Pemuatan ter-cache seluruh dataset dan artefak model dashboard Folio."""
from __future__ import annotations

import json
import warnings

import joblib
import pandas as pd
import streamlit as st
from scipy import sparse

import config


@st.cache_resource(show_spinner="Memuat model dan dataset Folio...")
def load_bundle() -> dict:
    """Muat model CF/CBF/K-Prototypes dari ``model/`` dan dataset olahan dari ``dataset/``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cf = joblib.load(config.MODEL_DIR / "cf_model.joblib")
        tfidf = sparse.load_npz(config.MODEL_DIR / "tfidf_matrix.npz").tocsr()
        vec_path = config.MODEL_DIR / "tfidf_vectorizer.joblib"
        vec = joblib.load(vec_path) if vec_path.exists() else None
        kp_path = config.MODEL_DIR / "kproto_final.joblib"
        kproto = joblib.load(kp_path) if kp_path.exists() else None

    meta = json.loads((config.MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    ratings = pd.read_pickle(config.DATASET_DIR / "model_ratings.pkl")
    books = pd.read_pickle(config.DATASET_DIR / "candidate_books.pkl").reset_index(drop=True)
    ratings["User-ID"] = pd.to_numeric(ratings["User-ID"], errors="coerce").astype("Int64")
    ratings["Book-Rating"] = pd.to_numeric(ratings["Book-Rating"], errors="coerce")
    ratings["ISBN"] = ratings["ISBN"].astype(str)
    books["ISBN"] = books["ISBN"].astype(str)
    row_map = {isbn: idx for idx, isbn in enumerate(books["ISBN"])}

    bs_path = config.DATASET_DIR / "book_stats.csv"
    if bs_path.exists():
        bs = pd.read_csv(bs_path, dtype={"ISBN": str})
    else:
        g = ratings.groupby("ISBN")["Book-Rating"].agg(n="size", avg="mean").reset_index()
        c_mean = ratings["Book-Rating"].mean()
        g["bayes"] = g["n"] / (g["n"] + 10) * g["avg"] + 10 / (g["n"] + 10) * c_mean
        bs = g

    meta_cols = ["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher", "Image-URL-M", "Image-URL-L"]
    cat = pd.concat([books[meta_cols], bs[[c for c in meta_cols if c in bs.columns]]]).drop_duplicates("ISBN")
    cat = cat.merge(bs[["ISBN", "n", "avg", "bayes"]], on="ISBN", how="left")
    cat["n"] = cat["n"].fillna(0).astype(int)
    cat["Year-Of-Publication"] = pd.to_numeric(cat["Year-Of-Publication"], errors="coerce")
    cat["in_model"] = cat["ISBN"].isin(row_map)

    cmp_path = config.OUTPUT_DIR / "cf_comparison.csv"
    alpha_path = config.OUTPUT_DIR / "alpha_evaluation.csv"
    cmp_df = pd.read_csv(cmp_path) if cmp_path.exists() else pd.DataFrame(meta.get("cf_comparison", []))
    alpha_df = pd.read_csv(alpha_path) if alpha_path.exists() else pd.DataFrame(meta.get("alpha_evaluation", []))

    eda_path = config.DATASET_DIR / "eda_summary.json"
    eda_raw = json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else None
    eda_books_path = config.DATASET_DIR / "eda_books.csv"
    eda_books = pd.read_csv(eda_books_path, dtype={"ISBN": str}) if eda_books_path.exists() else pd.DataFrame()
    cu_path = config.DATASET_DIR / "cluster_users.csv"
    cu = pd.read_csv(cu_path) if cu_path.exists() else None
    pb_path = config.DATASET_DIR / "popular_books.csv"
    pb = pd.read_csv(pb_path, dtype={"ISBN": str}) if pb_path.exists() else None

    cnt = ratings.groupby("User-ID").size()
    return {
        "cf": cf,
        "tfidf": tfidf,
        "vec": vec,
        "kproto": kproto,
        "meta": meta,
        "ratings": ratings,
        "books": books,
        "row": row_map,
        "cat": cat,
        "bidx": cat.set_index("ISBN"),
        "cmp": cmp_df,
        "alpha": alpha_df,
        "eda": eda_raw,
        "eda_books": eda_books,
        "cu": cu,
        "pb": pb,
        "ucount": cnt.to_dict(),
        "uids": cnt.sort_values(ascending=False).index.astype(int).tolist(),
    }
