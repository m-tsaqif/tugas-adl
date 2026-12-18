"""Mesin rekomendasi hybrid CF + CBF, jalur cold-start K-Prototypes, dan kartu buku Folio."""
from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from shared.icons import star_rating_html
from shared.theme import fmt_id, get_tokens
from utils.analytics import summarize_dataset
from utils.data_loader import load_bundle


def norm_title(title: str) -> str:
    """Normalisasi judul buku untuk deduplikasi antar edisi ISBN."""
    clean = re.sub(r"\(.*?\)|\[.*?\]", " ", str(title).lower())
    return re.sub(r"[^a-z0-9]+", " ", clean).strip()


def decade_of(year) -> str:
    """Konversi tahun terbit ke label dekade."""
    if pd.notna(year) and 1900 <= float(year) <= 2006:
        return f"{int(float(year) // 10 * 10)}-an"
    return "Tidak diketahui"


def dedupe_books(df: pd.DataFrame, exclude_isbns=(), limit: int | None = None) -> pd.DataFrame:
    """Buang judul duplikat antar ISBN dan judul yang sudah ada di riwayat."""
    bundle = load_bundle()
    seen = {norm_title(bundle["bidx"].loc[i, "Book-Title"]) for i in exclude_isbns if i in bundle["bidx"].index}
    keys = df["Book-Title"].map(norm_title)
    keep = ~keys.duplicated() & ~keys.isin(seen)
    out = df[keep.to_numpy()]
    return out.head(limit) if limit else out


def liked_books(hist: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Ambil buku disukai pengguna (rating >= ambang) untuk membentuk profil konten."""
    bundle = load_bundle()
    hist_m = hist[hist["ISBN"].isin(bundle["row"])]
    liked = hist_m[hist_m["Book-Rating"] >= threshold]
    return liked if not liked.empty else hist_m.nlargest(min(5, len(hist_m)), "Book-Rating")


def build_profile(isbns, weights=None):
    """Bentuk vektor profil TF-IDF berbobot dari daftar ISBN."""
    bundle = load_bundle()
    rows = [bundle["row"][i] for i in isbns if i in bundle["row"]]
    if not rows:
        return None
    w = np.ones(len(rows)) if weights is None else np.asarray(weights, dtype=float)
    return sparse.csr_matrix(bundle["tfidf"][rows].multiply(w[:, None]).sum(axis=0) / max(w.sum(), 1e-9))


def explain_because(rec_isbns: list[str], src_isbns: list[str]) -> list[str]:
    """Cari judul sumber paling mirip sebagai alasan rekomendasi tiap buku."""
    bundle = load_bundle()
    src = [i for i in src_isbns if i in bundle["row"]]
    if not src:
        return [""] * len(rec_isbns)
    sim = cosine_similarity(
        bundle["tfidf"][[bundle["row"][i] for i in rec_isbns]],
        bundle["tfidf"][[bundle["row"][i] for i in src]],
    )
    out = []
    for k, j in enumerate(sim.argmax(axis=1)):
        out.append(str(bundle["bidx"].loc[src[j], "Book-Title"]) if sim[k, j] > 0.05 else "")
    return out


@st.cache_data(show_spinner="Menghitung rekomendasi hybrid...")
def recommend_hybrid(uid: int, alpha: float, top_n: int, threshold: int) -> pd.DataFrame:
    """Hasilkan rekomendasi Top-N hybrid (alpha*CF + (1-alpha)*CBF) untuk pengguna terdaftar."""
    bundle = load_bundle()
    ratings, books, cf, tfidf = bundle["ratings"], bundle["books"], bundle["cf"], bundle["tfidf"]
    hist = ratings[ratings["User-ID"] == int(uid)]
    cand = books[~books["ISBN"].isin(set(hist["ISBN"]))].copy()
    if hist.empty or cand.empty:
        return pd.DataFrame()

    isbns = cand["ISBN"].tolist()
    est = np.array([cf.predict(int(uid), isbn).est for isbn in isbns], dtype=float)
    cf_s = np.clip((est - 1.0) / 9.0, 0.0, 1.0)
    liked = liked_books(hist, threshold)
    prof = build_profile(liked["ISBN"].tolist(), liked["Book-Rating"].to_numpy(dtype=float) / 10.0)
    cbf_s = (
        np.zeros(len(isbns))
        if prof is None
        else cosine_similarity(prof, tfidf[[bundle["row"][i] for i in isbns]]).ravel()
    )
    cand["Prediksi CF"] = est
    cand["Skor CF"] = cf_s
    cand["Skor CBF"] = cbf_s
    cand["Skor Hybrid"] = alpha * cf_s + (1.0 - alpha) * cbf_s

    top = dedupe_books(cand.sort_values("Skor Hybrid", ascending=False), hist["ISBN"].tolist(), top_n).reset_index(drop=True)
    top["Karena"] = explain_because(top["ISBN"].tolist(), liked["ISBN"].tolist())
    return top


def country_options() -> list[str]:
    """Daftar negara valid untuk form pengguna baru."""
    cu = load_bundle()["cu"]
    if cu is None:
        return []
    return sorted(
        c for c in cu["Country_Cluster"].dropna().astype(str).unique()
        if c not in ("Other", "Unknown", "", "nan", "None")
    )


def predict_user_cluster(age: int, country: str) -> int:
    """Prediksi segmen K-Prototypes dari usia dan negara."""
    kp = load_bundle()["kproto"]
    if kp is None:
        raise FileNotFoundError("Model kproto_final.joblib belum tersedia di folder model/.")
    cval = country if country in country_options() else "Other"
    return int(kp.predict(np.array([[float(age), cval]], dtype=object), categorical=[1])[0])


def lookup_user(uid: int) -> tuple[str, pd.Series | None]:
    """Periksa status User-ID: 'model' (dikenal SVD), 'known' (BX-Users), atau 'none'."""
    bundle = load_bundle()
    if uid in bundle["ucount"]:
        return "model", None
    cu = bundle["cu"]
    if cu is not None:
        hit = cu[cu["User-ID"] == uid]
        if len(hit):
            return "known", hit.iloc[0]
    return "none", None


def segment_books(cluster_id: int, limit: int) -> pd.DataFrame:
    """Ambil buku terpopuler dalam segmen K-Prototypes tertentu."""
    pb = load_bundle()["pb"]
    if pb is None:
        return pd.DataFrame()
    cb = pb[pd.to_numeric(pb["Cluster"], errors="coerce") == cluster_id].dropna(subset=["Book-Title"])
    cb = cb.sort_values(["Skor_Buku", "Jumlah_Rating"], ascending=False)
    return dedupe_books(cb, limit=limit) if limit < 10**6 else cb


@st.cache_data(show_spinner="Menyusun rekomendasi pengguna baru...")
def recommend_new_user(
    age: int,
    country: str,
    authors: tuple[str, ...],
    publishers: tuple[str, ...],
    decades: tuple[str, ...],
    favs: tuple[str, ...],
    limit: int,
) -> tuple[int, pd.DataFrame, bool, bool]:
    """Gabungkan segmen K-Prototypes dan preferensi konten TF-IDF untuk cold-start."""
    bundle = load_bundle()
    cl = predict_user_cluster(age, country)
    pool = bundle["cat"][bundle["cat"]["in_model"]].copy()
    pool = pool[~pool["ISBN"].isin(favs)]

    seg_map = segment_books(cl, 10**6).set_index("ISBN")["Skor_Buku"] if bundle["pb"] is not None else pd.Series(dtype=float)
    seg = pool["ISBN"].map(seg_map).fillna(pool["bayes"]).fillna(pool["bayes"].min())
    pool["Skor segmen"] = (seg - seg.min()) / max(seg.max() - seg.min(), 1e-9)

    rows = bundle["tfidf"][[bundle["row"][i] for i in pool["ISBN"]]]
    pref = np.zeros(len(pool))
    words = " ".join(list(authors) + list(publishers))
    if words.strip() and bundle["vec"] is not None:
        pref = np.maximum(pref, cosine_similarity(bundle["vec"].transform([words]), rows).ravel())
    elif words.strip():
        pref = np.maximum(pref, (pool["Book-Author"].isin(authors) | pool["Publisher"].isin(publishers)).astype(float).to_numpy())

    prof = build_profile(list(favs))
    if prof is not None:
        pref = np.maximum(pref, cosine_similarity(prof, rows).ravel())

    has_pref = bool(pref.max() > 0)
    pool["Skor preferensi"] = pref / pref.max() if has_pref else 0.0
    w = 0.7 if has_pref else 0.0
    pool["Skor akhir"] = w * pool["Skor preferensi"] + (1.0 - w) * pool["Skor segmen"]

    relaxed = False
    if decades:
        filtered = pool[pool["Year-Of-Publication"].map(decade_of).isin(decades)]
        relaxed = filtered.empty
        pool = pool if relaxed else filtered

    top = dedupe_books(pool.sort_values("Skor akhir", ascending=False), list(favs), limit).reset_index(drop=True)
    why = explain_because(top["ISBN"].tolist(), list(favs)) if favs else [""] * len(top)
    reasons = []
    for (_, row), similar_title in zip(top.iterrows(), why):
        if row["Book-Author"] in authors:
            reasons.append(f"Penulis pilihan: {row['Book-Author'][:28]}")
        elif str(row["Publisher"]) in publishers:
            reasons.append(f"Penerbit pilihan: {str(row['Publisher'])[:28]}")
        elif similar_title and row["Skor preferensi"] > 0.3:
            reasons.append(f"Mirip {similar_title[:34]}")
        elif row["ISBN"] in seg_map.index:
            reasons.append(f"Populer di Cluster {cl}")
        else:
            reasons.append("Populer secara umum")
    top["Alasan"] = reasons
    return cl, top, has_pref, relaxed


def search_catalog(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Cari buku berdasarkan judul, penulis, penerbit, atau ISBN."""
    q = query.strip()
    mask = pd.Series(False, index=df.index)
    for col in ("Book-Title", "Book-Author", "Publisher", "ISBN"):
        mask |= df[col].astype(str).str.contains(q, case=False, regex=False, na=False)
    return df[mask]


def similar_books(isbn: str, limit: int = 5) -> pd.DataFrame:
    """Temukan buku paling mirip secara konten TF-IDF untuk dialog detail."""
    bundle = load_bundle()
    idx = bundle["row"].get(isbn)
    if idx is None:
        return pd.DataFrame()
    sim = cosine_similarity(bundle["tfidf"][idx], bundle["tfidf"]).ravel()
    sim[idx] = -1.0
    return bundle["books"].iloc[np.argsort(-sim)[:limit]]


def enrich_books(df: pd.DataFrame) -> pd.DataFrame:
    """Lengkapi tabel ISBN dengan statistik rating umum dan URL sampul."""
    bundle = load_bundle()
    out = df.copy()
    out["ISBN"] = out["ISBN"].astype(str)
    add_cols = [c for c in ["n", "avg", "bayes", "Image-URL-M", "Image-URL-L", "Book-Title", "Book-Author"] if c not in out.columns]
    if add_cols:
        out = out.merge(bundle["bidx"][add_cols].reset_index(), on="ISBN", how="left")
    return out


@st.cache_data(show_spinner="Menghitung ringkasan EDA data model...")
def compute_model_eda() -> tuple[dict, pd.DataFrame]:
    """Hitung ringkasan EDA khusus himpunan data latih model."""
    bundle = load_bundle()
    users = pd.DataFrame({"User-ID": bundle["ratings"]["User-ID"].dropna().astype(int).unique()})
    if bundle["cu"] is not None:
        users = users.merge(bundle["cu"][["User-ID", "Age", "Country"]].drop_duplicates("User-ID"), on="User-ID", how="left")
    return summarize_dataset(bundle["books"], bundle["ratings"], users)


def _https_url(url) -> str:
    return url.replace("http://", "https://", 1) if isinstance(url, str) else ""


def inject_folio_book_css() -> None:
    """Suntikkan gaya sampul buku potret dan animasi hover miring khas Folio (seperti adladl1)."""
    t = get_tokens()
    is_dark = t["mode"] == "dark"
    card_hover_shadow = (
        "0 14px 30px rgba(0, 0, 0, 0.55)"
        if is_dark
        else "0 14px 30px rgba(15, 61, 46, 0.12)"
    )
    cover_shadow = (
        "-4px 0 0 rgba(0, 0, 0, 0.22) inset, 0 10px 24px rgba(0, 0, 0, 0.50)"
        if is_dark
        else "-4px 0 0 rgba(0, 0, 0, 0.08) inset, 0 10px 22px rgba(15, 61, 46, 0.25)"
    )
    st.html(
        f"""<style>
[data-testid="stVerticalBlockBorderWrapper"]:has(.folio-bk) {{
  transition: box-shadow 200ms ease, border-color 200ms ease !important;
}}
[data-testid="stVerticalBlockBorderWrapper"]:has(.folio-bk):hover {{
  box-shadow: {card_hover_shadow} !important;
  border-color: {t["border_strong"]} !important;
}}
.folio-bk {{
  text-align: center;
  position: relative;
}}
.folio-cv {{
  position: relative;
  margin: 0 auto;
}}
.folio-cover {{
  width: 100%;
  aspect-ratio: 2 / 3;
  object-fit: cover;
  border-radius: 6px 12px 12px 6px;
  display: block;
  box-shadow: {cover_shadow};
  transition: transform 250ms ease, box-shadow 250ms ease;
  background: {t["bg_cream"]};
}}
.folio-cover-ph {{
  width: 100%;
  aspect-ratio: 2 / 3;
  border-radius: 6px 12px 12px 6px;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 0.55rem;
  box-sizing: border-box;
  background: linear-gradient(160deg, #133124 0%, #1F6347 65%, #3B6E56 100%);
  color: #F6F3EA;
  font-weight: 700;
  font-size: 0.76rem;
  line-height: 1.25;
  box-shadow: {cover_shadow};
  transition: transform 250ms ease, box-shadow 250ms ease;
}}
.folio-bk:hover .folio-cover,
.folio-bk:hover .folio-cover-ph,
[data-testid="stVerticalBlockBorderWrapper"]:has(.folio-bk):hover .folio-cover,
[data-testid="stVerticalBlockBorderWrapper"]:has(.folio-bk):hover .folio-cover-ph {{
  transform: translateY(-4px) rotate(-1deg);
}}
.folio-rank {{
  position: absolute;
  top: -8px;
  left: -8px;
  width: 28px;
  height: 28px;
  border-radius: 50%;
  background: linear-gradient(135deg, #F3C969, #D99B26);
  color: #0F241B !important;
  font-weight: 800;
  font-size: 0.76rem;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 4px 10px rgba(0, 0, 0, 0.24);
  z-index: 3;
}}
@media (prefers-reduced-motion: reduce) {{
  .folio-cover, .folio-cover-ph {{
    transition: none !important;
    transform: none !important;
  }}
}}
</style>"""
    )


def _cover_html(
    url: str,
    title: str,
    width: int = 120,
    height: int = 176,
    rank: int | None = None,
) -> str:
    """Render sampul buku berbentuk potret (2:3) dengan punggung buku dan efek tilt saat hover."""
    safe_title = html.escape(str(title)[:45])
    rank_html = f'<span class="folio-rank">#{rank}</span>' if rank is not None else ""
    ph_style = f"width:100%;height:{height}px;"
    if not url or not str(url).startswith("http"):
        inner = f'<div class="folio-cover-ph" style="{ph_style}">{safe_title}</div>'
    else:
        src = html.escape(_https_url(url))
        inner = (
            f'<img class="folio-cover" src="{src}" alt="{safe_title}" '
            f'style="width:100%;height:{height}px;object-fit:cover" '
            f'onerror="this.outerHTML=\'<div class=folio-cover-ph style={ph_style}>{safe_title}</div>\'">'
        )
    return (
        f'<div class="folio-bk">'
        f'<div class="folio-cv" style="width:{width}px;max-width:100%">{rank_html}{inner}</div>'
        f"</div>"
    )


def rating_stars_row(
    rating_10: float,
    n_ratings: int | None = None,
    scale: str = "5",
    size: int = 13,
    centered: bool = False,
) -> str:
    """Bangun HTML satu baris berisi bintang proporsional (skala 5) dan teks nilai rating."""
    t = get_tokens()
    is_dark = t["mode"] == "dark"
    fill_col = "#F0CE78" if is_dark else "#C99316"
    empty_col = "#364C42" if is_dark else "#CED8D1"
    stars_img = star_rating_html(rating_10, max_scale=10.0, n_stars=5, fill_color=fill_col, empty_color=empty_col, size=size)
    if scale == "10":
        score_txt = f"{fmt_id(float(rating_10), 2)}/10"
    else:
        score_txt = f"{fmt_id(float(rating_10) / 2.0, 1)}/5"
    cnt_txt = f" ({fmt_id(int(n_ratings))})" if n_ratings is not None else ""
    just = "justify-content:center;" if centered else ""
    return (
        f'<span style="display:inline-flex;align-items:center;{just}gap:5px;flex-wrap:wrap">'
        f"{stars_img}"
        f'<span style="font-weight:700;color:{t["text_primary"]};font-variant-numeric:tabular-nums">{score_txt}</span>'
        f'<span style="color:{t["text_muted"]};font-variant-numeric:tabular-nums">{cnt_txt}</span>'
        f"</span>"
    )


@st.dialog("Detail buku", width="large")
def show_book_dialog(isbn: str) -> None:
    """Tampilkan detail metadata, sampul potret, rating berbintang, dan buku serupa dalam dialog modal."""
    bundle = load_bundle()
    if isbn not in bundle["bidx"].index:
        st.warning("Detail buku tidak ditemukan pada katalog.")
        return

    return_author = st.session_state.get("folio_return_author")
    if return_author:
        if st.button(f"Kembali ke katalog {return_author}", icon=":material/arrow_back:", key=f"dlg_back_{isbn}"):
            st.session_state["folio_pending_author"] = return_author
            st.session_state.pop("folio_return_author", None)
            st.rerun()

    t = get_tokens()
    row = bundle["bidx"].loc[isbn]
    col_img, col_info = st.columns([1.0, 2.2], gap="large")
    with col_img:
        st.html(_cover_html(row.get("Image-URL-L") or row.get("Image-URL-M") or "", row["Book-Title"], width=184, height=276))
    with col_info:
        st.subheader(str(row["Book-Title"]))
        yr = int(row["Year-Of-Publication"]) if pd.notna(row["Year-Of-Publication"]) and row["Year-Of-Publication"] > 0 else "–"
        st.caption(f"{row['Book-Author']} · {row['Publisher']} · {yr} · ISBN {isbn}")
        avg = row.get("avg")
        n_rat = int(row.get("n", 0))
        if pd.notna(avg) and n_rat > 0:
            stars_html = rating_stars_row(float(avg), n_ratings=None, scale="10", size=17)
            st.html(
                f'<div style="background:{t["bg_cream"]};border:1px solid {t["border"]};border-radius:12px;'
                f'padding:0.75rem 0.95rem;margin:0.45rem 0 0.75rem">'
                f'<div style="font-size:0.77rem;font-weight:700;color:{t["text_muted"]};margin-bottom:0.25rem">Rating eksplisit pembaca</div>'
                f'<div style="font-size:1.05rem">{stars_html}</div>'
                f'<div style="font-size:0.80rem;color:{t["text_secondary"]};margin-top:0.25rem">'
                f'Setara {fmt_id(float(avg) / 2.0, 2)}/5 · {fmt_id(n_rat)} rating eksplisit</div></div>'
            )
        else:
            st.caption("Belum ada rating eksplisit pada katalog.")
        st.badge("Masuk kandidat model hybrid" if row.get("in_model") else "Katalog umum", color="green" if row.get("in_model") else "gray")

    sim_df = similar_books(isbn, 4)
    if not sim_df.empty:
        st.markdown("**Buku serupa berdasarkan konten (TF-IDF)**")
        render_book_grid(sim_df, key_prefix=f"dlg_{isbn}", ncols=4, allow_dialog=False)


@st.dialog("Katalog karya penulis", width="large")
def show_author_books_dialog(author_name: str) -> None:
    """Tampilkan seluruh katalog karya penulis dalam pop-up scrollable beserta tombol Detail buku."""
    bundle = load_bundle()
    t = get_tokens()
    cat = bundle["cat"]
    au_all = cat[cat["Book-Author"].astype(str).str.lower() == author_name.lower()].copy()
    au_all = au_all.sort_values(["n", "bayes"], ascending=[False, False], na_position="last")
    au_books = dedupe_books(au_all).reset_index(drop=True)

    if au_books.empty:
        st.info(f"Belum ditemukan katalog buku untuk penulis {author_name}.")
        return

    rated = au_books[au_books["n"] > 0]
    total_ratings = int(au_books["n"].sum())
    weighted_avg = (
        float((rated["avg"] * rated["n"]).sum() / max(rated["n"].sum(), 1))
        if not rated.empty
        else None
    )
    avg_block = (
        rating_stars_row(weighted_avg, n_ratings=None, scale="10", size=15)
        if weighted_avg is not None
        else f'<span style="color:{t["text_muted"]}">Belum ada rating</span>'
    )
    st.html(
        f'<div style="background:{t["bg_cream"]};border:1px solid {t["border"]};border-radius:14px;'
        f'padding:0.85rem 1.05rem;margin-bottom:0.75rem">'
        f'<div style="font-size:1.15rem;font-weight:800;color:{t["text_primary"]}">{html.escape(author_name)}</div>'
        f'<div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-top:0.35rem;font-size:0.84rem;color:{t["text_secondary"]}">'
        f'<span><b>{fmt_id(len(au_books))}</b> judul unik di katalog</span>'
        f'<span>·</span><span><b>{fmt_id(total_ratings)}</b> total rating eksplisit</span>'
        f'<span>·</span>{avg_block}</div></div>'
    )

    q_au = st.text_input(
        "Saring judul karya penulis",
        placeholder="Cari judul buku dari penulis ini...",
        key=f"au_dlg_q_{author_name}",
        label_visibility="collapsed",
    )
    view = (
        au_books[au_books["Book-Title"].astype(str).str.contains(q_au.strip(), case=False, regex=False, na=False)]
        if q_au.strip()
        else au_books
    )

    if view.empty:
        st.warning("Tidak ada judul yang cocok dengan pencarian tersebut.")
        return

    with st.container(height=450, border=False):
        for idx, row in view.iterrows():
            isbn_str = str(row["ISBN"])
            yr = int(row["Year-Of-Publication"]) if pd.notna(row["Year-Of-Publication"]) and row["Year-Of-Publication"] > 0 else "–"
            avg_val = row.get("avg")
            n_val = int(row["n"]) if pd.notna(row.get("n")) else 0
            r_html = (
                rating_stars_row(float(avg_val), n_ratings=n_val, scale="5", size=13)
                if pd.notna(avg_val) and n_val > 0
                else f'<span style="font-size:0.78rem;color:{t["text_muted"]}">Belum ada rating eksplisit</span>'
            )
            badge_html = (
                f' <span style="font-size:0.70rem;font-weight:700;padding:0.14rem 0.50rem;border-radius:999px;'
                f'background:{t["primary_soft"]};color:{t["primary_ink"]};vertical-align:middle">Kandidat model</span>'
                if row.get("in_model")
                else ""
            )
            with st.container(border=True):
                c_cov, c_meta, c_act = st.columns([0.9, 3.6, 1.25], vertical_alignment="center")
                with c_cov:
                    st.html(_cover_html(row.get("Image-URL-M") or row.get("Image-URL-L") or "", row["Book-Title"], width=62, height=93))
                with c_meta:
                    st.html(
                        f'<div style="font-size:0.93rem;font-weight:700;color:{t["text_primary"]};line-height:1.3">'
                        f'<span style="color:{t["primary_ink"]};margin-right:4px">#{idx + 1}</span>'
                        f'{html.escape(str(row["Book-Title"]))}{badge_html}</div>'
                        f'<div style="font-size:0.78rem;color:{t["text_muted"]};margin:0.2rem 0 0.35rem">'
                        f'{html.escape(str(row["Publisher"]))} · {yr} · ISBN {html.escape(isbn_str)}</div>'
                        f'<div style="font-size:0.80rem">{r_html}</div>'
                    )
                with c_act:
                    if st.button("Detail buku", key=f"au_dlg_det_{idx}_{isbn_str}", width="stretch"):
                        st.session_state["folio_pending_book_isbn"] = isbn_str
                        st.session_state["folio_return_author"] = author_name
                        st.rerun()


def render_book_grid(
    df: pd.DataFrame,
    key_prefix: str,
    ncols: int = 5,
    score_col: str | None = None,
    score_label: str = "Skor",
    show_rank: bool = False,
    show_reason: bool = False,
    allow_dialog: bool = True,
) -> None:
    """Tampilkan daftar buku dalam grid kartu potret adaptif Light/Dark dengan tombol detail."""
    t = get_tokens()
    enriched = enrich_books(df).reset_index(drop=True)
    max_score = float(enriched[score_col].max()) if (score_col and score_col in enriched and len(enriched)) else 1.0
    max_score = max(max_score, 1e-9)

    for start in range(0, len(enriched), ncols):
        chunk = enriched.iloc[start:start + ncols]
        cols = st.columns(ncols, gap="medium")
        for idx_in_row, (_, row) in enumerate(chunk.iterrows()):
            rank = start + idx_in_row + 1
            with cols[idx_in_row], st.container(border=True):
                st.html(
                    _cover_html(
                        row.get("Image-URL-M") or row.get("Image-URL-L") or "",
                        row["Book-Title"],
                        width=118,
                        height=174,
                        rank=rank if show_rank else None,
                    )
                )
                title_esc = html.escape(str(row["Book-Title"])[:48])
                author_esc = html.escape(str(row["Book-Author"])[:32])
                avg_val = row.get("avg")
                n_val = int(row["n"]) if pd.notna(row.get("n")) else 0
                rating_html = (
                    rating_stars_row(float(avg_val), n_ratings=n_val, scale="5", size=12, centered=True)
                    if pd.notna(avg_val) and n_val > 0
                    else f'<span style="color:{t["text_muted"]}">Belum ada rating</span>'
                )

                bar_html = ""
                if score_col and score_col in row and pd.notna(row[score_col]):
                    pct = min(100.0, max(6.0, 100.0 * float(row[score_col]) / max_score))
                    bar_html = (
                        f'<div style="margin-top:0.45rem;max-width:136px;margin-left:auto;margin-right:auto">'
                        f'<div style="display:flex;justify-content:space-between;font-size:0.74rem;color:{t["text_muted"]}">'
                        f'<span>{html.escape(score_label)}</span><b style="color:{t["primary_ink"]}">{float(row[score_col]):.3f}</b></div>'
                        f'<div style="height:5px;background:{t["bg_cream"]};border-radius:99px;overflow:hidden;margin-top:3px">'
                        f'<div style="width:{pct:.1f}%;height:100%;background:linear-gradient(90deg,{t["primary"]},{t["accent"]});border-radius:99px"></div></div></div>'
                    )

                reason_html = ""
                if show_reason:
                    reason_txt = row.get("Alasan") or (f"Mirip {row['Karena'][:34]}" if row.get("Karena") else "")
                    if reason_txt:
                        reason_html = f'<div style="font-size:0.73rem;color:{t["accent"]};margin-top:0.35rem;line-height:1.3">{html.escape(str(reason_txt))}</div>'

                st.html(
                    f'<div class="folio-bk" style="margin-top:0.55rem">'
                    f'<div style="font-size:0.86rem;font-weight:700;color:{t["text_primary"]};line-height:1.28;min-height:2.2rem">'
                    f"{title_esc}</div>"
                    f'<div style="font-size:0.76rem;color:{t["text_muted"]};margin-top:0.15rem">{author_esc}</div>'
                    f'<div style="font-size:0.75rem;color:{t["text_secondary"]};margin-top:0.28rem;font-variant-numeric:tabular-nums">{rating_html}</div>'
                    f"{bar_html}{reason_html}</div>"
                )
                if allow_dialog:
                    if st.button("Detail", key=f"{key_prefix}_{rank}_{row['ISBN']}", width="stretch"):
                        st.session_state.pop("folio_return_author", None)
                        show_book_dialog(str(row["ISBN"]))
