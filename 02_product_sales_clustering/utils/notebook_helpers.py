"""Helper EDA, evaluasi, dan ekspor grafik ke folder output/ untuk notebook Strata."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from utils import clustering_engine as ce, model_store as ms


def summarize_representations(W: np.ndarray, radius: int = 2) -> pd.DataFrame:
    """Bandingkan statistik tiga representasi dan contoh jarak FastDTW vs Euclidean (P1 vs P2)."""
    rows = []
    for rep in ("original", "minmax", "zscore"):
        X = ce.represent(W, rep)
        eu = float(np.sqrt(((X[0] - X[1]) ** 2).sum()))
        fdtw, path, _ = ce.fastdtw_pair(X[0], X[1], radius=radius)
        rows.append({
            "Representasi": ce.REPRESENTATIONS[rep],
            "Min": round(float(X.min()), 3),
            "Mean": round(float(X.mean()), 3),
            "Max": round(float(X.max()), 3),
            "Euclidean_P1_P2": round(eu, 3),
            "FastDTW_P1_P2": round(fdtw, 3),
            "Langkah_Bergeser": int((path[:, 0] != path[:, 1]).sum()),
        })
    return pd.DataFrame(rows)


def compute_representation_ari(results: dict) -> pd.DataFrame:
    """Hitung matriks Adjusted Rand Index (ARI) antar model terbaik tiap representasi."""
    keys = {rep: k for rep, k in results["best"].items() if k}
    names = [ce.REPRESENTATIONS[r] for r in keys]
    matrix = [
        [adjusted_rand_score(results["runs"][keys[a]]["labels"], results["runs"][keys[b]]["labels"]) for b in keys]
        for a in keys
    ]
    return pd.DataFrame(matrix, index=names, columns=names)


def save_strata_notebook_outputs(
    weekly: pd.DataFrame,
    product_stats: pd.DataFrame,
    results: dict,
    W: np.ndarray,
    codes: np.ndarray,
    output_dir: Path,
    show: bool = True,
) -> list[Path]:
    """Simpan dan tampilkan seluruh visualisasi dashboard Strata (EDA, FastDTW, Diagnostik Klaster, & Profil Bisnis)."""
    from scipy.cluster.hierarchy import dendrogram

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    plt.rcParams.update({"axes.edgecolor": "#B8C4BC", "axes.grid": True, "grid.alpha": 0.25})
    palette = ["#1F6347", "#A47A22", "#1F6E6D", "#4F7552", "#8C4A43"]

    metrics_df = ms.metrics_table(results)
    p_metrics = output_dir / "metrik_semua_model.csv"
    metrics_df.to_csv(p_metrics, index=False)
    saved.append(p_metrics)

    ari_df = compute_representation_ari(results)
    p_ari = output_dir / "strata_representation_ari.csv"
    ari_df.to_csv(p_ari)
    saved.append(p_ari)

    best_key = results["best"].get("original") or next(iter(results["best"].values()))
    rep_best = best_key.split("|")[0]
    space_best = results["spaces"][rep_best]
    res_obj = ms.run_to_result(results["runs"][best_key], space_best)
    prof_df = pd.DataFrame(ce.cluster_profile_rows(res_obj, W, codes))
    p_prof = output_dir / "strata_best_cluster_profiles.csv"
    prof_df.to_csv(p_prof, index=False)
    saved.append(p_prof)

    # 1. EDA: Tren mingguan (sorotan penurunan W24-W26) + Pareto
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.2), dpi=140)
    totals = weekly["Total_Penjualan"].to_numpy()
    peak_w = int(np.argmax(totals))
    trough_w = peak_w + int(np.argmin(totals[peak_w:]))
    ax1.axvspan(peak_w, trough_w, color="#F6EDD8", alpha=0.85, label=f"Penurunan W{peak_w}→W{trough_w}")
    ax1.plot(weekly["Minggu"], totals, color="#1F6347", linewidth=2.2, label="Total Mingguan")
    ax1.plot(weekly["Minggu"], weekly["Total_Penjualan"].rolling(4).mean(), color="#A47A22", linewidth=2.0, linestyle="--", label="MA-4 Minggu")
    ax1.set_title("Tren Penjualan Total 811 Produk (W0–W51)", fontweight="bold")
    ax1.set_xlabel("Minggu")
    ax1.set_ylabel("Unit Terjual")
    ax1.legend(frameon=False, fontsize=8.5)

    sorted_vol = np.sort(product_stats["Total volume"].to_numpy(dtype=float))[::-1]
    cum_pct = 100.0 * np.cumsum(sorted_vol) / sorted_vol.sum()
    prod_pct = 100.0 * np.arange(1, len(sorted_vol) + 1) / len(sorted_vol)
    ax2.plot(prod_pct, cum_pct, color="#1F6347", linewidth=2.4)
    ax2.axvline(20, color="#A47A22", linestyle="--", label="20% Produk Teratas")
    ax2.fill_between(prod_pct, cum_pct, alpha=0.14, color="#1F6347")
    ax2.set_title("Kurva Pareto Konsentrasi Volume Penjualan", fontweight="bold")
    ax2.set_xlabel("Produk Terurut (%)")
    ax2.set_ylabel("Kumulatif Volume (%)")
    ax2.legend(frameon=False)
    fig.tight_layout()
    p1 = output_dir / "strata_eda_trend_pareto.png"
    fig.savefig(p1)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p1)

    # 2. EDA Produk: Top 15 Produk, Heatmap 40 Produk × 52 Minggu, Aktivitas vs Volume, Distribusi Volume
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=140)
    ax1, ax2, ax3, ax4 = axes.ravel()
    top15 = product_stats.sort_values("Total volume", ascending=False).head(15).iloc[::-1]
    ax1.barh(top15["Produk"], top15["Total volume"], color="#1F6347")
    ax1.set_title("Top 15 Produk Berdasarkan Total Volume Tahunan", fontweight="bold")
    ax1.set_xlabel("Total Unit Terjual")

    top40_idx = np.argsort(-W.sum(axis=1))[:40]
    im = ax2.imshow(W[top40_idx], aspect="auto", cmap="Greens")
    ax2.set_title("Heatmap Penjualan 52 Minggu (40 Produk Teratas)", fontweight="bold")
    ax2.set_xlabel("Minggu (W0–W51)")
    ax2.set_ylabel("Peringkat Produk (1–40)")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03, label="Unit")

    for i_c, cid in enumerate(res_obj.cluster_ids):
        m_c = res_obj.labels == cid
        ax3.scatter(
            product_stats.loc[m_c, "Minggu aktif (%)"],
            product_stats.loc[m_c, "Total volume"],
            s=18, alpha=0.72, color=palette[i_c % len(palette)], label=f"Cluster {int(cid)}",
        )
    ax3.set_title("Aktivitas Mingguan (%) vs Total Volume Tahunan", fontweight="bold")
    ax3.set_xlabel("Minggu Aktif (%)")
    ax3.set_ylabel("Total Volume Tahunan")
    ax3.legend(frameon=False, fontsize=8.5)

    ax4.hist(product_stats["Total volume"], bins=30, color="#A47A22", edgecolor="white")
    ax4.set_title("Distribusi Volume Tahunan 811 Produk", fontweight="bold")
    ax4.set_xlabel("Total Volume Tahunan (Unit)")
    ax4.set_ylabel("Jumlah Produk")
    fig.tight_layout()
    p2 = output_dir / "strata_eda_products_heatmap.png"
    fig.savefig(p2)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p2)

    # 3. Analisis Jarak FastDTW: Penyelarasan Pasangan P1 vs P2 & Matriks Biaya DTW Optimal
    X_orig = ce.represent(W, "original")
    dist_dtw, path_dtw, cost_mat = ce.dtw_pair(X_orig[0], X_orig[1], window=6)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=140)
    wks = np.arange(W.shape[1])
    shift = float(X_orig[1].max() - X_orig[0].min()) * 1.15
    a_sh = X_orig[0] + shift
    for pi, pj in path_dtw[::2]:
        ax1.plot([pi, pj], [a_sh[pi], X_orig[1, pj]], color="#BCC8BC", linewidth=0.7, alpha=0.75)
    ax1.plot(wks, a_sh, color="#1F6347", linewidth=2.2, label=f"{codes[0]} (digeser)")
    ax1.plot(wks, X_orig[1], color="#A47A22", linewidth=2.2, label=f"{codes[1]}")
    ax1.set_title(f"Penyelarasan FastDTW ({codes[0]} vs {codes[1]} · Jarak = {dist_dtw:.1f})", fontweight="bold")
    ax1.set_xlabel("Minggu")
    ax1.set_ylabel("Skala Penjualan (Digeser)")
    ax1.legend(frameon=False)

    finite_cost = np.where(np.isfinite(cost_mat), cost_mat, np.nan)
    im_c = ax2.imshow(np.log1p(np.nan_to_num(finite_cost, nan=np.nanmax(finite_cost))), origin="lower", cmap="YlGn", aspect="auto")
    ax2.plot(path_dtw[:, 1], path_dtw[:, 0], color="#A47A22", linewidth=2.4, label="Jalur DTW optimal")
    ax2.plot([0, 51], [0, 51], color="#A82D24", linestyle="--", linewidth=1.3, label="Diagonal Euclidean")
    ax2.set_title("Matriks Biaya Kumulatif & Jalur Warping Optimal", fontweight="bold")
    ax2.set_xlabel(f"Minggu ({codes[1]})")
    ax2.set_ylabel(f"Minggu ({codes[0]})")
    ax2.legend(frameon=False, fontsize=8.5)
    fig.colorbar(im_c, ax=ax2, fraction=0.046, pad=0.03, label="log(1 + biaya)")
    fig.tight_layout()
    p3 = output_dir / "strata_distance_fastdtw_analysis.png"
    fig.savefig(p3)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p3)

    # 4. Evaluasi Model: Silhouette per Representasi, Heatmap ARI Lintas-Representasi, Pemilihan K (K-Means)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=140)
    b_rows = [
        (ce.REPRESENTATIONS[r].split(" (")[0], results["runs"][k]["metrics"]["Silhouette"])
        for r, k in results["best"].items()
        if k
    ]
    axes[0].bar([r[0] for r in b_rows], [r[1] for r in b_rows], color=["#1F6347", "#A47A22", "#1F6E6D"][:len(b_rows)])
    axes[0].set_title("Silhouette Terbaik per Representasi", fontweight="bold")
    axes[0].set_ylabel("Silhouette Score (↑)")

    im_a = axes[1].imshow(ari_df.to_numpy(dtype=float), cmap="Greens", vmin=0, vmax=1)
    short_r = ["Asli", "Min-Max", "Z-Score"]
    axes[1].set_xticks(range(len(short_r)))
    axes[1].set_yticks(range(len(short_r)))
    axes[1].set_xticklabels(short_r)
    axes[1].set_yticklabels(short_r)
    for i in range(len(short_r)):
        for j in range(len(short_r)):
            v = float(ari_df.iloc[i, j])
            axes[1].text(j, i, f"{v:.3f}", ha="center", va="center", color="white" if v > 0.55 else "#0F241B", fontweight="bold", fontsize=9)
    axes[1].set_title("Kesepakatan Antar-Representasi (ARI)", fontweight="bold")

    km_orig = metrics_df[(metrics_df["Representasi"] == ce.REPRESENTATIONS["original"]) & (metrics_df["Algoritma"].str.startswith("K-Means"))].sort_values("K")
    axes[2].plot(km_orig["K"], km_orig["Silhouette"], marker="o", color="#1F6347", linewidth=2.3, label="Silhouette (↑)")
    ax2_twin = axes[2].twinx()
    ax2_twin.plot(km_orig["K"], km_orig["DBI_MDS"], marker="s", color="#A47A22", linestyle="--", linewidth=2.0, label="DBI_MDS (↓)")
    axes[2].set_title("Pemilihan K Optimal (K-Means · Data Asli)", fontweight="bold")
    axes[2].set_xlabel("Jumlah Klaster (K)")
    axes[2].set_ylabel("Silhouette", color="#1F6347")
    ax2_twin.set_ylabel("DBI_MDS", color="#A47A22")
    fig.tight_layout()
    p4 = output_dir / "strata_eval_representations_kselect.png"
    fig.savefig(p4)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p4)

    # 5. Diagnostik Klaster Lengkap: Peta MDS 2D, Profil Silhouette, Boxplot Jarak ke Pusat, Dendrogram + K-Distance
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=140)
    ax1, ax2, ax3, ax4 = axes.ravel()
    xy = np.asarray(space_best["xy"], dtype=float)
    exp_v = space_best["explained"]
    for i_c, cid in enumerate(res_obj.cluster_ids):
        m_c = res_obj.labels == cid
        ax1.scatter(xy[m_c, 0], xy[m_c, 1], s=18, alpha=0.78, color=palette[i_c % len(palette)], label=f"Cluster {int(cid)} (n={m_c.sum()})")
    if len(res_obj.center_xy):
        ax1.scatter(res_obj.center_xy[:, 0], res_obj.center_xy[:, 1], marker="D", s=85, color="#0F241B", edgecolors="#F2DA9B", linewidth=1.5, zorder=5, label="Pusat")
    ax1.set_title(f"Peta MDS 2D ({ms.key_label(best_key).split(' · ')[0]})", fontweight="bold")
    ax1.set_xlabel(f"MDS 1 ({exp_v[0]*100:.1f}%)")
    ax1.set_ylabel(f"MDS 2 ({exp_v[1]*100:.1f}%)")
    ax1.legend(frameon=False, fontsize=8)

    y_cur = 0
    for i_c, cid in enumerate(res_obj.cluster_ids):
        s_vals = np.sort(res_obj.silhouette[res_obj.labels == cid])
        ax2.barh(np.arange(y_cur, y_cur + len(s_vals)), s_vals, height=1.0, color=palette[i_c % len(palette)], edgecolor="none")
        y_cur += len(s_vals) + 18
    mean_s = float(res_obj.metrics["Silhouette"])
    ax2.axvline(mean_s, color="#A82D24", linestyle="--", linewidth=1.6, label=f"Rata-rata {mean_s:.3f}")
    ax2.set_title("Profil Silhouette per Produk", fontweight="bold")
    ax2.set_xlabel("Koefisien Silhouette")
    ax2.set_ylabel("Produk Terurut")
    ax2.legend(frameon=False)

    box_data = [res_obj.dist_to_center[res_obj.labels == cid] for cid in res_obj.cluster_ids]
    ax3.boxplot(box_data, tick_labels=[f"Cluster {int(c)}" for c in res_obj.cluster_ids], patch_artist=True,
                boxprops=dict(facecolor="#E4F2EA", color="#1F6347"), medianprops=dict(color="#A47A22", linewidth=2))
    ax3.set_title("Distribusi Jarak Produk ke Pusat Klaster", fontweight="bold")
    ax3.set_ylabel("Jarak FastDTW ke Pusat")

    Z = np.asarray(space_best["linkage"]["complete"]["Z"], dtype=float)
    dendrogram(Z, truncate_mode="lastp", p=24, ax=ax4, color_threshold=0, above_threshold_color="#1F6347", no_labels=True)
    ax4.set_title("Dendrogram Hierarchical Agglomerative (Complete)", fontweight="bold")
    ax4.set_xlabel("Gugus Produk (Terpotong 24 Daun)")
    ax4.set_ylabel("Jarak Penggabungan")
    fig.tight_layout()
    p5 = output_dir / "strata_clustering_diagnostics.png"
    fig.savefig(p5)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p5)

    # 6. Profil Bisnis: Kurva Rata-rata Klaster (52 Minggu), K-Distance DBSCAN, & Peta Rata-rata vs CV
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1), dpi=140)
    for idx_c, cid in enumerate(res_obj.cluster_ids):
        mean_curve = W[res_obj.labels == cid].mean(axis=0)
        axes[0].plot(np.arange(W.shape[1]), mean_curve, linewidth=2.2, color=palette[idx_c % len(palette)], label=f"Cluster {int(cid)} (n={(res_obj.labels == cid).sum()})")
    axes[0].set_title("Overlay Pola Rata-rata Klaster (52 Minggu)", fontweight="bold")
    axes[0].set_xlabel("Minggu")
    axes[0].set_ylabel("Rata-rata Unit / Minggu")
    axes[0].legend(frameon=False, fontsize=8.5)

    p_mean = W.mean(axis=1)
    p_cv = np.where(p_mean > 0, W.std(axis=1) / np.where(p_mean > 0, p_mean, 1.0), 0.0)
    for idx_c, cid in enumerate(res_obj.cluster_ids):
        m_c = res_obj.labels == cid
        axes[1].scatter(p_mean[m_c], p_cv[m_c], s=18, alpha=0.72, color=palette[idx_c % len(palette)], label=f"Cluster {int(cid)}")
    axes[1].set_title("Peta Rata-rata Mingguan vs Variasi (CV)", fontweight="bold")
    axes[1].set_xlabel("Rata-rata Unit / Minggu")
    axes[1].set_ylabel("Koefisien Variasi (CV)")
    axes[1].legend(frameon=False, fontsize=8.5)

    kdist = np.asarray(space_best["kdist"], dtype=float)
    axes[2].plot(np.arange(len(kdist)), kdist, color="#1F6347", linewidth=2.2)
    axes[2].axhline(float(np.percentile(kdist, 85)), color="#A47A22", linestyle="--", label=f"P85 = {np.percentile(kdist, 85):.1f}")
    axes[2].set_title("Kurva K-Distance DBSCAN (min_samples=7)", fontweight="bold")
    axes[2].set_xlabel("Produk Terurut")
    axes[2].set_ylabel("Jarak Tetangga ke-7")
    axes[2].legend(frameon=False)
    fig.tight_layout()
    p6 = output_dir / "strata_business_profiles_kdist.png"
    fig.savefig(p6)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p6)

    return saved
