"""Seluruh pembuat grafik Plotly adaptif Light/Dark untuk dashboard Strata."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram
from scipy.spatial import ConvexHull

from shared.theme import get_tokens, style_plotly
from utils.dashboard_loader import cluster_name


def cluster_color(cid: int, tokens: dict | None = None) -> str:
    """Warna konsisten untuk setiap ID klaster pada mode aktif."""
    t = tokens or get_tokens()
    if int(cid) == -1:
        return t["text_muted"]
    return t["series"][int(cid) % len(t["series"])]


def weekly_sales_figure(weekly: pd.DataFrame, peak: int | None = None, trough: int | None = None) -> go.Figure:
    """Tren penjualan mingguan total beserta rata-rata bergerak 4 minggu."""
    t = get_tokens()
    ma4 = weekly["Total_Penjualan"].rolling(4, min_periods=1).mean()
    fig = go.Figure()
    if peak is not None and trough is not None and trough > peak:
        fig.add_vrect(x0=peak, x1=trough, fillcolor=t["accent_soft"], opacity=0.7, line_width=0)
    fig.add_scatter(
        x=weekly["Minggu"], y=weekly["Total_Penjualan"], mode="lines",
        name="Total mingguan", line=dict(color=t["primary"], width=2.4),
        fill="tozeroy", fillcolor=t["primary_soft"],
        hovertemplate="W%{x}<br><b>%{y:,.0f}</b> unit<extra></extra>",
    )
    fig.add_scatter(
        x=weekly["Minggu"], y=ma4, mode="lines", name="Rata-rata bergerak 4 minggu",
        line=dict(color=t["accent"], width=2.2, dash="dash"),
        hovertemplate="W%{x} (MA4)<br><b>%{y:,.0f}</b> unit<extra></extra>",
    )
    return style_plotly(fig, height=320, show_legend=True, x_title="Minggu (W0–W51)", y_title="Total unit terjual", unified_hover=True)


def pareto_figure(stats: pd.DataFrame) -> go.Figure:
    """Kurva Pareto konsentrasi volume penjualan produk."""
    t = get_tokens()
    vals = np.sort(stats["Total volume"].to_numpy(dtype=float))[::-1]
    cum = 100.0 * np.cumsum(vals) / max(vals.sum(), 1e-9)
    pct_prod = 100.0 * np.arange(1, len(vals) + 1) / len(vals)
    fig = go.Figure()
    fig.add_scatter(
        x=pct_prod, y=cum, mode="lines", name="Kumulatif volume",
        line=dict(color=t["primary"], width=2.8), fill="tozeroy", fillcolor=t["primary_soft"],
        hovertemplate="%{x:.1f}% produk teratas<br><b>%{y:.1f}%</b> volume<extra></extra>",
    )
    fig.add_vline(x=20, line_dash="dot", line_color=t["accent"])
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(ticksuffix="%", range=[0, 103])
    return style_plotly(fig, height=320, x_title="Persentase produk terurut (%)", y_title="Kumulatif volume (%)")


def centroid_overlay_figure(centers: np.ndarray, cluster_ids: np.ndarray, y_title: str, height: int = 330) -> go.Figure:
    """Overlay kurva pola mingguan tiap centroid/klaster."""
    t = get_tokens()
    weeks = list(range(centers.shape[1]))
    fig = go.Figure()
    for pos, cid in enumerate(cluster_ids):
        col = cluster_color(int(cid), t)
        fig.add_scatter(
            x=weeks, y=centers[pos], mode="lines", name=cluster_name(int(cid)),
            line=dict(color=col, width=2.8),
            hovertemplate=f"{cluster_name(int(cid))} · W%{{x}}<br><b>%{{y:.2f}}</b><extra></extra>",
        )
    return style_plotly(fig, height=height, show_legend=True, x_title="Minggu", y_title=y_title, unified_hover=True)


def mean_cv_figure(W: np.ndarray, codes: np.ndarray, labels: np.ndarray) -> go.Figure:
    """Sebaran rata-rata penjualan mingguan terhadap koefisien variasi (CV) tiap produk."""
    t = get_tokens()
    mean = W.mean(axis=1)
    cv = np.where(mean > 0, W.std(axis=1) / np.where(mean > 0, mean, 1.0), 0.0)
    fig = go.Figure()
    for cid in sorted(set(labels.tolist())):
        mask = labels == cid
        fig.add_scatter(
            x=mean[mask], y=cv[mask], mode="markers", name=cluster_name(int(cid)),
            marker=dict(size=7, color=cluster_color(int(cid), t), opacity=0.78),
            text=codes[mask],
            hovertemplate="<b>%{text}</b><br>Rata-rata: %{x:.2f}/mg · CV: %{y:.2f}<extra></extra>",
        )
    return style_plotly(fig, height=330, show_legend=True, x_title="Rata-rata unit / minggu", y_title="Koefisien variasi (CV)")


def product_series_figure(y: np.ndarray, product_name: str, color: str, compare: tuple[str, np.ndarray] | None = None, y_title: str = "Unit terjual") -> go.Figure:
    """Grafik deret waktu 52 minggu satu produk (opsional pembanding)."""
    t = get_tokens()
    weeks = list(range(len(y)))
    fig = go.Figure()
    fig.add_scatter(
        x=weeks, y=y, mode="lines+markers", name=product_name,
        line=dict(color=color, width=2.5), marker=dict(size=4.5),
        hovertemplate=f"{product_name} · W%{{x}}: <b>%{{y:.2f}}</b><extra></extra>",
    )
    if compare is not None:
        fig.add_scatter(
            x=weeks, y=compare[1], mode="lines", name=compare[0],
            line=dict(color=t["accent"], width=2.1, dash="dot"),
            hovertemplate=f"{compare[0]} · W%{{x}}: <b>%{{y:.2f}}</b><extra></extra>",
        )
    return style_plotly(fig, height=310, show_legend=compare is not None, x_title="Minggu", y_title=y_title, unified_hover=True)


def similarity_heatmap(matrix_df: pd.DataFrame, title_metric: str = "ARI", height: int = 290) -> go.Figure:
    """Peta panas kesamaan partisi antar representasi atau jarak antar centroid."""
    t = get_tokens()
    z = matrix_df.to_numpy(dtype=float)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(matrix_df.columns),
            y=list(matrix_df.index),
            colorscale=[[i / (len(t["seq"]) - 1), c] for i, c in enumerate(t["seq"])],
            text=[[f"{v:.2f}" for v in row] for row in z],
            texttemplate="%{text}",
            textfont=dict(size=12),
            hovertemplate="%{y} vs %{x}<br>" + title_metric + ": <b>%{z:.3f}</b><extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return style_plotly(fig, height=height)


def top_products_figure(stats: pd.DataFrame, labels_map: dict[str, int], top_n: int = 10) -> go.Figure:
    """Grafik 10 produk bervolume tertinggi diwarnai berdasarkan klaster aktif."""
    t = get_tokens()
    top = stats.nlargest(top_n, "Total volume")
    colors = [cluster_color(labels_map.get(p, 0), t) for p in top["Produk"]]
    fig = go.Figure(
        go.Bar(
            y=top["Produk"], x=top["Total volume"], orientation="h",
            marker=dict(color=colors, cornerradius=5),
            text=[f"{v:,.0f}" for v in top["Total volume"]], textposition="outside", cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Total: %{x:,.0f} unit<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return style_plotly(fig, height=330, x_title="Total unit terjual (52 minggu)")


def sales_heatmap_figure(W: np.ndarray, X_scale: np.ndarray, labels: np.ndarray, codes: np.ndarray, mode_heat: str) -> go.Figure:
    """Peta panas 811 produk × 52 minggu yang diurutkan per klaster dan total volume."""
    t = get_tokens()
    order = np.lexsort((-W.sum(axis=1), labels))
    mat = np.log1p(W[order]) if mode_heat == "log" else X_scale[order]
    fig = go.Figure(
        go.Heatmap(
            z=mat,
            x=[f"W{i}" for i in range(W.shape[1])],
            y=[f"{codes[idx]} ({cluster_name(int(labels[idx]))})" for idx in order],
            colorscale=[[i / (len(t["seq"]) - 1), c] for i, c in enumerate(t["seq"])],
            hovertemplate="Produk %{y}<br>%{x}: %{z:.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(showticklabels=False)
    return style_plotly(fig, height=390, x_title="Minggu", y_title="Produk terurut menurut klaster")


def activity_volume_scatter(stats: pd.DataFrame, labels: np.ndarray) -> go.Figure:
    """Sebaran persentase minggu aktif terhadap total volume penjualan (skala log)."""
    t = get_tokens()
    fig = go.Figure()
    for cid in sorted(set(labels.tolist())):
        mask = labels == cid
        sub = stats[mask]
        fig.add_scatter(
            x=sub["Minggu aktif (%)"], y=sub["Total volume"], mode="markers",
            name=cluster_name(int(cid)),
            marker=dict(size=7, color=cluster_color(int(cid), t), opacity=0.78),
            text=sub["Produk"],
            hovertemplate="<b>%{text}</b><br>Aktif: %{x:.1f}% · Volume: %{y:,.0f}<extra></extra>",
        )
    fig.update_yaxes(type="log")
    return style_plotly(fig, height=320, show_legend=True, x_title="Minggu aktif (%)", y_title="Total volume (log)")


def volume_hist_figure(stats: pd.DataFrame) -> go.Figure:
    """Histogram logaritmik distribusi total volume penjualan."""
    t = get_tokens()
    fig = go.Figure(
        go.Histogram(
            x=np.log10(np.maximum(stats["Total volume"].to_numpy(dtype=float), 1.0)),
            nbinsx=28,
            marker=dict(color=t["primary"], line=dict(color=t["bg_surface"], width=0.8)),
            hovertemplate="log10(volume): %{x:.2f}<br>Jumlah produk: %{y}<extra></extra>",
        )
    )
    return style_plotly(fig, height=320, x_title="log10(Total volume 52 minggu)", y_title="Jumlah produk")


def dtw_alignment_figure(a: np.ndarray, b: np.ndarray, path: np.ndarray, name_a: str, name_b: str, y_title: str) -> go.Figure:
    """Visualisasi penyejajaran minggu FastDTW antara dua produk."""
    t = get_tokens()
    weeks = np.arange(len(a))
    offset = max(float(np.ptp(a)), float(np.ptp(b)), 1.0) * 1.15
    a_shifted = a + offset
    fig = go.Figure()
    step = max(1, len(path) // 35)
    for i, j in path[::step]:
        fig.add_scatter(
            x=[i, j], y=[a_shifted[i], b[j]], mode="lines",
            line=dict(color=t["border_strong"], width=1.0), showlegend=False, hoverinfo="skip",
        )
    fig.add_scatter(x=weeks, y=a_shifted, mode="lines", name=f"{name_a} (digeser ke atas)", line=dict(color=t["primary"], width=2.5))
    fig.add_scatter(x=weeks, y=b, mode="lines", name=name_b, line=dict(color=t["accent"], width=2.5))
    return style_plotly(fig, height=350, show_legend=True, x_title="Minggu", y_title=y_title)


def dtw_cost_figure(cost: np.ndarray, path: np.ndarray, name_a: str, name_b: str) -> go.Figure:
    """Matriks biaya kumulatif DTW dengan jalur optimal FastDTW."""
    t = get_tokens()
    fig = go.Figure(
        go.Heatmap(
            z=np.sqrt(cost),
            colorscale=[[i / (len(t["seq"]) - 1), c] for i, c in enumerate(t["seq"])],
            showscale=False,
            hovertemplate=f"{name_a} W%{{y}} · {name_b} W%{{x}}<br>Biaya: %{{z:.2f}}<extra></extra>",
        )
    )
    fig.add_scatter(
        x=path[:, 1], y=path[:, 0], mode="lines", name="Jalur FastDTW",
        line=dict(color=t["accent"], width=2.8),
    )
    fig.add_scatter(
        x=[0, cost.shape[1] - 1], y=[0, cost.shape[0] - 1], mode="lines", name="Diagonal Euclidean",
        line=dict(color=t["danger"], width=1.4, dash="dot"),
    )
    return style_plotly(fig, height=350, show_legend=True, x_title=f"Minggu {name_b}", y_title=f"Minggu {name_a}")


def mds_cluster_figure(
    xy: np.ndarray,
    explained: np.ndarray,
    labels: np.ndarray,
    codes: np.ndarray,
    center_xy: np.ndarray,
    cluster_ids: np.ndarray,
    medoids: np.ndarray,
    boundary: str = "hull",
    spider: bool = False,
) -> go.Figure:
    """Peta proyeksi MDS 2D bergaya factoextra dengan batas hull dan penanda pusat klaster."""
    t = get_tokens()
    fig = go.Figure()
    id_to_pos = {int(c): pos for pos, c in enumerate(cluster_ids)}

    for cid in sorted(set(labels.tolist())):
        mask = labels == cid
        pts = xy[mask]
        col = cluster_color(int(cid), t)
        if cid != -1 and boundary == "hull" and len(pts) >= 3:
            try:
                hull = ConvexHull(pts)
                verts = np.append(hull.vertices, hull.vertices[0])
                fig.add_scatter(
                    x=pts[verts, 0], y=pts[verts, 1], mode="lines", fill="toself",
                    fillcolor=t["primary_soft"] if cid == 0 else t["accent_soft"],
                    line=dict(color=col, width=1.2, dash="dot"),
                    showlegend=False, hoverinfo="skip",
                )
            except Exception:
                pass
        if spider and cid in id_to_pos and len(center_xy) > id_to_pos[cid]:
            cx, cy = center_xy[id_to_pos[cid]]
            sx, sy = [], []
            for px, py in pts:
                sx.extend([cx, px, None])
                sy.extend([cy, py, None])
            fig.add_scatter(x=sx, y=sy, mode="lines", line=dict(color=col, width=0.6), opacity=0.35, showlegend=False, hoverinfo="skip")

        fig.add_scatter(
            x=pts[:, 0], y=pts[:, 1], mode="markers", name=cluster_name(int(cid)),
            marker=dict(size=7.5, color=col, opacity=0.82),
            text=codes[mask],
            hovertemplate="<b>%{text}</b> (" + cluster_name(int(cid)) + ")<br>Dim 1: %{x:.2f} · Dim 2: %{y:.2f}<extra></extra>",
        )

    if len(center_xy):
        fig.add_scatter(
            x=center_xy[:, 0], y=center_xy[:, 1], mode="markers+text", name="Centroid / Medoid",
            text=[cluster_name(int(c)) for c in cluster_ids], textposition="top center",
            marker=dict(symbol="diamond", size=13, color=t["text_primary"], line=dict(color=t["accent"], width=2)),
        )

    e1 = 100.0 * explained[0] if len(explained) > 0 else 0.0
    e2 = 100.0 * explained[1] if len(explained) > 1 else 0.0
    return style_plotly(fig, height=420, show_legend=True, x_title=f"MDS Dim 1 ({e1:.1f}%)", y_title=f"MDS Dim 2 ({e2:.1f}%)")


def silhouette_figure(sil: np.ndarray, labels: np.ndarray, codes: np.ndarray) -> go.Figure:
    """Plot Silhouette terurut per klaster (gaya fviz_silhouette)."""
    t = get_tokens()
    fig = go.Figure()
    y_cursor = 0
    for cid in sorted(set(labels.tolist()) - {-1}):
        mask = (labels == cid) & np.isfinite(sil)
        vals = np.sort(sil[mask])
        if len(vals) == 0:
            continue
        ys = np.arange(y_cursor, y_cursor + len(vals))
        fig.add_bar(
            x=vals, y=ys, orientation="h", name=cluster_name(int(cid)),
            marker=dict(color=cluster_color(int(cid), t)),
            hovertemplate=f"{cluster_name(int(cid))}<br>Silhouette: %{{x:.3f}}<extra></extra>",
        )
        y_cursor += len(vals) + 12
    mean_sil = float(np.nanmean(sil[labels != -1])) if np.isfinite(sil[labels != -1]).any() else 0.0
    fig.add_vline(x=mean_sil, line_dash="dash", line_color=t["accent"], annotation_text=f"Rata-rata {mean_sil:.3f}")
    fig.update_yaxes(showticklabels=False)
    return style_plotly(fig, height=340, show_legend=True, x_title="Nilai Silhouette", y_title="Produk per klaster")


def distance_to_center_figure(dist: np.ndarray, labels: np.ndarray) -> go.Figure:
    """Boxplot jarak anggota terhadap pusat masing-masing klaster."""
    t = get_tokens()
    fig = go.Figure()
    for cid in sorted(set(labels.tolist()) - {-1}):
        vals = dist[(labels == cid) & np.isfinite(dist)]
        fig.add_box(y=vals, name=cluster_name(int(cid)), marker_color=cluster_color(int(cid), t))
    return style_plotly(fig, height=340, y_title="Jarak ke pusat klaster")


def dendrogram_figure(Z: np.ndarray, k: int) -> go.Figure:
    """Dendrogram pemotongan klaster hierarkis."""
    t = get_tokens()
    ddata = dendrogram(Z, no_plot=True, truncate_mode="lastp", p=30)
    fig = go.Figure()
    for xs, ys in zip(ddata["icoord"], ddata["dcoord"]):
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=t["primary"], width=1.6), showlegend=False, hoverinfo="skip")
    cut_height = float(Z[-(k - 1), 2]) if k > 1 and len(Z) >= k else float(Z[-1, 2])
    fig.add_hline(y=cut_height, line_dash="dash", line_color=t["danger"], annotation_text=f"Potong K={k}")
    fig.update_xaxes(showticklabels=False)
    return style_plotly(fig, height=320, x_title="Cabang klaster (diringkas 30 daun)", y_title="Jarak penggabungan")


def knn_distance_figure(kdist: np.ndarray, eps: float | None, min_samples: int) -> go.Figure:
    """Kurva kNN-distance terurut untuk penentuan ambang eps DBSCAN."""
    t = get_tokens()
    fig = go.Figure(
        go.Scatter(x=np.arange(len(kdist)), y=kdist, mode="lines", line=dict(color=t["primary"], width=2.4), name=f"Jarak tetangga ke-{min_samples}")
    )
    if eps is not None and np.isfinite(eps):
        fig.add_hline(y=eps, line_dash="dash", line_color=t["accent"], annotation_text=f"eps = {eps:.2f}")
    return style_plotly(fig, height=310, x_title="Urutan produk", y_title=f"Jarak tetangga ke-{min_samples}")


def nbclust_figure(rows: list[dict], active_k: int) -> go.Figure:
    """Kurva perbandingan Within-distance (elbow) dan Silhouette untuk K = 2..6."""
    t = get_tokens()
    df = pd.DataFrame(rows).sort_values("k")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(
        x=df["k"], y=df["Silhouette"], mode="lines+markers", name="Silhouette (↑)",
        line=dict(color=t["primary"], width=2.8), marker=dict(size=8), secondary_y=False,
    )
    fig.add_scatter(
        x=df["k"], y=df["Within"], mode="lines+markers", name="Total jarak ke pusat (↓)",
        line=dict(color=t["accent"], width=2.2, dash="dash"), marker=dict(size=7), secondary_y=True,
    )
    fig.add_vline(x=active_k, line_dash="dot", line_color=t["teal"])
    fig.update_yaxes(title_text="Silhouette", secondary_y=False)
    fig.update_yaxes(title_text="Total jarak dalam klaster", secondary_y=True)
    return style_plotly(fig, height=310, show_legend=True, x_title="Jumlah klaster (K)")
