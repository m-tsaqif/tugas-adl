"""Pembuat grafik Plotly adaptif Light/Dark untuk dashboard Avesonic."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from shared.theme import get_tokens, style_plotly
from utils.audio_engine import compute_spectrogram, species_id_name


def indonesia_recording_map(meta: pd.DataFrame, species_filter: str | None = None) -> go.Figure:
    """Peta interaktif titik perekaman Xeno-Canto di Indonesia adaptif Light/Dark."""
    t = get_tokens()
    df = meta.dropna(subset=["lat", "lon"])
    if species_filter:
        df = df[df["label"] == species_filter]
    grouped = (
        df.groupby(["lat", "lon"], as_index=False)
        .agg(
            klip=("label", "size"),
            lokasi=("lokasi", "first"),
            spesies=("label", lambda s: ", ".join(sorted({species_id_name(x) for x in s}))),
        )
    )
    fig = go.Figure(
        go.Scattermap(
            lat=grouped["lat"],
            lon=grouped["lon"],
            mode="markers",
            marker=dict(size=(6 + 3.1 * np.sqrt(grouped["klip"])).clip(upper=32), color=t["primary"], opacity=0.72),
            customdata=grouped[["lokasi", "klip", "spesies"]].to_numpy(),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} klip<br>%{customdata[2]}<extra></extra>",
        )
    )
    fig.update_layout(
        map=dict(style=t["map_style"], center=dict(lat=-2.3, lon=119.5), zoom=3.6),
        height=430,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor=t["hover_bg"], bordercolor=t["border_strong"], font=dict(color=t["text_primary"])),
    )
    return fig


def spectrogram_figure(x: np.ndarray, windows: list[dict] | None = None) -> go.Figure:
    """Grafik spektrogram log-dB adaptif Light/Dark dengan sorotan jendela aktif."""
    t = get_tokens()
    db, times, freqs = compute_spectrogram(x)
    fig = go.Figure(
        go.Heatmap(
            z=db,
            x=times,
            y=freqs,
            colorscale=[[i / (len(t["seq"]) - 1), c] for i, c in enumerate(t["seq"])],
            showscale=False,
            hovertemplate="Detik %{x:.2f} · %{y:.1f} kHz<extra></extra>",
        )
    )
    for w in windows or []:
        if w.get("dipakai"):
            x_end = min(w["mulai"] + 3.0, float(times[-1]) if len(times) else 3.0)
            fig.add_vrect(x0=w["mulai"], x1=x_end, line=dict(color=t["accent"], width=1.8), fillcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return style_plotly(fig, height=240, x_title="Waktu (detik)", y_title="Frekuensi (kHz)")


def confusion_matrix_figure(cm: np.ndarray, labels: list[str]) -> go.Figure:
    """Peta panas matriks kebingungan 10×10 ternormalisasi per baris."""
    t = get_tokens()
    names = [species_id_name(l) for l in labels]
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig = go.Figure(
        go.Heatmap(
            z=norm,
            x=names,
            y=names,
            colorscale=[[i / (len(t["seq"]) - 1), c] for i, c in enumerate(t["seq"])],
            text=[[str(int(v)) if v else "" for v in row] for row in cm],
            texttemplate="%{text}",
            textfont=dict(size=11),
            customdata=cm,
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>%{customdata} klip (%{z:.0%})<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-35)
    return style_plotly(fig, height=430, x_title="Prediksi model", y_title="Spesies aktual")


def region_species_matrix(region_dict: dict, ordered_labels: list[str]) -> go.Figure:
    """Peta panas distribusi jumlah rekaman tiap spesies menurut wilayah Indonesia."""
    t = get_tokens()
    regions = [w for w in next(iter(region_dict.values())) if w != "tidak diketahui"]
    names = [species_id_name(l) for l in ordered_labels]
    z = np.array([[region_dict[l][w] for w in regions] for l in ordered_labels], dtype=float)
    norm = z / np.maximum(1.0, z.sum(axis=1, keepdims=True))
    fig = go.Figure(
        go.Heatmap(
            z=norm,
            x=regions,
            y=names,
            colorscale=[[i / (len(t["seq"]) - 1), c] for i, c in enumerate(t["seq"])],
            text=[[str(int(v)) if v else "" for v in row] for row in z],
            texttemplate="%{text}",
            customdata=z,
            hovertemplate="%{y} di %{x}<br>%{customdata:.0f} rekaman (%{z:.0%})<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return style_plotly(fig, height=380, x_title="Wilayah", y_title="Spesies")


def confidence_diff_figure(diffs: list[dict], short_names: dict[str, str]) -> go.Figure:
    """Plot selisih Macro-F1 beserta interval kepercayaan 95% antar peringkat berurutan."""
    t = get_tokens()
    labels = [f"{short_names[d['a'].split('_')[0]]} vs {short_names[d['b'].split('_')[0]]}" for d in diffs]
    vals = [d["selisih"] for d in diffs]
    err_plus = [d["hi"] - d["selisih"] for d in diffs]
    err_minus = [d["selisih"] - d["lo"] for d in diffs]
    colors = [t["primary"] if d["lo"] > 0 else t["accent"] for d in diffs]

    fig = go.Figure(
        go.Scatter(
            x=vals,
            y=labels,
            mode="markers",
            marker=dict(size=10, color=colors),
            error_x=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus, color=t["text_muted"], thickness=2),
            hovertemplate="%{y}<br>Selisih: %{x:+.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color=t["danger"])
    fig.update_yaxes(autorange="reversed")
    return style_plotly(fig, height=320, x_title="Selisih Macro-F1 (rentang kepercayaan 95%)")


def dtw_alignment_heatmap(D: np.ndarray, path: list[tuple[int, int]]) -> go.Figure:
    """Peta panas jarak frame MFCC beserta jalur pelengkungan DTW vs diagonal Euclidean."""
    t = get_tokens()
    times = np.arange(D.shape[0]) * 0.02
    fig = go.Figure(
        go.Heatmap(
            z=D.T,
            x=times,
            y=times,
            colorscale=[[i / (len(t["seq"]) - 1), c] for i, c in enumerate(t["seq"][::-1])],
            showscale=False,
            hovertemplate="Klip A %{x:.2f} dtk · Klip B %{y:.2f} dtk<br>Jarak MFCC: %{z:.1f}<extra></extra>",
        )
    )
    fig.add_scatter(
        x=[0, float(times[-1])], y=[0, float(times[-1])], mode="lines",
        name="Tanpa tarik-ulur (Euclidean)", line=dict(color=t["danger"], width=1.6, dash="dot"),
    )
    fig.add_scatter(
        x=[i * 0.02 for i, _ in path], y=[j * 0.02 for _, j in path], mode="lines",
        name="Jalur DTW optimal", line=dict(color=t["accent"], width=2.8),
    )
    fig.update_xaxes(showgrid=False, constrain="domain")
    fig.update_yaxes(showgrid=False, scaleanchor="x")
    return style_plotly(fig, height=400, show_legend=True, x_title="Waktu klip A (detik)", y_title="Waktu klip B (detik)")
