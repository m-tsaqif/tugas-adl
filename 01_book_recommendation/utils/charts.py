"""Pembuat grafik Plotly adaptif Light/Dark untuk dashboard Folio."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from shared.theme import fmt_short, get_tokens, style_plotly


def bar_chart(
    x: list,
    y: list,
    highlight=None,
    height: int = 310,
    x_title: str | None = None,
    y_title: str | None = None,
    fmt_fn=fmt_short,
) -> go.Figure:
    """Grafik batang vertikal dengan sorotan satu kategori kunci."""
    t = get_tokens()
    colors = [t["accent"] if xi == highlight else t["primary"] for xi in x]
    fig = go.Figure(
        go.Bar(
            x=x,
            y=y,
            marker=dict(color=colors, cornerradius=6),
            text=[fmt_fn(v) for v in y],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br><b>%{y:,.0f}</b><extra></extra>",
        )
    )
    return style_plotly(fig, height=height, x_title=x_title, y_title=y_title)


def hbar_chart(
    labels: list[str],
    values: list[float],
    height: int | None = None,
    fmt_fn=fmt_short,
    x_title: str | None = None,
) -> go.Figure:
    """Grafik batang horizontal terurut dari atas ke bawah."""
    t = get_tokens()
    fig = go.Figure(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker=dict(color=t["primary"], cornerradius=5),
            text=[fmt_fn(v) for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br><b>%{x:,.2f}</b><extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return style_plotly(fig, height=height or max(280, 32 * len(labels)), x_title=x_title)


def donut_chart(labels: list[str], values: list[float], center_text: str, height: int = 290) -> go.Figure:
    """Grafik donat dengan label persentase di tengah."""
    t = get_tokens()
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.64,
            marker=dict(colors=t["series"][:len(labels)], line=dict(color=t["bg_surface"], width=2)),
            textinfo="percent",
            textfont=dict(size=12, color=t["text_primary"]),
            hovertemplate="%{label}<br><b>%{value:,.0f}</b> (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(
        text=center_text,
        showarrow=False,
        font=dict(size=15, color=t["text_primary"], family="Plus Jakarta Sans"),
    )
    return style_plotly(fig, height=height, show_legend=True)


def lorenz_figure(lorenz_points: list[list[float]], height: int = 310) -> go.Figure:
    """Kurva Lorenz konsentrasi aktivitas interaksi pembaca."""
    t = get_tokens()
    lz = np.array(lorenz_points) if lorenz_points else np.zeros((0, 2))
    fig = go.Figure()
    fig.add_scatter(
        x=[0, 100], y=[0, 100], mode="lines", name="Merata sempurna",
        line=dict(color=t["text_muted"], dash="dash", width=1.8),
    )
    if len(lz):
        fig.add_scatter(
            x=lz[:, 0], y=lz[:, 1], mode="lines", name="Aktivitas aktual",
            fill="tozeroy", fillcolor=t["primary_soft"],
            line=dict(color=t["primary"], width=2.8),
            hovertemplate="%{x:.1f}% profil teraktif<br>menyumbang <b>%{y:.1f}%</b> interaksi<extra></extra>",
        )
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(ticksuffix="%")
    return style_plotly(
        fig, height=height, show_legend=True,
        x_title="Profil pembaca paling aktif (%)", y_title="Kumulatif interaksi (%)",
    )


def cf_comparison_figure(cmp_df: pd.DataFrame, height: int = 320) -> go.Figure:
    """Perbandingan galat RMSE dan MAE antar model Collaborative Filtering."""
    t = get_tokens()
    fig = go.Figure()
    for metric, col in (("RMSE", t["primary"]), ("MAE", t["accent"])):
        fig.add_bar(
            x=cmp_df["Model"], y=cmp_df[metric], name=metric,
            marker=dict(color=col, cornerradius=6),
            text=[f"{v:.3f}" for v in cmp_df[metric]],
            textposition="outside", cliponaxis=False,
        )
    fig.update_layout(barmode="group")
    return style_plotly(fig, height=height, show_legend=True, y_title="Galat prediksi rating (1–10)")


def alpha_curve_figure(alpha_df: pd.DataFrame, metric: str, height: int = 320) -> go.Figure:
    """Kurva performa hybrid terhadap bobot alpha (0 = murni CBF, 1 = murni CF)."""
    t = get_tokens()
    df = alpha_df.sort_values("alpha")
    best_idx = df[metric].idxmax()
    fig = go.Figure()
    fig.add_scatter(
        x=df["alpha"], y=df[metric], mode="lines+markers", name=metric,
        line=dict(color=t["primary"], width=2.8),
        marker=dict(size=8, color=t["primary"]),
        fill="tozeroy", fillcolor=t["primary_soft"],
        hovertemplate="α = %{x:.1f}<br><b>%{y:.4f}</b><extra></extra>",
    )
    fig.add_scatter(
        x=[df.loc[best_idx, "alpha"]], y=[df.loc[best_idx, metric]],
        mode="markers", name="Optimum",
        marker=dict(size=13, color=t["accent"], line=dict(color=t["bg_surface"], width=2)),
        hovertemplate="Optimum α = %{x:.1f}<br><b>%{y:.4f}</b><extra></extra>",
    )
    return style_plotly(fig, height=height, show_legend=True, x_title="Bobot CF (α)", y_title=metric)
