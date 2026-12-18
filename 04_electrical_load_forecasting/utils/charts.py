"""Pembuat grafik Plotly adaptif Light/Dark untuk dashboard Arus."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from shared.theme import get_tokens, style_plotly
from utils.data_loader import DAY_NAMES, FAMILY_ORDER, MONTH_SHORT, format_date_id


def family_color(family: str, tokens: dict | None = None) -> str:
    """Warna konsisten per keluarga model yang tajam pada Light maupun Dark Mode."""
    t = tokens or get_tokens()
    idx = FAMILY_ORDER.index(family) if family in FAMILY_ORDER else 0
    return t["series"][idx % len(t["series"])]


def sample_day_preview_figure(actual: np.ndarray, pred: np.ndarray, model_name: str, date_label: str) -> go.Figure:
    """Pratinjau 24 jam beban aktual vs ramalan untuk halaman Ringkasan."""
    t = get_tokens()
    hours = [f"{j:02d}.00" for j in range(24)]
    fig = go.Figure()
    fig.add_scatter(
        x=hours, y=actual, mode="lines+markers", name="Aktual",
        line=dict(color=t["primary"], width=3.0), marker=dict(size=5),
        fill="tozeroy", fillcolor=t["primary_soft"],
        hovertemplate="%{x} · Aktual: <b>%{y:.0f} MWh</b><extra></extra>",
    )
    fig.add_scatter(
        x=hours, y=pred, mode="lines", name=f"Ramalan ({model_name})",
        line=dict(color=t["accent"], width=2.6, dash="dot"),
        hovertemplate="%{x} · Ramalan: <b>%{y:.0f} MWh</b><extra></extra>",
    )
    return style_plotly(fig, height=300, show_legend=True, x_title=f"Jam ({date_label})", y_title="Beban (MWh)", unified_hover=True)


def daily_profile_figure(groups: dict[str, pd.DataFrame]) -> go.Figure:
    """Kurva rata-rata beban per jam untuk perbandingan kelompok hari."""
    t = get_tokens()
    fig = go.Figure()
    for idx, (label, df) in enumerate(groups.items()):
        s = df.groupby(df.index.hour)["beban"].mean()
        fig.add_scatter(
            x=[f"{j:02d}.00" for j in s.index],
            y=s.to_numpy(),
            mode="lines",
            name=label,
            line=dict(color=t["series"][idx % len(t["series"])], width=2.8, shape="spline"),
            hovertemplate=f"{label}: %{{y:.0f}} MWh<extra></extra>",
        )
    return style_plotly(fig, height=340, show_legend=True, x_title="Jam", y_title="Rata-rata beban (MWh)", unified_hover=True)


def weekly_seasonality_heatmap(pre_covid_df: pd.DataFrame) -> go.Figure:
    """Peta panas rata-rata beban listrik menurut hari × jam."""
    t = get_tokens()
    pv = pre_covid_df.pivot_table(index=pre_covid_df.index.dayofweek, columns=pre_covid_df.index.hour, values="beban", aggfunc="mean")
    fig = go.Figure(
        go.Heatmap(
            z=pv.to_numpy(),
            x=[f"{h:02d}" for h in pv.columns],
            y=DAY_NAMES,
            colorscale=[[i / (len(t["seq"]) - 1), c] for i, c in enumerate(t["seq"])],
            colorbar=dict(title="MWh", thickness=11),
            xgap=2,
            ygap=2,
            hovertemplate="%{y} pukul %{x}.00<br><b>%{z:.0f} MWh</b><extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return style_plotly(fig, height=320, x_title="Jam")


def covid_shift_figure(hourly_df: pd.DataFrame) -> go.Figure:
    """Tren beban mingguan sejak 2018 menyoroti pergeseran level saat karantina COVID-19."""
    t = get_tokens()
    weekly = hourly_df["beban"].resample("W").mean()["2018-01-01":]
    fig = go.Figure(
        go.Scatter(
            x=weekly.index, y=weekly.to_numpy(), mode="lines",
            line=dict(color=t["primary"], width=2.5), fill="tozeroy", fillcolor=t["primary_soft"],
            hovertemplate="%{x|%d %b %Y}<br><b>%{y:.0f} MWh</b><extra></extra>",
        )
    )
    fig.add_vline(x=pd.Timestamp("2020-03-25"), line=dict(color=t["danger"], dash="dash", width=2))
    fig.add_annotation(
        x=pd.Timestamp("2020-03-25"), y=1.02, yref="paper", text="Karantina 25 Mar 2020",
        showarrow=False, xanchor="right", font=dict(size=11.5, color=t["danger"]),
    )
    fig.update_yaxes(range=[900, float(weekly.max()) * 1.05])
    return style_plotly(fig, height=320, y_title="Rata-rata mingguan (MWh)")


def temp_load_scatter(pre_covid_df: pd.DataFrame) -> go.Figure:
    """Sebaran suhu Kota Panama terhadap beban listrik diwarnai menurut jam."""
    t = get_tokens()
    smp = pre_covid_df.sample(min(3500, len(pre_covid_df)), random_state=0)
    fig = go.Figure(
        go.Scattergl(
            x=smp["suhu_toc"],
            y=smp["beban"],
            mode="markers",
            marker=dict(
                size=5,
                color=smp.index.hour,
                colorscale=[[0, t["primary"]], [0.5, t["accent"]], [1, t["primary"]]],
                opacity=0.62,
                colorbar=dict(title="Jam", thickness=11),
            ),
            hovertemplate="%{x:.1f} °C · %{y:.0f} MWh<extra></extra>",
        )
    )
    return style_plotly(fig, height=310, x_title="Suhu Kota Panama (°C)", y_title="Beban (MWh)")


def duel_scatter_figure(ea: np.ndarray, eb: np.ndarray, dates: pd.DatetimeIndex, name_a: str, name_b: str, col_a: str, col_b: str) -> go.Figure:
    """Scatter perbandingan berpasangan MAPE harian dua model terhadap garis y = x."""
    t = get_tokens()
    limit = float(np.percentile(np.r_[ea, eb], 99))
    fig = go.Figure(
        go.Scatter(
            x=ea, y=eb, mode="markers",
            marker=dict(size=7, color=np.where(ea < eb, col_a, col_b), opacity=0.78),
            text=[format_date_id(d) for d in dates],
            hovertemplate="%{text}<br>" + name_a + ": %{x:.2f}%<br>" + name_b + ": %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_scatter(x=[0, limit], y=[0, limit], mode="lines", line=dict(color=t["text_muted"], dash="dot"), hoverinfo="skip")
    fig.update_xaxes(range=[0, limit])
    fig.update_yaxes(range=[0, limit])
    return style_plotly(fig, height=300, x_title=f"MAPE harian {name_a} (%)", y_title=f"MAPE harian {name_b} (%)")


def mape_calendar_figure(dates: pd.DatetimeIndex, daily_err: np.ndarray, selected_date) -> go.Figure:
    """Kalender galat MAPE harian interaktif selama 362 hari uji."""
    t = get_tokens()
    week_idx = ((dates - (dates[0] - pd.Timedelta(days=dates[0].dayofweek))).days // 7).to_numpy()
    fig = go.Figure(
        go.Scatter(
            x=week_idx,
            y=dates.dayofweek,
            mode="markers",
            customdata=np.arange(len(dates)),
            text=[format_date_id(d) for d in dates],
            marker=dict(
                symbol="square",
                size=14,
                color=daily_err,
                cmin=1.0,
                cmax=9.0,
                colorscale=[[0, t["primary_soft"]], [0.4, t["accent"]], [1, t["danger"]]],
                colorbar=dict(title="MAPE %", thickness=10, len=0.88),
                line=dict(width=[2.8 if d.date() == selected_date else 0 for d in dates], color=t["text_primary"]),
            ),
            hovertemplate="%{text}<br>MAPE: <b>%{marker.color:.2f}%</b><extra></extra>",
        )
    )
    month_starts = [(int(week_idx[i]), f"{MONTH_SHORT[d.month - 1]} {str(d.year)[2:]}") for i, d in enumerate(dates) if d.day <= 7 and d.dayofweek == 0]
    fig.update_xaxes(tickvals=[x for x, _ in month_starts], ticktext=[lbl for _, lbl in month_starts], showgrid=False)
    fig.update_yaxes(tickvals=list(range(7)), ticktext=[d[:3] for d in DAY_NAMES], autorange="reversed", showgrid=False)
    return style_plotly(fig, height=225)


def forecast_24h_figure(
    actual: np.ndarray,
    pred: np.ndarray,
    model_name: str,
    lo: np.ndarray | None = None,
    hi: np.ndarray | None = None,
    compare: tuple[str, np.ndarray] | None = None,
) -> go.Figure:
    """Kurva ramalan 24 jam vs beban aktual beserta pita selang prediksi 80%."""
    t = get_tokens()
    hours = [f"{h:02d}.00" for h in range(24)]
    fig = go.Figure()
    if lo is not None and hi is not None:
        fig.add_scatter(x=hours, y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(
            x=hours, y=lo, mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor=t["accent_soft"], name="Selang prediksi 80%", hoverinfo="skip",
        )
    fig.add_scatter(x=hours, y=pred, mode="lines", name=f"Ramalan {model_name}", line=dict(color=t["accent"], width=2.8, dash="dot"))
    if compare is not None:
        fig.add_scatter(x=hours, y=compare[1], mode="lines", name=f"Ramalan {compare[0]}", line=dict(color=t["teal"], width=2.2, dash="dash"))
    fig.add_scatter(x=hours, y=actual, mode="lines+markers", name="Aktual", line=dict(color=t["primary"], width=3.2), marker=dict(size=5.5))
    return style_plotly(fig, height=390, show_legend=True, x_title="Jam", y_title="Beban (MWh)", unified_hover=True)


def reserve_curve_figure(grid: np.ndarray, costs: np.ndarray, chosen_pct: float, best_pct: float) -> go.Figure:
    """Kurva biaya operasi harian terhadap persentase cadangan putar."""
    t = get_tokens()
    fig = go.Figure(
        go.Scatter(
            x=grid, y=costs, mode="lines", name="Biaya harian",
            line=dict(color=t["primary"], width=2.8), fill="tozeroy", fillcolor=t["primary_soft"],
            hovertemplate="Cadangan %{x:.1f}%<br><b>$%{y:,.0f}</b> / hari<extra></extra>",
        )
    )
    fig.add_scatter(
        x=[chosen_pct], y=[float(np.interp(chosen_pct, grid, costs))], mode="markers",
        name="Pilihan slider", marker=dict(size=12, color=t["accent"], line=dict(color=t["text_primary"], width=1.8)),
    )
    fig.add_vline(x=best_pct, line_dash="dash", line_color=t["positive"])
    fig.add_annotation(x=best_pct, y=1.02, yref="paper", text=f"Optimal: {best_pct:.1f}%", showarrow=False, font=dict(size=11.5, color=t["positive"]))
    return style_plotly(fig, height=330, x_title="Cadangan di atas ramalan (%)", y_title="Estimasi biaya harian (USD)")
