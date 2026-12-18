"""Halaman Simulator Cadangan — Dampak galat peramalan pada cadangan putar & biaya."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from shared.components import insight_box, kpi_row, page_header
from shared.theme import PLOTLY_CONFIG, fmt_id, get_tokens, style_plotly
from utils import charts as ch, metrics as mt
from utils.data_loader import load_arus_bundle

bundle = load_arus_bundle()
model_list = bundle["model"]["model"].tolist()
tokens = get_tokens()

page_header(
    title="Simulator cadangan pembangkit",
    subtitle="Terjemahkan sebaran galat ramalan menjadi kebutuhan cadangan putar (spinning reserve) dan simulasi biaya operasi harian.",
    eyebrow="Arus · Simulasi Operasi",
    badge="Fungsi Rugi Asimetris",
)

with st.container(border=True):
    c1, c2, c3 = st.columns([1.3, 1.0, 1.0])
    mdl = c1.selectbox("Model peramalan", model_list, index=model_list.index("Chronos-2 +kalender"))
    reserve_pct = c2.slider("Cadangan di atas ramalan (%)", 0.0, 20.0, 5.0, 0.5, format="%.1f%%")
    cond = c3.selectbox("Periode evaluasi", list(bundle["conditions"])[:3])

    with st.expander("Asumsi biaya operasi (simulasi edukatif)", icon=":material/tune:"):
        b1, b2 = st.columns(2)
        standby_cost = float(b1.number_input("Biaya pembangkit siaga menganggur (USD/MWh)", 0, 500, 20))
        shortage_cost = float(b2.number_input("Biaya kekurangan daya (USD/MWh)", 0, 5000, 300))

mask = bundle["conditions"][cond]
act, pred = bundle["actual"][mask], bundle["ram"][mdl][mask]
sim = mt.simulate_reserve_cost(act, pred, reserve_pct, standby_cost, shortage_cost)

kpi_row([
    {"label": "Jam kekurangan daya", "value": fmt_id(sim["shortage_hours"]), "sub": f"{fmt_id(sim['shortage_pct'], 1)}% dari {fmt_id(act.size)} jam", "icon": "alert", "tone": "cream"},
    {"label": "Kekurangan maksimum", "value": f"{fmt_id(sim['max_shortage_mwh'], 0)} MWh", "sub": "puncak underforecast setelah cadangan", "icon": "bolt", "tone": "teal"},
    {"label": "Kapasitas menganggur", "value": f"{fmt_id(sim['mean_idle_mwh'], 0)} MWh", "sub": "rata-rata kapasitas siaga tak terpakai", "icon": "sliders", "tone": "olive"},
    {"label": "Estimasi biaya / hari", "value": f"${fmt_id(sim['daily_cost_usd'], 0)}", "sub": f"pada cadangan {fmt_id(reserve_pct, 1)}%", "icon": "shield", "tone": "green"},
])

left_c, right_c = st.columns([1.25, 1.0], gap="medium")
with left_c, st.container(border=True):
    st.markdown("**Kurva biaya harian terhadap persentase cadangan**")
    grid, costs, opt_pct = mt.reserve_cost_curve(act, pred, standby_cost, shortage_cost)
    st.plotly_chart(
        ch.reserve_curve_figure(grid, costs, reserve_pct, opt_pct),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Kurva estimasi biaya operasi pembangkit harian untuk tingkat cadangan nol hingga dua puluh persen",
    )
    insight_box(
        f"Karena biaya kekurangan jauh lebih mahal dari kapasitas menganggur, titik optimal model <b>{mdl}</b> berada pada cadangan "
        f"<b>{fmt_id(opt_pct, 1)}%</b>, bukan 0%.",
        title="Titik optimal",
    )

with right_c, st.container(border=True):
    st.markdown("**Kebutuhan cadangan kuantil 99% (12 model terhemat)**")
    q99 = {name: float(np.percentile(act / p[mask] - 1.0, 99) * 100.0) for name, p in bundle["ram"].items()}
    top12 = pd.Series(q99).sort_values().head(12)
    colors = [tokens["accent"] if n == mdl else ch.family_color(bundle["family"][n], tokens) for n in top12.index]
    fig = go.Figure(
        go.Bar(
            y=top12.index,
            x=top12.to_numpy(),
            orientation="h",
            marker=dict(color=colors, cornerradius=5),
            text=[f"{fmt_id(v, 1)}%" for v in top12.to_numpy()],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Cadangan Q99: <b>%{x:.1f}%</b><extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, float(top12.max()) * 1.22])
    st.plotly_chart(
        style_plotly(fig, height=330, x_title="Cadangan kuantil 99% (%)"),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt="Dua belas model dengan kebutuhan cadangan putar kuantil sembilan puluh sembilan persen terkecil",
    )
    insight_box(
        f"Untuk memenuhi 99% jam tanpa kekurangan daya, <b>{mdl}</b> membutuhkan cadangan <b>{fmt_id(q99[mdl], 1)}%</b> "
        f"dibanding Naif musiman sebesar <b>{fmt_id(q99['Naif musiman'], 1)}%</b>.",
        title="Risiko ekor galat",
        tone="accent",
    )
