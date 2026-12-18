"""Halaman Ramalan vs Aktual — Kalender MAPE harian dan overlay kurva 24 jam."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from shared.components import insight_box, kpi_row, page_header
from shared.theme import PLOTLY_CONFIG, fmt_id
from utils import charts as ch
from utils.data_loader import format_date_id, load_arus_bundle

bundle = load_arus_bundle()
model_list = bundle["model"]["model"].tolist()
dates = bundle["dates"]

page_header(
    title="Ramalan vs beban aktual per hari",
    subtitle="Telusuri kalender MAPE 362 hari uji lalu inspeksi kurva 24 jam beserta pita selang prediksi 80%.",
    eyebrow="Arus · Inspeksi Harian",
    badge="Horizon 24 Jam · Pita 80%",
)

st.session_state.setdefault("arus_mw_model", "Chronos-2 +kalender")
st.session_state.setdefault("arus_mw_date", pd.Timestamp("2020-04-06").date())

c1, c2 = st.columns([1.3, 1.0])
mdl = c1.selectbox("Model utama", model_list, key="arus_mw_model")
cmp_mdl = c2.selectbox("Bandingkan dengan", ["Tidak ada", *model_list], index=model_list.index("LightGBM") + 1)

err_series = bundle["daily_mape"][mdl]
quick_dates = {
    "Hari tersulit": err_series.idxmax().date(),
    "Hari termudah": err_series.idxmin().date(),
    "Libur 28 Nov 2019": pd.Timestamp("2019-11-28").date(),
    "Awal karantina": pd.Timestamp("2020-03-25").date(),
    "Natal 2019": pd.Timestamp("2019-12-25").date(),
}
q_cols = st.columns(len(quick_dates))
for col, (lbl, dt_val) in zip(q_cols, quick_dates.items()):
    if col.button(lbl, key=f"mw_q_{lbl}", width="stretch"):
        st.session_state["arus_mw_date"] = dt_val
        st.rerun()

with st.container(border=True):
    st.markdown("**Kalender MAPE harian (klik titik tanggal atau pilih lewat pemilih tanggal)**")
    ev = st.plotly_chart(
        ch.mape_calendar_figure(dates, err_series.to_numpy(), st.session_state["arus_mw_date"]),
        key="arus_cal_plot",
        width="stretch",
        config=PLOTLY_CONFIG,
        on_select="rerun",
        selection_mode="points",
        alt=f"Kalender galat MAPE harian model {mdl} sepanjang tiga ratus enam puluh dua hari uji",
    )
    try:
        pts = ev["selection"]["points"]
        clicked_idx = int(np.ravel(pts[0]["customdata"])[0]) if pts else None
    except Exception:
        clicked_idx = None
    if clicked_idx is not None and clicked_idx != st.session_state.get("arus_last_click"):
        st.session_state["arus_last_click"] = clicked_idx
        st.session_state["arus_mw_date"] = dates[clicked_idx].date()
        st.rerun()

chosen_date = st.date_input("Tanggal evaluasi", key="arus_mw_date", min_value=dates[0].date(), max_value=dates[-1].date())
idx = min(len(dates) - 1, int(np.searchsorted(dates.to_numpy(), np.datetime64(pd.Timestamp(chosen_date)))))
act = bundle["actual"][idx]
pred = bundle["ram"][mdl][idx]

tags = [
    lbl for lbl, flag in (
        ("Hari libur", bundle["flags"]["libur"].iloc[idx]),
        ("Akhir pekan", bundle["flags"]["akhir_pekan"].iloc[idx]),
        ("Masa COVID", bundle["flags"]["covid"].iloc[idx]),
    )
    if flag
]
tag_str = f" · {', '.join(tags)}" if tags else ""

lo_arr = bundle["lo"][mdl][idx] if mdl in bundle["lo"] else None
hi_arr = bundle["hi"][mdl][idx] if mdl in bundle["hi"] else None
cmp_pair = None if cmp_mdl == "Tidak ada" else (cmp_mdl, bundle["ram"][cmp_mdl][idx])

with st.container(border=True):
    st.markdown(f"**Kurva beban 24 jam · {format_date_id(dates[idx])}{tag_str}**")
    st.plotly_chart(
        ch.forecast_24h_figure(act, pred, mdl, lo=lo_arr, hi=hi_arr, compare=cmp_pair),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt=f"Kurva beban aktual melawan ramalan dua puluh empat jam model {mdl} pada {format_date_id(dates[idx])}",
    )
    insight_box(
        "Garis solid hijau adalah beban aktual, garis putus krem adalah ramalan pukul 00.00 untuk 24 jam berikutnya, "
        "dan pita lembut menandai selang prediksi 80% (kuantil 10%–90%).",
        title="Cara membaca",
    )

hourly_err = np.abs(pred - act) / act * 100.0
worst_hr = int(hourly_err.argmax())
direction = "overforecast" if pred[worst_hr] > act[worst_hr] else "underforecast"
cards = [
    {"label": "MAPE hari ini", "value": f"{fmt_id(hourly_err.mean(), 2)}%", "sub": f"rata-rata tahunan: {fmt_id(err_series.mean(), 2)}%", "icon": "bolt", "tone": "green"},
    {"label": "Galat terbesar", "value": f"{worst_hr:02d}.00", "sub": f"{fmt_id(abs(pred[worst_hr] - act[worst_hr]), 0)} MWh ({direction})", "icon": "alert", "tone": "cream"},
    {"label": "Puncak ramalan / aktual", "value": f"{fmt_id(pred.max(), 0)} / {fmt_id(act.max(), 0)}", "sub": "MWh beban puncak harian", "icon": "chart", "tone": "teal"},
]
if lo_arr is not None:
    cov_pct = 100.0 * float(((act >= lo_arr) & (act <= hi_arr)).mean())
    cards.append({"label": "Cakupan selang 80%", "value": f"{fmt_id(cov_pct, 0)}%", "sub": "target terkalibrasi ~80% jam", "icon": "shield", "tone": "olive"})
else:
    rank_today = int(bundle["daily_mape"].iloc[idx].rank()[mdl])
    cards.append({"label": "Peringkat hari ini", "value": f"#{rank_today}", "sub": f"dari {len(model_list)} model", "icon": "award", "tone": "olive"})
kpi_row(cards)
