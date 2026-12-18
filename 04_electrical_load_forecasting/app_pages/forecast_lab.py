"""Halaman Lab Ramalan — Uji ramalan 24 jam interaktif (Naif, LightGBM lokal, Chronos GPU)."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from shared.components import kpi_row, page_header
from shared.runtime import resolve_device
from shared.theme import PLOTLY_CONFIG, fmt_id, get_tokens, style_plotly
from utils import forecaster as fc, metrics as mt
from utils.data_loader import load_arus_bundle

bundle = load_arus_bundle()
tokens = get_tokens()
dev_info = resolve_device(use_gpu=config.USE_GPU_DEFAULT)

page_header(
    title="Lab ramalan 24 jam interaktif",
    subtitle="Uji ramalan langsung pada data beban Panama atau unggah deret waktu per jam Anda sendiri tanpa kebocoran masa depan.",
    eyebrow="Arus · Eksperimen Langsung",
    badge=dev_info["label"],
)

source = st.segmented_control(
    "Sumber data",
    ["Data Panama", "Unggah CSV/Excel sendiri"],
    default="Data Panama",
    label_visibility="collapsed",
) or "Data Panama"

series = None
if source == "Data Panama":
    series = bundle["beban"].set_index("waktu")["beban"]
else:
    up = st.file_uploader("Unggah berkas CSV atau Excel (kolom waktu per jam + nilai)", type=["csv", "xlsx"])
    if up is not None:
        df_up = pd.read_excel(up) if up.name.lower().endswith(".xlsx") else pd.read_csv(up)
        u1, u2 = st.columns(2)
        col_t = u1.selectbox("Kolom waktu", df_up.columns)
        num_cols = [c for c in df_up.columns if c != col_t and pd.api.types.is_numeric_dtype(df_up[c])]
        if not num_cols:
            st.error("Tidak ditemukan kolom numerik selain kolom waktu.")
        else:
            col_v = u2.selectbox("Kolom target numerik", num_cols)
            try:
                series = pd.Series(df_up[col_v].to_numpy(), index=pd.to_datetime(df_up[col_t])).sort_index().asfreq("h").interpolate()
            except Exception as exc:
                st.error(f"Gagal membaca deret waktu per jam: {exc}")

if series is not None:
    if len(series) < 24 * 15:
        st.warning("Data minimal 15 hari (360 jam) diperlukan untuk menyusun konteks ramalan.")
    else:
        avail_days = pd.DatetimeIndex(sorted(set(series.index.normalize())))
        next_day = avail_days[-1] + pd.Timedelta(days=1)

        model_choices = ["Naif musiman (168 jam lalu)"]
        if source == "Data Panama" and config.LGBM_MODEL_FILE.exists():
            model_choices.append("LightGBM lokal (model/lgbm_load_forecaster.joblib)")
        model_choices += [
            "Chronos-Bolt-small (zero-shot, GPU default)",
            "Chronos-2 (zero-shot, GPU default)",
        ]

        with st.container(border=True):
            o1, o2, o3 = st.columns([1.0, 1.4, 1.0])
            pick_date = o1.date_input(
                "Tanggal target ramalan",
                value=(pd.Timestamp("2020-04-06") if source == "Data Panama" else next_day).date(),
                min_value=(avail_days[0] + pd.Timedelta(days=14)).date(),
                max_value=next_day.date(),
            )
            mdl_pick = o2.selectbox("Model ramalan", model_choices)
            ctx_hours = o3.selectbox("Panjang konteks riwayat", [336, 672, 1008], index=2, format_func=lambda v: f"{v // 168} minggu ({v} jam)")
            run_btn = st.button("Jalankan ramalan 24 jam", type="primary", icon=":material/play_arrow:")

        if run_btn:
            t0 = pd.Timestamp(pick_date)
            hist = series[series.index < t0].dropna()
            target_idx = pd.date_range(t0, periods=24, freq="h")
            lo_arr = hi_arr = None
            if len(hist) < 168:
                st.error("Riwayat sebelum tanggal target kurang dari 1 minggu (168 jam).")
            else:
                pred = None
                if mdl_pick.startswith("Naif"):
                    pred = hist.to_numpy()[-168:-144]
                elif mdl_pick.startswith("LightGBM"):
                    feat_all = fc.build_hourly_features(bundle["beban"])
                    sub_f = feat_all[feat_all["waktu"].isin(target_idx)].sort_values("waktu")
                    if len(sub_f) == 24:
                        lgbm_mdl = joblib.load(config.LGBM_MODEL_FILE)
                        pred = lgbm_mdl.predict(sub_f[fc.FEATURE_COLS])
                    else:
                        st.error("Tanggal terpilih belum memiliki fitur lengkap 24 jam.")
                else:
                    try:
                        model_id = "amazon/chronos-bolt-small" if "Bolt" in mdl_pick else "amazon/chronos-2"
                        with st.spinner(f"Menjalankan {model_id} ({dev_info['label']})..."):
                            lo_arr, pred, hi_arr, used_dev = fc.forecast_chronos_24h(
                                hist.to_numpy()[-ctx_hours:], model_id=model_id, use_gpu=config.USE_GPU_DEFAULT
                            )
                        st.caption(f"Inferensi selesai pada perangkat: {used_dev}")
                    except ImportError:
                        st.error("Pustaka `chronos-forecasting` dan `torch` belum terpasang di environment ini. Gunakan Naif musiman atau pasang paket GPU sesuai README.")

                if pred is not None:
                    actual_target = series.reindex(target_idx)
                    recent_72 = hist.iloc[-72:]
                    fig = go.Figure()
                    fig.add_scatter(x=recent_72.index, y=recent_72.to_numpy(), mode="lines", name="Riwayat 72 jam", line=dict(color=tokens["text_muted"], width=2))
                    if lo_arr is not None:
                        fig.add_scatter(x=target_idx, y=hi_arr, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
                        fig.add_scatter(x=target_idx, y=lo_arr, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=tokens["accent_soft"], name="Selang prediksi 80%", hoverinfo="skip")
                    if actual_target.notna().any():
                        fig.add_scatter(x=target_idx, y=actual_target.to_numpy(), mode="lines+markers", name="Aktual", line=dict(color=tokens["primary"], width=3.0), marker=dict(size=5))
                    fig.add_scatter(x=target_idx, y=pred, mode="lines", name="Ramalan 24 jam", line=dict(color=tokens["accent"], width=2.8, dash="dot"))
                    with st.container(border=True):
                        st.plotly_chart(
                            style_plotly(fig, height=390, show_legend=True, x_title="Waktu", y_title="Nilai", unified_hover=True),
                            width="stretch",
                            config=PLOTLY_CONFIG,
                            alt="Hasil ramalan dua puluh empat jam terhadap riwayat tujuh puluh dua jam sebelumnya",
                        )

                    out_df = pd.DataFrame({"waktu": target_idx, "ramalan": np.round(np.asarray(pred, dtype=float), 2)})
                    if lo_arr is not None:
                        out_df["batas_bawah"] = np.round(lo_arr, 2)
                        out_df["batas_atas"] = np.round(hi_arr, 2)
                    if actual_target.notna().all():
                        out_df["aktual"] = actual_target.to_numpy()
                        ev_m = mt.evaluate_forecasts(actual_target.to_numpy(), pred)
                        kpi_row([
                            {"label": "MAPE", "value": f"{fmt_id(ev_m['mape'], 2)}%", "sub": "galat absolut relatif rata-rata", "icon": "bolt", "tone": "green"},
                            {"label": "MAE", "value": fmt_id(ev_m["mae"], 1), "sub": "galat absolut rata-rata", "icon": "chart", "tone": "cream"},
                            {"label": "RMSE", "value": fmt_id(ev_m["rmse"], 1), "sub": "peka terhadap galat ekstrem", "icon": "target", "tone": "teal"},
                        ])
                    st.download_button(
                        "Unduh hasil ramalan (CSV)",
                        out_df.to_csv(index=False).encode("utf-8-sig"),
                        f"ramalan_{pick_date}.csv",
                        "text/csv",
                        icon=":material/download:",
                    )
