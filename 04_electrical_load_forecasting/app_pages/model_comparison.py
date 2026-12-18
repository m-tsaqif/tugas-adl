"""Halaman Perbandingan Model — Papan peringkat 29 model, uji DM, duel, dan rekomendasi."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from shared.components import horizontal_bar_card, insight_box, page_header, section_header
from shared.theme import PLOTLY_CONFIG, fmt_id, get_tokens
from utils import charts as ch
from utils.data_loader import FAMILY_DESC, FAMILY_ORDER, compute_condition_report, load_arus_bundle

bundle = load_arus_bundle()
model_df = bundle["model"]
tokens = get_tokens()

page_header(
    title="Perbandingan akurasi 29 model",
    subtitle="Peringkat MAPE out-of-sample pada berbagai rezim hari, uji signifikansi Diebold-Mariano, dan perbandingan berpasangan.",
    eyebrow="Arus · Benchmark 29 Model",
    badge="Uji Diebold-Mariano HLN",
)

cond = st.segmented_control(
    "Kondisi hari evaluasi",
    list(bundle["conditions"]),
    default="Semua hari",
    label_visibility="collapsed",
) or "Semua hari"
fams = st.pills(
    "Filter keluarga metode",
    FAMILY_ORDER,
    selection_mode="multi",
    default=FAMILY_ORDER,
    label_visibility="collapsed",
) or FAMILY_ORDER

rep = compute_condition_report(cond)
rep = rep[rep["Keluarga"].isin(fams)].reset_index(drop=True)
n_days = int(bundle["conditions"][cond].sum())

if rep.empty:
    st.warning("Pilih minimal satu keluarga metode.")
else:
    left_c, right_c = st.columns([1.65, 1.0], gap="medium")
    with left_c:
        section_header(f"Peringkat MAPE · {cond} ({n_days} hari)", "Semakin pendek batang, semakin rendah galat relatif.")
        horizontal_bar_card(
            [
                {
                    "label": f"{idx + 1}. {r['Model']}",
                    "sub": f"{r['Keluarga']} · MAE {fmt_id(r['mae'], 1)} MWh",
                    "value": float(r["mape"]),
                    "text": f"{fmt_id(r['mape'], 2)}%",
                    "color": ch.family_color(r["Keluarga"], tokens),
                }
                for idx, r in rep.iterrows()
            ],
            max_val=float(rep["mape"].max()),
        )
    with right_c:
        section_header("Keluarga metode", "Ringkasan paradigma setiap kelompok model.")
        with st.container(border=True):
            for fam in FAMILY_ORDER:
                col_hex = ch.family_color(fam, tokens)
                st.html(
                    f'<div style="margin-bottom:0.65rem">'
                    f'<span style="display:inline-block;width:10px;height:10px;border-radius:3px;background:{col_hex};margin-right:7px"></span>'
                    f'<b style="font-size:0.86rem;color:var(--text-primary)">{fam}</b>'
                    f'<div style="font-size:0.78rem;color:var(--text-muted);margin-top:2px">{FAMILY_DESC[fam]}</div></div>'
                )

    section_header("Tabel metrik lengkap")
    full_tbl = rep.rename(
        columns={"mape": "MAPE (%)", "mae": "MAE (MWh)", "rmse": "RMSE (MWh)", "bias": "Bias (MWh)", "puncak": "Galat puncak (%)"}
    ).merge(model_df[["model", "mase", "dm_p"]].rename(columns={"model": "Model", "mase": "MASE", "dm_p": "p uji DM"}), on="Model")
    st.dataframe(
        full_tbl,
        hide_index=True,
        width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.3f" if c == "p uji DM" else "%.2f") for c in full_tbl.columns[2:]},
        alt=f"Tabel lengkap metrik akurasi seluruh model pada kondisi {cond}",
    )
    st.download_button(
        "Unduh tabel perbandingan (CSV)",
        full_tbl.to_csv(index=False).encode("utf-8-sig"),
        f"perbandingan_model_{cond.lower().replace(' ', '_')}.csv",
        "text/csv",
        icon=":material/download:",
    )

    tied = model_df[(model_df["dm_p"] > 0.05) & (model_df["peringkat"] > 1)]["model"].tolist()
    insight_box(
        f"Uji Diebold-Mariano (rugi kuadrat harian, koreksi HLN) menunjukkan <b>{len(tied)} model</b> tidak berbeda signifikan "
        f"dari peringkat pertama (p > 0,05): {', '.join(tied)}.",
        title="Signifikansi statistik",
    )

section_header("Duel berpasangan dua model", "Perbandingan MAPE harian kedua model pada tanggal yang sama.")
model_list = model_df["model"].tolist()
s1, s2 = st.columns(2)
mod_a = s1.selectbox("Model A", model_list, index=model_list.index("Chronos-2 +kalender"))
mod_b = s2.selectbox("Model B", model_list, index=model_list.index("LightGBM"))

mask = bundle["conditions"][cond]
ea = bundle["daily_mape"][mod_a].to_numpy()[mask]
eb = bundle["daily_mape"][mod_b].to_numpy()[mask]
win_a = 100.0 * float((ea < eb).mean())

d1, d2, d3 = st.columns([1.0, 1.0, 1.55], gap="medium")
with d1, st.container(border=True):
    st.metric(f"{mod_a} lebih akurat", f"{fmt_id(win_a, 0)}%", f"rata-rata {fmt_id(ea.mean(), 2)}%")
with d2, st.container(border=True):
    st.metric(f"{mod_b} lebih akurat", f"{fmt_id(100 - win_a, 0)}%", f"rata-rata {fmt_id(eb.mean(), 2)}%")
with d3, st.container(border=True):
    st.plotly_chart(
        ch.duel_scatter_figure(
            ea, eb, bundle["dates"][mask], mod_a, mod_b,
            ch.family_color(bundle["family"][mod_a], tokens),
            ch.family_color(bundle["family"][mod_b], tokens),
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
        alt=f"Perbandingan berpasangan MAPE harian antara {mod_a} dan {mod_b}",
    )

section_header("Panduan cepat memilih model")
q1, q2, q3 = st.columns(3)
has_hist = q1.segmented_control("Riwayat data latih", ["Panjang (>= 2 th)", "Terbatas"], default="Panjang (>= 2 th)") or "Panjang (>= 2 th)"
regime_shift = q2.segmented_control("Pergeseran pola mendadak", ["Jarang", "Sering"], default="Jarang") or "Jarang"
holiday_heavy = q3.segmented_control("Pengaruh hari libur lokal", ["Rendah", "Tinggi"], default="Rendah") or "Rendah"

if has_hist == "Terbatas" or regime_shift == "Sering":
    rec_model, rec_reason = "Chronos-2 +kalender", "Tahan terhadap pergeseran distribusi dan tidak membutuhkan pelatihan lokal bertahun-tahun."
elif holiday_heavy == "Tinggi":
    rec_model, rec_reason = "Random Forest", "Menangkap efek hari libur lokal paling baik sekaligus stabil di hari kerja normal."
else:
    rec_model, rec_reason = "LightGBM (latih ulang mingguan)", "Akurasi tertinggi di periode normal; pembaruan mingguan menjaga adaptivitas saat tren bergeser."
insight_box(f"<b>{rec_model}</b> — {rec_reason}", title="Rekomendasi konfigurasi", tone="accent")
