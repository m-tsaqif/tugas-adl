"""Feature engineering, training model beban listrik GPU-first (load-or-train), dan Lab Ramalan."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from shared.runtime import load_or_train, resolve_device
from utils.metrics import evaluate_forecasts

FEATURE_COLS = [
    "lag_24", "lag_48", "lag_168", "lag_336",
    "roll_mean_24", "roll_std_24", "roll_mean_168",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "is_weekend", "libur", "sekolah", "suhu_toc_lag24",
]


def build_hourly_features(df: pd.DataFrame) -> pd.DataFrame:
    """Bentuk fitur deret waktu bebas kebocoran (lag >= 24 jam, Fourier kalender, cuaca tertunda)."""
    h = df.sort_values("waktu").copy()
    t = pd.to_datetime(h["waktu"])
    y = h["beban"].astype(float)

    h["lag_24"] = y.shift(24)
    h["lag_48"] = y.shift(48)
    h["lag_168"] = y.shift(168)
    h["lag_336"] = y.shift(336)
    h["roll_mean_24"] = y.shift(24).rolling(24).mean()
    h["roll_std_24"] = y.shift(24).rolling(24).std()
    h["roll_mean_168"] = y.shift(24).rolling(168).mean()

    h["hour_sin"] = np.sin(2 * np.pi * t.dt.hour / 24.0)
    h["hour_cos"] = np.cos(2 * np.pi * t.dt.hour / 24.0)
    h["dow_sin"] = np.sin(2 * np.pi * t.dt.dayofweek / 7.0)
    h["dow_cos"] = np.cos(2 * np.pi * t.dt.dayofweek / 7.0)
    h["month_sin"] = np.sin(2 * np.pi * t.dt.month / 12.0)
    h["month_cos"] = np.cos(2 * np.pi * t.dt.month / 12.0)
    h["is_weekend"] = (t.dt.dayofweek >= 5).astype(int)
    h["suhu_toc_lag24"] = h["suhu_toc"].shift(24) if "suhu_toc" in h else 27.0
    return h.dropna(subset=FEATURE_COLS + ["beban"]).reset_index(drop=True)


def split_chronological(feat_df: pd.DataFrame, test_start: str = "2019-07-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pisahkan data latih dan uji secara kronologis tanpa pengacakan."""
    ts = pd.Timestamp(test_start)
    train = feat_df[feat_df["waktu"] < ts].copy()
    test = feat_df[feat_df["waktu"] >= ts].copy()
    return train, test


def load_or_train_lgbm(
    train_df: pd.DataFrame,
    model_path: Path,
    use_gpu: bool = True,
    force_retrain: bool = False,
    random_state: int = 42,
) -> tuple[Any, bool]:
    """Muat model LightGBM dari ``model/`` jika ada, atau latih ulang dengan opsi default GPU."""
    import lightgbm as lgb

    dev = resolve_device(use_gpu=use_gpu)

    def _train():
        X_train, y_train = train_df[FEATURE_COLS], train_df["beban"].to_numpy(dtype=float)
        params = dict(
            n_estimators=450,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            n_jobs=dev["cpu_threads"],
            verbose=-1,
        )
        if dev["use_gpu"]:
            try:
                model = lgb.LGBMRegressor(**params, device="gpu")
                model.fit(X_train, y_train)
                return model
            except Exception:
                # Sebagian wheel LightGBM Windows dikompilasi tanpa OpenCL/CUDA; fallback CPU aman
                pass
        model = lgb.LGBMRegressor(**params, device="cpu")
        model.fit(X_train, y_train)
        return model

    return load_or_train(
        model_path=model_path,
        loader_fn=joblib.load,
        trainer_fn=_train,
        saver_fn=joblib.dump,
        force_retrain=force_retrain,
        label=f"Arus LightGBM Forecaster ({dev['label']})",
    )


def load_or_train_ridge(
    train_df: pd.DataFrame,
    model_path: Path,
    force_retrain: bool = False,
) -> tuple[Pipeline, bool]:
    """Muat model Ridge dari ``model/`` jika ada, atau latih ulang dari fitur kronologis."""
    def _train():
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
        pipe.fit(train_df[FEATURE_COLS], train_df["beban"].to_numpy(dtype=float))
        return pipe

    return load_or_train(
        model_path=model_path,
        loader_fn=joblib.load,
        trainer_fn=_train,
        saver_fn=joblib.dump,
        force_retrain=force_retrain,
        label="Arus Ridge Baseline Forecaster",
    )


def forecast_chronos_24h(
    history_values: np.ndarray,
    model_id: str = "amazon/chronos-bolt-small",
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Jalankan inferensi zero-shot Chronos 24 jam ke depan dengan default GPU (fallback CPU)."""
    import torch
    from chronos import BaseChronosPipeline

    dev = resolve_device(use_gpu=use_gpu)
    device_map = "cuda" if dev["use_gpu"] else "cpu"
    pipe = BaseChronosPipeline.from_pretrained(model_id, device_map=device_map)
    x = np.asarray(history_values, dtype=np.float32)
    is_bolt = "bolt" in model_id.lower()
    quantiles, _ = pipe.predict_quantiles(
        [torch.tensor(x)] if is_bolt else [x],
        prediction_length=24,
        quantile_levels=[0.1, 0.5, 0.9],
    )
    q = np.asarray(quantiles[0])
    q = q[0] if q.ndim == 3 else q
    return q[:, 0], q[:, 1], q[:, 2], dev["label"]


def summarize_load_eda(beban: pd.DataFrame, covid_start: str = "2020-03-01") -> dict[str, float]:
    """Hitung metrik EDA deret waktu per jam: autokorelasi musiman, COVID level shift, dan korelasi suhu."""
    h = beban.set_index("waktu").sort_index()
    pre = h[h.index < covid_start]
    wk = pre[pre.index.dayofweek < 5]
    we = pre[pre.index.dayofweek >= 5]
    feb20 = float(h.loc["2020-02", "beban"].mean())
    apr20 = float(h.loc["2020-04", "beban"].mean())
    return {
        "n_hours": int(len(h)),
        "mean_load": float(h["beban"].mean()),
        "min_load": float(h["beban"].min()),
        "max_load": float(h["beban"].max()),
        "weekday_mean": float(wk["beban"].mean()),
        "weekend_mean": float(we["beban"].mean()),
        "holiday_mean": float(wk[wk["libur"] == 1]["beban"].mean()),
        "autocorr_24": float(pre["beban"].autocorr(24)),
        "autocorr_168": float(pre["beban"].autocorr(168)),
        "corr_temp_toc": float(pre["suhu_toc"].corr(pre["beban"])),
        "feb20_mean": feb20,
        "apr20_mean": apr20,
        "covid_drop_pct": float(100.0 * (apr20 / feb20 - 1.0)),
    }


def save_arus_notebook_outputs(
    beban: pd.DataFrame,
    model_df: pd.DataFrame,
    local_metrics: dict[str, dict[str, float]],
    output_dir: Path,
    studi: pd.DataFrame | None = None,
    kont: pd.DataFrame | None = None,
    actual: np.ndarray | None = None,
    pred_best: np.ndarray | None = None,
    pred_lgbm: np.ndarray | None = None,
    lo_best: np.ndarray | None = None,
    hi_best: np.ndarray | None = None,
    dates: np.ndarray | None = None,
    show: bool = True,
) -> list[Path]:
    """Simpan dan tampilkan seluruh visualisasi dashboard Arus (EDA, 29 model, duel, kalender MAPE, 24 jam, ablasi, kontaminasi, & cadangan)."""
    from utils.metrics import reserve_cost_curve

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    plt.rcParams.update({"axes.edgecolor": "#B8C4BC", "axes.grid": True, "grid.alpha": 0.25})
    c_green, c_gold, c_teal, c_red = "#1F6347", "#A47A22", "#1F6E6D", "#A82D24"
    fam_colors = {
        "Model fondasi (zero-shot)": "#1F6347",
        "Model fondasi (fine-tuned)": "#1F6E6D",
        "Deep learning": "#A47A22",
        "Machine learning": "#4F7552",
        "Statistik & baseline": "#8C4A43",
    }

    metrics_path = output_dir / "arus_local_model_metrics.json"
    metrics_path.write_text(json.dumps(local_metrics, indent=2), encoding="utf-8")
    saved.append(metrics_path)

    model_df.to_csv(output_dir / "arus_benchmark_29_models.csv", index=False)
    saved.append(output_dir / "arus_benchmark_29_models.csv")

    # 1. EDA Lengkap (4 panel): Tren Mingguan, Profil 24 Jam, Heatmap 7 Hari × 24 Jam, Scatter Suhu vs Beban
    h = beban.set_index("waktu").sort_index()
    weekly = h["beban"].resample("W").mean()
    pre = h[h.index < "2020-03-01"]
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), dpi=140)
    ax1, ax2, ax3, ax4 = axes.ravel()

    ax1.plot(weekly.index, weekly.values, color=c_green, linewidth=2.0)
    ax1.fill_between(weekly.index, weekly.values, weekly.min() * 0.96, color=c_green, alpha=0.10)
    ax1.axvline(pd.Timestamp("2020-03-25"), color=c_red, linestyle="--", linewidth=1.6, label="Karantina COVID-19")
    ax1.set_title("Tren Mingguan Beban Listrik Panama (2015–2020)", fontweight="bold")
    ax1.set_ylabel("Rata-rata Beban (MWh)")
    ax1.legend(frameon=False)

    ax2.plot(range(24), pre[pre.index.dayofweek < 5].groupby(pre[pre.index.dayofweek < 5].index.hour)["beban"].mean(), color=c_green, linewidth=2.3, label="Hari kerja")
    ax2.plot(range(24), pre[pre.index.dayofweek >= 5].groupby(pre[pre.index.dayofweek >= 5].index.hour)["beban"].mean(), color=c_gold, linewidth=2.2, label="Akhir pekan")
    ax2.plot(range(24), pre[pre["libur"] == 1].groupby(pre[pre["libur"] == 1].index.hour)["beban"].mean(), color=c_teal, linewidth=2.0, linestyle=":", label="Hari libur")
    ax2.plot(range(24), h["2020-04-01":"2020-06-26"].groupby(h["2020-04-01":"2020-06-26"].index.hour)["beban"].mean(), color=c_red, linestyle="--", linewidth=2.0, label="Karantina COVID")
    ax2.set_title("Profil Beban Harian Rata-rata per Jam (0–23)", fontweight="bold")
    ax2.set_xlabel("Jam")
    ax2.set_ylabel("Beban (MWh)")
    ax2.legend(frameon=False, fontsize=8.5)

    piv = pre.pivot_table(values="beban", index=pre.index.dayofweek, columns=pre.index.hour, aggfunc="mean")
    im_h = ax3.imshow(piv.to_numpy(), aspect="auto", cmap="Greens")
    ax3.set_yticks(range(7))
    ax3.set_yticklabels(["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"])
    ax3.set_xlabel("Jam (0–23)")
    ax3.set_title("Heatmap Musiman Mingguan (7 Hari × 24 Jam)", fontweight="bold")
    fig.colorbar(im_h, ax=ax3, fraction=0.046, pad=0.03, label="MWh")

    smp = pre.dropna(subset=["suhu_toc"]).sample(min(3000, len(pre)), random_state=42)
    sc = ax4.scatter(smp["suhu_toc"], smp["beban"], c=smp.index.hour, cmap="viridis", s=10, alpha=0.55)
    ax4.set_title("Hubungan Suhu Tocumen vs Beban (Diwarnai Jam)", fontweight="bold")
    ax4.set_xlabel("Suhu Tocumen (°C)")
    ax4.set_ylabel("Beban (MWh)")
    fig.colorbar(sc, ax=ax4, fraction=0.046, pad=0.03, label="Jam")
    fig.tight_layout()
    p1 = output_dir / "arus_eda_complete_suite.png"
    fig.savefig(p1)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p1)

    # 2. Peringkat Seluruh 29 Model (Keluarga) + Top-12 Normal vs COVID
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.4), dpi=140)
    m_all = model_df.sort_values("mape_semua", ascending=False)
    ax1.barh(m_all["model"], m_all["mape_semua"], color=[fam_colors.get(k, c_green) for k in m_all["keluarga"]])
    ax1.set_title("Peringkat MAPE Out-of-Sample Seluruh 29 Model (%)", fontweight="bold")
    ax1.set_xlabel("MAPE Keseluruhan (%)")
    ax1.tick_params(axis="y", labelsize=8)

    top12 = model_df.nsmallest(12, "mape_semua").iloc[::-1]
    y_pos = np.arange(len(top12))
    ax2.barh(y_pos - 0.18, top12["mape_normal"], height=0.34, color=c_green, label="Hari Normal")
    ax2.barh(y_pos + 0.18, top12["mape_covid"], height=0.34, color=c_gold, label="Masa COVID-19")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top12["model"], fontsize=8.5)
    ax2.set_title("12 Model Terbaik: Hari Normal vs Masa COVID-19", fontweight="bold")
    ax2.set_xlabel("MAPE (%)")
    ax2.legend(frameon=False)
    fig.tight_layout()
    p2 = output_dir / "arus_benchmark_29_and_top12.png"
    fig.savefig(p2)
    if show:
        plt.show()
    plt.close(fig)
    saved.append(p2)

    # 3. Duel Berpasangan + Kalender MAPE 362 Hari + Ramalan 24 Jam (Normal & COVID)
    if actual is not None and pred_best is not None and pred_lgbm is not None:
        ea = np.mean(np.abs(pred_best - actual) / np.maximum(actual, 1e-9), axis=1) * 100.0
        eb = np.mean(np.abs(pred_lgbm - actual) / np.maximum(actual, 1e-9), axis=1) * 100.0
        fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), dpi=140)
        ax1, ax2, ax3, ax4 = axes.ravel()

        lim = float(max(np.percentile(ea, 98), np.percentile(eb, 98))) * 1.08
        ax1.scatter(ea, eb, s=22, alpha=0.72, c=np.where(ea < eb, c_green, c_gold))
        ax1.plot([0, lim], [0, lim], linestyle="--", color="#5F7268", linewidth=1.3)
        ax1.set_xlim(0, lim)
        ax1.set_ylim(0, lim)
        ax1.set_title(f"Duel Harian: Chronos-2 Menang {100*(ea < eb).mean():.0f}% Hari", fontweight="bold")
        ax1.set_xlabel("MAPE Harian Chronos-2 +kalender (%)")
        ax1.set_ylabel("MAPE Harian LightGBM (%)")

        # Kalender MAPE 362 hari uji (52 minggu × 7 hari)
        n_weeks_cal = int(np.ceil(len(ea) / 7))
        cal_grid = np.full((7, n_weeks_cal), np.nan)
        for i_d, val_d in enumerate(ea):
            cal_grid[i_d % 7, i_d // 7] = val_d
        im_cal = ax2.imshow(cal_grid, aspect="auto", cmap="YlGn", vmin=0, vmax=float(np.percentile(ea, 95)))
        ax2.set_yticks(range(7))
        ax2.set_yticklabels(["H1", "H2", "H3", "H4", "H5", "H6", "H7"])
        ax2.set_xlabel("Minggu Uji (0–51)")
        ax2.set_title("Kalender Galat MAPE Harian 362 Hari Uji (Chronos-2)", fontweight="bold")
        fig.colorbar(im_cal, ax=ax2, fraction=0.046, pad=0.03, label="MAPE (%)")

        hrs = np.arange(24)
        for ax_d, d_idx, lbl_d in [(ax3, 40, "Contoh Hari Normal"), (ax4, len(actual) - 45, "Contoh Hari Masa COVID-19")]:
            dt_txt = str(pd.Timestamp(str(dates[d_idx])).date()) if dates is not None else f"Hari #{d_idx}"
            if lo_best is not None and hi_best is not None:
                ax_d.fill_between(hrs, lo_best[d_idx], hi_best[d_idx], color="#F6EDD8", alpha=0.85, label="Selang 80%")
            ax_d.plot(hrs, actual[d_idx], marker="o", markersize=3.8, color=c_green, linewidth=2.4, label="Aktual")
            ax_d.plot(hrs, pred_best[d_idx], linestyle="--", color=c_gold, linewidth=2.2, label="Chronos-2 +kal")
            ax_d.plot(hrs, pred_lgbm[d_idx], linestyle=":", color=c_teal, linewidth=2.0, label="LightGBM")
            ax_d.set_title(f"{lbl_d} ({dt_txt})", fontweight="bold")
            ax_d.set_xlabel("Jam (0–23)")
            ax_d.set_ylabel("Beban (MWh)")
            ax_d.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        p3 = output_dir / "arus_duel_calendar_forecast24h.png"
        fig.savefig(p3)
        if show:
            plt.show()
        plt.close(fig)
        saved.append(p3)

    # 4. Studi Ablasi Fitur, Adaptasi Mingguan, Uji Kontaminasi, & Kurva Biaya Cadangan
    if studi is not None and kont is not None and actual is not None and pred_best is not None and pred_lgbm is not None:
        fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), dpi=140)
        ax1, ax2, ax3, ax4 = axes.ravel()

        inp_df = studi[studi["studi"] == "input"].sort_values("nama").iloc[::-1]
        ax1.barh(inp_df["nama"].astype(str).str.slice(0, 26), inp_df["mape_normal"], color=c_green)
        ax1.set_title("Studi Ablasi Fitur Bertahap (MAPE Hari Normal %)", fontweight="bold")
        ax1.set_xlabel("MAPE Normal (%)")
        ax1.tick_params(axis="y", labelsize=8)

        adp_df = studi[studi["studi"] == "adaptasi"]
        xa = np.arange(len(adp_df))
        ax2.bar(xa - 0.18, adp_df["mape_normal"], width=0.34, color=c_green, label="Normal")
        ax2.bar(xa + 0.18, adp_df["mape_covid"], width=0.34, color=c_gold, label="COVID-19")
        ax2.set_xticks(xa)
        ax2.set_xticklabels([s.replace("latih ulang mingguan", "Retrain/mg") for s in adp_df["nama"]], fontsize=8)
        ax2.set_title("Dampak Latih Ulang Mingguan saat COVID-19", fontweight="bold")
        ax2.set_ylabel("MAPE (%)")
        ax2.legend(frameon=False)

        palette_k = [c_green, c_gold, c_teal]
        for i, m_name in enumerate(kont["model"].unique()):
            sub_k = kont[kont["model"] == m_name].sort_values("jam")
            is_tf = "TimesFM" in m_name
            ax3.plot(sub_k["jam"], sub_k["mape"], linewidth=2.6 if is_tf else 2.0, color=c_red if is_tf else palette_k[i % len(palette_k)], label=m_name)
        ax3.set_title("Uji Kontaminasi: MAPE Menurut Horizon (1–24 Jam)", fontweight="bold")
        ax3.set_xlabel("Horizon (Jam ke-)")
        ax3.set_ylabel("MAPE (%)")
        ax3.legend(frameon=False, fontsize=8.5)

        grid, c_best, opt_b = reserve_cost_curve(actual, pred_best)
        _, c_lgbm, opt_l = reserve_cost_curve(actual, pred_lgbm)
        ax4.plot(grid, c_best, color=c_green, linewidth=2.3, label=f"Chronos-2 +kal (opt {opt_b:.1f}%)")
        ax4.plot(grid, c_lgbm, color=c_gold, linewidth=2.1, linestyle="--", label=f"LightGBM (opt {opt_l:.1f}%)")
        ax4.set_title("Simulasi Biaya Cadangan Operasi Harian ($20 vs $300)", fontweight="bold")
        ax4.set_xlabel("Cadangan di Atas Ramalan (%)")
        ax4.set_ylabel("Biaya Harian (USD)")
        ax4.legend(frameon=False)
        fig.tight_layout()
        p4 = output_dir / "arus_ablation_contamination_reserve.png"
        fig.savefig(p4)
        if show:
            plt.show()
        plt.close(fig)
        saved.append(p4)

    return saved
