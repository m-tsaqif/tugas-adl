"""Metrik evaluasi peramalan deret waktu, uji Diebold-Mariano HLN, dan simulasi cadangan."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def evaluate_forecasts(actual: np.ndarray, pred: np.ndarray, naive_train_mae: float | None = None) -> dict[str, float]:
    """Hitung MAPE, MAE, RMSE, MASE (opsional), Bias, dan galat puncak harian."""
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - actual
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    mape = float(np.mean(np.abs(err) / np.maximum(actual, 1e-9)) * 100.0)
    bias = float(err.mean())
    if actual.ndim == 2:
        peak_err = float(np.mean(np.abs(pred.max(axis=1) - actual.max(axis=1)) / actual.max(axis=1)) * 100.0)
    else:
        peak_err = float(abs(pred.max() - actual.max()) / max(actual.max(), 1e-9) * 100.0)
    out = {"mape": mape, "mae": mae, "rmse": rmse, "bias": bias, "galat_puncak": peak_err}
    if naive_train_mae is not None and naive_train_mae > 0:
        out["mase"] = mae / naive_train_mae
    return out


def diebold_mariano_hln(actual: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, h: int = 1) -> tuple[float, float]:
    """Uji Diebold-Mariano dua arah (rugi kuadrat harian) dengan koreksi Harvey-Leybourne-Newbold."""
    actual = np.asarray(actual, dtype=float)
    loss_a = ((np.asarray(pred_a, dtype=float) - actual) ** 2).mean(axis=1) if actual.ndim == 2 else (pred_a - actual) ** 2
    loss_b = ((np.asarray(pred_b, dtype=float) - actual) ** 2).mean(axis=1) if actual.ndim == 2 else (pred_b - actual) ** 2
    d = loss_a - loss_b
    n = len(d)
    if n < 5 or np.std(d) < 1e-12:
        return 0.0, 1.0
    d_mean = d.mean()
    gamma0 = np.var(d, ddof=1)
    var_d = gamma0
    for k in range(1, h):
        cov = np.cov(d[k:], d[:-k], ddof=1)[0, 1]
        var_d += 2.0 * cov
    dm_stat = d_mean / np.sqrt(max(var_d / n, 1e-12))
    hln_factor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat_hln = float(dm_stat * hln_factor)
    p_val = float(2.0 * stats.t.sf(abs(stat_hln), df=n - 1))
    return stat_hln, p_val


def simulate_reserve_cost(
    actual: np.ndarray,
    pred: np.ndarray,
    reserve_pct: float,
    standby_cost: float = 20.0,
    shortage_cost: float = 300.0,
) -> dict[str, float | int]:
    """Simulasikan kekurangan daya, kapasitas menganggur, dan biaya harian operasi pembangkit."""
    ready = pred * (1.0 + reserve_pct / 100.0)
    shortage = np.maximum(actual - ready, 0.0)
    idle = np.maximum(ready - actual, 0.0)
    n_hours = actual.size
    total_cost = float(idle.sum() * standby_cost + shortage.sum() * shortage_cost)
    return {
        "shortage_hours": int((shortage > 0).sum()),
        "shortage_pct": float((shortage > 0).mean() * 100.0),
        "max_shortage_mwh": float(shortage.max()),
        "mean_idle_mwh": float(idle.mean()),
        "daily_cost_usd": total_cost / max(n_hours / 24.0, 1.0),
    }


def reserve_cost_curve(
    actual: np.ndarray,
    pred: np.ndarray,
    standby_cost: float = 20.0,
    shortage_cost: float = 300.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Hitung kurva biaya harian untuk cadangan 0%–20% dan titik optimalnya."""
    grid = np.arange(0.0, 20.5, 0.5)
    costs = np.array([
        simulate_reserve_cost(actual, pred, r, standby_cost, shortage_cost)["daily_cost_usd"]
        for r in grid
    ])
    return grid, costs, float(grid[int(np.argmin(costs))])
