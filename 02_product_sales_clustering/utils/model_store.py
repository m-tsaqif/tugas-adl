"""Penyimpanan, pemuatan, seleksi guardrail, dan load-or-train grid 105 model Strata."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from sklearn.metrics import adjusted_rand_score

from shared.runtime import load_or_train
from utils import clustering_engine as ce

ALGORITHMS = ["kmeans", "kmedoids", "agglomerative", "dbscan", "fcm", "fcmdd"]


def run_key(rep: str, algorithm: str, k: int | None = None, extra: str | float | None = None) -> str:
    """Bentuk kunci unik konfigurasi model, mis. ``original|kmeans|3|``."""
    return f"{rep}|{algorithm}|{0 if algorithm == 'dbscan' else int(k)}|{'' if extra is None else extra}"


def key_label(key: str) -> str:
    """Ubah kunci konfigurasi menjadi label ringkas ramah baca."""
    rep, algo, k, extra = key.split("|")
    algo_name = ce.ALGORITHMS.get(algo, algo).split(" (")[0]
    param = f"eps p{extra}" if algo == "dbscan" else f"K={k}" + (f" · {extra}" if extra else "")
    return f"{algo_name} ({param}) · {ce.REPRESENTATIONS.get(rep, rep)}"


def _to_json_list(values, digits: int = 4):
    arr = np.asarray(values, dtype=float)
    out = np.round(arr, digits).astype(object)
    out[~np.isfinite(arr)] = None
    return out.tolist()


def _clean_scalar(value):
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else round(float(value), 6)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _center_distances(result: ce.ClusterResult, D: np.ndarray) -> np.ndarray:
    k = len(result.cluster_ids)
    if k == 0:
        return np.zeros((0, 0))
    if result.center_kind == "medoid":
        return D[np.ix_(result.medoids, result.medoids)]
    return ce.dtw_batch(np.repeat(result.centers, k, axis=0), np.tile(result.centers, (k, 1)), None).reshape(k, k)


def _pack(result: ce.ClusterResult, D: np.ndarray) -> dict:
    return {
        "labels": result.labels.astype(int).tolist(),
        "silhouette": _to_json_list(result.silhouette, 4),
        "dist_to_center": _to_json_list(result.dist_to_center, 4),
        "centers": _to_json_list(result.centers, 4),
        "center_kind": result.center_kind,
        "medoids": [int(m) for m in result.medoids],
        "cluster_ids": [int(c) for c in result.cluster_ids],
        "center_xy": _to_json_list(result.center_xy, 4),
        "center_dm": _to_json_list(_center_distances(result, D), 4),
        "membership": _to_json_list(result.membership, 4) if result.membership is not None else None,
        "eps": _clean_scalar(result.eps),
        "notes": list(result.notes),
        "metrics": {k: _clean_scalar(v) for k, v in result.metrics.items()},
        "n_iter": int(result.n_iter),
    }


def select_best(runs: dict, rep: str, n_products: int, cfg) -> tuple[str | None, pd.DataFrame]:
    """Pilih model terbaik per representasi yang lolos guardrail dan peringkat metrik tertinggi."""
    rows = []
    for key, run in runs.items():
        if not key.startswith(rep + "|"):
            continue
        m = run["metrics"]
        ok = (
            (m["Cluster"] or 0) >= cfg.MIN_CLUSTERS
            and (m["Balance"] or 0) >= cfg.MIN_BALANCE
            and (m["Noise"] or 0) / n_products <= cfg.MAX_NOISE_SHARE
            and m["Silhouette"] is not None
        )
        rows.append({
            "Kunci": key,
            "Lolos_guardrail": ok,
            **{c: m.get(c) for c in ["Silhouette", "DBI_MDS", "CHI_MDS", "Balance", "Cluster", "Noise", "Eta2_nol", "Waktu_s"]},
        })
    table = pd.DataFrame(rows)
    passed = table[table["Lolos_guardrail"]].copy()
    if passed.empty:
        return None, table
    ranked = pd.DataFrame(ce.rank_methods(passed.drop(columns="Lolos_guardrail").to_dict("records")))
    return str(ranked.iloc[0]["Kunci"]), ranked


def seed_stability(X: np.ndarray, D: np.ndarray, key: str, cfg, seeds=(42, 52, 62)) -> dict:
    """Ukur stabilitas partisi antar-seed dengan rata-rata Adjusted Rand Index (ARI)."""
    _, algo, k, _ = key.split("|")
    if algo in ("kmedoids", "agglomerative", "dbscan"):
        return {"ARI": None, "status": "deterministik (tidak bergantung seed)"}
    labels = [
        ce.run_clustering(X, D, algo, cfg.DISTANCE, k=int(k), fuzziness=cfg.FUZZINESS, seed=s, n_init=1).labels
        for s in seeds
    ]
    ari = float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(labels, 2)]))
    return {"ARI": round(ari, 4), "status": f"ARI {ari:.3f} " + ("(stabil)" if ari >= 0.75 else "(kurang stabil, < 0,75)")}


def build_model_results(
    W: np.ndarray,
    codes: np.ndarray,
    cfg,
    cache_dir: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Bangun seluruh grid 3 representasi × FastDTW × 6 algoritma (105 model)."""
    W = np.asarray(W, dtype=float)
    codes = np.asarray(codes).astype(str)
    started = time.time()
    spaces, runs, best, rankings, stability = {}, {}, {}, {}, {}

    for rep in cfg.REPRESENTATIONS:
        t0 = time.time()
        X = ce.represent(W, rep)
        D, note = ce.distance_matrix(X, cfg.DISTANCE, radius=cfg.FASTDTW_RADIUS, cache_dir=cache_dir)
        emb = ce.classical_mds(D, 5)
        log(f"[{rep}] matriks {ce.DISTANCES[cfg.DISTANCE]} {len(W)}×{len(W)} siap ({time.time() - t0:.1f} dtk · {note})")

        linkages = {}
        for lk in cfg.LINKAGES:
            res = ce.run_clustering(X, D, "agglomerative", cfg.DISTANCE, k=2, linkage_method=lk)
            linkages[lk] = {
                "Z": _to_json_list(res.linkage, 6),
                "leaves": dendrogram(res.linkage, no_plot=True, count_sort=True)["leaves"],
            }
        spaces[rep] = {
            "xy": _to_json_list(emb.coords[:, :2], 4),
            "explained": _to_json_list(emb.explained, 4),
            "kdist": _to_json_list(ce.kdistance(D, cfg.DBSCAN_MIN_SAMPLES), 4),
            "linkage": linkages,
            "note": note,
        }

        specs = [(a, k, None, {}) for a in ["kmeans", "kmedoids", "fcm", "fcmdd"] for k in cfg.K_GRID]
        specs += [("agglomerative", k, lk, {"linkage_method": lk}) for lk in cfg.LINKAGES for k in cfg.K_GRID]
        specs += [("dbscan", 0, p, {"min_samples": cfg.DBSCAN_MIN_SAMPLES, "eps_percentile": p}) for p in cfg.DBSCAN_EPS_PERCENTILES]

        for algo, k, extra, kwargs in specs:
            res = ce.run_clustering(
                X, D, algo, cfg.DISTANCE, k=max(k, 2), fuzziness=cfg.FUZZINESS,
                seed=cfg.RANDOM_STATE, n_init=cfg.KMEANS_N_INIT, **kwargs,
            )
            res = ce.evaluate(res, D, emb, W)
            runs[run_key(rep, algo, k, extra)] = _pack(res, D)

        best[rep], rankings[rep] = select_best(runs, rep, len(W), cfg)
        log(f"[{rep}] model terbaik: {best[rep]}")
        if best[rep]:
            stability[rep] = seed_stability(X, D, best[rep], cfg)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_products": int(W.shape[0]),
        "n_weeks": int(W.shape[1]),
        "total_sales": float(W.sum()),
        "data_digest": hashlib.sha256(np.ascontiguousarray(W).tobytes()).hexdigest()[:16],
        "distance": {
            "name": ce.DISTANCES[cfg.DISTANCE],
            "radius": cfg.FASTDTW_RADIUS,
            "notes": {rep: spaces[rep]["note"] for rep in spaces},
        },
        "config": {
            k: getattr(cfg, k)
            for k in [
                "REPRESENTATIONS", "K_GRID", "LINKAGES", "DBSCAN_MIN_SAMPLES",
                "DBSCAN_EPS_PERCENTILES", "FUZZINESS", "RANDOM_STATE",
                "MIN_BALANCE", "MAX_NOISE_SHARE", "MIN_CLUSTERS",
            ]
        },
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "runtime_s": round(time.time() - started, 1),
        "stability": stability,
    }
    return {
        "metadata": metadata,
        "codes": codes.tolist(),
        "W": W.astype(int if np.allclose(W, np.round(W)) else float).tolist(),
        "spaces": spaces,
        "runs": runs,
        "best": best,
    }


def metrics_table(results: dict) -> pd.DataFrame:
    """Konversi seluruh konfigurasi model dalam ``results`` menjadi DataFrame metrik."""
    rows = []
    for key, run in results["runs"].items():
        rep, algo, k, extra = key.split("|")
        m = run["metrics"]
        rows.append({
            "Representasi": ce.REPRESENTATIONS[rep],
            "Algoritma": ce.ALGORITHMS[algo],
            "K": int(k) if algo != "dbscan" else None,
            "Parameter": extra,
            **{c: m.get(c) for c in ["Silhouette", "DBI_MDS", "CHI_MDS", "Balance", "Cluster", "Noise", "Eta2_nol", "Waktu_s"]},
            "Terbaik": key in results["best"].values(),
            "Kunci": key,
        })
    return pd.DataFrame(rows)


def save_model_artifacts(results: dict, model_dir: Path, output_dir: Path) -> None:
    """Simpan artefak model ke ``model/`` dan tabel evaluasi metrik ke ``output/``."""
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in results.items() if not k.startswith("_")}
    (model_dir / "model_results.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (model_dir / "metadata.json").write_text(
        json.dumps({**results["metadata"], "best": results["best"]}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    labels = pd.DataFrame({"Product_Code": results["codes"]})
    for rep, key in results["best"].items():
        if key:
            labels[f"{rep}__{key.split('|', 1)[1].replace('|', '_')}"] = results["runs"][key]["labels"]
    labels.to_csv(model_dir / "label_model_terbaik.csv", index=False)
    metrics_table(results).to_csv(output_dir / "metrik_semua_model.csv", index=False)


def load_results(path: str | Path) -> dict:
    """Muat ``model_results.json`` dari folder model atau path file langsung."""
    p = Path(path)
    if p.is_dir():
        p = p / "model_results.json"
    return json.loads(p.read_text(encoding="utf-8"))


def load_or_train_grid(
    W: np.ndarray,
    codes: np.ndarray,
    cfg,
    force_retrain: bool = False,
) -> tuple[dict, bool]:
    """Cek keberadaan ``model/model_results.json``; muat langsung jika ada, atau latih ulang 105 model."""
    return load_or_train(
        model_path=cfg.RESULTS_FILE,
        loader_fn=load_results,
        trainer_fn=lambda: build_model_results(W, codes, cfg, cache_dir=cfg.CACHE_DIR),
        saver_fn=lambda res, _: save_model_artifacts(res, cfg.MODEL_DIR, cfg.OUTPUT_DIR),
        force_retrain=force_retrain,
        label="Strata FastDTW 105-Model Grid",
    )


def run_to_result(run: dict, space: dict, linkage_name: str | None = None) -> SimpleNamespace:
    """Ubah entri JSON satu konfigurasi menjadi objek hasil siap visualisasi."""
    to_arr = lambda v: np.array([np.nan if x is None else x for x in v], dtype=float) if v is not None else None
    centers = (
        np.array([[np.nan if x is None else x for x in row] for row in run["centers"]], dtype=float)
        if run["centers"]
        else np.empty((0, 0))
    )
    return SimpleNamespace(
        labels=np.asarray(run["labels"], dtype=int),
        silhouette=to_arr(run["silhouette"]),
        dist_to_center=to_arr(run["dist_to_center"]),
        centers=centers,
        center_kind=run["center_kind"],
        medoids=np.asarray(run["medoids"], dtype=int),
        cluster_ids=np.asarray(run["cluster_ids"], dtype=int),
        center_xy=np.array(run["center_xy"], dtype=float).reshape(-1, 2) if run["center_xy"] else np.empty((0, 2)),
        center_dm=np.array(run["center_dm"], dtype=float) if run["center_dm"] else np.zeros((0, 0)),
        membership=np.array(run["membership"], dtype=float) if run["membership"] is not None else None,
        linkage=np.array(space["linkage"][linkage_name]["Z"], dtype=float) if linkage_name else None,
        eps=run["eps"],
        notes=run["notes"],
        metrics={k: (np.nan if v is None else v) for k, v in run["metrics"].items()},
        n_iter=run["n_iter"],
        runtime=run["metrics"].get("Waktu_s") or 0.0,
    )
