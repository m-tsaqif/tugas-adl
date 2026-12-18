"""Implementasi FastDTW multiresolusi terakselerasi Numba dan matriks jarak."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import numpy as np
from numba import njit, prange, set_num_threads


@njit(cache=True)
def fastdtw_numba(a: np.ndarray, b: np.ndarray, radius: int = 2, return_path: bool = False):
    """Hitung jarak FastDTW univariat (akar jumlah selisih kuadrat di jalur optimal)."""
    n0 = len(a)
    if n0 != len(b) or n0 == 0 or radius < 1:
        return np.inf, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    max_levels = 16
    aa = np.zeros((max_levels, n0), dtype=np.float64)
    bb = np.zeros((max_levels, n0), dtype=np.float64)
    lengths = np.zeros(max_levels, dtype=np.int32)
    aa[0, :] = a
    bb[0, :] = b
    lengths[0] = n0
    nlevels = 1

    while lengths[nlevels - 1] >= radius + 2 and nlevels < max_levels:
        m = lengths[nlevels - 1] // 2
        if m < 1:
            break
        for q in range(m):
            aa[nlevels, q] = (aa[nlevels - 1, 2 * q] + aa[nlevels - 1, 2 * q + 1]) / 2.0
            bb[nlevels, q] = (bb[nlevels - 1, 2 * q] + bb[nlevels - 1, 2 * q + 1]) / 2.0
        lengths[nlevels] = m
        nlevels += 1

    path_i = np.zeros(2 * n0 + 2, dtype=np.int32)
    path_j = np.zeros(2 * n0 + 2, dtype=np.int32)
    path_len = 0
    final_cost = np.inf

    for level in range(nlevels - 1, -1, -1):
        n = lengths[level]
        mask = np.zeros((n, n), dtype=np.bool_)
        if level == nlevels - 1:
            mask[:, :] = True
        else:
            for t in range(path_len):
                base_i = path_i[t]
                base_j = path_j[t]
                for di in range(-radius, radius + 1):
                    ii = base_i + di
                    if ii < 0 or ii >= lengths[level + 1]:
                        continue
                    for dj in range(-radius, radius + 1):
                        jj = base_j + dj
                        if jj < 0 or jj >= lengths[level + 1]:
                            continue
                        for ai in range(2):
                            x = ii * 2 + ai
                            if x >= n:
                                continue
                            for bj in range(2):
                                y = jj * 2 + bj
                                if y < n:
                                    mask[x, y] = True
            mask[0, 0] = True
            mask[n - 1, n - 1] = True

        dp = np.full((n + 1, n + 1), np.inf, dtype=np.float64)
        move = np.zeros((n + 1, n + 1), dtype=np.int8)
        dp[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                if not mask[i - 1, j - 1]:
                    continue
                delta = aa[level, i - 1] - bb[level, j - 1]
                local_cost = delta * delta
                best = dp[i - 1, j]
                direction = 1
                if dp[i, j - 1] < best:
                    best = dp[i, j - 1]
                    direction = 2
                if dp[i - 1, j - 1] < best:
                    best = dp[i - 1, j - 1]
                    direction = 3
                dp[i, j] = best + local_cost
                move[i, j] = direction

        final_cost = dp[n, n]
        if not np.isfinite(final_cost):
            return np.inf, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

        i, j = n, n
        p = 0
        while i > 0 and j > 0:
            path_i[p] = i - 1
            path_j[p] = j - 1
            p += 1
            direction = move[i, j]
            if direction == 1:
                i -= 1
            elif direction == 2:
                j -= 1
            elif direction == 3:
                i -= 1
                j -= 1
            else:
                return np.inf, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

        for t in range(p // 2):
            path_i[t], path_i[p - 1 - t] = path_i[p - 1 - t], path_i[t]
            path_j[t], path_j[p - 1 - t] = path_j[p - 1 - t], path_j[t]
        path_len = p

    distance = np.sqrt(final_cost)
    if return_path:
        return distance, path_i[:path_len].copy(), path_j[:path_len].copy()
    return distance, path_i[:0], path_j[:0]


@njit(parallel=True, cache=True)
def _all_pairs_fastdtw(X: np.ndarray, radius: int):
    n = X.shape[0]
    distances = np.zeros((n, n), dtype=np.float64)
    for i in prange(n):
        for j in range(i + 1, n):
            distance, _, _ = fastdtw_numba(X[i], X[j], radius, False)
            distances[i, j] = distance
            distances[j, i] = distance
    return distances


def compute_distance_matrix(X: np.ndarray, radius: int = 2, n_threads: int | None = None) -> np.ndarray:
    """Hitung matriks jarak FastDTW simetris secara paralel untuk seluruh produk."""
    values = np.ascontiguousarray(X, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError("X harus berupa matriks produk × minggu yang valid.")
    threads = int(n_threads) if n_threads else max(1, os.cpu_count() or 4)
    set_num_threads(threads)
    distances = _all_pairs_fastdtw(values, int(radius))
    np.fill_diagonal(distances, 0.0)
    return distances


def data_digest(X: np.ndarray) -> str:
    """Hasilkan hash singkat untuk identifikasi cache matriks jarak."""
    return hashlib.sha256(np.ascontiguousarray(X, dtype="<f8").tobytes()).hexdigest()[:16]


def load_or_compute_distance_matrix(
    X: np.ndarray,
    radius: int,
    cache_dir: str | Path,
    reuse_cache: bool = True,
    n_threads: int | None = None,
) -> tuple[np.ndarray, Path, bool]:
    """Muat matriks jarak dari cache jika cocok, atau hitung lalu simpan."""
    folder = Path(cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    cache_path = folder / f"fastdtw_{data_digest(X)}_r{int(radius)}.npy"
    if reuse_cache and cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape == (len(X), len(X)) and np.isfinite(cached).all():
            return cached, cache_path, True
        cache_path.unlink(missing_ok=True)
    distances = compute_distance_matrix(X, radius=radius, n_threads=n_threads)
    np.save(cache_path, distances)
    return distances, cache_path, False
