"""Compute device resolution (GPU-first default) and load-or-train model caching helpers."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")


def resolve_device(use_gpu: bool = True) -> dict[str, Any]:
    """Return compute device configuration, preferring CUDA GPU with safe CPU fallback."""
    cuda_available = False
    gpu_name = "CPU"
    vram_gb = 0.0

    if use_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                cuda_available = True
                gpu_name = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                vram_gb = round(props.total_memory / (1024**3), 1)
        except Exception:
            cuda_available = False

    cpu_threads = os.cpu_count() or 4
    return {
        "requested_gpu": use_gpu,
        "use_gpu": cuda_available,
        "torch_device": "cuda" if cuda_available else "cpu",
        "lgbm_device": "gpu" if cuda_available else "cpu",
        "xgb_device": "cuda" if cuda_available else "cpu",
        "cpu_threads": cpu_threads,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "label": (
            f"CUDA · {gpu_name} ({vram_gb:.1f} GB VRAM)"
            if cuda_available
            else f"CPU ({cpu_threads} threads, GPU fallback)"
        ),
    }


def load_or_train(
    model_path: Path,
    loader_fn: Callable[[Path], T],
    trainer_fn: Callable[[], T],
    saver_fn: Callable[[T, Path], None],
    force_retrain: bool = False,
    label: str = "Model",
) -> tuple[T, bool]:
    """Load an existing model artifact if present; otherwise train, persist, and return it.

    Returns a tuple of ``(artifact, was_trained)``.
    """
    model_path = Path(model_path)
    if model_path.exists() and not force_retrain:
        print(f"[CACHE] {label} ditemukan di {model_path.name}; memuat tanpa training ulang.")
        return loader_fn(model_path), False

    action = "melatih ulang (force_retrain=True)" if model_path.exists() else "belum ditemukan, memulai training"
    print(f"[TRAIN] {label} {action} -> {model_path.name}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = trainer_fn()
    saver_fn(artifact, model_path)
    print(f"[SAVED] {label} tersimpan di {model_path}")
    return artifact, True
