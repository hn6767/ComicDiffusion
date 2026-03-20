"""VRAM monitoring and cleanup utilities."""

from __future__ import annotations

import gc
import logging

import torch

logger = logging.getLogger(__name__)


def get_vram_usage_mb() -> float:
    """Get current GPU VRAM usage in MB."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / (1024 * 1024)


def get_vram_total_mb() -> float:
    """Get total GPU VRAM in MB."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)


def log_vram(label: str = "") -> None:
    """Log current VRAM usage."""
    if not torch.cuda.is_available():
        return
    used = get_vram_usage_mb()
    total = get_vram_total_mb()
    logger.info(f"VRAM [{label}]: {used:.0f} MB / {total:.0f} MB ({used/total*100:.1f}%)")


def clear_vram() -> None:
    """Aggressively free GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_torch_dtype(dtype_str: str) -> torch.dtype:
    """Convert string dtype to torch dtype."""
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(dtype_str, torch.float16)
