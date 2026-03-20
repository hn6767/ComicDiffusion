"""Depth estimation using Depth-Anything-V2-Small."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch

from ..config import DepthConfig

# Module-level model cache to avoid reloading per-panel
_depth_model: Optional[object] = None
_depth_processor: Optional[object] = None


def estimate_depth(
    image: np.ndarray,
    config: DepthConfig,
) -> np.ndarray:
    """Estimate depth map from an image using Depth-Anything-V2-Small.

    The model is loaded on first call and cached. Call unload_depth_model()
    after processing all panels to free GPU memory.

    Args:
        image: Input image in BGR format.
        config: Depth estimation configuration.

    Returns:
        Depth map as uint8 grayscale image (0=far, 255=near).
    """
    global _depth_model, _depth_processor

    if _depth_model is None:
        _depth_model, _depth_processor = _load_depth_model(config)

    # Convert BGR to RGB
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Prepare input
    from PIL import Image

    pil_image = Image.fromarray(rgb)
    inputs = _depth_processor(images=pil_image, return_tensors="pt")

    device = next(_depth_model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Run inference
    with torch.no_grad():
        outputs = _depth_model(**inputs)
        predicted_depth = outputs.predicted_depth

    # Interpolate to original size
    h, w = image.shape[:2]
    depth = torch.nn.functional.interpolate(
        predicted_depth.unsqueeze(1),
        size=(h, w),
        mode="bicubic",
        align_corners=False,
    ).squeeze()

    # Normalize to 0-255
    depth = depth.cpu().numpy()
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8) * 255
    depth = depth.astype(np.uint8)

    return depth


def _load_depth_model(config: DepthConfig):
    """Load Depth-Anything-V2-Small model."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(config.model_id)
    model = AutoModelForDepthEstimation.from_pretrained(
        config.model_id, torch_dtype=torch.float32
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    return model, processor


def unload_depth_model() -> None:
    """Unload the depth model to free GPU memory."""
    global _depth_model, _depth_processor

    if _depth_model is not None:
        del _depth_model
        _depth_model = None
    if _depth_processor is not None:
        del _depth_processor
        _depth_processor = None

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
