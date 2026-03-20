"""Canny edge-based lineart extraction."""

from __future__ import annotations

import cv2
import numpy as np

from ..config import LineartConfig


def extract_lineart(
    image: np.ndarray,
    config: LineartConfig,
) -> np.ndarray:
    """Extract lineart from an image using Canny edge detection.

    For manga-to-photorealistic conversion, we intentionally soften the
    edges heavily. Sharp manga lines would force the ControlNet to
    reproduce the manga art style. Soft/blurred edges give just enough
    structural guidance while letting the diffusion model generate
    photorealistic textures and lighting.

    Args:
        image: Input image in BGR format.
        config: Lineart extraction configuration.

    Returns:
        Lineart image (white lines on black background), single channel.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Heavier blur before Canny to lose fine manga detail
    blur_k = max(config.blur_kernel, 5)
    if blur_k % 2 == 0:
        blur_k += 1
    gray = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)

    # Canny edge detection with higher thresholds to only capture major edges
    edges = cv2.Canny(gray, config.low_threshold, config.high_threshold)

    # Dilate then heavily blur the edges to make them soft guides
    # instead of crisp manga lines
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.GaussianBlur(edges, (7, 7), 2.0)

    return edges
