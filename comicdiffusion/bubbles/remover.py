"""Bubble removal via OpenCV inpainting."""

from __future__ import annotations

import cv2
import numpy as np

from ..config import BubblesConfig
from ..models import BubbleData


def remove_bubbles(
    panel_image: np.ndarray,
    bubbles: list[BubbleData],
    config: BubblesConfig,
) -> np.ndarray:
    """Remove speech bubbles from a panel using inpainting.

    Uses OpenCV TELEA inpainting to fill in bubble regions. The result only
    needs to be "good enough" since bubbles will be re-overlaid after diffusion.

    Args:
        panel_image: Panel image in BGR format.
        bubbles: Detected bubble data with masks.
        config: Bubble configuration.

    Returns:
        Panel image with bubbles inpainted.
    """
    if not bubbles:
        return panel_image.copy()

    # Combine all bubble masks
    h, w = panel_image.shape[:2]
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    for bubble in bubbles:
        combined_mask = cv2.bitwise_or(combined_mask, bubble.mask * 255)

    # Dilate mask slightly to cover bubble borders
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined_mask = cv2.dilate(combined_mask, kernel, iterations=2)

    # Inpaint using TELEA algorithm
    result = cv2.inpaint(
        panel_image, combined_mask, config.inpaint_radius, cv2.INPAINT_TELEA
    )

    return result
