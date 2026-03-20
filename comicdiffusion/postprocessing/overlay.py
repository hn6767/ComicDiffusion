"""Re-composite text/bubble regions onto diffused panels."""

from __future__ import annotations

import cv2
import numpy as np

from ..models import PanelData


def overlay_bubbles(panel: PanelData) -> np.ndarray:
    """Overlay original text regions back onto the diffused panel.

    Uses the text region masks to composite the original regions
    (with text) on top of the diffused result.

    Args:
        panel: Panel data with diffused image and bubble data.

    Returns:
        Final panel image with text regions re-overlaid.
    """
    # Start with diffused image, fall back to original
    base = panel.diffused if panel.diffused is not None else panel.image.copy()

    if not panel.bubbles:
        return base

    result = base.copy()
    h, w = result.shape[:2]

    for bubble in panel.bubbles:
        mask = bubble.mask

        # Ensure mask dimensions match the result
        if mask.shape[:2] != (h, w):
            continue

        # Feather the mask edges for smoother blending
        mask_float = mask.astype(np.float32)
        mask_blurred = cv2.GaussianBlur(mask_float, (7, 7), 2.0)
        mask_3ch = np.stack(
            [mask_blurred, mask_blurred, mask_blurred], axis=-1
        )

        # Ensure original and result have the same dimensions
        original = panel.image
        if original.shape[:2] != (h, w):
            original = cv2.resize(original, (w, h), interpolation=cv2.INTER_LANCZOS4)

        # Composite: result = original * mask + diffused * (1 - mask)
        result = (
            original.astype(np.float32) * mask_3ch
            + result.astype(np.float32) * (1.0 - mask_3ch)
        ).astype(np.uint8)

    return result
