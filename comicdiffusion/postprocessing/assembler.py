"""Reassemble processed panels back into full page layout."""

from __future__ import annotations

import cv2
import numpy as np

from ..models import PageData


def assemble_page(page: PageData) -> np.ndarray:
    """Place processed panels back into the original page layout.

    Each panel's final image is placed at its original bounding box position
    on a copy of the original page. Areas outside panels are kept from
    the original page.

    Args:
        page: Page data with processed panels.

    Returns:
        Assembled full page image in BGR format.
    """
    result = page.image.copy()

    for panel in page.panels:
        final = panel.final if panel.final is not None else panel.image

        x, y, w, h = panel.bbox

        # Resize panel to fit its original bounding box if needed
        if final.shape[:2] != (h, w):
            final = cv2.resize(final, (w, h), interpolation=cv2.INTER_LANCZOS4)

        # Place panel back into page
        result[y : y + h, x : x + w] = final

    return result
