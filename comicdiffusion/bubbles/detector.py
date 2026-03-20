"""Text region detection using EasyOCR for manga/comic panels.

Instead of detecting dialogue bubble shapes (which misses rectangular boxes,
irregular bubbles, etc.), this detects actual text regions directly.
This is agnostic of bubble shape — it finds all text regardless of container.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from ..config import BubblesConfig
from ..models import BubbleData

logger = logging.getLogger(__name__)

# Module-level EasyOCR reader cache
_ocr_reader: Optional[object] = None


def _get_ocr_reader():
    """Lazy-load EasyOCR reader (downloads model on first use)."""
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        logger.info("Loading EasyOCR model...")
        _ocr_reader = easyocr.Reader(
            ["en", "ja"],  # English + Japanese for manga
            gpu=False,     # Run on CPU to save VRAM for diffusion
        )
    return _ocr_reader


def detect_bubbles(
    panel_image: np.ndarray,
    config: BubblesConfig,
) -> list[BubbleData]:
    """Detect text regions in a panel image using EasyOCR.

    Finds all text in the image regardless of whether it's inside a speech
    bubble, caption box, sound effect, or floating text. Each text region
    gets expanded with padding to cover the surrounding bubble/box area,
    then a mask is created for inpainting and later re-overlay.

    Args:
        panel_image: Panel image in BGR format.
        config: Bubble detection configuration.

    Returns:
        List of BubbleData with masks and bounding boxes for text regions.
    """
    h, w = panel_image.shape[:2]
    panel_area = h * w
    max_area = int(panel_area * config.max_area_ratio)

    reader = _get_ocr_reader()

    # Convert BGR to RGB for EasyOCR
    rgb = cv2.cvtColor(panel_image, cv2.COLOR_BGR2RGB)

    # Detect text regions
    results = reader.readtext(rgb, paragraph=True)

    bubbles = []
    for result in results:
        bbox_points, text = result[0], result[1]

        # Convert polygon points to bounding rect
        pts = np.array(bbox_points, dtype=np.int32)
        x, y, bw, bh = cv2.boundingRect(pts)

        # Skip tiny detections (noise)
        area = bw * bh
        if area < config.min_area:
            continue
        if area > max_area:
            continue

        # Expand the bounding box with padding to capture the bubble/box
        # around the text (typically text has margin inside its container)
        pad_x = int(bw * 0.25)
        pad_y = int(bh * 0.35)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)
        bw_padded = x2 - x1
        bh_padded = y2 - y1

        # Try to find the actual bubble contour around the text region
        mask = _find_enclosing_region(panel_image, x1, y1, x2, y2, h, w)

        # Extract the crop from the original image
        crop = panel_image[y1:y2, x1:x2].copy()

        bubbles.append(
            BubbleData(
                mask=mask,
                bbox=(x1, y1, bw_padded, bh_padded),
                crop=crop,
            )
        )

    # Merge overlapping text regions
    bubbles = _merge_overlapping(bubbles, h, w)

    return bubbles


def _find_enclosing_region(
    image: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    h: int, w: int,
) -> np.ndarray:
    """Try to find the enclosing white region (bubble/box) around a text area.

    Uses flood-fill from the text region center on a binarized image.
    Falls back to a simple rectangular mask if no clear enclosing region is found.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # The text region center should be inside a white bubble
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    # Threshold to find white regions
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

    # Check if center is in a white region
    if binary[min(cy, h - 1), min(cx, w - 1)] > 0:
        # Flood fill from center to find the enclosing white region
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        filled = binary.copy()
        cv2.floodFill(filled, flood_mask, (cx, cy), 128, 10, 10)

        # Extract the filled region
        region_mask = (filled == 128).astype(np.uint8)

        # Check if the flood-filled region is reasonable size
        region_area = region_mask.sum()
        bbox_area = (x2 - x1) * (y2 - y1)
        if bbox_area * 0.5 < region_area < bbox_area * 5:
            return region_mask

    # Fallback: rectangular mask over the padded text region
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 1
    return mask


def _merge_overlapping(
    bubbles: list[BubbleData], h: int, w: int
) -> list[BubbleData]:
    """Merge text regions whose bounding boxes overlap significantly."""
    if len(bubbles) <= 1:
        return bubbles

    merged = True
    while merged:
        merged = False
        new_bubbles = []
        used = set()

        for i in range(len(bubbles)):
            if i in used:
                continue
            ax, ay, aw, ah = bubbles[i].bbox
            current_mask = bubbles[i].mask.copy()

            for j in range(i + 1, len(bubbles)):
                if j in used:
                    continue
                bx, by, bw, bh = bubbles[j].bbox

                # Check overlap
                ox = max(0, min(ax + aw, bx + bw) - max(ax, bx))
                oy = max(0, min(ay + ah, by + bh) - max(ay, by))
                overlap = ox * oy
                min_area = min(aw * ah, bw * bh)

                if overlap > min_area * 0.3:
                    # Merge
                    nx = min(ax, bx)
                    ny = min(ay, by)
                    nw = max(ax + aw, bx + bw) - nx
                    nh = max(ay + ah, by + bh) - ny
                    ax, ay, aw, ah = nx, ny, nw, nh
                    current_mask = cv2.bitwise_or(current_mask, bubbles[j].mask)
                    used.add(j)
                    merged = True

            # Rebuild crop for merged region
            crop = np.zeros((ah, aw, 3), dtype=np.uint8)
            src_y1 = max(0, ay)
            src_y2 = min(h, ay + ah)
            src_x1 = max(0, ax)
            src_x2 = min(w, ax + aw)

            new_bubbles.append(
                BubbleData(
                    mask=current_mask,
                    bbox=(ax, ay, aw, ah),
                    crop=crop,
                )
            )
            used.add(i)

        bubbles = new_bubbles

    return bubbles
