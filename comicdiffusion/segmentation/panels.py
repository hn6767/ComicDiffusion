"""Panel segmentation for manga/comic pages.

Primary: YOLOv5 model from Manga-Panel-Extractor (avans06/AdenzuMangaPanelExtractor).
Fallback: OpenCV contour-based detection.
"""

from __future__ import annotations

import warnings
import pathlib
from pathlib import Path

import cv2
import numpy as np

from ..config import SegmentationConfig
from ..models import PanelData


# ── YOLOv5 model singleton ──────────────────────────────────

_yolo_model = None

MODEL_PATH = Path(__file__).resolve().parents[2] / "Manga-Panel-Extractor" / "src" / "ai-models" / "2024-11-00" / "best.pt"


def _load_yolo():
    """Load the YOLOv5 manga panel detection model (lazy singleton)."""
    global _yolo_model
    if _yolo_model is not None:
        return _yolo_model

    import torch

    # Fix PosixPath issue on Windows
    temp = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath
    _yolo_model = torch.hub.load(
        'ultralytics/yolov5', 'custom',
        path=str(MODEL_PATH), trust_repo=True,
    )
    pathlib.PosixPath = temp
    return _yolo_model


def _preprocess_for_yolo(gray: np.ndarray) -> np.ndarray:
    """Gaussian blur + Laplacian (same as Manga-Panel-Extractor)."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.Laplacian(blurred, -1)


# ── Main entry point ─────────────────────────────────────────

def segment_panels(
    page_image: np.ndarray,
    config: SegmentationConfig,
    reading_order: str = "rtl",
    confidence_threshold: float = 0.9,
    use_yolo: bool = True,
) -> list[PanelData]:
    """Detect and extract panels from a comic page.

    Args:
        page_image: Full page image in BGR format.
        config: Segmentation configuration.
        reading_order: "rtl" for manga (right-to-left), "ltr" for western comics.
        confidence_threshold: Min confidence for YOLOv5 detections.
        use_yolo: If True, use YOLOv5 model. Falls back to OpenCV if model missing.

    Returns:
        List of PanelData with extracted panel images and bounding boxes.
    """
    h, w = page_image.shape[:2]

    bboxes = []
    if use_yolo and MODEL_PATH.exists():
        bboxes = _segment_yolo(page_image, confidence_threshold)

    # Fallback to OpenCV if YOLO found nothing or is disabled
    if not bboxes:
        bboxes = _segment_opencv(page_image, config)

    # Fallback: treat entire page as one panel
    if not bboxes:
        bboxes = [(0, 0, w, h)]

    # Sort in reading order
    bboxes = _sort_reading_order(bboxes, reading_order, page_width=w)

    # Extract panel images
    panels = []
    for i, (x, y, bw, bh) in enumerate(bboxes):
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + bw)
        y2 = min(h, y + bh)
        panel_img = page_image[y1:y2, x1:x2].copy()
        panels.append(PanelData(image=panel_img, bbox=(x1, y1, x2 - x1, y2 - y1), index=i))

    return panels


# ── YOLOv5 segmentation ─────────────────────────────────────

def _segment_yolo(
    page_bgr: np.ndarray,
    confidence_threshold: float = 0.9,
) -> list[tuple[int, int, int, int]]:
    """Run YOLOv5 panel detection. Returns list of (x, y, w, h) bboxes."""
    model = _load_yolo()
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    processed = _preprocess_for_yolo(gray)

    warnings.filterwarnings("ignore", category=FutureWarning)
    results = model(processed)
    warnings.filterwarnings("default", category=FutureWarning)

    bboxes = []
    for det in results.xyxy[0]:
        x1, y1, x2, y2, conf, cls = det.tolist()
        if conf < confidence_threshold:
            continue
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        bboxes.append((x1, y1, x2 - x1, y2 - y1))

    return bboxes


# ── OpenCV fallback ──────────────────────────────────────────

def _segment_opencv(
    page_image: np.ndarray,
    config: SegmentationConfig,
) -> list[tuple[int, int, int, int]]:
    """OpenCV contour-based panel detection (fallback)."""
    h, w = page_image.shape[:2]
    page_area = h * w
    min_area = int(page_area * config.min_panel_area_ratio)
    max_area = int(page_area * config.max_panel_area_ratio)

    gray = cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10
    )
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (config.border_thickness, config.border_thickness)
    )
    dilated = cv2.dilate(binary, kernel, iterations=2)
    closed = cv2.morphologyEx(
        dilated, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)),
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_bboxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        aspect = bw / bh if bh > 0 else 0
        if aspect > 10 or aspect < 0.1:
            continue
        raw_bboxes.append((x, y, bw, bh))

    return _merge_close_bboxes(raw_bboxes, config.merge_distance)


# ── Utilities ────────────────────────────────────────────────

def _merge_close_bboxes(
    bboxes: list[tuple[int, int, int, int]], distance: int
) -> list[tuple[int, int, int, int]]:
    """Merge bounding boxes that are within `distance` pixels of each other."""
    if not bboxes:
        return []

    merged = list(bboxes)
    changed = True
    while changed:
        changed = False
        new_merged = []
        used = set()
        for i in range(len(merged)):
            if i in used:
                continue
            x1, y1, w1, h1 = merged[i]
            for j in range(i + 1, len(merged)):
                if j in used:
                    continue
                x2, y2, w2, h2 = merged[j]
                if (
                    x1 - distance <= x2 + w2
                    and x2 - distance <= x1 + w1
                    and y1 - distance <= y2 + h2
                    and y2 - distance <= y1 + h1
                ):
                    nx = min(x1, x2)
                    ny = min(y1, y2)
                    nw = max(x1 + w1, x2 + w2) - nx
                    nh = max(y1 + h1, y2 + h2) - ny
                    x1, y1, w1, h1 = nx, ny, nw, nh
                    used.add(j)
                    changed = True
            new_merged.append((x1, y1, w1, h1))
            used.add(i)
        merged = new_merged

    return merged


def _sort_reading_order(
    bboxes: list[tuple[int, int, int, int]],
    reading_order: str,
    page_width: int,
) -> list[tuple[int, int, int, int]]:
    """Sort bounding boxes in reading order.

    For manga (RTL): top-to-bottom, right-to-left.
    For western (LTR): top-to-bottom, left-to-right.
    """
    if not bboxes:
        return []

    sorted_by_y = sorted(bboxes, key=lambda b: b[1])

    rows: list[list[tuple[int, int, int, int]]] = []
    current_row: list[tuple[int, int, int, int]] = [sorted_by_y[0]]
    current_row_bottom = sorted_by_y[0][1] + sorted_by_y[0][3]

    for bbox in sorted_by_y[1:]:
        x, y, w, h = bbox
        row_mid = (current_row[0][1] + current_row_bottom) / 2
        if y < row_mid:
            current_row.append(bbox)
            current_row_bottom = max(current_row_bottom, y + h)
        else:
            rows.append(current_row)
            current_row = [bbox]
            current_row_bottom = y + h
    rows.append(current_row)

    result = []
    for row in rows:
        if reading_order == "rtl":
            row.sort(key=lambda b: b[0], reverse=True)
        else:
            row.sort(key=lambda b: b[0])
        result.extend(row)

    return result
