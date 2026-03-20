"""Data models for the ComicDiffusion pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class BubbleData:
    """Data for a single speech bubble."""
    mask: np.ndarray              # Binary mask of the bubble region
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in panel coordinates
    crop: np.ndarray              # Original bubble image crop (with text)


@dataclass
class FaceData:
    """Data for a detected face."""
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in panel coordinates
    embedding: np.ndarray         # Face embedding vector
    cluster_id: int = -1          # Assigned character cluster ID


@dataclass
class PanelData:
    """Data for a single panel through the pipeline."""
    image: np.ndarray             # Original panel image (BGR)
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in page coordinates
    index: int                    # Panel index in reading order

    # Populated during processing
    bubbles: list[BubbleData] = field(default_factory=list)
    image_no_bubbles: Optional[np.ndarray] = None
    lineart: Optional[np.ndarray] = None
    depth_map: Optional[np.ndarray] = None
    faces: list[FaceData] = field(default_factory=list)
    diffused: Optional[np.ndarray] = None
    final: Optional[np.ndarray] = None


@dataclass
class PageData:
    """Data for a full page through the pipeline."""
    name: str
    image: np.ndarray             # Original full page image (BGR)
    panels: list[PanelData] = field(default_factory=list)
    result: Optional[np.ndarray] = None
