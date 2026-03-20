"""Face detection using InsightFace."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from ..config import CharactersConfig
from ..models import FaceData

logger = logging.getLogger(__name__)

# Module-level model cache
_face_app: Optional[object] = None


def detect_faces(
    image: np.ndarray,
    config: CharactersConfig,
) -> list[FaceData]:
    """Detect faces in an image using InsightFace.

    Args:
        image: Input image in BGR format.
        config: Character detection configuration.

    Returns:
        List of FaceData with bounding boxes and embeddings.
    """
    global _face_app

    if _face_app is None:
        _face_app = _load_face_model(config)

    if _face_app is None:
        return []

    try:
        faces = _face_app.get(image)
    except Exception as e:
        logger.warning(f"Face detection failed: {e}")
        return []

    results = []
    for face in faces:
        if face.det_score < config.face_detection_threshold:
            continue

        # Convert bbox from [x1, y1, x2, y2] to [x, y, w, h]
        x1, y1, x2, y2 = face.bbox.astype(int)
        bbox = (x1, y1, x2 - x1, y2 - y1)

        # Get embedding
        embedding = face.normed_embedding if hasattr(face, "normed_embedding") else face.embedding

        results.append(FaceData(bbox=bbox, embedding=embedding))

    return results


def _load_face_model(config: CharactersConfig):
    """Load InsightFace model."""
    try:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name=config.model_name,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        app.prepare(ctx_id=0, det_size=(640, 640))
        logger.info("InsightFace model loaded successfully")
        return app
    except Exception as e:
        logger.warning(f"Could not load InsightFace: {e}")
        logger.warning("Face detection will be disabled")
        return None


def unload_face_model() -> None:
    """Unload the face model to free GPU memory."""
    global _face_app
    if _face_app is not None:
        del _face_app
        _face_app = None

    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
