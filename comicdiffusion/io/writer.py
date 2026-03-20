"""Output writer for images, CBZ, and PDF formats."""

from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np


def write_output(
    pages: list[tuple[str, np.ndarray]],
    output_path: Path,
    fmt: str = "auto",
    jpeg_quality: int = 95,
) -> None:
    """Write processed pages to the specified output format.

    Args:
        pages: List of (page_name, image_bgr) tuples.
        output_path: Output file or directory path.
        fmt: Output format - auto, png, jpg, cbz, pdf.
        jpeg_quality: JPEG quality (1-100).
    """
    output_path = Path(output_path)

    if fmt == "auto":
        fmt = _infer_format(output_path)

    if fmt == "cbz":
        _write_cbz(pages, output_path, jpeg_quality)
    elif fmt == "pdf":
        _write_pdf(pages, output_path)
    elif fmt in ("png", "jpg", "jpeg"):
        _write_images(pages, output_path, fmt, jpeg_quality)
    else:
        # Single image output
        if len(pages) == 1:
            _write_single_image(pages[0][1], output_path, jpeg_quality)
        else:
            _write_images(pages, output_path, "png", jpeg_quality)


def _infer_format(path: Path) -> str:
    """Infer output format from file extension."""
    suffix = path.suffix.lower()
    mapping = {
        ".cbz": "cbz",
        ".pdf": "pdf",
        ".png": "png",
        ".jpg": "jpg",
        ".jpeg": "jpg",
    }
    return mapping.get(suffix, "png")


def _write_single_image(
    img: np.ndarray, path: Path, jpeg_quality: int
) -> None:
    """Write a single image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    params = []
    if path.suffix.lower() in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    cv2.imwrite(str(path), img, params)


def _write_images(
    pages: list[tuple[str, np.ndarray]],
    output_path: Path,
    fmt: str,
    jpeg_quality: int,
) -> None:
    """Write pages as individual image files in a directory."""
    output_path.mkdir(parents=True, exist_ok=True)
    ext = "jpg" if fmt in ("jpg", "jpeg") else "png"
    params = []
    if ext == "jpg":
        params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]

    for name, img in pages:
        filepath = output_path / f"{name}.{ext}"
        cv2.imwrite(str(filepath), img, params)


def _write_cbz(
    pages: list[tuple[str, np.ndarray]],
    output_path: Path,
    jpeg_quality: int,
) -> None:
    """Write pages to a CBZ archive."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, (name, img) in enumerate(pages):
            _, buf = cv2.imencode(
                ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
            )
            zf.writestr(f"{i:04d}_{name}.jpg", buf.tobytes())


def _write_pdf(
    pages: list[tuple[str, np.ndarray]], output_path: Path
) -> None:
    """Write pages to a PDF."""
    import fitz  # PyMuPDF

    doc = fitz.open()
    for _name, img in pages:
        # Convert BGR to RGB
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        page = doc.new_page(width=w, height=h)
        # Insert image
        _, buf = cv2.imencode(".png", img)
        page.insert_image(fitz.Rect(0, 0, w, h), stream=buf.tobytes())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    doc.close()
