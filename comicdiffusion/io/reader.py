"""Input reader for CBZ, CBR, PDF, and image files."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}


def read_input(path: Path) -> list[tuple[str, np.ndarray]]:
    """Read input file and return list of (page_name, image_bgr) tuples."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".cbz" or (suffix == ".zip"):
        return list(_read_cbz(path))
    elif suffix == ".cbr" or suffix == ".rar":
        return list(_read_cbr(path))
    elif suffix == ".pdf":
        return list(_read_pdf(path))
    elif suffix in IMAGE_EXTENSIONS:
        return _read_image(path)
    elif path.is_dir():
        return _read_directory(path)
    else:
        raise ValueError(f"Unsupported input format: {suffix}")


def _read_image(path: Path) -> list[tuple[str, np.ndarray]]:
    """Read a single image file."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return [(path.stem, img)]


def _read_directory(path: Path) -> list[tuple[str, np.ndarray]]:
    """Read all images from a directory, sorted by name."""
    pages = []
    for img_path in sorted(path.iterdir()):
        if img_path.suffix.lower() in IMAGE_EXTENSIONS:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is not None:
                pages.append((img_path.stem, img))
    if not pages:
        raise ValueError(f"No images found in directory: {path}")
    return pages


def _read_cbz(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Read pages from a CBZ (ZIP) archive."""
    with zipfile.ZipFile(path, "r") as zf:
        names = sorted(
            n for n in zf.namelist()
            if Path(n).suffix.lower() in IMAGE_EXTENSIONS
            and not Path(n).name.startswith(".")
        )
        for name in names:
            data = zf.read(name)
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                yield (Path(name).stem, img)


def _read_cbr(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Read pages from a CBR (RAR) archive."""
    import rarfile

    with rarfile.RarFile(str(path), "r") as rf:
        names = sorted(
            n for n in rf.namelist()
            if Path(n).suffix.lower() in IMAGE_EXTENSIONS
            and not Path(n).name.startswith(".")
        )
        for name in names:
            data = rf.read(name)
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                yield (Path(name).stem, img)


def _read_pdf(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Read pages from a PDF as rasterized images."""
    import fitz  # PyMuPDF

    doc = fitz.open(str(path))
    for i, page in enumerate(doc):
        # Render at 2x for quality
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
        # Convert RGB(A) to BGR
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        yield (f"page_{i:04d}", img)
    doc.close()
