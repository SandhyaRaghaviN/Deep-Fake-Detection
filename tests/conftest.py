"""Shared pytest fixtures.

Test images are generated in memory, except ``tests/data/astronaut.png``: a
public-domain NASA portrait (Eileen Collins), redistributed by scikit-image.
It is used as a real face for the face-detection tests.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = Path(__file__).parent / "data"
FACE_IMAGE_PATH = DATA_DIR / "astronaut.png"


def encode(img: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


@pytest.fixture
def rgb_array() -> np.ndarray:
    """Deterministic 120x160 RGB gradient image (no face)."""
    h, w = 120, 160
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([x * 255 // w, y * 255 // h, (x + y) * 255 // (w + h)], axis=-1).astype(np.uint8)


@pytest.fixture
def jpeg_bytes(rgb_array) -> bytes:
    return encode(Image.fromarray(rgb_array), "JPEG", quality=95)


@pytest.fixture
def png_bytes(rgb_array) -> bytes:
    return encode(Image.fromarray(rgb_array), "PNG")


@pytest.fixture
def face_rgb() -> np.ndarray:
    if not FACE_IMAGE_PATH.exists():
        pytest.skip(f"Test face image missing: {FACE_IMAGE_PATH}")
    return np.array(Image.open(FACE_IMAGE_PATH).convert("RGB"))
