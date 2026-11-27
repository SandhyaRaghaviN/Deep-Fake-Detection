"""Tests for modules/image_processor.py (upload validation, decoding, statistics)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from conftest import encode
from modules.image_processor import (
    MAX_FILE_SIZE_BYTES,
    compute_histograms,
    compute_image_statistics,
    format_file_size,
    load_image,
    validate_extension,
)
from utils.exceptions import (
    CorruptedImageError,
    ImageValidationError,
    UnsupportedFormatError,
)


# ----------------------------------------------------------------- valid input
def test_valid_jpeg(jpeg_bytes, rgb_array):
    data = load_image(jpeg_bytes, "photo.jpg")
    assert data.format == "JPEG"
    assert (data.width, data.height) == (160, 120)
    assert data.rgb.shape == (120, 160, 3) and data.rgb.dtype == np.uint8
    assert data.file_size_bytes == len(jpeg_bytes)


def test_valid_png_is_lossless(png_bytes, rgb_array):
    data = load_image(png_bytes, "photo.PNG")  # extension check is case-insensitive
    assert data.format == "PNG"
    np.testing.assert_array_equal(data.rgb, rgb_array)


def test_original_bytes_preserved(png_bytes):
    data = load_image(png_bytes, "x.png")
    assert data.original_bytes == png_bytes
    # Modifying the PIL copy must not touch the stored array.
    before = data.rgb.copy()
    pil = data.pil
    pil.paste((0, 0, 0), (0, 0, 10, 10))
    np.testing.assert_array_equal(data.rgb, before)


@pytest.mark.parametrize("mode", ["RGBA", "L", "P", "LA"])
def test_non_rgb_modes_converted(mode, rgb_array):
    img = Image.fromarray(rgb_array).convert(mode)
    data = load_image(encode(img, "PNG"), "x.png")
    assert data.original_mode == mode
    assert data.rgb.shape == (120, 160, 3)


def test_transparent_pixels_become_white():
    img = Image.new("RGBA", (64, 64), (255, 0, 0, 0))  # fully transparent red
    data = load_image(encode(img, "PNG"), "t.png")
    assert data.rgb[0, 0].tolist() == [255, 255, 255]


def test_metadata_fields(jpeg_bytes):
    meta = load_image(jpeg_bytes, "a.jpeg").metadata()
    for key in ("filename", "format", "width_px", "height_px", "file_size", "sha256"):
        assert key in meta
    assert len(meta["sha256"]) == 64


# ------------------------------------------------------- unsupported / invalid
@pytest.mark.parametrize("name", ["a.gif", "a.bmp", "a.webp", "a", "a.jpg.exe"])
def test_unsupported_extension(name):
    with pytest.raises(UnsupportedFormatError):
        validate_extension(name)


def test_content_format_mismatch_rejected(rgb_array):
    gif = encode(Image.fromarray(rgb_array), "GIF")
    with pytest.raises(UnsupportedFormatError):
        load_image(gif, "disguised.png")


def test_png_content_with_jpg_extension_accepted(png_bytes):
    # The decoded format decides; extension only needs to be in the allowed set.
    assert load_image(png_bytes, "x.jpg").format == "PNG"


def test_non_image_file_rejected():
    with pytest.raises(CorruptedImageError):
        load_image(b"this is just text, not an image", "notes.jpg")


def test_truncated_jpeg_rejected(jpeg_bytes):
    with pytest.raises(CorruptedImageError):
        load_image(jpeg_bytes[: len(jpeg_bytes) // 3], "broken.jpg")


def test_corrupted_png_rejected(png_bytes):
    corrupted = bytearray(png_bytes)
    corrupted[40:80] = b"\x00" * 40  # damage the IDAT chunk
    with pytest.raises(CorruptedImageError):
        load_image(bytes(corrupted), "broken.png")


def test_empty_file_rejected():
    with pytest.raises(ImageValidationError):
        load_image(b"", "empty.png")


def test_too_small_image_rejected():
    tiny = encode(Image.new("RGB", (10, 10)), "PNG")
    with pytest.raises(ImageValidationError, match="too small"):
        load_image(tiny, "tiny.png")


def test_oversized_file_rejected():
    with pytest.raises(ImageValidationError, match="too large"):
        load_image(b"\x00" * (MAX_FILE_SIZE_BYTES + 1), "huge.png")


# ------------------------------------------------------------------ statistics
def test_statistics_constant_image():
    grey = np.full((50, 50, 3), 128, dtype=np.uint8)
    s = compute_image_statistics(grey)
    assert s["brightness_mean"] == pytest.approx(128, abs=0.5)
    assert s["contrast_rms"] == pytest.approx(0, abs=1e-6)
    assert s["sharpness_laplacian_var"] == pytest.approx(0, abs=1e-6)


def test_histograms_sum_to_pixel_count(rgb_array):
    hists = compute_histograms(rgb_array)
    assert set(hists) == {"Red", "Green", "Blue", "Luma"}
    for h in hists.values():
        assert h.shape == (256,)
        assert h.sum() == rgb_array.shape[0] * rgb_array.shape[1]


def test_format_file_size():
    assert format_file_size(500) == "500 B"
    assert format_file_size(2048) == "2.00 KB"
    assert format_file_size(3 * 1024 * 1024) == "3.00 MB"
