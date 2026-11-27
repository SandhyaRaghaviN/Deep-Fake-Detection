"""
Image upload validation, decoding, RGB conversion and basic image statistics.

Design rules
------------
* The uploaded bytes are never modified. ``ImageData.original_bytes`` keeps
  them exactly as received, and ``ImageData.rgb`` is a decoded *copy*.
* Validation happens on two levels: the file extension, and the format
  actually decoded by Pillow (a ``.png`` that is really a GIF is rejected).
* Any decoding failure is turned into a ``CorruptedImageError`` with a clear
  user-facing message instead of a Pillow traceback.
"""

from __future__ import annotations

import hashlib
import io
import os
import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from utils.exceptions import (
    CorruptedImageError,
    ImageValidationError,
    UnsupportedFormatError,
)

# --------------------------------------------------------------------------- #
# Validation limits (application-level choices, documented in the README)
# --------------------------------------------------------------------------- #
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
SUPPORTED_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG"})  # Pillow format names
MAX_FILE_SIZE_BYTES: int = 20 * 1024 * 1024   # 20 MB
MIN_DIMENSION: int = 32                       # px, smaller images carry too little detail
MAX_PIXELS: int = 50_000_000                  # guards against decompression bombs


@dataclass
class ImageData:
    """A validated, decoded upload plus its metadata."""

    filename: str
    format: str                 # decoded format, e.g. "JPEG" or "PNG"
    original_mode: str          # Pillow mode before RGB conversion, e.g. "RGBA"
    width: int
    height: int
    file_size_bytes: int
    sha256: str                 # fingerprint of the original bytes (used in reports)
    original_bytes: bytes = field(repr=False)
    rgb: np.ndarray = field(repr=False)   # H x W x 3, uint8, RGB order
    exif_rotated: bool = False  # True if EXIF orientation was applied for display

    @property
    def pil(self) -> Image.Image:
        """A fresh PIL copy of the RGB image (callers may modify it freely)."""
        return Image.fromarray(self.rgb)

    @property
    def megapixels(self) -> float:
        return (self.width * self.height) / 1_000_000

    def metadata(self) -> dict:
        """Plain-dict summary used by the UI and the report generator."""
        return {
            "filename": self.filename,
            "format": self.format,
            "original_mode": self.original_mode,
            "width_px": self.width,
            "height_px": self.height,
            "megapixels": round(self.megapixels, 3),
            "file_size": format_file_size(self.file_size_bytes),
            "file_size_bytes": self.file_size_bytes,
            "exif_orientation_applied": self.exif_rotated,
            "sha256": self.sha256,
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def format_file_size(num_bytes: int) -> str:
    """Human-readable file size (e.g. ``'1.25 MB'``)."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB"):
        if size < 1024 or unit == "MB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} MB"  # unreachable, keeps type-checkers happy


def validate_extension(filename: str) -> str:
    """Return the lower-case extension or raise ``UnsupportedFormatError``."""
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported file type '{ext or 'none'}'. Please upload a JPG, JPEG or PNG image.",
            details=f"filename={filename!r}",
        )
    return ext


def _to_rgb(img: Image.Image) -> Image.Image:
    """Convert any Pillow mode to RGB.

    Transparent pixels (RGBA, LA, or palette images with transparency) are
    composited onto a white background. A plain ``convert('RGB')`` would turn
    them black, which would change what the classifier sees.
    """
    if img.mode == "RGB":
        return img
    if img.mode == "P" and "transparency" in img.info:
        img = img.convert("RGBA")
    if img.mode in ("RGBA", "LA"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img.convert("RGBA"), mask=img.convert("RGBA").getchannel("A"))
        return background
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        # 16-bit PNGs: scale to 8 bits before conversion.
        arr = np.asarray(img, dtype=np.float64)
        arr = (255.0 * (arr - arr.min()) / max(arr.max() - arr.min(), 1.0)).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    return img.convert("RGB")


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def load_image(file_bytes: bytes, filename: str) -> ImageData:
    """Validate and decode an uploaded image.

    Raises
    ------
    UnsupportedFormatError
        Wrong extension, or the decoded format is not JPEG/PNG.
    ImageValidationError
        Empty file, file too large, image too small or too large.
    CorruptedImageError
        The bytes cannot be decoded as an image.
    """
    validate_extension(filename)

    if not file_bytes:
        raise ImageValidationError("The uploaded file is empty.")
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ImageValidationError(
            f"The file is too large ({format_file_size(len(file_bytes))}). "
            f"The maximum is {format_file_size(MAX_FILE_SIZE_BYTES)}."
        )

    # Pass 1: verify() detects truncated or corrupted files without decoding pixels.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(file_bytes)) as probe:
                detected_format = probe.format
                probe.verify()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError(
            "The image resolution is too large to process safely.", details=str(exc)
        ) from exc
    except UnidentifiedImageError as exc:
        raise CorruptedImageError(
            "The file could not be recognised as an image. It may be corrupted "
            "or not actually a JPG/PNG file.",
            details=str(exc),
        ) from exc
    except Exception as exc:  # noqa: BLE001 - Pillow raises many different types
        raise CorruptedImageError(
            "The image file appears to be corrupted or truncated.", details=repr(exc)
        ) from exc

    if detected_format not in SUPPORTED_FORMATS:
        raise UnsupportedFormatError(
            f"The file content is {detected_format or 'unknown'}, not JPG or PNG. "
            "Please upload a genuine JPG/JPEG or PNG image.",
            details=f"extension={os.path.splitext(filename)[1]!r}, decoded={detected_format!r}",
        )

    # Pass 2: verify() leaves the image unusable, so re-open and fully decode.
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.load()
            original_mode = img.mode
            # EXIF tag 0x0112 = Orientation; 1 means "already upright".
            exif_rotated = img.getexif().get(0x0112, 1) not in (1, None)
            rgb_img = _to_rgb(ImageOps.exif_transpose(img) if exif_rotated else img)
    except Exception as exc:  # noqa: BLE001
        raise CorruptedImageError(
            "The image could not be decoded. The file may be damaged.", details=repr(exc)
        ) from exc

    width, height = rgb_img.size
    if min(width, height) < MIN_DIMENSION:
        raise ImageValidationError(
            f"The image is too small ({width}x{height} px). Both sides must be at "
            f"least {MIN_DIMENSION} px."
        )
    if width * height > MAX_PIXELS:
        raise ImageValidationError(
            f"The image is too large ({width}x{height} px). The maximum is "
            f"{MAX_PIXELS / 1e6:.0f} megapixels."
        )

    return ImageData(
        filename=filename,
        format=detected_format,
        original_mode=original_mode,
        width=width,
        height=height,
        file_size_bytes=len(file_bytes),
        sha256=hashlib.sha256(file_bytes).hexdigest(),
        original_bytes=file_bytes,
        rgb=np.array(rgb_img, dtype=np.uint8),
        exif_rotated=exif_rotated,
    )


# --------------------------------------------------------------------------- #
# Image statistics (brightness / contrast / sharpness analysis)
# --------------------------------------------------------------------------- #
def compute_image_statistics(rgb: np.ndarray) -> dict:
    """Descriptive statistics of an RGB uint8 image.

    Definitions
    -----------
    brightness_mean
        Mean of the luma channel (ITU-R BT.601 grayscale), from 0 to 255.
    contrast_rms
        RMS contrast: the standard deviation of luma, from 0 to about 127.5.
    sharpness_laplacian_var
        Variance of the Laplacian of luma, a common focus measure. Higher
        means more high-frequency detail. It is relative and only meaningful
        when comparing versions of the same image.
    mean_r / mean_g / mean_b
        Per-channel mean intensity, from 0 to 255.

    These are descriptive image-quality measures. They do not by themselves
    indicate whether an image is real or manipulated.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ImageValidationError("Expected an RGB image array of shape HxWx3.")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {
        "brightness_mean": float(gray.mean()),
        "contrast_rms": float(gray.std()),
        "sharpness_laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "mean_r": float(rgb[..., 0].mean()),
        "mean_g": float(rgb[..., 1].mean()),
        "mean_b": float(rgb[..., 2].mean()),
    }


def compute_histograms(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """256-bin intensity histograms for R, G, B and luma (counts per bin)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hist = lambda ch: cv2.calcHist([ch], [0], None, [256], [0, 256]).ravel()  # noqa: E731
    return {
        "Red": hist(rgb[..., 0].copy()),
        "Green": hist(rgb[..., 1].copy()),
        "Blue": hist(rgb[..., 2].copy()),
        "Luma": hist(gray),
    }
