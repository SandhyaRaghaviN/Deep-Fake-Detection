"""Six synthetic image degradations at three severities (mild / moderate / severe).

All functions take and return uint8 RGB arrays and never touch files on disk.
Random noise is seeded per image (crc32 of the image id + degradation + level + global seed), so
every run produces identical degraded images.

Design choices (documented in the README)
    gaussian_blur      sigma 1.0 / 2.0 / 3.5 px (kernel = 6*sigma+1)
    gaussian_noise     additive, per-pixel per-channel sigma 8 / 16 / 30 (0-255 scale)
    jpeg_compression   re-encode at quality 50 / 25 / 10 (OpenCV libjpeg, 4:2:0)
    downscale          area-downscale by 0.50 / 0.33 / 0.20 and KEEP the small image
                       (128 / 85 / 51 px). Each consumer resizes it as it normally would, which is
                       how a low-resolution upload reaches a detector.
    brightness         multiply all channels by 0.70 / 0.50 / 0.30 (low-light direction)
    contrast           scale deviations from the image mean by 0.70 / 0.50 / 0.30 (washed out)
Brightness and contrast are varied in the reducing direction only (the common real-world case);
increases are not studied.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import cv2
import numpy as np

from . import config

LEVELS = ("mild", "moderate", "severe")


@dataclass(frozen=True)
class DegradationSpec:
    key: str
    name: str
    parameter: str
    unit: str
    values: dict  # level -> parameter value


SPECS: dict[str, DegradationSpec] = {
    "gaussian_blur": DegradationSpec("gaussian_blur", "Gaussian blur", "sigma", "px",
                                     {"mild": 1.0, "moderate": 2.0, "severe": 3.5}),
    "gaussian_noise": DegradationSpec("gaussian_noise", "Gaussian noise", "sigma", "intensity (0-255)",
                                      {"mild": 8.0, "moderate": 16.0, "severe": 30.0}),
    "jpeg_compression": DegradationSpec("jpeg_compression", "JPEG compression", "quality", "",
                                        {"mild": 50, "moderate": 25, "severe": 10}),
    "downscale": DegradationSpec("downscale", "Downscaling", "scale", "x",
                                 {"mild": 0.50, "moderate": 0.33, "severe": 0.20}),
    "brightness": DegradationSpec("brightness", "Brightness reduction", "factor", "x",
                                  {"mild": 0.70, "moderate": 0.50, "severe": 0.30}),
    "contrast": DegradationSpec("contrast", "Contrast reduction", "factor", "x",
                                {"mild": 0.70, "moderate": 0.50, "severe": 0.30}),
}
TYPES = tuple(SPECS)


def image_seed(image_id: str, key: str, level: str, seed: int = config.SEED) -> int:
    return zlib.crc32(f"{seed}|{image_id}|{key}|{level}".encode())


def gaussian_blur(rgb, sigma):
    k = int(2 * np.ceil(3 * sigma) + 1)
    return cv2.GaussianBlur(rgb, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)


def gaussian_noise(rgb, sigma, seed):
    rng = np.random.default_rng(seed)
    noisy = rgb.astype(np.float32) + rng.normal(0.0, sigma, rgb.shape).astype(np.float32)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def jpeg_compression(rgb, quality):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def downscale(rgb, scale):
    h, w = rgb.shape[:2]
    size = (max(8, int(round(w * scale))), max(8, int(round(h * scale))))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def brightness(rgb, factor):
    return np.clip(np.round(rgb.astype(np.float32) * factor), 0, 255).astype(np.uint8)


def contrast(rgb, factor):
    x = rgb.astype(np.float32)
    mean = x.mean()
    return np.clip(np.round(mean + (x - mean) * factor), 0, 255).astype(np.uint8)


def apply(rgb: np.ndarray, key: str, level: str, image_id: str = "") -> tuple[np.ndarray, dict]:
    """Apply one degradation. Returns (degraded image, metadata record)."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected uint8 RGB (H, W, 3)")
    spec = SPECS[key]
    value = spec.values[level]
    meta = {"degradation": key, "level": level, "parameter": spec.parameter, "value": value,
            "input_shape": f"{rgb.shape[1]}x{rgb.shape[0]}", "seed": None}
    if key == "gaussian_blur":
        out = gaussian_blur(rgb, value)
    elif key == "gaussian_noise":
        meta["seed"] = image_seed(image_id, key, level)
        out = gaussian_noise(rgb, value, meta["seed"])
    elif key == "jpeg_compression":
        out = jpeg_compression(rgb, value)
    elif key == "downscale":
        out = downscale(rgb, value)
    elif key == "brightness":
        out = brightness(rgb, value)
    elif key == "contrast":
        out = contrast(rgb, value)
    else:
        raise KeyError(key)
    meta["output_shape"] = f"{out.shape[1]}x{out.shape[0]}"
    return out, meta


def all_conditions() -> list[tuple[str, str]]:
    return [(k, lv) for k in TYPES for lv in LEVELS]


def conditions_table():
    import pandas as pd
    return pd.DataFrame([{"degradation": s.key, "name": s.name, "level": lv, "parameter": s.parameter,
                          "value": v, "unit": s.unit} for s in SPECS.values() for lv, v in s.values.items()])
