"""No-reference image-quality estimation.

Every measure is computed from the pixels alone. Nothing here knows which (if any) synthetic
degradation was applied, and REAL/FAKE labels are never used.

Measures (computed on the luma channel at the image's own resolution)
    sharpness       variance of the Laplacian (low = blurry)
    noise_sigma     Immerkaer (1996) fast noise estimate, restricted to the flattest 50% of pixels
                    so that edges and texture are not counted as noise
    blockiness      mean |step| across 8-px JPEG block boundaries / mean |step| elsewhere
                    (about 1.0 for uncompressed or high-quality images, > 1 for blocky JPEG)
    brightness      mean luma (0-255)
    contrast        RMS contrast = standard deviation of luma
    contrast_cv     std / mean of luma. Multiplicative darkening keeps this ratio, while a
                    contrast reduction lowers it, so it separates the two causes of low RMS contrast
    min_side        smallest image dimension in pixels

Flag thresholds come from the distribution of CLEAN validation images
(`calibrate_thresholds`): a measure is flagged when it falls outside the range typical of clean
data (for example noise above the 99th percentile of clean images). Labels are not used.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import config

THRESHOLDS_JSON = config.RESULTS_DIR / "quality_thresholds.json"
MODEL_INPUT_SIDE = 256

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def luma(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_32F, ksize=3).var())


def noise_sigma(gray: np.ndarray) -> float:
    conv = np.abs(cv2.filter2D(gray, cv2.CV_32F, _IMMERKAER, borderType=cv2.BORDER_REFLECT))[1:-1, 1:-1]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)[1:-1, 1:-1]
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)[1:-1, 1:-1]
    grad = np.hypot(gx, gy)
    flat = grad <= np.percentile(grad, 50)
    if flat.sum() < 16:
        flat = np.ones_like(flat, dtype=bool)
    return float(np.sqrt(np.pi / 2) * conv[flat].mean() / 6.0)


def blockiness(gray: np.ndarray) -> float:
    if min(gray.shape) < 24:
        return 1.0
    dh = np.abs(np.diff(gray, axis=1))          # step between column j and j+1
    dv = np.abs(np.diff(gray, axis=0))
    cols = np.arange(dh.shape[1])
    rows = np.arange(dv.shape[0])
    bh, bv = (cols % 8) == 7, (rows % 8) == 7    # steps across block boundaries 7|8, 15|16 ...
    boundary = (dh[:, bh].mean() + dv[bv, :].mean()) / 2
    inner = (dh[:, ~bh].mean() + dv[~bv, :].mean()) / 2
    return float(boundary / (inner + 1e-6))


def measure(rgb: np.ndarray) -> dict:
    g = luma(rgb)
    return {
        "sharpness": sharpness(g),
        "noise_sigma": noise_sigma(g),
        "blockiness": blockiness(g),
        "brightness": float(g.mean()),
        "contrast": float(g.std()),
        "contrast_cv": float(g.std() / max(g.mean(), 1.0)),
        "min_side": int(min(rgb.shape[:2])),
    }


# ---------------------------------------------------------------------------------------------
# Thresholds from clean validation data
# ---------------------------------------------------------------------------------------------

def calibrate_thresholds(clean_images, low_pct: float = 1.0, high_pct: float = 99.0) -> dict:
    import pandas as pd

    q = pd.DataFrame([measure(im) for im in clean_images])
    th = {
        "n_images": len(q),
        "percentiles": [low_pct, high_pct],
        "sharpness_low": float(np.percentile(q["sharpness"], low_pct)),
        "noise_high": float(np.percentile(q["noise_sigma"], high_pct)),
        "blockiness_high": float(np.percentile(q["blockiness"], high_pct)),
        "brightness_low": float(np.percentile(q["brightness"], low_pct)),
        "brightness_high": float(np.percentile(q["brightness"], high_pct)),
        "contrast_low": float(np.percentile(q["contrast"], low_pct)),
        "contrast_cv_low": float(np.percentile(q["contrast_cv"], low_pct)),
        "min_side_low": MODEL_INPUT_SIDE,
        # reference values used by corrections (targets = clean medians)
        "brightness_target": float(q["brightness"].median()),
        "contrast_target": float(q["contrast"].median()),
        "sharpness_target": float(q["sharpness"].median()),
        "clean_summary": q.describe(percentiles=[0.01, 0.5, 0.99]).round(4).to_dict(),
    }
    return th


def save_thresholds(th: dict, path: Path = THRESHOLDS_JSON) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(th, indent=2))


def load_thresholds(path: Path = THRESHOLDS_JSON) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python scripts/phase5_calibrate_quality.py")
    return json.loads(path.read_text())


def flags(q: dict, th: dict) -> dict:
    """Boolean degradation flags from measures and clean-data thresholds."""
    return {
        "low_resolution": q["min_side"] < th["min_side_low"],
        "jpeg_artifacts": q["blockiness"] > th["blockiness_high"],
        "noisy": q["noise_sigma"] > th["noise_high"],
        "dark": q["brightness"] < th["brightness_low"],
        "bright": q["brightness"] > th["brightness_high"],
        "low_contrast": q["contrast"] < th["contrast_low"],
        "blurry": q["sharpness"] < th["sharpness_low"],
    }


def assess(rgb: np.ndarray, th: dict) -> dict:
    q = measure(rgb)
    f = flags(q, th)
    return {**q, **{f"flag_{k}": v for k, v in f.items()},
            "n_flags": int(sum(f.values())), "issues": [k for k, v in f.items() if v]}
