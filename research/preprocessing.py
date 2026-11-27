"""Fixed and degradation-aware adaptive preprocessing.

Both pipelines return a 256 x 256 uint8 RGB image plus a list describing every operation applied,
so the selected operations can be saved alongside each prediction.

FIXED pipeline (identical operations and parameters for every image)
    1. resize          bicubic to 256 x 256 (no-op if already 256)
    2. jpeg_deblock    boundary-targeted smoothing of 8x8 block edges, strength 0.5
    3. denoise         bilateral filter d=7, sigmaColor=20 (noise sigma 8), sigmaSpace=3
    4. brightness      gain on luma so that mean luma = clean-validation median
    5. contrast        CLAHE on L (Lab), clipLimit=2.0, 8x8 tiles
    6. sharpen         unsharp mask, sigma=1.0, amount=0.5

ADAPTIVE pipeline (proposed). Analyse -> select -> apply -> re-analyse, in this order:
    low resolution  -> Lanczos upscale to 256 (careful resizing)
    JPEG artifacts  -> block-boundary deblocking, strength grows with measured blockiness
    noise           -> bilateral denoising, colour range proportional to estimated noise sigma
                       (non-local means was too slow on this CPU: 1-4 s per 256-px image)
    dark / bright   -> gamma correction moving mean luma to the clean-validation median
    low contrast    -> if std/mean is normal the cause is darkening -> gamma correction;
                       otherwise linear stretch toward the midpoint of the clean 1st-percentile and
                       median contrast; CLAHE (clip 1.5) only if contrast is still low afterwards
    blur            -> cautious unsharp mask (only if not noisy; amount capped at 0.8)
Selection uses ONLY the quality measures of the image itself and thresholds derived from clean
validation images. It never sees the ground-truth label or which degradation was applied.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import quality as Q

SIDE = 256


# ---------------------------------------------------------------------------------------------
# Elementary operations
# ---------------------------------------------------------------------------------------------

def resize_to(rgb, side=SIDE, method="bicubic"):
    if rgb.shape[:2] == (side, side):
        return rgb
    interp = {"bicubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4,
              "area": cv2.INTER_AREA, "bilinear": cv2.INTER_LINEAR}[method]
    return cv2.resize(rgb, (side, side), interpolation=interp)


def _boundary_weight(shape, width=1):
    """1.0 on pixels adjacent to an 8x8 JPEG block boundary, 0 elsewhere."""
    h, w = shape[:2]
    r = np.arange(h) % 8
    c = np.arange(w) % 8
    near_r = (r >= 8 - width) | (r < width)
    near_c = (c >= 8 - width) | (c < width)
    return (near_r[:, None] | near_c[None, :]).astype(np.float32)


def deblock(rgb, strength=0.6):
    """JPEG artifact reduction: blend a smoothed image in only along 8x8 block boundaries,
    plus a light global low-pass for ringing. strength in [0, 1]."""
    x = rgb.astype(np.float32)
    smooth = cv2.GaussianBlur(x, (0, 0), 1.0)
    wgt = (strength * _boundary_weight(rgb.shape))[..., None]
    out = x * (1 - wgt) + smooth * wgt
    out = cv2.addWeighted(out, 1 - 0.3 * strength, cv2.GaussianBlur(out, (0, 0), 0.6), 0.3 * strength, 0)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def denoise(rgb, sigma=8.0):
    """Edge-preserving denoising (bilateral filter); colour range scales with noise sigma.
    Non-local means was evaluated first but cost 1-4 s per 256-px image on this CPU."""
    return cv2.bilateralFilter(rgb, d=7, sigmaColor=float(2.5 * sigma), sigmaSpace=3.0)


def gain_to_mean(rgb, target):
    cur = Q.luma(rgb).mean()
    g = float(np.clip(target / max(cur, 1.0), 0.5, 3.0))
    return np.clip(rgb.astype(np.float32) * g, 0, 255).astype(np.uint8), g


def gamma_to_mean(rgb, target):
    """Choose gamma so that the mean luma moves to target (solved numerically on a LUT)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    hist /= hist.sum()
    levels = np.clip(np.arange(256) / 255.0, 1e-6, 1)
    lo, hi = 0.2, 5.0
    for _ in range(30):                                  # bisection on gamma (histogram-based)
        mid = (lo + hi) / 2
        m = 255.0 * float(hist @ np.power(levels, mid))
        if m > target:
            lo = mid
        else:
            hi = mid
    gamma = (lo + hi) / 2
    lut = np.clip(255.0 * np.power(np.arange(256) / 255.0, gamma), 0, 255).astype(np.uint8)
    return cv2.LUT(rgb, lut), gamma


def clahe(rgb, clip=2.0, tiles=8):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def contrast_stretch(rgb, target_std):
    x = rgb.astype(np.float32)
    mean, std = Q.luma(rgb).mean(), Q.luma(rgb).std()
    g = float(np.clip(target_std / max(std, 1.0), 1.0, 3.5))
    return np.clip(mean + (x - mean) * g, 0, 255).astype(np.uint8), g


def unsharp(rgb, sigma=1.0, amount=0.5):
    blur = cv2.GaussianBlur(rgb, (0, 0), sigma)
    return cv2.addWeighted(rgb, 1 + amount, blur, -amount, 0)


# ---------------------------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------------------------

def fixed_pipeline(rgb: np.ndarray, th: dict) -> tuple[np.ndarray, list[str]]:
    ops = []
    out = resize_to(rgb, method="bicubic"); ops.append("resize(bicubic,256)")
    out = deblock(out, 0.5); ops.append("deblock(strength=0.5)")
    out = denoise(out, 8); ops.append("denoise(bilateral,sigma=8)")
    out, g = gain_to_mean(out, th["brightness_target"]); ops.append(f"brightness(gain={g:.2f})")
    out = clahe(out, 2.0); ops.append("clahe(clip=2.0)")
    out = unsharp(out, 1.0, 0.5); ops.append("unsharp(s=1,a=0.5)")
    return out, ops


def adaptive_pipeline(rgb: np.ndarray, th: dict) -> tuple[np.ndarray, list[str], dict]:
    """Returns (image, operations, initial quality assessment)."""
    ops: list[str] = []
    first = Q.assess(rgb, th)
    q = first
    out = rgb

    if q["flag_low_resolution"]:
        out = resize_to(out, method="lanczos")
        ops.append(f"resize(lanczos,{q['min_side']}->{SIDE})")
        q = Q.assess(out, th)
    elif out.shape[:2] != (SIDE, SIDE):
        out = resize_to(out, method="area" if q["min_side"] > SIDE else "bicubic")
        ops.append("resize(standard)")
        q = Q.assess(out, th)

    if first["flag_jpeg_artifacts"]:
        excess = first["blockiness"] / th["blockiness_high"]
        s = float(np.clip(0.4 + 1.5 * (excess - 1), 0.4, 1.0))
        out = deblock(out, s)
        ops.append(f"deblock(strength={s:.2f})")
        q = Q.assess(out, th)

    if q["flag_noisy"]:
        sigma = float(np.clip(q["noise_sigma"], 3, 30))
        out = denoise(out, sigma)
        ops.append(f"denoise(bilateral,sigma={sigma:.1f})")
        q = Q.assess(out, th)

    if q["flag_dark"] or q["flag_bright"]:
        out, gamma = gamma_to_mean(out, th["brightness_target"])
        ops.append(f"brightness(gamma={gamma:.2f})")
        q = Q.assess(out, th)

    if q["flag_low_contrast"]:
        if q["contrast_cv"] >= th["contrast_cv_low"] and q["brightness"] < th["brightness_target"]:
            # std/mean is normal: the low spread comes from darkening, not a contrast loss
            out, gamma = gamma_to_mean(out, th["brightness_target"])
            ops.append(f"brightness(gamma={gamma:.2f})")
        else:
            target = (th["contrast_low"] + th["contrast_target"]) / 2
            out, g = contrast_stretch(out, target)
            ops.append(f"contrast(stretch x{g:.2f})")
        q = Q.assess(out, th)
        if q["flag_low_contrast"]:
            out = clahe(out, 1.5)
            ops.append("clahe(clip=1.5)")
            q = Q.assess(out, th)

    if q["flag_blurry"] and not q["flag_noisy"]:
        deficit = 1 - q["sharpness"] / max(th["sharpness_low"], 1e-6)
        amount = float(np.clip(0.3 + deficit, 0.3, 0.8))
        out = unsharp(out, 1.0, amount)
        ops.append(f"sharpen(unsharp,a={amount:.2f})")

    if not ops:
        ops.append("none")
    return out, ops, first
