"""Random degradation augmentation for robust training (training time only).

The fixed degradations in `degradations.py` (6 types x 3 levels) are the EVALUATION conditions.
Training draws continuous random parameters over a slightly wider range, so the model sees the whole
spectrum from clean to severe instead of the 18 exact test settings.

    p_clean = 0.25            image left clean (only flip / framing jitter)
    otherwise 1 operation, or 2 with probability 0.35, chosen from:
        blur        Gaussian sigma ~ U(0.3, 4.0) px
        noise       Gaussian sigma ~ U(2, 35) (0-255 scale)
        jpeg        quality ~ U(8, 95)
        downscale   scale ~ U(0.15, 0.9), then resized back to 256 (bilinear / area / cubic)
        brightness  factor ~ U(0.25, 1.35)
        contrast    factor ~ U(0.25, 1.25)
    always: horizontal flip p=0.5; framing jitter p=0.5 (random crop keeping 80-100% of the side,
            resized back), which covers tighter face crops such as a detector would produce.

Labels never change: a blurred REAL photo is still REAL. Images degraded beyond recognition push the
model towards 0.5, which the decision rule turns into UNCERTAIN.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import degradations as D

SIDE = 256
OPS = ("blur", "noise", "jpeg", "downscale", "brightness", "contrast")
_INTERP = (cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC)


def _resize(rgb, side=SIDE, interp=cv2.INTER_LINEAR):
    return cv2.resize(rgb, (side, side), interpolation=interp)


def apply_op(rgb: np.ndarray, op: str, rng: np.random.Generator) -> np.ndarray:
    if op == "blur":
        return D.gaussian_blur(rgb, float(rng.uniform(0.3, 4.0)))
    if op == "noise":
        return D.gaussian_noise(rgb, float(rng.uniform(2, 35)), int(rng.integers(1 << 31)))
    if op == "jpeg":
        return D.jpeg_compression(rgb, int(rng.integers(8, 96)))
    if op == "downscale":
        small = D.downscale(rgb, float(rng.uniform(0.15, 0.9)))
        return _resize(small, rgb.shape[0], _INTERP[int(rng.integers(len(_INTERP)))])
    if op == "brightness":
        return D.brightness(rgb, float(rng.uniform(0.25, 1.35)))
    if op == "contrast":
        return D.contrast(rgb, float(rng.uniform(0.25, 1.25)))
    raise KeyError(op)


def random_degrade(rgb: np.ndarray, rng: np.random.Generator, p_clean: float = 0.25) -> np.ndarray:
    """One training sample: uint8 RGB 256x256 in, uint8 RGB 256x256 out."""
    x = rgb
    if rng.random() < 0.5:                                   # framing jitter
        s = int(round(x.shape[0] * rng.uniform(0.80, 1.0)))
        y0 = int(rng.integers(0, x.shape[0] - s + 1))
        x0 = int(rng.integers(0, x.shape[1] - s + 1))
        x = _resize(x[y0:y0 + s, x0:x0 + s])
    if rng.random() < 0.5:
        x = x[:, ::-1]
    x = np.ascontiguousarray(x)
    if rng.random() < p_clean:
        return x
    n = 2 if rng.random() < 0.35 else 1
    for op in rng.choice(OPS, size=n, replace=False):
        x = apply_op(x, str(op), rng)
    if x.shape[:2] != (SIDE, SIDE):
        x = _resize(x)
    return x


def fixed_condition_set(images, ids, seed: int = 7):
    """Deterministic degraded copy per image: one of the 18 evaluation conditions, chosen per image.
    Small images (downscale) are resized back with bilinear, as the app does. Returns (images, conds)."""
    rng = np.random.default_rng(seed)
    conds = D.all_conditions()
    out, used = [], []
    for im, iid in zip(images, ids):
        k, lv = conds[int(rng.integers(len(conds)))]
        d, _ = D.apply(im, k, lv, image_id=str(iid))
        if d.shape[:2] != (SIDE, SIDE):
            d = _resize(d)
        out.append(d)
        used.append(f"{k}:{lv}")
    return out, used
