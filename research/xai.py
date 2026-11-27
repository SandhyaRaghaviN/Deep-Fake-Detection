"""Explainability (XAI) for the research detectors.

Two complementary maps, both explaining the label the system predicted (REAL or FAKE):

Grad-CAM (MesoNet)
    Gradients of the target logit w.r.t. the 32x32x16 feature map of MesoNet's last conv block
    (output of its batch-norm, before the final 4x4 max-pool). Channel weights = spatially averaged
    gradients; CAM = ReLU(sum_k w_k A_k), normalised to [0, 1] and upsampled to the image.
    Shows where the network's own features respond in favour of the predicted label.

Occlusion sensitivity (model-agnostic, any detector or the ensemble)
    The image is divided into a grid; each cell is hidden (filled with the image mean) and the
    detector is re-run. sensitivity = score(original) - score(cell hidden), for the predicted label.
    Positive = the region supports the decision; negative = it argues against it.
    Cost: grid**2 + 1 forward passes (8x8 -> 65; ~1 s for MesoNet, ~25 s for the ViT on CPU).

Both maps are explanations of a model's behaviour, not proof of manipulation.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .models import mesonet as M


@dataclass
class HeatMap:
    method: str
    target_label: str
    heatmap: np.ndarray        # (H, W) in the input image's resolution
    signed: bool               # True for occlusion (values around 0), False for Grad-CAM ([0, 1])
    grid: np.ndarray | None = None
    note: str = ""

    def top_cells(self, k: int = 3) -> list[dict]:
        if self.grid is None:
            return []
        g = self.grid
        idx = np.argsort(g.ravel())[::-1][:k]
        return [{"row": int(i // g.shape[1]) + 1, "col": int(i % g.shape[1]) + 1,
                 "score_drop": round(float(g.ravel()[i]), 4)} for i in idx]


def mesonet_gradcam(detector: M.MesoNetDetector, rgb: np.ndarray, target_label: str) -> HeatMap:
    """Grad-CAM on MesoNet's last conv block for target_label ('REAL' or 'FAKE')."""
    model = detector.model
    model.eval()
    layer = model.b4[2]                                  # BN output of block 4: (N, 16, 32, 32)
    store = {}

    def hook(_m, _i, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    h = layer.register_forward_hook(hook)
    try:
        x = M.to_input([rgb])
        with torch.enable_grad():
            real_logit = model.forward_logit(x)[0]
            target = real_logit if target_label == "REAL" else -real_logit
            model.zero_grad(set_to_none=True)
            target.backward()
    finally:
        h.remove()
    act, grad = store["act"][0].detach(), store["grad"][0].detach()
    w = grad.mean(dim=(1, 2))
    cam = torch.relu((w[:, None, None] * act).sum(0)).numpy().astype(np.float32)
    degenerate = float(cam.max()) <= 0
    if not degenerate:
        cam /= cam.max()
    hm = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    return HeatMap("Grad-CAM (MesoNet, last conv block)", target_label, np.clip(hm, 0, 1), signed=False,
                   grid=cam, note="No region pushed the score towards this label." if degenerate else "")


def occlusion(score_fn, rgb: np.ndarray, target_label: str, grid: int = 8) -> HeatMap:
    """score_fn(list of RGB) -> FAKE scores. Explains target_label."""
    h, w = rgb.shape[:2]
    ys = [round(i * h / grid) for i in range(grid + 1)]
    xs = [round(j * w / grid) for j in range(grid + 1)]
    fill = rgb.reshape(-1, 3).mean(0).astype(np.uint8)
    batch = [rgb]
    for i in range(grid):
        for j in range(grid):
            im = rgb.copy()
            im[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = fill
            batch.append(im)
    p = np.asarray(score_fn(batch), dtype=float)
    if target_label == "REAL":
        p = 1 - p
    sens = (p[0] - p[1:]).reshape(grid, grid)
    hm = np.zeros((h, w), np.float64)
    for i in range(grid):
        for j in range(grid):
            hm[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = sens[i, j]
    return HeatMap(f"Occlusion sensitivity ({grid}x{grid})", target_label, hm, signed=True, grid=sens)


def overlay(rgb: np.ndarray, hm: HeatMap, alpha: float = 0.45) -> np.ndarray:
    from matplotlib import colormaps

    if hm.signed:
        m = float(np.abs(hm.heatmap).max()) or 1.0
        norm, cmap = (hm.heatmap / m + 1) / 2, "RdBu_r"
    else:
        norm, cmap = hm.heatmap, "inferno"
    col = colormaps[cmap](norm)[..., :3] * 255
    return np.clip((1 - alpha) * rgb + alpha * col, 0, 255).astype(np.uint8)
