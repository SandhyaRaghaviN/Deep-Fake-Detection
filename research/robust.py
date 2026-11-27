"""Robust detection system: REAL / FAKE / UNCERTAIN with the degradation-trained models (phase 8).

Models   MesoNet robust (weights/checkpoints/meso4_robust_best.pt), and the ViT robust head
         (vit_robust_head.pt) when it exists. Temperatures are fitted on the MIXED validation set
         (clean + degraded), so scores stay meaningful on blurry, compressed or dark images.

Rule (all thresholds from scripts/phase9_calibrate_robust.py, validation data only), in order:
    1. image could not be read                               -> UNCERTAIN "invalid image"
    2. smallest side < MIN_SIDE_PX                           -> UNCERTAIN "image too small"
    3. sharpness of the model input < blur_threshold         -> UNCERTAIN "too blurry to judge"
       (the level below which validation accuracy fell under the target; milder blur is judged)
    4. two models, both confident (>= disagree_conf) but opposite labels
                                                              -> UNCERTAIN "models disagree"
    5. confidence of the combined score < tau                -> UNCERTAIN "low confidence"
    6. otherwise REAL (score < 0.5) or FAKE (score >= 0.5)
Combined score = mean of the models' calibrated FAKE probabilities.

Proposed method (phase 10, research/fusion.py): when both models and the fitted fusion exist, the
blind degradation regime of the image selects the MesoNet/ViT weights and the threshold (step 5
becomes: fused confidence < tau_regime -> UNCERTAIN; tau_regime = 1 means the regime abstains).
Step 4 (confident disagreement) stays active under fusion.
App only: a domain check (no face, or the face covers < 15 % of the image) -> UNCERTAIN.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from . import config
from . import quality as Q

ROBUST_JSON = config.RESULTS_DIR / "decision_config_robust.json"
MESO_CKPT = config.CHECKPOINT_DIR / "meso4_robust_best.pt"
VIT_CKPT = config.CHECKPOINT_DIR / "vit_robust_head.pt"
MIN_SIDE_PX = 64
SIDE = 256
# Domain check: DeepGuard training images are close-up face crops. On 300 validation images the
# largest Haar face covers >= 23.5 % of the frame (1st percentile; median 45 %); below 15 % the
# input is outside the training domain (e.g. a full-body scene or a screenshot).
MIN_FACE_AREA_RATIO = 0.15


def model_input(rgb: np.ndarray) -> np.ndarray:
    """What the detectors see: the image resized to 256x256 (bilinear), as in training."""
    if rgb.shape[:2] == (SIDE, SIDE):
        return rgb
    return cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)


def sharpness(rgb256: np.ndarray) -> float:
    """Laplacian variance of the 256x256 model input (low = blurry or upscaled from tiny)."""
    return Q.sharpness(Q.luma(rgb256))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def conf(p):
    p = np.asarray(p, dtype=float)
    return np.maximum(p, 1 - p)


@dataclass
class Decision:
    decision: str
    reasons: list[str] = field(default_factory=list)
    score_fake: float | None = None
    per_model: dict = field(default_factory=dict)
    sharpness: float | None = None
    regime: str | None = None
    fused: bool = False
    tau_used: float | None = None

    @property
    def score_real(self):
        return None if self.score_fake is None else 1 - self.score_fake

    def to_dict(self):
        return asdict(self)


def decide(scores: dict[str, float], cfg: dict, *, sharp: float | None, min_side: int | None,
           image_valid: bool = True, regime: str | None = None, domain_check: bool = False,
           face_area_ratio: float | None = None) -> Decision:
    """scores: model name -> calibrated FAKE probability. regime: blind degradation regime
    (research/fusion.py); with both models and a fitted "fusion" entry in cfg, the proposed
    degradation-aware fusion replaces the mean score and the global tau. The confident-disagreement
    rule always applies: a fitted weight of 1.0 for one model must not silence a confident second
    opinion on inputs unlike the validation data.
    domain_check: if True, face_area_ratio (largest face area / image area, None = no face found)
    below MIN_FACE_AREA_RATIO -> UNCERTAIN (input is not a close-up face like the training data)."""
    per = {k: {"fake_score": float(p), "label": "FAKE" if p >= 0.5 else "REAL", "confidence": float(conf(p))}
           for k, p in scores.items() if p is not None and np.isfinite(p)}
    fused = bool(regime and "fusion" in cfg and {"mesonet", "vit"} <= set(per))
    if fused:
        rc = cfg["fusion"]["regimes"][regime]
        mean_p = rc["w_mesonet"] * per["mesonet"]["fake_score"] + (1 - rc["w_mesonet"]) * per["vit"]["fake_score"]
        tau = rc["tau"]
    else:
        mean_p = float(np.mean([v["fake_score"] for v in per.values()])) if per else None
        tau = cfg["tau"]
    d = Decision("UNCERTAIN", score_fake=mean_p, per_model=per, sharpness=sharp)
    d.regime, d.fused, d.tau_used = regime, fused, tau
    if not image_valid:
        d.reasons.append("The image could not be read.")
        return d
    if not per:
        d.reasons.append("No detection model produced a valid output.")
        return d
    if domain_check:
        if face_area_ratio is None:
            d.reasons.append("No face was found. The models were trained only on close-up face photos, so "
                             "they cannot judge this image.")
        elif face_area_ratio < MIN_FACE_AREA_RATIO:
            d.reasons.append(f"The face fills only {face_area_ratio:.0%} of the image (training images: at least "
                             f"~24%). This is not a close-up face photo like the training data; try "
                             f"'Crop to detected face'.")
    if min_side is not None and min_side < MIN_SIDE_PX:
        d.reasons.append(f"Image too small to judge ({min_side}px; at least {MIN_SIDE_PX}px needed).")
    if sharp is not None and sharp < cfg["blur_threshold"]:
        d.reasons.append(f"Too blurry to judge reliably (sharpness {sharp:.0f} < {cfg['blur_threshold']:.0f}).")
    labels = {v["label"] for v in per.values()}
    if (len(per) > 1 and len(labels) > 1
            and all(v["confidence"] >= cfg["disagree_conf"] for v in per.values())):
        d.reasons.append("The models confidently disagree: "
                         + ", ".join(f"{k} says {v['label']} ({v['confidence']:.2f})" for k, v in per.items()) + ".")
    if tau >= 1.0:
        d.reasons.append(f"Images estimated as '{regime}' could not be judged reliably on validation data, "
                         "so the system abstains.")
    elif conf(mean_p) < tau:
        d.reasons.append(f"Low confidence: combined confidence {float(conf(mean_p)):.2f} < {tau:.2f}"
                         + (f" (threshold for '{regime}' images)" if fused else "") + ".")
    if not d.reasons:
        d.decision = "FAKE" if mean_p >= 0.5 else "REAL"
    return d


def decide_arrays(p_by_model: dict[str, np.ndarray], cfg: dict, sharp: np.ndarray) -> np.ndarray:
    """Vectorised version of decide() for evaluation (valid images of normal size)."""
    ps = np.stack(list(p_by_model.values()))
    mean_p = ps.mean(0)
    out = np.where(mean_p >= 0.5, "FAKE", "REAL").astype(object)
    unc = conf(mean_p) < cfg["tau"]
    unc |= sharp < cfg["blur_threshold"]
    if ps.shape[0] > 1:
        lab = ps >= 0.5
        unc |= (lab.any(0) & ~lab.all(0)) & (conf(ps) >= cfg["disagree_conf"]).all(0)
    out[unc] = "UNCERTAIN"
    return out


def load_config() -> dict | None:
    return json.loads(ROBUST_JSON.read_text()) if ROBUST_JSON.exists() else None
