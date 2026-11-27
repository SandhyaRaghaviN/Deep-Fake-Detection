"""REAL / FAKE / UNCERTAIN decision rules.

UNCERTAIN is an inference-time abstention. The data has only two classes (REAL, FAKE); no model is
ever trained on an UNCERTAIN label.

Scores
    Each model's FAKE logit is temperature-scaled (one parameter, fitted on CLEAN validation data).
    The resulting scores are calibrated only for clean, in-distribution images; under degradation
    they are just scores. The UI states this.

Confidence and margin
    For two classes, confidence = max(p, 1 - p) and margin = |p_FAKE - p_REAL| = 2 * confidence - 1.
    A margin threshold m is therefore identical to a confidence threshold (1 + m) / 2. We keep one
    threshold per model (tau) and report both numbers.

Threshold selection (validation only)
    tau = the confidence value at which the model keeps TARGET_COVERAGE of CLEAN validation images,
    never below TAU_FLOOR (so a coin-flip prediction is never accepted).

Single-model rule (used in the experiment tables)
    invalid score -> UNCERTAIN; confidence < tau -> UNCERTAIN; else REAL/FAKE by p >= 0.5.

System rule (application and system-level experiment), in order:
    1. image validation failed                       -> UNCERTAIN "invalid image"
    2. face required but not found                   -> UNCERTAIN "no usable face"
    3. invalid model output (NaN/inf)                -> UNCERTAIN "invalid model output"
    4. image too small, or quality still insufficient after preprocessing
       (>= QUALITY_MAX_RESIDUAL_FLAGS flags)          -> UNCERTAIN "insufficient image quality"
    5. MesoNet and ViT disagree                       -> UNCERTAIN "models disagree"
    6. either model below its own tau                 -> UNCERTAIN "low confidence"
    7. otherwise the agreed label; reported score = mean of the two calibrated scores
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from . import config
from .config import UNCERTAIN

DECISION_JSON = config.RESULTS_DIR / "decision_config.json"
TARGET_COVERAGE = 0.80
TAU_FLOOR = 0.60
QUALITY_MAX_RESIDUAL_FLAGS = 2
MIN_SIDE_PX = 64


def confidence(p):
    p = np.asarray(p, dtype=float)
    return np.maximum(p, 1 - p)


def choose_threshold(fake_scores, target_coverage: float = TARGET_COVERAGE,
                     floor: float = TAU_FLOOR) -> float:
    conf = confidence(fake_scores)
    tau = float(np.quantile(conf, 1 - target_coverage))
    return max(tau, floor)


def decide_single(fake_scores, tau: float) -> np.ndarray:
    p = np.asarray(fake_scores, dtype=float)
    out = np.where(p >= 0.5, "FAKE", "REAL").astype(object)
    out[~np.isfinite(p)] = UNCERTAIN
    out[confidence(np.nan_to_num(p, nan=0.5)) < tau] = UNCERTAIN
    return out


@dataclass
class SystemDecision:
    decision: str
    reasons: list[str] = field(default_factory=list)
    score_fake: float | None = None
    score_real: float | None = None
    margin: float | None = None
    per_model: dict = field(default_factory=dict)
    agreement: bool | None = None

    def to_dict(self):
        return asdict(self)


def decide_system(model_scores: dict[str, float], taus: dict[str, float], *,
                  image_valid: bool = True, face_found: bool | None = None,
                  face_required: bool = False, residual_quality_flags: list[str] | None = None,
                  min_side: int | None = None) -> SystemDecision:
    reasons = []
    per_model = {}
    for name, p in model_scores.items():
        ok = p is not None and np.isfinite(p)
        per_model[name] = {
            "fake_score": float(p) if ok else None,
            "label": ("FAKE" if p >= 0.5 else "REAL") if ok else None,
            "confidence": float(confidence(p)) if ok else None,
            "tau": taus.get(name),
            "confident": bool(ok and confidence(p) >= taus.get(name, 1.0)),
        }
    valid_scores = [v["fake_score"] for v in per_model.values() if v["fake_score"] is not None]
    mean_p = float(np.mean(valid_scores)) if valid_scores else None
    labels = {v["label"] for v in per_model.values() if v["label"]}
    agreement = len(labels) == 1 if valid_scores else None

    if not image_valid:
        reasons.append("Invalid image: the file could not be validated.")
    if not model_scores:
        reasons.append("No detection model is available.")
    if face_required and face_found is False:
        reasons.append("No usable face was detected.")
    if len(valid_scores) < len(model_scores):
        reasons.append("A model produced an invalid (NaN/inf) output.")
    if min_side is not None and min_side < MIN_SIDE_PX:
        reasons.append(f"Image too small ({min_side}px < {MIN_SIDE_PX}px).")
    if residual_quality_flags is not None and len(residual_quality_flags) >= QUALITY_MAX_RESIDUAL_FLAGS:
        reasons.append("Insufficient image quality after preprocessing: " + ", ".join(residual_quality_flags) + ".")
    if agreement is False:
        reasons.append("The models disagree: " + ", ".join(f"{k} says {v['label']}" for k, v in per_model.items()) + ".")
    low = [k for k, v in per_model.items() if v["fake_score"] is not None and not v["confident"]]
    if low:
        reasons.append("Low confidence: " + ", ".join(
            f"{k} {per_model[k]['confidence']:.2f} < "
            + (f"{per_model[k]['tau']:.2f}" if per_model[k]["tau"] is not None else "no fitted threshold")
            for k in low) + ".")

    decision = UNCERTAIN if reasons else labels.pop()
    return SystemDecision(decision=decision, reasons=reasons,
                          score_fake=mean_p, score_real=None if mean_p is None else 1 - mean_p,
                          margin=None if mean_p is None else abs(2 * mean_p - 1),
                          per_model=per_model, agreement=agreement)


def save_decision_config(cfg: dict, path=DECISION_JSON):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2))


def load_decision_config(path=DECISION_JSON) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python scripts/phase3_thresholds.py")
    return json.loads(path.read_text())
