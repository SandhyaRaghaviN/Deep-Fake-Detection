"""Degradation-aware decision fusion (the proposed method).

Idea
    The phase-6 experiments showed that choosing PREPROCESSING from a blind degradation estimate
    does not reliably help (results R3). This module uses the same blind estimate for the DECISION
    instead: per estimated degradation regime it learns
        w_r    how much to trust MesoNet vs ViT:   p = w_r * p_MesoNet + (1 - w_r) * p_ViT
        tau_r  how confident the fused score must be before REAL / FAKE is answered
    The two architectures fail differently under degradation (a CNN on local texture, a ViT on
    global structure), so a fixed 50/50 average and one global threshold waste information.

Regime (blind; computed from pixels only, never from labels or the applied degradation)
    research/quality.py flags on the 256 px model input (low resolution from the raw size),
    mapped by priority:
        low_resolution > blurry > noisy > jpeg > low_light (dark / low contrast / bright) > clean
    The first matching flag wins, so every image has exactly one regime.

Fitting (mixed validation set only: clean + one degraded copy per image)
    w_r    grid 0, 0.05, ..., 1 minimising the negative log-likelihood of the fused score
    tau_r  smallest threshold reaching the target selective accuracy within the regime;
           if no threshold reaches it, tau_r = 1.0 (the regime always abstains -> UNCERTAIN)
    Regimes with fewer than MIN_N validation images use the global (all-images) values.
"""
from __future__ import annotations

import numpy as np

from . import quality as Q

REGIMES = ("low_resolution", "blurry", "noisy", "jpeg", "low_light", "clean")
_FLAG_TO_REGIME = (("low_resolution", "low_resolution"), ("blurry", "blurry"), ("noisy", "noisy"),
                   ("jpeg_artifacts", "jpeg"), ("dark", "low_light"), ("low_contrast", "low_light"),
                   ("bright", "low_light"))
MIN_N = 60
W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)


def regime_from_flags(flags: dict) -> str:
    for flag, regime in _FLAG_TO_REGIME:
        if flags.get(flag):
            return regime
    return "clean"


def regime_of(rgb_raw: np.ndarray, th: dict) -> str:
    """Blind regime: quality flags of the 256 px model input (what the detectors see, and the
    resolution the clean thresholds were calibrated at); low resolution from the raw size.
    Measuring at the upload's own resolution made every large photo 'blurry' (audit H1)."""
    import cv2
    h, w = rgb_raw.shape[:2]
    if (h, w) == (256, 256):
        x = rgb_raw
    else:
        interp = cv2.INTER_AREA if min(h, w) > 256 else cv2.INTER_LINEAR
        x = cv2.resize(rgb_raw, (256, 256), interpolation=interp)
    f = Q.flags(Q.measure(x), th)
    f["low_resolution"] = min(h, w) < th["min_side_low"]
    return regime_from_flags(f)


def _nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _tau(p, y, target):
    conf = np.maximum(p, 1 - p)
    for tau in np.round(np.arange(0.5, 0.9951, 0.005), 3):
        keep = conf >= tau
        if keep.sum() < 10:
            break
        if ((p[keep] >= .5).astype(int) == y[keep]).mean() >= target:
            return float(tau)
    return 1.0


def fit(p_meso, p_vit, y, regimes, target: float = 0.97, tau_floor: float = 0.6) -> dict:
    p_meso, p_vit, y, regimes = map(np.asarray, (p_meso, p_vit, y, regimes))

    def one(mask):
        w = min(W_GRID, key=lambda w: _nll(w * p_meso[mask] + (1 - w) * p_vit[mask], y[mask]))
        p = w * p_meso[mask] + (1 - w) * p_vit[mask]
        return {"w_mesonet": float(w), "tau": max(_tau(p, y[mask], target), tau_floor), "n_val": int(mask.sum())}

    out = {"target_selective_acc": target, "min_n": MIN_N, "global": one(np.ones(len(y), bool)), "regimes": {}}
    for r in REGIMES:
        m = regimes == r
        out["regimes"][r] = one(m) if m.sum() >= MIN_N else {**out["global"], "n_val": int(m.sum()),
                                                              "fallback": "global"}
    return out


def fused_score(p_meso, p_vit, regimes, fcfg: dict) -> np.ndarray:
    w = np.array([fcfg["regimes"][r]["w_mesonet"] for r in np.asarray(regimes)])
    return w * np.asarray(p_meso) + (1 - w) * np.asarray(p_vit)


def taus(regimes, fcfg: dict) -> np.ndarray:
    return np.array([fcfg["regimes"][r]["tau"] for r in np.asarray(regimes)])


def decide(p_meso, p_vit, regimes, fcfg: dict) -> np.ndarray:
    p = fused_score(p_meso, p_vit, regimes, fcfg)
    out = np.where(p >= 0.5, "FAKE", "REAL").astype(object)
    out[np.maximum(p, 1 - p) < taus(regimes, fcfg)] = "UNCERTAIN"
    return out
