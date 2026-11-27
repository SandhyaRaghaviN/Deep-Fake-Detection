"""Evaluation metrics: binary classification, selective prediction (abstention) and calibration.

Conventions
    y_true      0 = REAL, 1 = FAKE (FAKE is the positive class for precision/recall/F1)
    fake_score  model score for FAKE in [0, 1]; NOT assumed to be a calibrated probability
    decision    "REAL" | "FAKE" | "UNCERTAIN"

Two views are always reported so uncertain predictions are never silently dropped:
    forced      every image gets REAL/FAKE by score >= 0.5 (classic metrics)
    selective   UNCERTAIN counts as abstention: coverage, selective accuracy, and accuracy where an
                abstention is scored as an error ("effective accuracy")
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from .config import UNCERTAIN


def binary_metrics(y_true, fake_score, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(fake_score, dtype=float)
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    try:
        auc = roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan
    except ValueError:
        auc = np.nan
    return {
        "n": int(len(y)), "invalid_scores": int((~valid).sum()),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "roc_auc": auc,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "pred_fake_rate": float(pred.mean()) if len(pred) else np.nan,
        "mean_fake_score": float(s.mean()) if len(s) else np.nan,
    }


def selective_metrics(y_true, decisions) -> dict:
    """decisions: array of "REAL"/"FAKE"/"UNCERTAIN"."""
    y = np.asarray(y_true).astype(int)
    d = np.asarray(decisions, dtype=object)
    n = len(d)
    accepted = d != UNCERTAIN
    pred = np.where(d == "FAKE", 1, 0)
    correct = accepted & (pred == y)
    wrong = accepted & (pred != y)
    n_acc = int(accepted.sum())
    return {
        "n": n,
        "n_real_decisions": int((d == "REAL").sum()),
        "n_fake_decisions": int((d == "FAKE").sum()),
        "n_uncertain": int((~accepted).sum()),
        "abstention_rate": float((~accepted).mean()) if n else np.nan,
        "coverage": float(accepted.mean()) if n else np.nan,
        "selective_accuracy": float(correct.sum() / n_acc) if n_acc else np.nan,
        "n_incorrect": int(wrong.sum()),
        "error_rate_overall": float(wrong.sum() / n) if n else np.nan,   # wrong & accepted / all
        "effective_accuracy": float(correct.sum() / n) if n else np.nan,  # abstain counted as miss
        "uncertain_on_real": int(((~accepted) & (y == 0)).sum()),
        "uncertain_on_fake": int(((~accepted) & (y == 1)).sum()),
    }


def risk_coverage_curve(y_true, fake_score, n_points: int = 101) -> dict:
    """Selective accuracy as the confidence threshold rises (images sorted by confidence)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(fake_score, dtype=float)
    conf = np.maximum(s, 1 - s)
    pred = (s >= 0.5).astype(int)
    order = np.argsort(-conf, kind="stable")
    correct = (pred == y)[order]
    cum = np.cumsum(correct) / np.arange(1, len(y) + 1)
    cov = np.arange(1, len(y) + 1) / len(y)
    idx = np.unique(np.clip(np.round(np.linspace(1, len(y), n_points)).astype(int) - 1, 0, len(y) - 1))
    return {"coverage": cov[idx], "selective_accuracy": cum[idx], "threshold": conf[order][idx]}


def expected_calibration_error(y_true, fake_score, n_bins: int = 15) -> float:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(fake_score, dtype=float)
    conf = np.maximum(s, 1 - s)
    pred = (s >= 0.5).astype(int)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def fit_temperature(y_true, fake_logits, grid=None) -> float:
    """Temperature scaling (Guo et al., 2017) fitted by NLL on validation logits."""
    y = np.asarray(y_true).astype(float)
    z = np.asarray(fake_logits, dtype=float)
    grid = grid if grid is not None else np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    best, best_nll = 1.0, np.inf
    for t in grid:
        p = 1 / (1 + np.exp(-z / t))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if nll < best_nll:
            best, best_nll = float(t), nll
    return best
