"""Experiment runner shared by the scripts and the Streamlit app.

For each evaluation image the runner builds every condition:
    A  original                     pipeline = none | fixed | adaptive  (clean-image sanity check)
    B  degraded (type, level)       pipeline = none
    C  degraded + fixed pipeline    pipeline = fixed
    D  degraded + adaptive pipeline pipeline = adaptive
and runs every detector on exactly the same images. Raw FAKE logits are stored; temperature
scaling and REAL/FAKE/UNCERTAIN decisions are applied later from validation-fitted settings.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import degradations as D
from . import preprocessing as P
from . import quality as Q

PIPELINES = ("none", "fixed", "adaptive")


@dataclass
class Variant:
    degradation: str      # "original" or a degradation key
    level: str            # "none" or mild/moderate/severe
    pipeline: str         # none / fixed / adaptive
    image: np.ndarray
    ops: str
    quality_in: dict      # assessment of the image entering the pipeline
    quality_out: dict     # assessment of the image the model sees
    preprocess_ms: float


def build_variants(rgb: np.ndarray, image_id: str, th: dict,
                   conditions: list[tuple[str, str]] | None = None) -> list[Variant]:
    conditions = conditions if conditions is not None else [("original", "none")] + D.all_conditions()
    out = []
    for key, level in conditions:
        base = rgb if key == "original" else D.apply(rgb, key, level, image_id)[0]
        q_in = Q.assess(base, th)
        out.append(Variant(key, level, "none", base, "", q_in, q_in, 0.0))
        t0 = time.perf_counter()
        fx, fops = P.fixed_pipeline(base, th)
        t1 = time.perf_counter()
        ad, aops, _ = P.adaptive_pipeline(base, th)
        t2 = time.perf_counter()
        out.append(Variant(key, level, "fixed", fx, ";".join(fops), q_in, Q.assess(fx, th), 1000 * (t1 - t0)))
        out.append(Variant(key, level, "adaptive", ad, ";".join(aops), q_in, Q.assess(ad, th), 1000 * (t2 - t1)))
    return out


QUALITY_COLS = ("sharpness", "noise_sigma", "blockiness", "brightness", "contrast", "min_side")


def variant_records(rel_path: str, label: int, pair_id: int, variants: list[Variant]) -> list[dict]:
    recs = []
    for v in variants:
        r = {"rel_path": rel_path, "label": label, "pair_id": pair_id, "degradation": v.degradation,
             "level": v.level, "pipeline": v.pipeline, "ops": v.ops, "preprocess_ms": v.preprocess_ms,
             "in_issues": ";".join(v.quality_in["issues"]), "in_n_flags": v.quality_in["n_flags"],
             "out_issues": ";".join(v.quality_out["issues"]), "out_n_flags": v.quality_out["n_flags"]}
        for c in QUALITY_COLS:
            r[f"in_{c}"] = v.quality_in[c]
            r[f"out_{c}"] = v.quality_out[c]
        recs.append(r)
    return recs


def run_models(detectors: dict, images: list[np.ndarray]) -> tuple[dict, dict]:
    """detectors: {name: obj with fake_logits(list)}. Returns logits and ms/image per model."""
    logits, ms = {}, {}
    for name, det in detectors.items():
        t0 = time.perf_counter()
        z = det.fake_logits(images)
        ms[name] = 1000 * (time.perf_counter() - t0) / max(len(images), 1)
        logits[name] = np.where(np.isfinite(z), z, np.nan)
    return logits, ms


def run_chunk(rows: pd.DataFrame, load_rgb, th: dict, detectors: dict) -> tuple[pd.DataFrame, dict]:
    recs, imgs = [], []
    for rel, label, pid in zip(rows["rel_path"], rows["label"], rows["pair_id"]):
        vs = build_variants(load_rgb(rel), rel, th)
        recs += variant_records(rel, int(label), int(pid), vs)
        imgs += [v.image for v in vs]
    logits, ms = run_models(detectors, imgs)
    df = pd.DataFrame(recs)
    for name, z in logits.items():
        df[f"logit_{name}"] = z
    return df, ms
