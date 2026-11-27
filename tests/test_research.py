"""Tests for the research pipeline (research/ package)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from research import config
from research import dataset as ds
from research import degradations as D
from research import evaluation as ev
from research import preprocessing as P
from research import quality as Q
from research import uncertainty as U

DATA = config.ROOT / "tests" / "data" / "astronaut.png"

# Clean-data thresholds (values as produced by scripts/phase5_calibrate_quality.py), fixed here so
# the tests do not depend on generated files.
TH = {"sharpness_low": 875.9, "noise_high": 4.255, "blockiness_high": 1.084, "brightness_low": 50.3,
      "brightness_high": 179.5, "contrast_low": 32.8, "contrast_cv_low": 0.253, "min_side_low": 256,
      "brightness_target": 113.1, "contrast_target": 56.9, "sharpness_target": 4385.9}


@pytest.fixture(scope="module")
def face():
    with Image.open(DATA) as im:
        return np.asarray(im.convert("RGB").resize((256, 256)))


# ------------------------------------------------------------------------------- degradations

@pytest.mark.parametrize("key,level", D.all_conditions())
def test_degradation_shape_dtype_and_input_untouched(face, key, level):
    before = face.copy()
    out, meta = D.apply(face, key, level, "img")
    assert out.dtype == np.uint8 and out.ndim == 3
    assert np.array_equal(face, before)
    assert meta["degradation"] == key and meta["level"] == level
    if key != "downscale":
        assert out.shape == face.shape


def test_noise_is_reproducible_and_image_specific(face):
    a = D.apply(face, "gaussian_noise", "moderate", "x")[0]
    b = D.apply(face, "gaussian_noise", "moderate", "x")[0]
    c = D.apply(face, "gaussian_noise", "moderate", "y")[0]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_downscale_keeps_small_image(face):
    sizes = [D.apply(face, "downscale", lv)[0].shape[0] for lv in D.LEVELS]
    assert sizes == [128, 84, 51] or sizes == [128, 85, 51]


@pytest.mark.parametrize("key,measure,direction", [
    ("gaussian_blur", "sharpness", -1), ("gaussian_noise", "noise_sigma", +1),
    ("jpeg_compression", "blockiness", +1), ("brightness", "brightness", -1),
    ("contrast", "contrast", -1)])
def test_severity_is_monotonic(face, key, measure, direction):
    vals = [Q.measure(D.apply(face, key, lv, "m")[0])[measure] for lv in D.LEVELS]
    assert all(direction * (b - a) > 0 for a, b in zip(vals, vals[1:])), vals


# ------------------------------------------------------------------------------- quality

def test_quality_flags_detect_synthetic_degradations(face):
    assert "noisy" in Q.assess(D.apply(face, "gaussian_noise", "severe", "q")[0], TH)["issues"]
    assert "blurry" in Q.assess(D.apply(face, "gaussian_blur", "moderate")[0], TH)["issues"]
    assert "jpeg_artifacts" in Q.assess(D.apply(face, "jpeg_compression", "severe")[0], TH)["issues"]
    assert "low_resolution" in Q.assess(D.apply(face, "downscale", "mild")[0], TH)["issues"]


def test_contrast_cv_separates_darkening_from_contrast_loss(face):
    cv0 = Q.measure(face)["contrast_cv"]
    dark = Q.measure(D.brightness(face, 0.5))["contrast_cv"]
    flat = Q.measure(D.contrast(face, 0.5))["contrast_cv"]
    assert abs(dark - cv0) < 0.05 * cv0 + 0.01
    assert flat < 0.7 * cv0


# ------------------------------------------------------------------------------- preprocessing

def test_pipelines_return_256_uint8(face):
    small = D.apply(face, "downscale", "severe")[0]
    for img in (face, small):
        fx, fops = P.fixed_pipeline(img, TH)
        ad, aops, _ = P.adaptive_pipeline(img, TH)
        assert fx.shape == ad.shape == (256, 256, 3)
        assert fx.dtype == ad.dtype == np.uint8
        assert aops


def test_fixed_pipeline_applies_same_operations_to_every_image(face):
    ops1 = [o.split("(")[0] for o in P.fixed_pipeline(face, TH)[1]]
    ops2 = [o.split("(")[0] for o in P.fixed_pipeline(D.apply(face, "gaussian_noise", "severe", "z")[0], TH)[1]]
    assert ops1 == ops2


@pytest.mark.parametrize("key,expected_op", [("gaussian_noise", "denoise"), ("gaussian_blur", "sharpen"),
                                              ("jpeg_compression", "deblock"), ("downscale", "resize"),
                                              ("contrast", "contrast"), ("brightness", "brightness")])
def test_adaptive_selects_matching_operation(face, key, expected_op):
    img = D.apply(face, key, "severe", "a")[0]
    ops = [o.split("(")[0] for o in P.adaptive_pipeline(img, TH)[1]]
    assert expected_op in ops, ops


def test_adaptive_does_not_receive_label_or_degradation():
    import inspect
    assert list(inspect.signature(P.adaptive_pipeline).parameters) == ["rgb", "th"]


# ------------------------------------------------------------------------------- uncertainty

def test_decide_single():
    d = U.decide_single([0.95, 0.05, 0.55, np.nan], tau=0.8)
    assert list(d) == ["FAKE", "REAL", "UNCERTAIN", "UNCERTAIN"]


def test_choose_threshold_respects_floor_and_coverage():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 1000)
    tau = U.choose_threshold(p, target_coverage=0.8, floor=0.6)
    assert tau >= 0.6
    assert abs((U.confidence(p) >= tau).mean() - 0.8) < 0.02


@pytest.mark.parametrize("kwargs,scores,fragment", [
    ({"image_valid": False}, {"a": 0.99, "b": 0.99}, "Invalid image"),
    ({"face_required": True, "face_found": False}, {"a": 0.99, "b": 0.99}, "No usable face"),
    ({}, {"a": float("nan"), "b": 0.99}, "invalid"),
    ({"residual_quality_flags": ["noisy", "blurry"]}, {"a": 0.99, "b": 0.99}, "quality"),
    ({}, {"a": 0.99, "b": 0.01}, "disagree"),
    ({}, {"a": 0.7, "b": 0.99}, "Low confidence"),
    ({"min_side": 40}, {"a": 0.99, "b": 0.99}, "too small"),
])
def test_decide_system_uncertain_reasons(kwargs, scores, fragment):
    d = U.decide_system(scores, {"a": 0.8, "b": 0.8}, **kwargs)
    assert d.decision == "UNCERTAIN"
    assert any(fragment.lower() in r.lower() for r in d.reasons), d.reasons


def test_decide_system_confident_agreement():
    d = U.decide_system({"a": 0.95, "b": 0.9}, {"a": 0.8, "b": 0.8}, residual_quality_flags=["noisy"])
    assert d.decision == "FAKE" and d.agreement and not d.reasons
    assert d.margin == pytest.approx(abs(2 * 0.925 - 1))


# ------------------------------------------------------------------------------- evaluation

def test_binary_and_selective_metrics():
    y = [0, 0, 1, 1]
    m = ev.binary_metrics(y, [0.1, 0.6, 0.9, 0.4])
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    s = ev.selective_metrics(y, ["REAL", "UNCERTAIN", "FAKE", "REAL"])
    assert s["n_uncertain"] == 1 and s["coverage"] == 0.75
    assert s["selective_accuracy"] == pytest.approx(2 / 3)
    assert s["effective_accuracy"] == 0.5 and s["n_incorrect"] == 1


def test_fit_temperature_recovers_scale():
    rng = np.random.default_rng(1)
    z_true = rng.normal(0, 2, 5000)
    y = (rng.uniform(size=5000) < 1 / (1 + np.exp(-z_true))).astype(int)
    assert ev.fit_temperature(y, 3 * z_true) == pytest.approx(3, rel=0.15)


# ------------------------------------------------------------------------------- dataset / splits

def test_leakage_groups_join_shared_faces_and_duplicates():
    meta = pd.DataFrame({"id": [0, 1, 2, 3], "source_identity": ["a", "b", "c", "x"],
                         "target_face": ["t1", "a", "t3", "t4"],
                         "real_file": ["r0", "r1", "r2", "r3"], "fake_file": ["f0", "f1", "f2", "f3"]})
    g, rep = ds.leakage_groups(meta, duplicate_pairs=[("r2", "r3")])
    assert g[0] == g[1]           # face "a" is source of pair 0 and target of pair 1
    assert g[2] == g[3]           # duplicate image link
    assert g[0] != g[2]
    assert rep.duplicate_links == 1


def test_assign_splits_deterministic_and_group_pure():
    groups = pd.Series(np.repeat(np.arange(200), 2)[:300], index=range(300))
    s1, s2 = ds.assign_splits(groups), ds.assign_splits(groups)
    assert s1.equals(s2)
    assert (pd.DataFrame({"g": groups, "s": s1}).groupby("g")["s"].nunique() == 1).all()


@pytest.mark.skipif(not config.SPLITS_CSV.exists(), reason="splits not generated")
def test_saved_splits_have_no_leakage():
    s = ds.load_splits()
    for col in ("pair_id", "group_id"):
        assert (s.groupby(col)["split"].nunique() == 1).all()
    faces = pd.concat([s[["split", "target_face"]].rename(columns={"target_face": "f"}),
                       s[["split", "source_identity"]].rename(columns={"source_identity": "f"})])
    assert (faces.drop_duplicates().groupby("f")["split"].nunique() == 1).all()
    counts = s.groupby(["split", "label"]).size().unstack()
    assert (counts[0] == counts[1]).all()


# ------------------------------------------------------------------------------- MesoNet port

@pytest.mark.skipif(not config.MESO4_DF_H5.exists(), reason="official weights not downloaded")
def test_mesonet_port_matches_keras_reference(face):
    import torch
    from research.models import meso_reference, mesonet

    det = mesonet.MesoNetDetector("pretrained")
    with torch.no_grad():
        port = float(det.model(mesonet.to_input([face]))[0])
    ref = meso_reference.keras_forward(face, h5_path=config.MESO4_DF_H5)
    assert port == pytest.approx(ref, abs=1e-5)
    assert det.predict_fake_scores([face])[0] == pytest.approx(1 - port, abs=1e-5)


def test_decide_system_without_models_is_uncertain():
    from research import uncertainty as U
    d = U.decide_system({}, {})
    assert d.decision == U.UNCERTAIN
    assert any("No detection model" in r for r in d.reasons)


def test_decide_system_missing_tau_does_not_crash():
    from research import uncertainty as U
    d = U.decide_system({"vit": 0.7}, {})
    assert d.decision == U.UNCERTAIN
