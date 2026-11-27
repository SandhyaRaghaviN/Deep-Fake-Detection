"""Robust system: decision rule, augmentation, XAI (no dataset or trained weights needed)."""
import numpy as np
import pytest

from research import augment as A
from research import robust as R
from research import xai
from research.models import mesonet as M

CFG = {"tau": 0.8, "blur_threshold": 300.0, "disagree_conf": 0.75}


def test_confident_sharp_image_gets_label():
    assert R.decide({"mesonet": 0.95}, CFG, sharp=2000, min_side=256).decision == "FAKE"
    assert R.decide({"mesonet": 0.03}, CFG, sharp=2000, min_side=256).decision == "REAL"


@pytest.mark.parametrize("scores,sharp,min_side,fragment", [
    ({"mesonet": 0.95}, 100, 256, "blurry"),
    ({"mesonet": 0.95}, 2000, 40, "too small"),
    ({"mesonet": 0.6}, 2000, 256, "Low confidence"),
    ({"mesonet": 0.97, "vit": 0.05}, 2000, 256, "disagree"),
])
def test_uncertain_reasons(scores, sharp, min_side, fragment):
    d = R.decide(scores, CFG, sharp=sharp, min_side=min_side)
    assert d.decision == "UNCERTAIN"
    assert any(fragment in r for r in d.reasons)


def test_invalid_image_and_no_models():
    assert R.decide({"mesonet": 0.9}, CFG, sharp=2000, min_side=256, image_valid=False).decision == "UNCERTAIN"
    assert R.decide({}, CFG, sharp=2000, min_side=256).decision == "UNCERTAIN"
    assert R.decide({"mesonet": float("nan")}, CFG, sharp=2000, min_side=256).decision == "UNCERTAIN"


def test_vectorised_rule_matches_scalar_rule():
    rng = np.random.default_rng(0)
    pm, pv, s = rng.random(200), rng.random(200), rng.uniform(0, 1000, 200)
    vec = R.decide_arrays({"mesonet": pm, "vit": pv}, CFG, s)
    one = [R.decide({"mesonet": a, "vit": b}, CFG, sharp=c, min_side=256).decision for a, b, c in zip(pm, pv, s)]
    assert list(vec) == one


def test_blur_lowers_sharpness():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    blurred = A.apply_op(img, "blur", np.random.default_rng(2))
    assert R.sharpness(blurred) < R.sharpness(img)


def test_random_degrade_shape_and_type():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    for _ in range(30):
        out = A.random_degrade(img, rng)
        assert out.shape == (256, 256, 3) and out.dtype == np.uint8


def test_regime_priority_and_clean():
    from research import fusion as F
    assert F.regime_from_flags({}) == "clean"
    assert F.regime_from_flags({"blurry": True, "noisy": True}) == "blurry"
    assert F.regime_from_flags({"low_resolution": True, "blurry": True}) == "low_resolution"
    assert F.regime_from_flags({"low_contrast": True}) == "low_light"


def test_regime_is_resolution_invariant():
    """Audit H1: a large upload of a sharp image must not be called 'blurry'."""
    import cv2
    from research import fusion as F
    th = {"sharpness_low": 876.0, "noise_high": 1e9, "blockiness_high": 1e9, "brightness_low": 0,
          "brightness_high": 255, "contrast_low": 0, "min_side_low": 256}
    rng = np.random.default_rng(6)
    img = cv2.GaussianBlur(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8), (0, 0), 0.6)
    assert F.regime_of(img, th) == "clean"
    big = cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_CUBIC)
    assert F.regime_of(big, th) == "clean"
    small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
    assert F.regime_of(small, th) == "low_resolution"


def test_fusion_fit_prefers_the_informative_model():
    from research import fusion as F
    rng = np.random.default_rng(5)
    n = 400
    y = rng.integers(0, 2, n)
    good = np.clip(y * 0.9 + 0.05 + rng.normal(0, 0.03, n), 0.01, 0.99)
    noise = rng.random(n)
    regimes = np.array(["noisy"] * 200 + ["jpeg"] * 200)
    pm = np.where(regimes == "noisy", noise, good)   # MesoNet useless on 'noisy'
    pv = np.where(regimes == "noisy", good, noise)   # ViT useless on 'jpeg'
    cfg = F.fit(pm, pv, y, regimes)
    assert cfg["regimes"]["noisy"]["w_mesonet"] <= 0.1
    assert cfg["regimes"]["jpeg"]["w_mesonet"] >= 0.9
    assert cfg["regimes"]["clean"].get("fallback") == "global"     # no clean samples -> global
    d = F.decide(pm, pv, regimes, cfg)
    truth = np.where(y == 1, "FAKE", "REAL")
    assert (d[d != "UNCERTAIN"] == truth[d != "UNCERTAIN"]).mean() > 0.95


def test_decide_uses_fusion_and_abstaining_regime():
    cfg = {**CFG, "fusion": {"regimes": {"clean": {"w_mesonet": 1.0, "tau": 0.8},
                                         "blurry": {"w_mesonet": 0.5, "tau": 1.0}}}}
    d = R.decide({"mesonet": 0.97, "vit": 0.40}, cfg, sharp=2000, min_side=256, regime="clean")
    assert d.fused and d.decision == "FAKE"           # weight 1.0 -> MesoNet only; ViT not confident
    # a confident second opinion is never silenced by a fitted weight of 1.0 (user report: AI-generated
    # scene, MesoNet REAL 0.91 vs ViT FAKE 0.999 was answered REAL)
    d = R.decide({"mesonet": 0.09, "vit": 0.999}, cfg, sharp=2000, min_side=256, regime="clean")
    assert d.decision == "UNCERTAIN" and any("disagree" in r for r in d.reasons)
    d = R.decide({"mesonet": 0.99, "vit": 0.99}, cfg, sharp=2000, min_side=256, regime="blurry")
    assert d.decision == "UNCERTAIN" and any("abstains" in r for r in d.reasons)


def test_domain_check():
    ok = dict(sharp=2000, min_side=256, domain_check=True)
    assert R.decide({"mesonet": 0.03}, CFG, face_area_ratio=0.45, **ok).decision == "REAL"
    d = R.decide({"mesonet": 0.03}, CFG, face_area_ratio=0.05, **ok)
    assert d.decision == "UNCERTAIN" and any("close-up" in r for r in d.reasons)
    d = R.decide({"mesonet": 0.03}, CFG, face_area_ratio=None, **ok)
    assert d.decision == "UNCERTAIN" and any("No face" in r for r in d.reasons)
    # without the check (e.g. a face crop) the ratio is ignored
    assert R.decide({"mesonet": 0.03}, CFG, sharp=2000, min_side=256, face_area_ratio=0.05).decision == "REAL"


def test_xai_maps_have_image_shape():
    det = M.MesoNetDetector.__new__(M.MesoNetDetector)
    det.model, det.temperature = M.Meso4().eval(), 1.0
    x = np.random.default_rng(4).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    g = xai.mesonet_gradcam(det, x, "FAKE")
    o = xai.occlusion(det.predict_fake_scores, x, "REAL", grid=4)
    assert g.heatmap.shape == o.heatmap.shape == (256, 256)
    assert 0 <= g.heatmap.min() and g.heatmap.max() <= 1
    assert xai.overlay(x, o).shape == x.shape
