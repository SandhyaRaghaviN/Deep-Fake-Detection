"""Single Image Detection: robust REAL / FAKE / UNCERTAIN decision with explainability (XAI).

Pipeline: upload -> (optional face crop) -> 256px model input -> robust MesoNet (+ robust ViT)
-> decision rule (research/robust.py) -> Grad-CAM + occlusion maps for the predicted label.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st

from modules.face_detector import crop_face, detect_faces, draw_face_boxes
from modules.image_processor import load_image
from research import fusion as F
from research import robust as R
from research import xai
from utils.exceptions import DeepfakeAppError

from . import common as C

NAMES = {"mesonet": "MesoNet (robust)", "vit": "ViT-B/16 (robust head)"}


def _face_input(rgb, use_face: bool):
    """Returns (analysed region, info text, annotated upload or None, domain_check, face_area_ratio).
    Face detection always runs: it feeds the domain check (are we looking at a close-up face like
    the training data?). With cropping on, the largest face is cropped and the crop is in-domain."""
    try:
        res = detect_faces(rgb)
    except DeepfakeAppError as err:
        return rgb, f"Face detection failed ({err.user_message}); whole image analysed.", None, True, None
    if not res.found:
        return rgb, "No face found; whole image analysed.", None, True, None
    ratio = res.boxes[0].area / float(rgb.shape[0] * rgb.shape[1])
    boxes = draw_face_boxes(rgb, res.boxes)
    if not use_face:
        return (rgb, f"Whole image analysed (face cropping off). Largest face covers {ratio:.0%} of the image.",
                boxes, True, ratio)
    crop = crop_face(rgb, res.boxes[0], margin=0.25)
    return crop, f"{res.num_faces} face(s) found; the largest is analysed.", boxes, False, ratio


def render() -> None:
    C.page_header("Single Image Detection",
                  "Upload a face image. Robust detectors (trained with blur, noise, JPEG, low resolution and "
                  "low light) decide REAL, FAKE or UNCERTAIN, and heat maps show which regions drove the decision.")
    bundle = C.load_robust_detectors()
    cfg, dets = bundle["config"], bundle["detectors"]
    if cfg is None:
        st.info("The robust system is not calibrated yet. Run:\n\n```\npython scripts/phase8_robust_mesonet.py\n"
                "python scripts/phase9_calibrate_robust.py\n```")
        return
    if bundle["errors"]:
        with st.expander("Some models could not be loaded"):
            st.json(bundle["errors"])
    if not dets:
        st.error("No robust detector could be loaded.")
        return

    c1, c2 = st.columns([2, 1])
    up = c1.file_uploader("Image", type=["jpg", "jpeg", "png"])
    use_face = c2.toggle("Crop to detected face", value=False,
                         help="Off: the whole image is analysed (best for images that are already face crops). "
                              "On: the largest face found is cropped first; if none is found the whole image is used.")
    show_xai = c2.toggle("Explain the decision (XAI)", value=True)
    xai_vit = c2.toggle("Include ViT in occlusion map (slower, ~25 s)", value=False,
                        disabled=not (show_xai and "vit" in dets))
    if up is None:
        st.info("Upload an image to start.")
        return

    t_all = time.perf_counter()
    try:
        img = load_image(up.getvalue(), up.name)
    except DeepfakeAppError as err:
        st.markdown(C.decision_badge("UNCERTAIN", big=True), unsafe_allow_html=True)
        st.error(f"{err.user_message} {err.details or ''}")
        return

    region, face_info, annotated, domain_check, face_ratio = _face_input(img.rgb, use_face)
    x = R.model_input(region)
    sharp = R.sharpness(x)
    th = C.thresholds()
    regime = F.regime_of(region, th) if th is not None else None
    scores, ms = C.calibrated_scores(dets, x)
    d = R.decide(scores, cfg, sharp=sharp, min_side=min(region.shape[:2]), regime=regime,
                 domain_check=domain_check, face_area_ratio=face_ratio)
    total_ms = 1000 * (time.perf_counter() - t_all)

    st.divider()
    left, right = st.columns([1, 1.3])
    with left:
        st.markdown(C.decision_badge(d.decision, big=True), unsafe_allow_html=True)
        if d.score_fake is not None:
            m1, m2 = st.columns(2)
            m1.metric("REAL probability", f"{d.score_real:.1%}")
            m2.metric("FAKE probability", f"{d.score_fake:.1%}")
        if d.reasons:
            st.markdown("**Why UNCERTAIN**")
            for r in d.reasons:
                st.markdown(f"- {r}")
        if d.fused:
            w = cfg["fusion"]["regimes"][regime]["w_mesonet"]
            st.markdown(f"**Degradation-aware fusion** · estimated condition: **{regime.replace('_', ' ')}** · "
                        f"weights MesoNet {w:.0%} / ViT {1 - w:.0%} · threshold {d.tau_used:.0%}")
        st.caption(f"Answers REAL/FAKE when the combined confidence reaches the threshold and the image is sharp "
                   f"enough (sharpness ≥ {cfg['blur_threshold']:.0f}; this image: {sharp:.0f}). The condition is "
                   "estimated blindly from the pixels; weights and thresholds per condition were fitted on "
                   "validation images, clean and degraded.")
    with right:
        rows = [{"Model": NAMES.get(k, k), "Says": v["label"], "FAKE probability": round(v["fake_score"], 4),
                 "Confidence": round(v["confidence"], 4), "Time (ms)": round(ms[k], 1)}
                for k, v in d.per_model.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"Total time {total_ms:.0f} ms. Trained on DeepGuard close-up face swaps (inswapper_128). "
                   "Fully AI-generated images (diffusion/GAN scenes), other manipulation types and non-face "
                   "images are outside what the models were trained on: a REAL answer does not prove an "
                   "image is authentic.")

    a, b = st.columns(2)
    a.image(annotated if annotated is not None else img.rgb, caption=f"Upload ({img.width}x{img.height})",
            use_container_width=True)
    a.caption(face_info)
    b.image(x, caption="Model input (256x256)", use_container_width=True)

    if not show_xai:
        return
    st.divider()
    st.subheader("Explanation (XAI)")
    target = d.decision if d.decision in ("REAL", "FAKE") else ("FAKE" if (d.score_fake or 0) >= 0.5 else "REAL")
    st.caption(f"Both maps explain the label **{target}**"
               + ("" if d.decision != "UNCERTAIN" else " (the label the score leans towards)") + ".")
    with st.spinner("Computing heat maps..."):
        maps = []
        if "mesonet" in dets:
            maps.append(xai.mesonet_gradcam(dets["mesonet"], x, target))
        occ_models = [dets[k] for k in dets if k == "mesonet" or (k == "vit" and xai_vit)]

        def score_fn(batch):
            return np.mean([m.predict_fake_scores(batch) for m in occ_models], axis=0)

        occ = xai.occlusion(score_fn, x, target, grid=8)
        occ.method += " · " + " + ".join(NAMES[k] for k in dets if k == "mesonet" or (k == "vit" and xai_vit))
        maps.append(occ)
    cols = st.columns(len(maps))
    for col, hm in zip(cols, maps):
        col.image(xai.overlay(x, hm), caption=hm.method, use_container_width=True)
        if hm.signed:
            col.caption(f"Red: hiding this region lowers the {target} probability (it supports the decision). "
                        f"Blue: it argues against it.")
            top = hm.top_cells(3)
            col.caption("Most influential cells (row, col of 8x8): " + "; ".join(
                f"({t['row']},{t['col']}) −{t['score_drop']:.3f}" for t in top))
        else:
            col.caption(f"Bright: regions whose features push MesoNet towards {target}. {hm.note}")
    st.caption("Heat maps describe what the models respond to. They are not proof of manipulation.")
