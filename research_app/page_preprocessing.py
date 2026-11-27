"""Preprocessing Comparison: degraded vs fixed vs adaptive on one image, with live model scores."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from research import degradations as D
from research import preprocessing as P
from research import quality as Q
from research import uncertainty as U

from . import common as C


def render() -> None:
    C.page_header("Preprocessing Comparison",
                  "Same degraded image, three treatments: none, the fixed pipeline, and the adaptive pipeline.")
    th, cfg = C.thresholds(), C.decision_config()
    if th is None:
        C.missing_note("quality_thresholds", "Preprocessing")
        return
    with st.expander("What each pipeline does", expanded=False):
        st.markdown(P.__doc__.replace("\n    ", "\n"))
    picked = C.pick_image("pre")
    if picked is None:
        return
    rgb, image_id, truth = picked
    c1, c2 = st.columns(2)
    key = c1.selectbox("Degradation", ["original"] + list(D.TYPES),
                       format_func=lambda k: "None (clean image)" if k == "original" else D.SPECS[k].name)
    level = c2.select_slider("Severity", D.LEVELS, value="moderate", disabled=key == "original")
    base = rgb if key == "original" else D.apply(rgb, key, level, image_id)[0]

    variants = {}
    for pipe in ("none", "fixed", "adaptive"):
        img, ops, ms = C.preprocess(base, pipe, th)
        variants[pipe] = (img, ops, ms, Q.assess(img, th))
    q_in = Q.assess(base, th)

    cols = st.columns(3)
    for col, (pipe, (img, ops, ms, q)) in zip(cols, variants.items()):
        col.image(img, caption=C.PIPE_NAMES[pipe], use_container_width=True)
        col.caption(f"{ms:.0f} ms · " + ", ".join(ops))
        col.caption("Residual flags: " + (", ".join(q["issues"]) or "none"))
    st.caption("Input flags detected by the adaptive analysis: " + (", ".join(q_in["issues"]) or "none")
               + (f" · ground truth: **{truth}**" if truth else ""))

    bundle = C.load_detectors()
    if cfg is None:
        C.missing_note("decision_config", "Model scores")
        return
    # a model is only scored once its validation temperature and threshold exist
    dets = {k: v for k, v in bundle["detectors"].items() if k in cfg["models"]}
    pending = [C.MODEL_NAMES[k] for k in bundle["detectors"] if k not in cfg["models"]]
    if pending:
        st.info("Loaded but not yet calibrated (thresholds are refitted by the pipeline shortly): "
                + ", ".join(pending))
    if not dets:
        return
    rows = []
    for pipe, (img, ops, ms, q) in variants.items():
        scores, _ = C.calibrated_scores(dets, img)
        r = {"Pipeline": C.PIPE_NAMES[pipe]}
        for k, p in scores.items():
            tau = cfg["models"][k]["tau"]
            r[f"{C.SHORT[k]} FAKE score"] = round(p, 4)
            r[f"{C.SHORT[k]} decision"] = U.decide_single([p], tau)[0]
        if {"mesonet_finetuned", "vit"} <= set(scores):
            d = U.decide_system({k: scores[k] for k in ("mesonet_finetuned", "vit")},
                                {k: cfg["models"][k]["tau"] for k in ("mesonet_finetuned", "vit")},
                                residual_quality_flags=q["issues"], min_side=q_in["min_side"])
            r["System decision"] = d.decision
        rows.append(r)
    df = pd.DataFrame(rows)

    def colour(v):
        if v in C.DECISION_STYLE:
            fg, bg, _ = C.DECISION_STYLE[v]
            return f"color:{fg};background-color:{bg};font-weight:600"
        return ""
    st.dataframe(df.style.map(colour), hide_index=True, use_container_width=True)
    st.caption("Single-model decisions use each model's validation threshold; the system decision adds model "
               "agreement and the residual-quality gate. One image is an illustration, not evidence: see "
               "Robustness Analysis for test-set results.")
