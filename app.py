"""Research application: Degradation-Aware Adaptive Preprocessing for Robust Deepfake Detection.

    streamlit run app.py

Single Image Detection uses the robust (degradation-trained) detectors with REAL / FAKE /
UNCERTAIN decisions and Grad-CAM + occlusion explanations (research/robust.py, research/xai.py).
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Deepfake Robustness Research", page_icon="🔬", layout="wide")

from research_app import (  # noqa: E402
    page_dashboard, page_dataset, page_degradation, page_fusion, page_models, page_preprocessing,
    page_results, page_robustness, page_single_image,
)

PAGES = {
    "Research Dashboard": page_dashboard.render,
    "Single Image Detection": page_single_image.render,
    "Proposed Method (Fusion)": page_fusion.render,
    "Image Degradation": page_degradation.render,
    "Preprocessing Comparison": page_preprocessing.render,
    "Model Comparison": page_models.render,
    "Robustness Analysis": page_robustness.render,
    "Dataset Analysis": page_dataset.render,
    "Research Results": page_results.render,
}

with st.sidebar:
    st.markdown("### 🔬 Deepfake Robustness")
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("MesoNet (Afchar et al., 2018) vs ViT-B/16 on DeepGuard (inswapper_128 face swaps). "
               "Results pages read only files produced by scripts/.")
    st.caption("Decisions: "
               "<span style='color:#1a7f37;font-weight:700'>REAL</span> · "
               "<span style='color:#cf222e;font-weight:700'>FAKE</span> · "
               "<span style='color:#9a6700;font-weight:700'>UNCERTAIN</span>", unsafe_allow_html=True)

PAGES[page]()
