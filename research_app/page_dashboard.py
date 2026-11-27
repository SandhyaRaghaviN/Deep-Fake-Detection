"""Research Dashboard: project framing, pipeline status and headline numbers read from results."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from research import config

from . import common as C

STEPS = [
    ("splits", "1. Dataset inspection and leakage-safe split"),
    ("meso_verification", "2a. Official MesoNet weights verified (PyTorch port)"),
    ("meso_finetuned", "2b. MesoNet fine-tuned on DeepGuard"),
    ("quality_thresholds", "5. Quality thresholds calibrated (clean validation)"),
    ("vit", "7. ViT trained"),
    ("decision_config", "3. Temperatures and UNCERTAIN thresholds (validation)"),
    ("experiments", "6. Conditions A-D evaluated on the test split"),
    ("figures", "Figures generated"),
]


def render() -> None:
    C.page_header("A Degradation-Aware Adaptive Preprocessing Framework for Robust Deepfake Image Detection",
                  "Using CNN (MesoNet) and Vision Transformer architectures · Base paper: Afchar et al. (2018), "
                  "MesoNet: a Compact Facial Video Forgery Detection Network")
    st.markdown("""
**Research question.** Does selecting preprocessing from an estimate of the image's own degradation
(adaptive) recover deepfake-detection performance better than one fixed pipeline, for a CNN and a ViT?

**Experimental conditions** (identical test images for every model):
A original · B degraded (6 types x 3 severities) · C degraded + fixed preprocessing · D degraded + adaptive preprocessing.

**Outcomes:** REAL / FAKE / **UNCERTAIN** - UNCERTAIN is an abstention at inference time, never a training label.
""")
    st.subheader("Pipeline status")
    C.pipeline_panel()
    st.dataframe(pd.DataFrame([{"Step": name, "Status": "✔ done" if C.available(k) else "○ not run",
                                "Produced by": C.RESULT_FILES[k][1].replace("\n", " ; ")} for k, name in STEPS]),
                 hide_index=True, use_container_width=True)

    C.interim_controls()
    rdir, summ = C.phase6_dir()
    if summ is None:
        C.missing_note("experiments", "Headline results", show_panel=False)  # panel already shown above
        return
    C.interim_banner(summ)
    st.subheader(f"Headline results ({summ['n_images']:,} test images)")
    rows = []
    for m in summ["models"]:
        s = summ[m]
        rows.append({"Model": C.MODEL_NAMES[m], "Clean acc.": s["clean"]["accuracy"],
                     "Degraded acc.": s["degraded_none_mean"]["accuracy"],
                     "+ fixed": s["degraded_fixed_mean"]["accuracy"],
                     "+ adaptive": s["degraded_adaptive_mean"]["accuracy"],
                     "Adaptive sig. better / worse than degraded (of 18)":
                         f"{s['adaptive_vs_none']['significant_improvements']} / {s['adaptive_vs_none']['significant_degradations']}",
                     "Adaptive sig. better / worse than fixed (of 18)":
                         f"{s['adaptive_vs_fixed']['significant_improvements']} / {s['adaptive_vs_fixed']['significant_degradations']}"})
    st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, use_container_width=True)
    st.caption("Degraded columns are means over the 18 degradation conditions. 'Significant' = exact McNemar test, "
               "p < 0.05, on paired predictions for the same images (no multiple-comparison correction).")
    for name in ("06_accuracy_by_severity.png", "07_fixed_vs_adaptive.png"):
        p = config.FIGURES_DIR / name
        if p.exists():
            st.image(str(p), use_container_width=True)
