"""Model Comparison: MesoNet (pretrained / fine-tuned) vs ViT on identical images."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from research import config

from . import common as C

MODEL_COLORS = {"mesonet_pretrained": "#8c959f", "mesonet_finetuned": "#0072B2", "vit": "#E69F00"}


def _clean_table() -> pd.DataFrame | None:
    rep = C.load_json(config.RESULTS_DIR / "phase3" / "threshold_report.json")
    if rep is None:
        return None
    rows = []
    for m, r in rep.items():
        if m == "system":
            continue
        for split in ("val", "test"):
            s = r[split]
            rows.append({"Model": C.MODEL_NAMES[m], "Split": split, "Accuracy": s["accuracy"],
                         "Precision": s["precision"], "Recall": s["recall"], "F1": s["f1"],
                         "ROC-AUC": s["roc_auc"], "TN": s["tn"], "FP": s["fp"], "FN": s["fn"], "TP": s["tp"],
                         "Temperature": r["temperature"], "tau": r["tau"],
                         "Coverage": s["sel_coverage"], "Selective acc.": s["sel_selective_accuracy"],
                         "UNCERTAIN": s["sel_n_uncertain"], "ECE raw": s["ece_raw"], "ECE calibrated": s["ece_calibrated"]})
    return pd.DataFrame(rows)


def render() -> None:
    C.page_header("Model Comparison",
                  "Clean-image performance and inference cost. All models are scored on the same test images.")
    t = _clean_table()
    if t is None:
        C.missing_note("decision_config", "Model comparison")
        return
    st.subheader("Clean validation and test performance")
    st.caption("Thresholds and temperatures were fitted on validation; test rows are the held-out estimate. "
               "Pretrained MesoNet is the official Meso4_DF model evaluated cross-dataset (no DeepGuard training).")
    st.dataframe(t.round(4), hide_index=True, use_container_width=True)
    C.df_download(t, "model_comparison_clean.csv")

    test = t[t.Split == "test"]
    fig = go.Figure()
    for metric in ("Accuracy", "F1", "ROC-AUC", "Selective acc."):
        fig.add_bar(name=metric, x=test["Model"], y=test[metric],
                    text=test[metric].map(lambda v: f"{v:.3f}"), textposition="outside")
    fig.update_layout(barmode="group", height=380, yaxis_range=[0, 1.1], yaxis_title="Test score",
                      legend_orientation="h", margin=dict(t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

    rdir, summ = C.phase6_dir()
    m = C.load_csv(rdir / "metrics_by_condition.csv") if rdir else None
    if m is not None:
        st.subheader("Under degradation (same test images for every model)")
        C.interim_banner(summ)
        g = (m.assign(group=lambda d: d.degradation.where(d.degradation == "original", "degraded (18 conditions)"))
             .groupby(["model", "group", "pipeline"])[["accuracy", "f1", "roc_auc", "sel_abstention_rate",
                                                     "sel_selective_accuracy"]].mean().reset_index())
        g["model"] = g["model"].map(C.MODEL_NAMES)
        st.dataframe(g.round(4), hide_index=True, use_container_width=True)
        timing = C.load_csv(config.RESULTS_DIR / "phase6" / "timing_chunks.csv")  # written by the run itself
        if timing is not None:
            st.subheader("Inference time (CPU, ms per image, mean over experiment chunks)")
            tcols = [c for c in timing.columns if c.startswith("ms_") or c.startswith("preprocess")]
            st.dataframe(timing[tcols].mean().round(2).rename("ms/image").to_frame().T, use_container_width=True)
    else:
        C.missing_note("experiments", "The degradation comparison")

    figp = config.FIGURES_DIR / "08_confusion_matrices.png"
    if figp.exists():
        st.image(str(figp), caption="Confusion matrices on clean test images")
