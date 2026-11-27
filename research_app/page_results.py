"""Research Results: every generated table and figure, with CSV export and stated limitations."""
from __future__ import annotations

import json

import streamlit as st

from research import config

from . import common as C

TABLES = [
    ("phase6/metrics_by_condition.csv", "All metrics per model x degradation x level x pipeline"),
    ("phase6/comparisons.csv", "Paired comparisons (bootstrap CI, McNemar)"),
    ("phase6/system_metrics.csv", "System rule (MesoNet + ViT) per condition"),
    ("phase6/adaptive_ops.csv", "Operations chosen by the adaptive pipeline"),
    ("phase6/quality_vs_performance.csv", "Residual quality flags vs accuracy / confidence / abstention"),
    ("phase5/flag_rates.csv", "Blind estimator diagnostic (validation)"),
    ("phase2/finetune_mesonet_history.csv", "MesoNet fine-tuning history"),
    ("phase7/history_linear_probe.csv", "ViT linear-probe history"),
    ("phase7/history_last_block.csv", "ViT last-block fine-tuning history"),
]
JSONS = [
    ("phase6/summary.json", "Headline summary"),
    ("phase3/threshold_report.json", "Calibration and thresholds (validation-fitted)"),
    ("phase2/mesonet_verification.json", "MesoNet weight verification"),
    ("phase2/metrics_mesonet_pretrained.json", "Pretrained MesoNet, cross-dataset"),
    ("phase2/metrics_mesonet_finetuned.json", "Fine-tuned MesoNet"),
    ("phase7/metrics_vit.json", "ViT"),
    ("decision_config.json", "Decision configuration"),
    ("phase5/pipeline_timing.json", "Preprocessing time"),
]

LIMITATIONS = """
- **One dataset, one generator.** DeepGuard fakes are all made with InsightFace inswapper_128. Results say nothing
  about other face-swap methods, GAN/diffusion-generated faces or real-world deepfakes.
- **Dataset change.** The original MesoNet dataset was unavailable; the pretrained Meso4_DF weights are therefore
  evaluated cross-dataset, and MesoNet is adapted to single aligned 256 px face images (no video aggregation).
- **Possible shortcut.** Fakes have less high-frequency detail (smaller JPEG files at identical quality). Models
  may partly rely on that cue, which blur and downscaling also remove.
- **Synthetic degradations.** Six parametric degradations at three levels, applied one at a time; real images
  combine degradations. Brightness and contrast are studied only in the reducing direction.
- **Rule-based estimator.** Mild brightness/contrast changes are often not detected (see the validation diagnostic),
  and thresholds come from clean DeepGuard statistics only.
- **Hardware.** CPU-only training. The ViT used in all experiments is a **linear probe** (frozen ImageNet-21k
  backbone + trained 2-class head). Last-block fine-tuning ran one epoch (42 min; val acc 0.919 -> 0.925) and was
  stopped for time (`results/phase7/last_block_stopped_run.json`). ViT numbers are a lower bound for a fine-tuned ViT.
- **Calibration.** Temperatures are fitted on clean validation images; scores under degradation are not calibrated.
- **No claim of superiority** is made beyond the paired, per-condition tests reported here.
"""


def render() -> None:
    C.page_header("Research Results",
                  "Generated tables, figures and JSON reports. Nothing on this page is typed in by hand.")
    rdir, summ = C.phase6_dir()
    tab_fig, tab_tab, tab_json, tab_lim = st.tabs(["Figures", "Tables (CSV)", "Reports (JSON)", "Limitations"])
    with tab_fig:
        figs = sorted(config.FIGURES_DIR.glob("*.png"))
        if not C.available("figures"):
            C.missing_note("figures", "Figures 03-10 (they need the degradation experiment)")
        for p in figs:
            st.image(str(p), caption=p.name, use_container_width=True)
            st.download_button(f"Download {p.name}", p.read_bytes(), file_name=p.name, mime="image/png",
                               key=f"fig_{p.name}")
    with tab_tab:
        C.interim_banner(summ)
        for rel, title in TABLES:
            p = config.RESULTS_DIR / rel
            if rel.startswith("phase6/") and rdir is not None:
                p = rdir / rel.split("/", 1)[1]
                rel = p.relative_to(config.RESULTS_DIR).as_posix()
            df = C.load_csv(p)
            if df is None:
                continue
            with st.expander(f"{title}  ·  results/{rel}  ({len(df):,} rows)"):
                st.dataframe(df, hide_index=True, use_container_width=True)
                C.df_download(df, rel.replace("/", "_"))
        raw = config.RESULTS_DIR / "phase6" / "raw_predictions.csv"
        if raw.exists():
            st.caption(f"Raw per-image predictions: results/phase6/raw_predictions.csv "
                       f"({raw.stat().st_size / 1e6:.1f} MB) - open it directly; it is too large to show here.")
    with tab_json:
        for rel, title in JSONS:
            if rel.startswith("phase6/") and rdir is not None:
                rel = (rdir / rel.split("/", 1)[1]).relative_to(config.RESULTS_DIR).as_posix()
            data = C.load_json(config.RESULTS_DIR / rel)
            if data is not None:
                with st.expander(f"{title}  ·  results/{rel}"):
                    st.json(data)
                    st.download_button("Download JSON", json.dumps(data, indent=2), file_name=rel.replace("/", "_"),
                                       key=f"json_{rel}")
    with tab_lim:
        st.markdown(LIMITATIONS)
