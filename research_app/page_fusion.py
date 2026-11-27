"""Proposed Method: degradation-aware decision fusion of MesoNet and ViT (phase 10 results)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from research import config

from . import common as C

P10 = config.RESULTS_DIR / "phase10"
P9 = config.RESULTS_DIR / "phase9"


def render() -> None:
    C.page_header("Proposed Method: Degradation-Aware Decision Fusion",
                  "The blind degradation estimate decides how much to trust the CNN vs the ViT, and how sure the "
                  "system must be before it answers.")
    st.markdown("""
**Why.** Choosing *preprocessing* from the degradation estimate did not reliably help (Research Results, R3).
MesoNet (local texture) and ViT (global structure) fail under *different* degradations, so the estimate is
used for the *decision* instead:

1. **Blind regime estimate** from pixels only: low resolution, blurry, noisy, JPEG, low light, or clean.
2. **Regime weights** `p = w·p_MesoNet + (1−w)·p_ViT`, with `w` fitted per regime on validation data.
3. **Regime thresholds**: per regime, the lowest confidence giving the target selective accuracy; a regime that
   never reaches it always answers UNCERTAIN.

Both models were first trained with random degradations (phase 8), and all weights and thresholds come from the
mixed (clean + degraded) validation split. The test split is used once.
""")
    summ = C.load_json(P10 / "summary.json")
    if summ is None:
        st.info("Results appear after:\n\n```\npython scripts/phase8_robust_mesonet.py\npython scripts/phase8_robust_vit.py\n"
                "python scripts/phase9_calibrate_robust.py\npython scripts/phase10_degradation_aware_fusion.py\n```")
        return
    st.caption(f"Test: {summ['n_images']} images ({summ['n_pairs']} REAL/FAKE pairs) × 19 conditions = "
               f"{summ['n_predictions']:,} predictions per system; identical images for every system.")

    sysdf = C.load_csv(P10 / "systems.csv")
    show = sysdf.copy()
    for c in ("coverage", "selective_acc", "error_rate", "real_called_fake", "fake_called_real", "uncertain"):
        show[c] = (100 * show[c]).round(1)
    show["aurc"] = show["aurc"].round(4)
    st.subheader("Systems at the same target selective accuracy")
    st.dataframe(show.rename(columns={"coverage": "Answered %", "selective_acc": "Accuracy when answered %",
                                      "error_rate": "Wrong (of all) %", "real_called_fake": "REAL→FAKE %",
                                      "fake_called_real": "FAKE→REAL %", "uncertain": "UNCERTAIN %",
                                      "aurc": "AURC ↓"}), hide_index=True, use_container_width=True)
    C.df_download(sysdf, "fusion_systems.csv")

    st.subheader("Paired bootstrap: proposed (S4) minus each baseline")
    b = C.load_csv(P10 / "bootstrap.csv")
    st.dataframe(b.round(4), hide_index=True, use_container_width=True)
    st.caption("95% CI over REAL/FAKE test pairs (2,000 resamples). Coverage: higher is better; error rate and "
               "AURC: lower is better. 'significant' = the CI excludes 0.")

    st.subheader("Fitted weights and thresholds per regime (validation)")
    reg = pd.DataFrame([{"regime": r, "MesoNet weight": v["w_mesonet"], "ViT weight": round(1 - v["w_mesonet"], 2),
                         "threshold tau": v["tau"], "validation images": v["n_val"],
                         "note": v.get("fallback", "") and "too few images: global values"}
                        for r, v in summ["fusion"]["regimes"].items()])
    st.dataframe(reg, hide_index=True, use_container_width=True)

    st.subheader("By estimated regime (test)")
    br = C.load_csv(P10 / "by_regime.csv")
    if br is not None:
        st.dataframe(br.round(3), hide_index=True, use_container_width=True)
    st.subheader("By applied degradation (test): baseline vs the app's system")
    bc = C.load_csv(P10 / "by_condition.csv")
    if bc is not None:
        st.dataframe(bc.round(3), hide_index=True, use_container_width=True)
    sys9 = C.load_csv(P9 / "system_test_by_condition.csv")
    if sys9 is not None:
        with st.expander("MesoNet robust on all 1,606 test images (phase 9)"):
            st.dataframe(sys9.round(3), hide_index=True, use_container_width=True)
