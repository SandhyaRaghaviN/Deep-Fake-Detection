"""Image Degradation: apply any of the six degradations at three severities and inspect quality."""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st
from PIL import Image

from research import degradations as D
from research import quality as Q

from . import common as C


def render() -> None:
    C.page_header("Image Degradation",
                  "The six synthetic degradations used in the experiments, with the exact parameters. "
                  "The original image is never modified.")
    th = C.thresholds()
    picked = C.pick_image("deg")
    st.dataframe(D.conditions_table().rename(columns=str.title), hide_index=True, use_container_width=True)
    if picked is None:
        return
    rgb, image_id, truth = picked

    c1, c2 = st.columns(2)
    key = c1.selectbox("Degradation", D.TYPES, format_func=lambda k: D.SPECS[k].name)
    level = c2.select_slider("Severity", D.LEVELS, value="moderate")
    out, meta = D.apply(rgb, key, level, image_id)

    a, b = st.columns(2)
    a.image(rgb, caption=f"Original {rgb.shape[1]}x{rgb.shape[0]}" + (f" · ground truth {truth}" if truth else ""),
            use_container_width=True)
    b.image(out, caption=f"{D.SPECS[key].name}, {level} ({meta['parameter']} = {meta['value']}) · "
            f"{out.shape[1]}x{out.shape[0]}", use_container_width=True)
    st.json(meta, expanded=False)

    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    st.download_button("Download degraded image (PNG, lossless)", buf.getvalue(),
                       file_name=f"{image_id.replace('/', '_').rsplit('.', 1)[0]}_{key}_{level}.png", mime="image/png")

    if th is None:
        C.missing_note("quality_thresholds", "Quality analysis")
        return
    qa, qb = Q.assess(rgb, th), Q.assess(out, th)
    st.subheader("Blind quality estimate")
    st.caption("Computed from pixels only. Flags fire when a measure leaves the range of clean validation images.")
    x, y = st.columns(2)
    x.markdown("**Original**")
    x.dataframe(C.quality_table(qa, th), hide_index=True, use_container_width=True)
    y.markdown("**Degraded**")
    y.dataframe(C.quality_table(qb, th), hide_index=True, use_container_width=True)

    st.subheader("All severities")
    cols = st.columns(4)
    cols[0].image(rgb, caption="original", use_container_width=True)
    rows = [{"level": "original", **{k: round(v, 3) for k, v in Q.measure(rgb).items()}}]
    for col, lv in zip(cols[1:], D.LEVELS):
        img = D.apply(rgb, key, lv, image_id)[0]
        col.image(img, caption=f"{lv} ({D.SPECS[key].values[lv]})", use_container_width=True)
        rows.append({"level": lv, **{k: round(v, 3) for k, v in Q.measure(img).items()}})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    diag = C.load_csv(C.config.RESULTS_DIR / "phase5" / "flag_rates.csv")
    if diag is not None:
        st.subheader("How often the blind estimator flags each degradation (validation diagnostic, 400 images)")
        st.dataframe(diag, hide_index=True, use_container_width=True)
