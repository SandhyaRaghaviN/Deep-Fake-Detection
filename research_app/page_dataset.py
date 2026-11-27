"""Dataset Analysis: DeepGuard inspection, exclusions, identity graph, duplicates and splits."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from research import config
from research import dataset as ds

from . import common as C


def render() -> None:
    C.page_header("Dataset Analysis",
                  "DeepGuard (Sowaiba01/Deepfake, Hugging Face). Everything below comes from "
                  "results/phase1/dataset_report.json and data/splits/splits.csv.")
    rep = C.load_json(config.RESULTS_DIR / "phase1" / "dataset_report.json")
    if rep is None:
        C.missing_note("dataset_report", "Dataset analysis")
        return

    a, b, c, d = st.columns(4)
    a.metric("Files on disk", f"{rep['files_on_disk']:,}")
    b.metric("Pairs in metadata.csv", f"{rep['metadata_rows']:,}")
    c.metric("Images used", f"{2 * rep['metadata_rows']:,}")
    d.metric("Corrupt / unreadable", rep["unreadable_or_corrupt"])
    st.warning(f"The dataset card reports 5,426 pairs, but metadata.csv lists {rep['metadata_rows']:,}. "
               f"{rep['files_on_disk'] - 2 * rep['metadata_rows']} files (pair ids 4500-4573) have no metadata row, "
               "so their identities cannot be checked for leakage; they are excluded.")

    st.subheader("Split (leakage-safe, whole identity groups)")
    sc = pd.DataFrame(rep["split_counts"]).T.reindex(["train", "val", "test"])
    fig = go.Figure()
    for lab, col in (("REAL", "#1a7f37"), ("FAKE", "#cf222e")):
        fig.add_bar(name=lab, x=sc.index, y=sc[lab], marker_color=col, text=sc[lab], textposition="outside")
    fig.update_layout(barmode="group", height=320, margin=dict(t=20), legend_orientation="h")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(sc, use_container_width=True)
    st.json(rep["leakage_check"])
    st.markdown(f"""
**How the split prevents leakage.** Each pair (real target photo + its face-swapped fake) shares background,
hair and pose, so both images always go to the same split. Face photos can be reused: {rep['target_faces_used_more_than_once']}
targets and {rep['source_identities_used_more_than_once']} sources appear twice, and {rep['faces_used_as_both_source_and_target']}
photos are used as both source and target. Pairs sharing any face photo, or containing exact / near-duplicate images,
are joined into one group (connected components). {rep['grouping_identity_plus_duplicates']['n_groups']:,} groups result
(largest: {rep['grouping_identity_plus_duplicates']['largest_group_pairs']} pairs), and whole groups are assigned to
70/15/15 splits with seed {rep['split_seed']}.
""")

    st.subheader("Integrity and properties")
    props = pd.DataFrame({
        "Check": ["Format", "Colour mode", "Resolution", "Pairs with equal real/fake resolution",
                  "Exact duplicate links (MD5)", "Near-duplicate links across pairs (dHash <= 2 bits)",
                  "Real vs own fake near-identical (dHash <= 2)", "Generation method"],
        "Result": [str(rep["formats"]), str(rep["modes"]), str(rep["top_resolutions"]),
                   rep["pairs_with_equal_real_fake_resolution"], rep["exact_duplicate_links"],
                   rep["near_duplicate_links_across_pairs"], rep["near_duplicate_links_within_pair_real_vs_fake"],
                   str(rep["methods"])]})
    st.dataframe(props.astype(str), hide_index=True, use_container_width=True)

    fb = pd.DataFrame(rep["file_bytes_by_class"]).T
    st.markdown("**File size by class (bytes)**: both classes use identical JPEG quantisation tables (quality 95), "
                "yet fakes are about 19% smaller on average. The swapped face carries less fine detail, which a "
                "detector can exploit, and which blur or downscaling also removes. Treat this as a possible shortcut.")
    st.dataframe(fb, use_container_width=True)

    st.subheader("Example pairs (test split)")
    s = ds.load_splits()
    ex = ds.subset(s, "test", n_pairs=4, seed=3)
    cols = st.columns(8)
    for col, r in zip(cols, ex.itertuples()):
        col.image(ds.load_rgb(r.rel_path), caption=f"{r.label_name}\npair {r.pair_id}", use_container_width=True)
    th = C.load_json(config.RESULTS_DIR / "quality_thresholds.json")
    if th:
        st.subheader("Clean-image quality distribution (validation, used for adaptive thresholds)")
        st.dataframe(pd.DataFrame(th["clean_summary"]).round(3), use_container_width=True)
