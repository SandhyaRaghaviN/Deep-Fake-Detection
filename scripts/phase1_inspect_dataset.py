"""Phase 1: inspect the DeepGuard dataset and create leakage-safe, reproducible splits.

Run from the project root:
    python scripts/phase1_inspect_dataset.py

Outputs
    results/phase1/image_inventory.csv     per-file integrity record (size, mode, md5, dhash, errors)
    results/phase1/duplicates.csv          exact (md5) and near (dHash <= 2 bits) duplicate links
    results/phase1/dataset_report.json     every statistic printed below
    data/splits/splits.csv                 split assignment per image (the file all experiments use)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import config, dataset as ds  # noqa: E402

OUT = config.RESULTS_DIR / "phase1"


def main() -> None:
    config.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report: dict = {}

    # ---- metadata ---------------------------------------------------------------------------
    meta = ds.load_metadata()
    report["metadata_rows"] = len(meta)
    report["metadata_columns"] = list(meta.columns)
    report["methods"] = meta["method"].value_counts().to_dict()
    report["label_columns_constant"] = bool((meta["label_fake"] == 1).all() and (meta["label_real"] == 0).all())
    report["pair_id_unique"] = bool(meta["id"].is_unique)
    report["real_file_unique"] = bool(meta["real_file"].is_unique)
    report["fake_file_unique"] = bool(meta["fake_file"].is_unique)
    # do real_k / fake_k indices match the row id?
    idx_real = meta["real_file"].str.extract(r"(\d+)")[0].astype(int)
    idx_fake = meta["fake_file"].str.extract(r"(\d+)")[0].astype(int)
    report["file_index_equals_pair_id"] = bool((idx_real == meta["id"]).all() and (idx_fake == meta["id"]).all())

    tgt, src = meta["target_face"].astype(str), meta["source_identity"].astype(str)
    report["unique_target_faces"] = int(tgt.nunique())
    report["unique_source_identities"] = int(src.nunique())
    report["target_faces_used_more_than_once"] = int((tgt.value_counts() > 1).sum())
    report["source_identities_used_more_than_once"] = int((src.value_counts() > 1).sum())
    report["max_uses_of_one_source"] = int(src.value_counts().max())
    report["max_uses_of_one_target"] = int(tgt.value_counts().max())
    report["faces_used_as_both_source_and_target"] = int(len(set(tgt) & set(src)))
    report["rows_with_source_equal_target"] = int((tgt == src).sum())

    # ---- files on disk ----------------------------------------------------------------------
    images = ds.pairs_to_images(meta)
    on_disk = {p.relative_to(config.DATASET_DIR).as_posix()
               for sub in ("real", "fake") for p in (config.DATASET_DIR / sub).glob("*")}
    listed = set(images["rel_path"])
    report["files_on_disk"] = len(on_disk)
    report["files_listed_not_on_disk"] = sorted(listed - on_disk)[:20]
    report["files_on_disk_not_listed"] = sorted(on_disk - listed)[:20]

    print(f"Inspecting {len(images)} image files ...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(ds.inspect_file, images["rel_path"]))
    inv = images.merge(pd.DataFrame(rows), on="rel_path")
    inv.to_csv(OUT / "image_inventory.csv", index=False)

    bad = inv[~inv["readable"]]
    report["unreadable_or_corrupt"] = int(len(bad))
    report["unreadable_examples"] = bad[["rel_path", "error"]].head(20).to_dict("records")
    ok = inv[inv["readable"]].copy()
    report["formats"] = ok["format"].value_counts().to_dict()
    report["modes"] = ok["mode"].value_counts().to_dict()
    size_counts = (ok["width"].astype(int).astype(str) + "x" + ok["height"].astype(int).astype(str)).value_counts()
    report["distinct_resolutions"] = int(size_counts.size)
    report["top_resolutions"] = size_counts.head(10).to_dict()
    for col in ("width", "height", "file_bytes", "mean_intensity"):
        d = ok.groupby("label_name")[col].describe()[["mean", "std", "min", "50%", "max"]]
        report[f"{col}_by_class"] = d.round(2).to_dict("index")
    # do real and fake of a pair have the same resolution?
    piv = ok.pivot_table(index="pair_id", columns="label", values=["width", "height"])
    same = ((piv[("width", 0)] == piv[("width", 1)]) & (piv[("height", 0)] == piv[("height", 1)]))
    report["pairs_with_equal_real_fake_resolution"] = int(same.sum())
    report["near_black_or_blank_images"] = int((ok["mean_intensity"] < 5).sum() + (ok["mean_intensity"] > 250).sum())

    # ---- duplicates -------------------------------------------------------------------------
    dup_rows = []
    for md5, grp in ok.groupby("md5"):
        if len(grp) > 1:
            paths = grp["rel_path"].tolist()
            for other in paths[1:]:
                dup_rows.append({"a": paths[0], "b": other, "kind": "exact_md5", "hamming": 0})
    hashes = ok["dhash"].astype("uint64").to_numpy()
    paths = ok["rel_path"].to_numpy()
    labels = ok["label"].to_numpy()
    pair_ids = ok["pair_id"].to_numpy()
    near = ds.near_duplicate_pairs(hashes, max_distance=2)
    within_pair = 0
    for i, j, dist in near:
        if pair_ids[i] == pair_ids[j]:
            within_pair += 1          # real and its own fake: expected (same target photo)
            continue
        dup_rows.append({"a": paths[i], "b": paths[j], "kind": "near_dhash", "hamming": dist,
                         "labels": f"{labels[i]}-{labels[j]}"})
    dups = pd.DataFrame(dup_rows)
    dups.to_csv(OUT / "duplicates.csv", index=False)
    report["exact_duplicate_links"] = int((dups["kind"] == "exact_md5").sum()) if len(dups) else 0
    report["near_duplicate_links_across_pairs"] = int((dups["kind"] == "near_dhash").sum()) if len(dups) else 0
    report["near_duplicate_links_within_pair_real_vs_fake"] = within_pair
    if len(dups) and "labels" in dups:
        report["near_duplicate_cross_pair_label_combos"] = dups["labels"].value_counts().to_dict()

    # ---- leakage-safe grouping --------------------------------------------------------------
    dup_links = list(zip(dups["a"], dups["b"])) if len(dups) else []
    groups_ids_only, rep_ids = ds.leakage_groups(meta)
    groups, rep = ds.leakage_groups(meta, duplicate_pairs=dup_links)
    report["grouping_identity_only"] = rep_ids.__dict__
    report["grouping_identity_plus_duplicates"] = rep.__dict__

    split_of_pair = ds.assign_splits(groups)
    splits = images.copy()
    splits["group_id"] = splits["pair_id"].map(groups)
    splits["split"] = splits["pair_id"].map(split_of_pair)
    splits = splits.merge(ok[["rel_path", "width", "height"]], on="rel_path", how="left")
    splits = splits[splits["rel_path"].isin(ok["rel_path"])]          # drop corrupt files, if any
    # drop pairs that lost a member so classes stay paired and balanced
    complete = splits.groupby("pair_id")["label"].transform("nunique") == 2
    report["images_dropped_incomplete_pair"] = int((~complete).sum())
    splits = splits[complete].sort_values(["split", "pair_id", "label"]).reset_index(drop=True)
    splits.to_csv(config.SPLITS_CSV, index=False)

    # ---- verify there is no leakage ---------------------------------------------------------
    def crossing(key_cols):
        keys = []
        for c in key_cols:
            keys.append(splits[["split", c]].rename(columns={c: "key"}))
        k = pd.concat(keys).drop_duplicates()
        return int((k.groupby("key")["split"].nunique() > 1).sum())
    report["leakage_check"] = {
        "pairs_crossing_splits": crossing(["pair_id"]),
        "face_photos_crossing_splits": crossing(["target_face", "source_identity"]),
        "groups_crossing_splits": crossing(["group_id"]),
    }
    path_split = dict(zip(splits["rel_path"], splits["split"]))
    report["leakage_check"]["duplicate_links_crossing_splits"] = int(sum(
        1 for a, b in dup_links if a in path_split and b in path_split and path_split[a] != path_split[b]))

    counts = splits.groupby(["split", "label_name"]).size().unstack(fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts["share_of_images"] = (counts["total"] / counts["total"].sum()).round(4)
    report["split_counts"] = counts.to_dict("index")
    report["split_seed"] = config.SEED
    report["runtime_seconds"] = round(time.time() - t0, 1)

    (OUT / "dataset_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    print(f"\nSplits saved to {config.SPLITS_CSV}")


if __name__ == "__main__":
    main()
