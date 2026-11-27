"""Phase 2a: verify the official Meso4_DF weights and evaluate them cross-dataset on DeepGuard.

    python scripts/phase2_mesonet_pretrained.py

Outputs (results/phase2/)
    mesonet_verification.json          hash, layer mapping, port-vs-reference agreement, sample images
    predictions_mesonet_pretrained.csv val + test predictions (fake_score per image)
    metrics_mesonet_pretrained.json    metrics per split
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import config, dataset as ds, evaluation as ev  # noqa: E402
from research.models import mesonet, meso_reference  # noqa: E402

OUT = config.RESULTS_DIR / "phase2"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rec: dict = {}

    # 1. integrity of the official weight file
    sha = hashlib.sha256(config.MESO4_DF_H5.read_bytes()).hexdigest().upper()
    rec["weights_file"] = str(config.MESO4_DF_H5.relative_to(config.ROOT))
    rec["sha256"] = sha
    rec["sha256_matches_download"] = sha == config.MESO4_DF_SHA256

    # 2. load into the PyTorch port
    det = mesonet.MesoNetDetector("pretrained")
    rec["load"] = det.load_info
    raw = mesonet.read_keras_h5(config.MESO4_DF_H5)

    # 3. port vs independent NumPy (Keras-semantics) forward pass
    samples = sorted((config.MESONET_OFFICIAL_DIR / "test_images").rglob("*.jpg"))
    splits = ds.load_splits()
    dg = ds.subset(splits, "val", n_pairs=4)
    check_imgs = [(p.relative_to(config.MESONET_OFFICIAL_DIR).as_posix(), ds.load_rgb(p)) for p in samples]
    check_imgs += [(r, ds.load_rgb(r)) for r in dg["rel_path"]]
    diffs, official = [], []
    for name, rgb in check_imgs:
        rgb256 = mesonet.to_input([rgb])[0].permute(1, 2, 0).numpy()
        rgb256 = np.round(rgb256 * 255).astype(np.uint8)
        ref = meso_reference.keras_forward(rgb256, weights=raw)
        with torch.no_grad():
            port = float(det.model(mesonet.to_input([rgb256]))[0])
        diffs.append(abs(ref - port))
        if name.startswith("test_images"):
            official.append({"image": name, "folder_label": "FAKE (df)" if "/df/" in name else "REAL",
                             "sigmoid_output": round(port, 4), "reference_output": round(ref, 4),
                             "fake_score": round(1 - port, 4)})
    rec["port_vs_reference_max_abs_diff"] = float(max(diffs))
    rec["port_vs_reference_images"] = len(diffs)
    rec["official_sample_images"] = official
    rec["label_convention"] = ("sigmoid output = score for REAL (Keras flow_from_directory: "
                               "'df'->0, 'real'->1); fake_score = 1 - output")

    # 4. cross-dataset evaluation on DeepGuard validation and test splits
    rows, metrics = [], {}
    for split in ("val", "test"):
        part = ds.subset(splits, split)
        imgs = [ds.load_rgb(r) for r in part["rel_path"]]
        t0 = time.perf_counter()
        logits = det.fake_logits(imgs)
        dt = time.perf_counter() - t0
        scores = 1 / (1 + np.exp(-logits))
        part = part.assign(fake_logit=logits, fake_score=scores)
        rows.append(part[["rel_path", "split", "label", "pair_id", "fake_logit", "fake_score"]])
        m = ev.binary_metrics(part["label"], scores)
        m["ms_per_image"] = 1000 * dt / len(imgs)
        m["ece"] = ev.expected_calibration_error(part["label"], scores)
        # inverted reading, reported only to diagnose a possible label-convention issue
        m["roc_auc_if_labels_inverted"] = 1 - m["roc_auc"]
        metrics[split] = m
    pd.concat(rows).to_csv(OUT / "predictions_mesonet_pretrained.csv", index=False)
    (OUT / "metrics_mesonet_pretrained.json").write_text(json.dumps(metrics, indent=2, default=float))
    (OUT / "mesonet_verification.json").write_text(json.dumps(rec, indent=2, default=str))
    print(json.dumps(rec, indent=2, default=str))
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
