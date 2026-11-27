"""Phase A.3: train-on {original, P4-matched} x test-on {original, P4-matched}, for every detector.

    python scripts/phaseA_cross_eval.py

Detectors (each with ITS OWN validation-fitted temperature):
    mesonet_ft      phase-2 recipe (clean training)            weights/checkpoints[_p4]/meso4_deepguard_best.pt
    vit_lp          phase-7 linear probe (clean features)      .../vit_linear_probe_best.pt
    mesonet_robust  phase-8 degradation-augmented              .../meso4_robust_best.pt
    vit_robust      phase-8 robust head                        .../vit_robust_head.pt
Test sets: the 1,606 DeepGuard test images, original files and the P4 variant (same images, same
split). Metrics: accuracy, ROC-AUC, ECE (15 bins, calibrated), with 95% bootstrap CIs over REAL/FAKE
pairs (1,000 resamples). Shortcut diagnostic: share of test images called FAKE after mild blur
(sigma 1) and mild downscaling (0.5x) - 50 % is unbiased; ~100 % means "less detail = fake".
The ViT diagnostic uses a seeded 100-pair test subset (CPU cost).

Output: results/phaseA/cross_eval.csv, cross_eval.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import config, dataset as ds, degradations as D, evaluation as ev  # noqa: E402
from research.models import mesonet as M, vit as V  # noqa: E402

OUT = config.ROOT / "results" / "phaseA"
VARIANTS = {
    "original": {"data": config.ORIGINAL_DATASET_DIR, "ckpt": config.ROOT / "weights" / "checkpoints",
                 "res": config.ROOT / "results"},
    "p4_matched": {"data": Path(os.environ.get("DEEPFAKE_P4_DIR", Path(config.CACHE_DIR) / "deepguard_p4")),
                   "ckpt": config.ROOT / "weights" / "checkpoints_p4", "res": config.ROOT / "results_p4"},
}
N_BOOT = 1000


def temps(res: Path) -> dict:
    t = {}
    dc, dr = res / "decision_config.json", res / "decision_config_robust.json"
    if dc.exists():
        m = json.loads(dc.read_text())["models"]
        t["mesonet_ft"] = m.get("mesonet_finetuned", {}).get("temperature", 1.0)
        t["vit_lp"] = m.get("vit", {}).get("temperature", 1.0)
    if dr.exists():
        m = json.loads(dr.read_text())["models"]
        t["mesonet_robust"] = m.get("mesonet", {}).get("temperature", 1.0)
        t["vit_robust"] = m.get("vit", {}).get("temperature", 1.0)
    return t


def load_imgs(root: Path, rel_paths):
    from PIL import Image
    return [np.asarray(Image.open(root / rp).convert("RGB")) for rp in rel_paths]


def boot_ci(y, p, pairs, fn, rng):
    uniq = np.unique(pairs)
    idx = {u: np.nonzero(pairs == u)[0] for u in uniq}
    vals = []
    for _ in range(N_BOOT):
        ii = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
        vals.append(fn(y[ii], p[ii]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def acc(y, p):
    return float(((p >= .5).astype(int) == y).mean())


def auc(y, p):
    return float(ev.binary_metrics(y, p)["roc_auc"])


def mild(images, kind, ids):
    out = []
    for im, rp in zip(images, ids):
        d = D.apply(im, kind, "mild", image_id=rp)[0]
        out.append(cv2.resize(d, (256, 256), interpolation=cv2.INTER_LINEAR) if d.shape[:2] != (256, 256) else d)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.SEED)
    te = ds.subset(ds.load_splits(), "test")
    y, pairs = te["label"].to_numpy(), te["pair_id"].to_numpy()
    sub = te["pair_id"].isin(ds.subset(te, "test", n_pairs=100, seed=11)["pair_id"]).to_numpy()
    test_sets = {k: load_imgs(v["data"], te["rel_path"]) for k, v in VARIANTS.items() if v["data"].exists()}
    backbone = V.load_backbone()
    vit_feats = {k: V.cls_features(backbone, ims) for k, ims in test_sets.items()}
    sub_idx = np.nonzero(sub)[0]
    sub_ids = te["rel_path"].to_numpy()[sub_idx]
    vit_diag = {k: {dk: V.cls_features(backbone, mild([ims[i] for i in sub_idx], dk, sub_ids))
                    for dk in ("gaussian_blur", "downscale")} for k, ims in test_sets.items()}

    def head_logits(det, feats):
        import torch
        with torch.no_grad():
            zz = det.head(torch.from_numpy(feats))
        return (zz[:, 1] - zz[:, 0]).numpy()
    rows = []
    for train_name, tv in VARIANTS.items():
        T = temps(tv["res"])
        dets = {}
        for key, fname in (("mesonet_ft", "meso4_deepguard_best.pt"), ("mesonet_robust", "meso4_robust_best.pt")):
            if (tv["ckpt"] / fname).exists():
                dets[key] = ("meso", M.MesoNetDetector("finetuned", checkpoint=tv["ckpt"] / fname))
        for key, fname in (("vit_lp", "vit_linear_probe_best.pt"), ("vit_robust", "vit_robust_head.pt")):
            if (tv["ckpt"] / fname).exists():
                dets[key] = ("vit", V.ViTDetector(checkpoint=tv["ckpt"] / fname, backbone=backbone))
        for key, (kind, det) in dets.items():
            t = T.get(key, 1.0)
            for test_name, ims in test_sets.items():
                z = det.fake_logits(ims) if kind == "meso" else head_logits(det, vit_feats[test_name])
                p = 1 / (1 + np.exp(-z / t))
                fake_rate = {}
                for dk in ("gaussian_blur", "downscale"):
                    zd = (det.fake_logits(mild(ims, dk, te["rel_path"])) if kind == "meso"
                          else head_logits(det, vit_diag[test_name][dk]))
                    fake_rate[dk] = float((zd >= 0).mean())     # temperature does not move the 0.5 point
                diag_n = len(ims) if kind == "meso" else len(sub_idx)
                rows.append({"detector": key, "trained_on": train_name, "tested_on": test_name, "n": len(y),
                             "temperature": t, "accuracy": acc(y, p), "accuracy_ci": boot_ci(y, p, pairs, acc, rng),
                             "roc_auc": auc(y, p), "roc_auc_ci": boot_ci(y, p, pairs, auc, rng),
                             "ece": ev.expected_calibration_error(y, p),
                             "real_as_real": float((p[y == 0] < .5).mean()), "fake_as_fake": float((p[y == 1] >= .5).mean()),
                             "called_fake_mild_blur": fake_rate["gaussian_blur"],
                             "called_fake_mild_downscale": fake_rate["downscale"], "diagnostic_n": diag_n})
                r = rows[-1]
                print(f"{key:15s} train={train_name:10s} test={test_name:10s} acc {r['accuracy']:.4f} "
                      f"[{r['accuracy_ci'][0]:.3f},{r['accuracy_ci'][1]:.3f}] auc {r['roc_auc']:.4f} ece {r['ece']:.3f} "
                      f"FAKE@blur {r['called_fake_mild_blur']:.2f} FAKE@down {r['called_fake_mild_downscale']:.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cross_eval.csv", index=False)
    (OUT / "cross_eval.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
