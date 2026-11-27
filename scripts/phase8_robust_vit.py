"""Phase 8b: robust ViT head - linear probe on clean + degraded [CLS] features.

    python scripts/phase8_robust_vit.py        # ~1 h CPU (one backbone pass per degraded image)

The ViT-B/16 backbone stays frozen (as in phase 7). The phase-7 head saw clean features only; here
the head is trained on the cached clean TRAIN features plus features of ONE randomly degraded copy
of every train image (research/augment.py, seeded). Selection uses the mixed validation set
(clean val + one fixed degraded copy per image, the same set as phase 8 MesoNet).

Outputs
    weights/checkpoints/vit_robust_head.pt          (phase-7 checkpoints are left unchanged)
    results/phase8/vit_history.csv, vit_metrics.json, vit_predictions_val_mixed.csv,
    vit_test_by_condition.csv
Test grid: a seeded subset of 100 REAL/FAKE test pairs (200 images) x 19 conditions.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import augment as A, config, dataset as ds, degradations as D, evaluation as ev  # noqa: E402
from research.models import vit  # noqa: E402
from scripts.phase7_vit import train_linear_probe  # noqa: E402

OUT = config.RESULTS_DIR / "phase8"
CACHE = config.CACHE_DIR / "vit"
CKPT = config.CHECKPOINT_DIR / "vit_robust_head.pt"


def features(backbone, images, name, cache_name=None):
    path = CACHE / f"{cache_name}.npy" if cache_name else None
    if path is not None and path.exists():
        return np.load(path)
    out, t0, bs = [], time.time(), 32
    for i in range(0, len(images), bs):
        out.append(vit.cls_features(backbone, images[i:i + bs], bs))
        if (i // bs) % 20 == 0:
            print(f"  {name}: {i + bs}/{len(images)}  {(i + bs) / (time.time() - t0):.1f} img/s", flush=True)
    f = np.concatenate(out)
    if path is not None:
        np.save(path, f)
    return f


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pairs", type=int, default=None,
                    help="degrade only this many seeded train PAIRS (default: all 3,746 pairs)")
    ap.add_argument("--test-pairs", type=int, default=100)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    backbone = vit.load_backbone()
    splits = ds.load_splits()
    tr, va = ds.subset(splits, "train"), ds.subset(splits, "val")

    f_tr_clean = np.load(CACHE / "train_cls.npy")
    f_va_clean = np.load(CACHE / "val_cls.npy")

    tr_aug = ds.subset(splits, "train", n_pairs=args.train_pairs, seed=88) if args.train_pairs else tr
    path = CACHE / f"train_aug_cls_{len(tr_aug)}.npy"
    if path.exists():
        f_tr_aug = np.load(path)
    else:
        rng = np.random.default_rng(config.SEED + 88)
        imgs = [A.random_degrade(ds.load_rgb(r), rng, p_clean=0.0) for r in tr_aug["rel_path"]]
        f_tr_aug = features(backbone, imgs, "train (degraded)", path.stem)
        del imgs
    va_imgs = [ds.load_rgb(r) for r in va["rel_path"]]
    va_deg, va_conds = A.fixed_condition_set(va_imgs, va["rel_path"])
    f_va_deg = features(backbone, va_deg, "val (degraded)", "val_mixed_deg_cls")

    x_tr = np.concatenate([f_tr_clean, f_tr_aug])
    y_tr = np.concatenate([tr["label"].to_numpy(), tr_aug["label"].to_numpy()])
    x_va = np.concatenate([f_va_clean, f_va_deg])
    y_va = np.concatenate([va["label"].to_numpy()] * 2)
    head, best, ep, hist = train_linear_probe(x_tr, y_tr, x_va, y_va)
    hist.to_csv(OUT / "vit_history.csv", index=False)
    torch.save({"stage": "linear_probe_robust", "head": head.state_dict(), "epoch": ep, "val_loss": best}, CKPT)
    print(f"robust head: best epoch {ep}, mixed val loss {best:.4f}", flush=True)

    with torch.no_grad():
        zv = head(torch.from_numpy(x_va))
    pd.DataFrame({"rel_path": list(va["rel_path"]) * 2, "label": y_va,
                  "condition": ["clean"] * len(va) + va_conds,
                  "fake_logit": (zv[:, 1] - zv[:, 0]).numpy()}).to_csv(OUT / "vit_predictions_val_mixed.csv", index=False)

    # test grid on a seeded subset (full grid = 30k backbone passes, too slow on CPU)
    te = ds.subset(splits, "test", n_pairs=args.test_pairs, seed=11)
    te_clean = [ds.load_rgb(r) for r in te["rel_path"]]
    y_te = te["label"].to_numpy()
    rows, preds = [], []
    det = vit.ViTDetector(checkpoint=CKPT, backbone=backbone)
    for cond in [("clean", None)] + D.all_conditions():
        if cond[0] == "clean":
            imgs, name = te_clean, "clean"
        else:
            name = f"{cond[0]}:{cond[1]}"
            imgs = []
            for im, rp in zip(te_clean, te["rel_path"]):
                d, _ = D.apply(im, cond[0], cond[1], image_id=rp)
                imgs.append(A._resize(d) if d.shape[:2] != (256, 256) else d)
        zt = det.fake_logits(imgs)
        p = 1 / (1 + np.exp(-zt))
        pred = (p >= .5).astype(int)
        rows.append({"condition": name, "accuracy": float((pred == y_te).mean()),
                     "real_as_real": float((pred[y_te == 0] == 0).mean()),
                     "fake_as_fake": float((pred[y_te == 1] == 1).mean()),
                     "roc_auc": ev.binary_metrics(y_te, p)["roc_auc"]})
        preds.append(pd.DataFrame({"rel_path": te["rel_path"], "label": y_te, "condition": name, "fake_logit": zt}))
        print(f"test {name:28s} acc {rows[-1]['accuracy']:.3f} real {rows[-1]['real_as_real']:.3f} "
              f"fake {rows[-1]['fake_as_fake']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "vit_test_by_condition.csv", index=False)
    pd.concat(preds).to_csv(OUT / "vit_predictions_test_grid.csv", index=False)
    (OUT / "vit_metrics.json").write_text(json.dumps(
        {"degraded_train_images": len(tr_aug), "selected_epoch": ep, "best_mixed_val_loss": best, "test_subset_images": len(te), "test": rows},
        indent=2, default=float))
    print("done", flush=True)


if __name__ == "__main__":
    main()
