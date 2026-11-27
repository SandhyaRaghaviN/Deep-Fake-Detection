"""Phase 2b: fine-tune Meso4 on DeepGuard (initialised from the official Meso4_DF weights).

    python scripts/phase2_finetune_mesonet.py                 # full run
    python scripts/phase2_finetune_mesonet.py --benchmark     # time 20 batches, then stop

Training setup (kept deliberately simple and documented):
    init        official Meso4_DF weights (transfer learning)
    data        DeepGuard TRAIN split only, clean images; augmentation = random horizontal flip
    loss        binary cross-entropy on the REAL logit (official output convention kept)
    optimiser   Adam, lr 1e-4 (official training used 1e-3 from scratch; lower for fine-tuning), batch 32
    batchnorm   momentum 0.1 (Keras default 0.99 made running stats lag; see note in main)
    selection   best epoch by VALIDATION loss; early stopping, patience 4; max 25 epochs
    test split  never touched here except for the final evaluation of the selected checkpoint

Outputs
    weights/checkpoints/meso4_deepguard_best.pt
    results/phase2/finetune_mesonet_history.csv
    results/phase2/predictions_mesonet_finetuned.csv
    results/phase2/metrics_mesonet_finetuned.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import config, dataset as ds, evaluation as ev  # noqa: E402
from research.models import mesonet  # noqa: E402

OUT = config.RESULTS_DIR / "phase2"


def load_split(splits, name):
    part = ds.subset(splits, name)
    x = np.stack([ds.load_rgb(r) for r in part["rel_path"]])      # (N, 256, 256, 3) uint8
    y_real = (part["label"].to_numpy() == 0).astype(np.float32)   # target for the REAL logit
    return part, x, y_real


def batches(x, idx, bs):
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield j, torch.from_numpy(x[j]).permute(0, 3, 1, 2).float().div_(255.0)


@torch.no_grad()
def evaluate(model, x, y_real, bs=128):
    model.eval()
    logits = []
    for _, xb in batches(x, np.arange(len(x)), bs):
        logits.append(model.forward_logit(xb))
    z = torch.cat(logits)
    loss = nn.functional.binary_cross_entropy_with_logits(z, torch.from_numpy(y_real)).item()
    fake_logit = (-z).numpy()
    return loss, fake_logit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    torch.manual_seed(config.SEED)
    rng = np.random.default_rng(config.SEED)
    config.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)

    splits = ds.load_splits()
    t0 = time.time()
    tr_part, x_tr, y_tr = load_split(splits, "train")
    va_part, x_va, y_va = load_split(splits, "val")
    print(f"loaded train {x_tr.shape} val {x_va.shape} in {time.time() - t0:.0f}s")

    model = mesonet.Meso4()
    mesonet.load_keras_weights(model)
    # Keras BN momentum 0.99 (= PyTorch 0.01) lets running statistics lag behind the changing
    # weights during fine-tuning; a first run collapsed to 51% val accuracy at epoch 2 while val AUC
    # stayed 0.998. Use the standard PyTorch momentum for fine-tuning.
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.BCEWithLogitsLoss()

    va_loss0, va_logit0 = evaluate(model, x_va, y_va)
    m0 = ev.binary_metrics(va_part["label"], 1 / (1 + np.exp(-va_logit0)))
    history = [{"epoch": 0, "train_loss": np.nan, "val_loss": va_loss0, "val_acc": m0["accuracy"],
                "val_auc": m0["roc_auc"], "seconds": 0.0}]
    print(f"epoch 0 (official weights): val_loss {va_loss0:.4f} acc {m0['accuracy']:.4f} auc {m0['roc_auc']:.4f}")

    best_loss, best_epoch, bad = va_loss0, 0, 0
    ckpt = config.CHECKPOINT_DIR / "meso4_deepguard_best.pt"
    torch.save({"model": model.state_dict(), "epoch": 0}, ckpt)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        perm = rng.permutation(len(x_tr))
        losses = []
        for b, (j, xb) in enumerate(batches(x_tr, perm, args.batch_size)):
            flip = torch.from_numpy(rng.random(len(j)) < 0.5)
            xb[flip] = xb[flip].flip(-1)
            yb = torch.from_numpy(y_tr[j])
            opt.zero_grad()
            loss = lossf(model.forward_logit(xb), yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if args.benchmark and b + 1 == 20:
                dt = time.time() - t_ep
                n_batches = int(np.ceil(len(x_tr) / args.batch_size))
                print(f"benchmark: {dt / 20:.3f}s/batch -> ~{dt / 20 * n_batches / 60:.1f} min/epoch")
                return
        va_loss, va_logit = evaluate(model, x_va, y_va)
        m = ev.binary_metrics(va_part["label"], 1 / (1 + np.exp(-va_logit)))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": va_loss,
                        "val_acc": m["accuracy"], "val_auc": m["roc_auc"], "seconds": time.time() - t_ep})
        print(f"epoch {epoch}: train_loss {np.mean(losses):.4f} val_loss {va_loss:.4f} "
              f"acc {m['accuracy']:.4f} auc {m['roc_auc']:.4f} ({time.time() - t_ep:.0f}s)", flush=True)
        if va_loss < best_loss - 1e-4:
            best_loss, best_epoch, bad = va_loss, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": va_loss}, ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no val-loss improvement for {args.patience} epochs")
                break
    pd.DataFrame(history).to_csv(OUT / "finetune_mesonet_history.csv", index=False)

    # final evaluation of the selected checkpoint on val and (once) on test
    det = mesonet.MesoNetDetector("finetuned", checkpoint=ckpt)
    rows, metrics = [], {"selected_epoch": best_epoch, "best_val_loss": best_loss,
                         "epochs_run": len(history) - 1, "train_images": len(x_tr),
                         "config": vars(args)}
    del x_tr
    for split in ("val", "test"):
        part = ds.subset(splits, split)
        imgs = [ds.load_rgb(r) for r in part["rel_path"]]
        t1 = time.perf_counter()
        logit = det.fake_logits(imgs)
        dt = time.perf_counter() - t1
        score = 1 / (1 + np.exp(-logit))
        m = ev.binary_metrics(part["label"], score)
        m["ms_per_image"] = 1000 * dt / len(imgs)
        m["ece"] = ev.expected_calibration_error(part["label"], score)
        metrics[split] = m
        rows.append(part[["rel_path", "split", "label", "pair_id"]].assign(fake_logit=logit, fake_score=score))
    pd.concat(rows).to_csv(OUT / "predictions_mesonet_finetuned.csv", index=False)
    (OUT / "metrics_mesonet_finetuned.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
