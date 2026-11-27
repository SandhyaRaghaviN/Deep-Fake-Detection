"""Phase 8: robust MesoNet - fine-tune with random degradation augmentation.

    python scripts/phase8_robust_mesonet.py --benchmark   # time 20 batches, then stop
    python scripts/phase8_robust_mesonet.py               # full run (~1 h CPU)

Why: the phase-2 model was trained on clean images only. On test images with mild blur (sigma 1) or
2x downscaling it called every REAL image FAKE. This run teaches it that blur, noise, JPEG,
low resolution and low light do not change the label (research/augment.py).

Setup
    init        phase-2 checkpoint (meso4_deepguard_best.pt), which is left unchanged
    data        DeepGuard TRAIN split; every batch is freshly augmented (research/augment.py)
    loss        BCE on the REAL logit (official output convention)
    optimiser   Adam lr 1e-4, batch 32, ReduceLROnPlateau(factor 0.3, patience 2)
    selection   lowest loss on the MIXED validation set = clean val + one fixed degraded copy of
                every val image (one of the 18 evaluation conditions, seeded); early stop patience 5
    test        only touched once at the end: clean + all 18 conditions

Outputs
    weights/checkpoints/meso4_robust_best.pt
    results/phase8/history.csv, metrics.json, test_by_condition.csv, predictions_val_mixed.csv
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
from research import augment as A, config, dataset as ds, degradations as D, evaluation as ev  # noqa: E402
from research.models import mesonet  # noqa: E402

OUT = config.RESULTS_DIR / "phase8"
CKPT = config.CHECKPOINT_DIR / "meso4_robust_best.pt"


def to_tensor(batch):
    return torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float().div_(255.0)


@torch.no_grad()
def fake_logits(model, images, bs=128):
    model.eval()
    out = [-model.forward_logit(to_tensor(images[i:i + bs])) for i in range(0, len(images), bs)]
    return torch.cat(out).numpy()


def bce_fake(logit, label):
    return float(nn.functional.binary_cross_entropy_with_logits(
        torch.from_numpy(logit), torch.from_numpy(label.astype(np.float32))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training; evaluate the saved meso4_robust_best.pt (val predictions + test grid)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    torch.manual_seed(config.SEED)
    rng = np.random.default_rng(config.SEED + 8)
    OUT.mkdir(parents=True, exist_ok=True)
    splits = ds.load_splits()

    t0 = time.time()
    va = ds.subset(splits, "val")
    if args.eval_only:
        va_clean = [ds.load_rgb(r) for r in va["rel_path"]]
        va_deg, va_conds = A.fixed_condition_set(va_clean, va["rel_path"])
        model = mesonet.Meso4()
        st = torch.load(CKPT, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        hist = pd.read_csv(OUT / "history.csv") if (OUT / "history.csv").exists() else None
        return final_eval(model, splits, va, va_clean, va_deg, va_conds, st.get("epoch"), st.get("val_loss"),
                          args, note="training stopped manually for time; best checkpoint so far"
                          + (f" (epochs run: {int(hist.epoch.max())})" if hist is not None else ""))
    tr = ds.subset(splits, "train")
    x_tr = np.stack([ds.load_rgb(r) for r in tr["rel_path"]])
    y_tr_real = (tr["label"].to_numpy() == 0).astype(np.float32)
    va_clean = [ds.load_rgb(r) for r in va["rel_path"]]
    va_deg, va_conds = A.fixed_condition_set(va_clean, va["rel_path"])
    va_imgs = va_clean + va_deg
    va_y = np.concatenate([va["label"].to_numpy()] * 2)
    print(f"loaded train {x_tr.shape}, mixed val {len(va_imgs)} in {time.time() - t0:.0f}s", flush=True)

    model = mesonet.Meso4()
    state = torch.load(config.CHECKPOINT_DIR / "meso4_deepguard_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=2)
    lossf = nn.BCEWithLogitsLoss()

    def val_record(epoch, train_loss, secs):
        z = fake_logits(model, va_imgs)
        n = len(va_clean)
        p = 1 / (1 + np.exp(-z))
        acc = lambda a, b: float(((p[a:b] >= .5).astype(int) == va_y[a:b]).mean())  # noqa: E731
        return z, {"epoch": epoch, "train_loss": train_loss, "val_loss": bce_fake(z, va_y),
                   "val_acc_clean": acc(0, n), "val_acc_degraded": acc(n, 2 * n),
                   "val_auc": ev.binary_metrics(va_y, p)["roc_auc"], "lr": opt.param_groups[0]["lr"],
                   "seconds": secs}

    _, rec = val_record(0, np.nan, 0.0)
    history = [rec]
    print(f"epoch 0 (phase-2 model): {rec}", flush=True)
    best, best_epoch, bad = rec["val_loss"], 0, 0
    torch.save({"model": model.state_dict(), "epoch": 0, "val_loss": best}, CKPT)

    n_batches = int(np.ceil(len(x_tr) / args.batch_size))
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        perm = rng.permutation(len(x_tr))
        losses = []
        for b in range(n_batches):
            j = perm[b * args.batch_size:(b + 1) * args.batch_size]
            xb = to_tensor([A.random_degrade(x_tr[i], rng) for i in j])
            opt.zero_grad()
            loss = lossf(model.forward_logit(xb), torch.from_numpy(y_tr_real[j]))
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if args.benchmark and b + 1 == 20:
                dt = (time.time() - t_ep) / 20
                print(f"benchmark: {dt:.3f}s/batch -> ~{dt * n_batches / 60:.1f} min/epoch")
                return
        _, rec = val_record(epoch, float(np.mean(losses)), time.time() - t_ep)
        history.append(rec)
        sched.step(rec["val_loss"])
        print(f"epoch {epoch}: " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                             for k, v in rec.items() if k != "epoch"), flush=True)
        pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)
        if rec["val_loss"] < best - 1e-4:
            best, best_epoch, bad = rec["val_loss"], epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": best}, CKPT)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no improvement for {args.patience} epochs", flush=True)
                break
    del x_tr
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True)["model"])
    final_eval(model, splits, va, va_clean, va_deg, va_conds, best_epoch, best, args)


def final_eval(model, splits, va, va_clean, va_deg, va_conds, best_epoch, best, args, note=""):
    """Selected checkpoint: mixed-val predictions (for calibration) and the full test grid."""
    va_imgs = va_clean + va_deg
    va_y = np.concatenate([va["label"].to_numpy()] * 2)
    z = fake_logits(model, va_imgs)
    pd.DataFrame({"rel_path": list(va["rel_path"]) * 2, "label": va_y,
                  "condition": ["clean"] * len(va_clean) + va_conds, "fake_logit": z}
                 ).to_csv(OUT / "predictions_val_mixed.csv", index=False)

    te = ds.subset(splits, "test")
    te_clean = [ds.load_rgb(r) for r in te["rel_path"]]
    y_te = te["label"].to_numpy()
    rows, preds = [], []
    for cond in [("clean", None)] + D.all_conditions():
        if cond[0] == "clean":
            imgs = te_clean
        else:
            imgs = []
            for im, rp in zip(te_clean, te["rel_path"]):
                d, _ = D.apply(im, cond[0], cond[1], image_id=rp)
                imgs.append(A._resize(d) if d.shape[:2] != (256, 256) else d)
        zt = fake_logits(model, imgs)
        p = 1 / (1 + np.exp(-zt))
        pred = (p >= .5).astype(int)
        name = "clean" if cond[0] == "clean" else f"{cond[0]}:{cond[1]}"
        rows.append({"condition": name, "accuracy": float((pred == y_te).mean()),
                     "real_as_real": float((pred[y_te == 0] == 0).mean()),
                     "fake_as_fake": float((pred[y_te == 1] == 1).mean()),
                     "roc_auc": ev.binary_metrics(y_te, p)["roc_auc"]})
        preds.append(pd.DataFrame({"rel_path": te["rel_path"], "label": y_te, "condition": name, "fake_logit": zt}))
        print(f"test {name:28s} acc {rows[-1]['accuracy']:.3f} real {rows[-1]['real_as_real']:.3f} "
              f"fake {rows[-1]['fake_as_fake']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "test_by_condition.csv", index=False)
    pd.concat(preds).to_csv(OUT / "predictions_test_grid.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(
        {"selected_epoch": best_epoch, "best_mixed_val_loss": best, "config": vars(args), "note": note,
         "test": rows}, indent=2, default=float))
    print("done", flush=True)


if __name__ == "__main__":
    main()
