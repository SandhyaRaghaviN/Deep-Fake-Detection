"""Phase 7: train the ViT-B/16 detector on DeepGuard (CPU-feasible, two stages).

    python scripts/phase7_vit.py --benchmark       # time the backbone on 64 images, then stop
    python scripts/phase7_vit.py                    # cache features, train both stages, select

Stage 1  linear_probe   backbone frozen, Linear(768->2) head on [CLS] features (AdamW, lr 1e-3)
Stage 2  last_block     encoder block 12 + final layernorm + head trained (lr 2e-5 block, 1e-4 head)
                        on cached block-11 outputs; blocks 1-11 stay frozen. Max 4 epochs.
Selection: the stage with the lower VALIDATION loss becomes the ViT used in all experiments.
No augmentation is used (activations are cached once), and only TRAIN images are used to fit.

Outputs
    weights/checkpoints/vit_linear_probe_best.pt, vit_last_block_best.pt
    results/phase7/history_*.csv, vit_selection.json, predictions_vit.csv, metrics_vit.json
"""
from __future__ import annotations

import argparse
import copy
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
from research.models import vit  # noqa: E402

OUT = config.RESULTS_DIR / "phase7"
CACHE = config.CACHE_DIR / "vit"


def cache_split(backbone, part: pd.DataFrame, name: str, with_blocks: bool):
    """One backbone pass -> CLS features (N,768) and optionally block-11 outputs (N,197,768) fp16."""
    cls_path = CACHE / f"{name}_cls.npy"
    blk_path = CACHE / f"{name}_block11.npy"
    if cls_path.exists() and (blk_path.exists() or not with_blocks):
        return np.load(cls_path), (np.load(blk_path, mmap_mode="r") if with_blocks else None)
    n = len(part)
    cls = np.zeros((n, vit.HIDDEN), np.float32)
    blk = np.lib.format.open_memmap(blk_path, mode="w+", dtype=np.float16,
                                    shape=(n, 197, vit.HIDDEN)) if with_blocks else None
    t0 = time.time()
    bs = 32
    with torch.no_grad():
        for i in range(0, n, bs):
            imgs = [ds.load_rgb(r) for r in part["rel_path"].iloc[i:i + bs]]
            out = backbone(pixel_values=vit.to_input(imgs), output_hidden_states=True)
            cls[i:i + len(imgs)] = out.last_hidden_state[:, 0].numpy()
            if with_blocks:
                blk[i:i + len(imgs)] = out.hidden_states[11].numpy().astype(np.float16)
            if (i // bs) % 20 == 0:
                rate = (i + len(imgs)) / (time.time() - t0)
                print(f"  {name}: {i + len(imgs)}/{n}  {rate:.1f} img/s", flush=True)
    np.save(cls_path, cls)
    if with_blocks:
        blk.flush()
        del blk
        blk = np.load(blk_path, mmap_mode="r")
    return cls, blk


def bce_from_two_logits(z, y):
    return nn.functional.cross_entropy(z, torch.as_tensor(y, dtype=torch.long))


def train_linear_probe(x_tr, y_tr, x_va, y_va, epochs=300, patience=20):
    torch.manual_seed(config.SEED)
    head = nn.Linear(vit.HIDDEN, 2)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, xv = torch.from_numpy(x_tr), torch.from_numpy(x_va)
    rng = np.random.default_rng(config.SEED)
    best, best_state, best_ep, bad, hist = np.inf, None, 0, 0, []
    for ep in range(1, epochs + 1):
        head.train()
        perm = rng.permutation(len(xt))
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]
            opt.zero_grad()
            loss = bce_from_two_logits(head(xt[j]), y_tr[j])
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            tl = bce_from_two_logits(head(xt), y_tr).item()
            zv = head(xv)
            vl = bce_from_two_logits(zv, y_va).item()
        acc = float(((zv[:, 1] > zv[:, 0]).numpy().astype(int) == y_va).mean())
        hist.append({"epoch": ep, "train_loss": tl, "val_loss": vl, "val_acc": acc})
        if vl < best - 1e-5:
            best, best_state, best_ep, bad = vl, copy.deepcopy(head.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(best_state)
    return head, best, best_ep, pd.DataFrame(hist)


def train_last_block(backbone, head_init, blk_tr, y_tr, blk_va, y_va, epochs=4, bs=32):
    torch.manual_seed(config.SEED)
    block = copy.deepcopy(vit.encoder_blocks(backbone)[-1])
    norm = copy.deepcopy(backbone.layernorm)
    head = copy.deepcopy(head_init)
    params = [{"params": list(block.parameters()) + list(norm.parameters()), "lr": 2e-5},
              {"params": head.parameters(), "lr": 1e-4}]
    for p in list(block.parameters()) + list(norm.parameters()):
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    rng = np.random.default_rng(config.SEED)

    def forward(h):
        return head(norm(vit.run_block(block, h))[:, 0])

    def evaluate():
        block.eval(); norm.eval(); head.eval()
        zs = []
        with torch.no_grad():
            for i in range(0, len(blk_va), 128):
                zs.append(forward(torch.from_numpy(np.asarray(blk_va[i:i + 128], np.float32))))
        z = torch.cat(zs)
        return bce_from_two_logits(z, y_va).item(), float(((z[:, 1] > z[:, 0]).numpy().astype(int) == y_va).mean())

    vl0, acc0 = evaluate()
    print(f"  last_block epoch 0: val_loss {vl0:.4f} acc {acc0:.4f}", flush=True)
    best = vl0
    best_states = (copy.deepcopy(block.state_dict()), copy.deepcopy(norm.state_dict()), copy.deepcopy(head.state_dict()))
    best_ep, hist = 0, [{"epoch": 0, "train_loss": np.nan, "val_loss": vl0, "val_acc": acc0, "seconds": 0}]
    for ep in range(1, epochs + 1):
        block.train(); norm.train(); head.train()
        t0 = time.time()
        perm = rng.permutation(len(blk_tr))
        losses = []
        for i in range(0, len(perm), bs):
            j = np.sort(perm[i:i + bs])
            h = torch.from_numpy(np.asarray(blk_tr[j], np.float32))
            opt.zero_grad()
            loss = bce_from_two_logits(forward(h), y_tr[j])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        vl, acc = evaluate()
        hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_loss": vl, "val_acc": acc,
                     "seconds": time.time() - t0})
        print(f"  last_block epoch {ep}: train {np.mean(losses):.4f} val_loss {vl:.4f} acc {acc:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if vl < best - 1e-5:
            best, best_ep = vl, ep
            best_states = (copy.deepcopy(block.state_dict()), copy.deepcopy(norm.state_dict()), copy.deepcopy(head.state_dict()))
    return best_states, best, best_ep, pd.DataFrame(hist)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--block-epochs", type=int, default=4)
    ap.add_argument("--skip-last-block", action="store_true")
    args = ap.parse_args()
    config.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    backbone = vit.load_backbone()
    splits = ds.load_splits()
    if args.benchmark:
        part = ds.subset(splits, "train", n_pairs=32)
        imgs = [ds.load_rgb(r) for r in part["rel_path"]]
        t0 = time.time()
        vit.cls_features(backbone, imgs)
        dt = (time.time() - t0) / len(imgs)
        print(f"ViT-B/16 forward: {1000 * dt:.0f} ms/image -> train+val cache ~{dt * 9098 / 60:.0f} min")
        return

    parts = {s: ds.subset(splits, s) for s in ("train", "val")}
    feats = {}
    for s, part in parts.items():
        print(f"caching {s} ({len(part)} images)", flush=True)
        feats[s] = cache_split(backbone, part, s, with_blocks=not args.skip_last_block)
    y = {s: parts[s]["label"].to_numpy() for s in parts}

    print("stage 1: linear probe", flush=True)
    head, lp_loss, lp_ep, lp_hist = train_linear_probe(feats["train"][0], y["train"], feats["val"][0], y["val"])
    lp_hist.to_csv(OUT / "history_linear_probe.csv", index=False)
    torch.save({"stage": "linear_probe", "head": head.state_dict(), "epoch": lp_ep, "val_loss": lp_loss},
               config.CHECKPOINT_DIR / "vit_linear_probe_best.pt")
    print(f"  linear probe best epoch {lp_ep} val_loss {lp_loss:.4f}", flush=True)

    selection = {"checkpoint": "vit_linear_probe_best.pt", "stage": "linear_probe",
                 "val_loss": {"linear_probe": lp_loss}}
    if not args.skip_last_block:
        print("stage 2: last block", flush=True)
        (b_state, n_state, h_state), lb_loss, lb_ep, lb_hist = train_last_block(
            backbone, head, feats["train"][1], y["train"], feats["val"][1], y["val"], epochs=args.block_epochs)
        lb_hist.to_csv(OUT / "history_last_block.csv", index=False)
        torch.save({"stage": "last_block", "head": h_state, "block_state": b_state, "layernorm_state": n_state,
                    "epoch": lb_ep, "val_loss": lb_loss}, config.CHECKPOINT_DIR / "vit_last_block_best.pt")
        selection["val_loss"]["last_block"] = lb_loss
        if lb_loss < lp_loss:
            selection.update(checkpoint="vit_last_block_best.pt", stage="last_block")
    (OUT / "vit_selection.json").write_text(json.dumps(selection, indent=2))
    print("selected:", selection, flush=True)

    # evaluate the selected detector end-to-end from raw images on val and test (clean)
    det = vit.ViTDetector()
    rows, metrics = [], {"selection": selection}
    for s in ("val", "test"):
        part = ds.subset(splits, s)
        imgs = [ds.load_rgb(r) for r in part["rel_path"]]
        t0 = time.perf_counter()
        logit = det.fake_logits(imgs)
        dt = time.perf_counter() - t0
        score = 1 / (1 + np.exp(-logit))
        m = ev.binary_metrics(part["label"], score)
        m["ms_per_image"] = 1000 * dt / len(imgs)
        m["ece"] = ev.expected_calibration_error(part["label"], score)
        metrics[s] = m
        rows.append(part[["rel_path", "split", "label", "pair_id"]].assign(fake_logit=logit, fake_score=score))
    pd.concat(rows).to_csv(OUT / "predictions_vit.csv", index=False)
    (OUT / "metrics_vit.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
