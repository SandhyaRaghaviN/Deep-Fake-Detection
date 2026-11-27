"""Phase 9: calibrate the robust REAL / FAKE / UNCERTAIN system and evaluate it on the test grid.

    python scripts/phase9_calibrate_robust.py

Fitted on the MIXED validation set only (clean val + one fixed degraded copy per image):
    temperature      per model, minimising validation NLL
    blur_threshold   sharpness (Laplacian variance of the 256px model input) below which the
                     combined model's validation accuracy falls under BLUR_MIN_ACC -> UNCERTAIN
    tau              smallest combined confidence at which accepted validation predictions reach
                     TARGET_SELECTIVE_ACC (never below TAU_FLOOR)
    disagree_conf    fixed at 0.75 (both models at least this sure of opposite labels -> UNCERTAIN)

Test (touched once): clean + 18 degradation conditions. MesoNet-only system on all 1,606 test
images; two-model system on the ViT test subset (200 images) when the robust ViT exists.

Outputs
    results/decision_config_robust.json
    results/phase9/system_test_by_condition.csv, calibration_report.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import augment as A, config, dataset as ds, degradations as D, evaluation as ev, robust as R  # noqa: E402

P8 = config.RESULTS_DIR / "phase8"
OUT = config.RESULTS_DIR / "phase9"
TARGET_SELECTIVE_ACC = 0.97
BLUR_MIN_ACC = 0.85
TAU_FLOOR = 0.60
DISAGREE_CONF = 0.75
TEMPERATURE_GRID = np.exp(np.linspace(np.log(0.2), np.log(8), 400))  # search range for T


def sharpness_of(images):
    return np.array([R.sharpness(R.model_input(im)) for im in images])


def mixed_val_images(va):
    clean = [ds.load_rgb(r) for r in va["rel_path"]]
    deg, conds = A.fixed_condition_set(clean, va["rel_path"])
    return clean + deg, ["clean"] * len(clean) + conds


def choose_blur_threshold(p, y, sharp, n_bins=20):
    """Sort by sharpness; walk up from the blurriest bin while bin accuracy < BLUR_MIN_ACC."""
    order = np.argsort(sharp)
    bins = np.array_split(order, n_bins)
    th, rows = 0.0, []
    still_bad = True
    for b in bins:
        acc = float(((p[b] >= .5).astype(int) == y[b]).mean())
        rows.append({"sharp_min": float(sharp[b].min()), "sharp_max": float(sharp[b].max()), "accuracy": acc})
        if still_bad and acc < BLUR_MIN_ACC:
            th = float(sharp[b].max())
        else:
            still_bad = False
    return th, rows


def choose_tau(p, y, keep):
    for tau in np.round(np.arange(0.5, 0.995, 0.005), 3):
        acc_mask = keep & (R.conf(p) >= tau)
        if acc_mask.sum() == 0:
            break
        if ((p[acc_mask] >= .5).astype(int) == y[acc_mask]).mean() >= TARGET_SELECTIVE_ACC:
            return max(float(tau), TAU_FLOOR)
    return 1.0   # target unreachable: always abstain (same convention as research/fusion.py)


def outcome_row(name, dec, y):
    r = {"condition": name, "n": len(y)}
    for lab, cls in (("real", 0), ("fake", 1)):
        d = dec[y == cls]
        r[f"{lab}_correct"] = float((d == ("REAL" if cls == 0 else "FAKE")).mean())
        r[f"{lab}_uncertain"] = float((d == "UNCERTAIN").mean())
        r[f"{lab}_wrong"] = float((d == ("FAKE" if cls == 0 else "REAL")).mean())
    acc = dec != "UNCERTAIN"
    r["coverage"] = float(acc.mean())
    truth = np.where(y == 1, "FAKE", "REAL")
    r["selective_acc"] = float((dec[acc] == truth[acc]).mean()) if acc.any() else float("nan")
    return r


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    splits = ds.load_splits()
    va = ds.subset(splits, "val")
    meso_val = pd.read_csv(P8 / "predictions_val_mixed.csv")
    has_vit = R.VIT_CKPT.exists() and (P8 / "vit_predictions_val_mixed.csv").exists()
    y = meso_val["label"].to_numpy()

    print("measuring sharpness of mixed validation images", flush=True)
    va_imgs, va_conds = mixed_val_images(va)
    assert list(meso_val["condition"]) == va_conds, "validation set mismatch with phase 8"
    sharp_va = sharpness_of(va_imgs)
    del va_imgs

    models = {"mesonet": meso_val["fake_logit"].to_numpy()}
    if has_vit:
        vit_val = pd.read_csv(P8 / "vit_predictions_val_mixed.csv")
        assert list(vit_val["condition"]) == va_conds
        models["vit"] = vit_val["fake_logit"].to_numpy()

    cfg = {"fitted_on": "mixed validation split (clean + one degraded copy per image)",
           "target_selective_acc": TARGET_SELECTIVE_ACC, "blur_min_acc": BLUR_MIN_ACC,
           "disagree_conf": DISAGREE_CONF, "min_side_px": R.MIN_SIDE_PX, "models": {}}
    p_va = {}
    for k, z in models.items():
        t = ev.fit_temperature(y, z, grid=TEMPERATURE_GRID)
        cfg["models"][k] = {"temperature": t}
        p_va[k] = R.sigmoid(z / t)
    mean_p = np.mean(list(p_va.values()), axis=0)
    cfg["blur_threshold"], blur_bins = choose_blur_threshold(mean_p, y, sharp_va)
    keep = sharp_va >= cfg["blur_threshold"]
    if len(p_va) > 1:
        ps = np.stack(list(p_va.values()))
        lab = ps >= .5
        keep &= ~((lab.any(0) & ~lab.all(0)) & (R.conf(ps) >= DISAGREE_CONF).all(0))
    cfg["tau"] = choose_tau(mean_p, y, keep)
    R.ROBUST_JSON.write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg, indent=2), flush=True)

    dec_va = R.decide_arrays(p_va, cfg, sharp_va)
    val_rows = [outcome_row("val clean", dec_va[:len(va)], y[:len(va)]),
                outcome_row("val degraded", dec_va[len(va):], y[len(va):])]

    # ---- test grid ----
    grid_m = pd.read_csv(P8 / "predictions_test_grid.csv")
    te = ds.subset(splits, "test")
    te_clean = {rp: ds.load_rgb(rp) for rp in te["rel_path"]}
    rows = []
    sharp_cache = {}
    print("evaluating test grid", flush=True)
    for name, g in grid_m.groupby("condition", sort=False):
        imgs = []
        for rp in g["rel_path"]:
            if name == "clean":
                imgs.append(te_clean[rp])
            else:
                k, lv = name.split(":")
                imgs.append(D.apply(te_clean[rp], k, lv, image_id=rp)[0])
        s = sharpness_of(imgs)
        sharp_cache[name] = dict(zip(g["rel_path"], s))
        p = {"mesonet": R.sigmoid(g["fake_logit"].to_numpy() / cfg["models"]["mesonet"]["temperature"])}
        one = {**cfg, "models": {"mesonet": cfg["models"]["mesonet"]}}
        rows.append({"system": "MesoNet robust", **outcome_row(name, R.decide_arrays(p, one, s), g["label"].to_numpy())})
    if has_vit:
        grid_v = pd.read_csv(P8 / "vit_predictions_test_grid.csv")
        for name, gv in grid_v.groupby("condition", sort=False):
            gm = grid_m[grid_m["condition"] == name].set_index("rel_path").loc[gv["rel_path"]]
            p = {"mesonet": R.sigmoid(gm["fake_logit"].to_numpy() / cfg["models"]["mesonet"]["temperature"]),
                 "vit": R.sigmoid(gv["fake_logit"].to_numpy() / cfg["models"]["vit"]["temperature"])}
            s = np.array([sharp_cache[name][rp] for rp in gv["rel_path"]])
            rows.append({"system": "MesoNet + ViT robust",
                         **outcome_row(name, R.decide_arrays(p, cfg, s), gv["label"].to_numpy())})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "system_test_by_condition.csv", index=False)
    (OUT / "calibration_report.json").write_text(json.dumps(
        {"config": cfg, "blur_bins": blur_bins, "validation": val_rows}, indent=2, default=float))
    pd.set_option("display.width", 200)
    print(pd.DataFrame(val_rows).round(3).to_string(index=False))
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
