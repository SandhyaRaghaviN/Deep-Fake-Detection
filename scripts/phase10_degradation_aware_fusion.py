"""Phase 10: degradation-aware decision fusion (proposed method) vs baselines, with ablations.

    python scripts/phase10_degradation_aware_fusion.py      (after phases 8, 8b and 9)

Fit on the MIXED validation set (research/fusion.py); evaluate once on the ViT test subset
(200 test images = 100 REAL/FAKE pairs x 19 conditions = 3,800 predictions per system).

Systems (identical images, identical temperatures from phase 9, same target selective accuracy)
    S1  MesoNet robust               global threshold
    S2  ViT robust                   global threshold
    S3  mean fusion (w = 0.5)        global threshold          <- strongest simple baseline
    A1  regime weights               global threshold          (ablation: weights only)
    A2  mean fusion                  regime thresholds         (ablation: thresholds only)
    S4  degradation-aware fusion     regime weights + regime thresholds   <- PROPOSED
    S4+ S4 + blur gate + confident-disagreement rule (phase 9) = the system used by the app
        (the app's face-domain check is not applied: every test image is an in-domain face crop)

Metrics: coverage (answered REAL/FAKE), selective accuracy, error rate over ALL images (wrong
answers / all), REAL->FAKE and FAKE->REAL rates, AURC (area under the risk-coverage curve of the
fused score; lower is better). Paired bootstrap over test pairs (2,000 resamples, seed 42) for
S4 - baseline differences.

Outputs: results/phase10/systems.csv, by_regime.csv, by_condition.csv, bootstrap.csv, summary.json;
the fitted fusion is added to results/decision_config_robust.json (key "fusion") for the app.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import augment as A, config, dataset as ds, degradations as D  # noqa: E402
from research import fusion as F, quality as Q, robust as R  # noqa: E402

P8, OUT = config.RESULTS_DIR / "phase8", config.RESULTS_DIR / "phase10"
B = 2000


def raw_mixed_val(va, th):
    """Regimes (from the image at its own resolution) and 256px sharpness for the mixed val set."""
    clean = [ds.load_rgb(r) for r in va["rel_path"]]
    _, conds = A.fixed_condition_set(clean, va["rel_path"])
    reg, sharp = [], []
    for im in clean:
        reg.append(F.regime_of(im, th)); sharp.append(R.sharpness(im))
    for im, rp, c in zip(clean, va["rel_path"], conds):
        k, lv = c.split(":")
        raw = D.apply(im, k, lv, image_id=rp)[0]
        reg.append(F.regime_of(raw, th)); sharp.append(R.sharpness(R.model_input(raw)))
    return np.array(reg), np.array(sharp), ["clean"] * len(clean) + conds


def aurc(p, y):
    conf = np.maximum(p, 1 - p)
    order = np.argsort(-conf, kind="stable")
    wrong = ((p[order] >= .5).astype(int) != y[order]).astype(float)
    return float(np.mean(np.cumsum(wrong) / np.arange(1, len(wrong) + 1)))


def summarise(dec, p, y):
    truth = np.where(y == 1, "FAKE", "REAL")
    ans = dec != "UNCERTAIN"
    wrong = ans & (dec != truth)
    return {"coverage": ans.mean(), "selective_acc": (dec[ans] == truth[ans]).mean() if ans.any() else np.nan,
            "error_rate": wrong.mean(), "real_called_fake": (dec[y == 0] == "FAKE").mean(),
            "fake_called_real": (dec[y == 1] == "REAL").mean(), "uncertain": (~ans).mean(),
            "aurc": aurc(p, y)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = R.load_config()
    if cfg is None or "vit" not in cfg["models"]:
        sys.exit("Needs phase 9 with the robust ViT (results/decision_config_robust.json with a 'vit' entry).")
    th = Q.load_thresholds()
    splits = ds.load_splits()
    T = {k: v["temperature"] for k, v in cfg["models"].items()}
    target = cfg["target_selective_acc"]

    # ---- fit on mixed validation ----
    va = ds.subset(splits, "val")
    mv, vv = pd.read_csv(P8 / "predictions_val_mixed.csv"), pd.read_csv(P8 / "vit_predictions_val_mixed.csv")
    print("blind regimes for mixed validation", flush=True)
    reg_va, sharp_va, conds_va = raw_mixed_val(va, th)
    assert list(mv["condition"]) == conds_va == list(vv["condition"])
    y_va = mv["label"].to_numpy()
    pm_va, pv_va = R.sigmoid(mv["fake_logit"] / T["mesonet"]), R.sigmoid(vv["fake_logit"] / T["vit"])
    fcfg = F.fit(pm_va, pv_va, y_va, reg_va, target=target)
    print(json.dumps(fcfg, indent=2), flush=True)

    glob = {"S1": F.fit(pm_va, pm_va, y_va, np.full(len(y_va), "clean"), target)["global"]["tau"],
            "S2": F.fit(pv_va, pv_va, y_va, np.full(len(y_va), "clean"), target)["global"]["tau"]}
    mean_cfg = {"regimes": {r: {"w_mesonet": 0.5, "tau": 0} for r in F.REGIMES}}
    pmean_va = 0.5 * (pm_va + pv_va)
    glob["S3"] = F._tau(pmean_va, y_va, target)
    glob["A1"] = F._tau(F.fused_score(pm_va, pv_va, reg_va, fcfg), y_va, target)
    a2 = {"regimes": {r: {"w_mesonet": 0.5, "tau": max(F._tau(pmean_va[reg_va == r], y_va[reg_va == r], target), .6)
                          if (reg_va == r).sum() >= F.MIN_N else max(glob["S3"], .6)} for r in F.REGIMES}}
    glob = {k: max(v, 0.6) for k, v in glob.items()}

    # ---- test grid (ViT subset) ----
    gm = pd.read_csv(P8 / "predictions_test_grid.csv")
    gv = pd.read_csv(P8 / "vit_predictions_test_grid.csv")
    g = gv.merge(gm, on=["rel_path", "condition", "label"], suffixes=("_vit", "_meso"))
    pair_of = splits.set_index("rel_path")["pair_id"]
    g["pair_id"] = g["rel_path"].map(pair_of)
    print("blind regimes for the test grid", flush=True)
    cache = {rp: ds.load_rgb(rp) for rp in g["rel_path"].unique()}
    regs, sharps = [], []
    for rp, c in zip(g["rel_path"], g["condition"]):
        raw = cache[rp] if c == "clean" else D.apply(cache[rp], *c.split(":"), image_id=rp)[0]
        regs.append(F.regime_of(raw, th)); sharps.append(R.sharpness(R.model_input(raw)))
    g["regime"], g["sharpness"] = regs, sharps
    y = g["label"].to_numpy()
    pm = R.sigmoid(g["fake_logit_meso"].to_numpy() / T["mesonet"])
    pv = R.sigmoid(g["fake_logit_vit"].to_numpy() / T["vit"])
    reg = g["regime"].to_numpy()
    pmean, pfus = 0.5 * (pm + pv), F.fused_score(pm, pv, reg, fcfg)

    def thr(p, t):
        d = np.where(p >= .5, "FAKE", "REAL").astype(object)
        d[np.maximum(p, 1 - p) < t] = "UNCERTAIN"
        return d

    s4 = F.decide(pm, pv, reg, fcfg)
    s4plus = s4.copy()
    s4plus[g["sharpness"].to_numpy() < cfg["blur_threshold"]] = "UNCERTAIN"
    disagree = ((pm >= .5) != (pv >= .5)) & (R.conf(pm) >= cfg["disagree_conf"]) & (R.conf(pv) >= cfg["disagree_conf"])
    s4plus[disagree] = "UNCERTAIN"
    systems = {
        "S1 MesoNet robust": (thr(pm, glob["S1"]), pm),
        "S2 ViT robust": (thr(pv, glob["S2"]), pv),
        "S3 mean fusion, global tau": (thr(pmean, glob["S3"]), pmean),
        "A1 regime weights, global tau": (thr(pfus, glob["A1"]), pfus),
        "A2 mean fusion, regime tau": (F.decide(pm, pv, reg, a2), pmean),
        "S4 degradation-aware fusion (proposed)": (s4, pfus),
        "S4+ proposed + blur gate + disagreement (app)": (s4plus, pfus),
    }
    rows = [{"system": k, **summarise(d, p, y)} for k, (d, p) in systems.items()]
    sys_df = pd.DataFrame(rows)
    sys_df.to_csv(OUT / "systems.csv", index=False)

    by_reg = []
    for r in F.REGIMES:
        m = reg == r
        if m.any():
            for k in ("S3 mean fusion, global tau", "S4 degradation-aware fusion (proposed)"):
                d, p = systems[k]
                by_reg.append({"regime": r, "system": k, "n": int(m.sum()), **summarise(d[m], p[m], y[m])})
    pd.DataFrame(by_reg).to_csv(OUT / "by_regime.csv", index=False)

    by_cond = []
    for c in g["condition"].unique():
        m = (g["condition"] == c).to_numpy()
        for k in ("S3 mean fusion, global tau", "S4+ proposed + blur gate + disagreement (app)"):
            by_cond.append({"condition": c, "system": k, **summarise(systems[k][0][m], systems[k][1][m], y[m])})
    pd.DataFrame(by_cond).to_csv(OUT / "by_condition.csv", index=False)

    # ---- paired bootstrap over pairs ----
    rng = np.random.default_rng(config.SEED)
    pairs = g["pair_id"].to_numpy()
    uniq = np.unique(pairs)
    idx_of = {p: np.nonzero(pairs == p)[0] for p in uniq}
    boot = []
    prop = "S4 degradation-aware fusion (proposed)"
    for base in ("S1 MesoNet robust", "S2 ViT robust", "S3 mean fusion, global tau",
                 "A1 regime weights, global tau", "A2 mean fusion, regime tau"):
        diffs = {m: [] for m in ("coverage", "error_rate", "aurc")}
        for _ in range(B):
            ii = np.concatenate([idx_of[p] for p in rng.choice(uniq, len(uniq))])
            a, b = summarise(systems[prop][0][ii], systems[prop][1][ii], y[ii]), \
                summarise(systems[base][0][ii], systems[base][1][ii], y[ii])
            for m in diffs:
                diffs[m].append(a[m] - b[m])
        point_a, point_b = summarise(*systems[prop], y), summarise(*systems[base], y)
        for m, v in diffs.items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            boot.append({"comparison": f"S4 - {base.split(' ')[0]}", "metric": m,
                         "diff": point_a[m] - point_b[m], "ci_low": lo, "ci_high": hi,
                         "significant": bool(lo > 0 or hi < 0)})
    bdf = pd.DataFrame(boot)
    bdf.to_csv(OUT / "bootstrap.csv", index=False)

    cfg["fusion"] = fcfg
    R.ROBUST_JSON.write_text(json.dumps(cfg, indent=2))
    (OUT / "summary.json").write_text(json.dumps(
        {"n_predictions": len(g), "n_images": int(g["rel_path"].nunique()), "n_pairs": len(uniq),
         "global_taus": glob, "fusion": fcfg, "systems": rows, "bootstrap": boot,
         "test_regime_counts": g["regime"].value_counts().to_dict()}, indent=2, default=float))
    pd.set_option("display.width", 220)
    print(sys_df.round(4).to_string(index=False))
    print(pd.DataFrame(by_reg).round(3).to_string(index=False))
    print(bdf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
