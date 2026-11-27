"""Phase 6b: metrics, paired comparisons and uncertainty analysis from raw experiment predictions.

    python scripts/phase6_analyze.py

Inputs : results/phase6/raw_predictions.csv, results/decision_config.json (validation-fitted)
Outputs (results/phase6/)
    metrics_by_condition.csv   model x degradation x level x pipeline: accuracy, precision, recall,
                               F1, ROC-AUC, confusion matrix, abstention, coverage, selective acc.
    comparisons.csv            paired differences with bootstrap 95% CI (over REAL/FAKE pairs) and
                               exact McNemar p-values: drop (B vs A), fixed vs degraded (C-B),
                               adaptive vs degraded (D-B), adaptive vs fixed (D-C)
    system_metrics.csv         MesoNet(fine-tuned)+ViT system rule incl. quality gate and agreement
    adaptive_ops.csv           how often the adaptive pipeline chose each operation, per condition
    quality_vs_performance.csv accuracy / abstention / confidence by number of residual quality flags
    summary.json               headline aggregates (means over the 18 degraded conditions)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import config, evaluation as ev, uncertainty as U  # noqa: E402

OUT = config.RESULTS_DIR / "phase6"
RAW = OUT / "raw_predictions.csv"
INTERIM_OUT = config.RESULTS_DIR / "phase6_interim"
N_BOOT = 1000
KEYS = ["degradation", "level", "pipeline"]


def mcnemar_p(correct_a, correct_b) -> float:
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return 1.0
    return float(binomtest(b, b + c, 0.5).pvalue)


def paired_diff(df_a, df_b, col, rng):
    """Accuracy difference b - a on identical images; bootstrap over pairs."""
    a = df_a.set_index("rel_path").sort_index()
    b = df_b.set_index("rel_path").loc[a.index]
    ca = (a[col] == a["truth"]).to_numpy()
    cb = (b[col] == b["truth"]).to_numpy()
    pid = a["pair_id"].to_numpy()
    uniq, inv = np.unique(pid, return_inverse=True)
    sa = np.bincount(inv, ca.astype(float))
    sb = np.bincount(inv, cb.astype(float))
    cnt = np.bincount(inv)
    idx = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))
    diffs = (sb[idx].sum(1) - sa[idx].sum(1)) / cnt[idx].sum(1)
    return {"acc_a": ca.mean(), "acc_b": cb.mean(), "diff": cb.mean() - ca.mean(),
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
            "mcnemar_p": mcnemar_p(ca, cb), "n": len(ca)}


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", action="store_true",
                    help="analyse the images finished so far into results/phase6_interim (labelled INTERIM); "
                         "the final results in results/phase6 are never touched")
    args = ap.parse_args()
    raw = pd.read_csv(RAW, keep_default_na=False, na_values=[""],
                      on_bad_lines="skip" if args.interim else "error")
    if args.interim:
        OUT = INTERIM_OUT
        OUT.mkdir(parents=True, exist_ok=True)
        # keep only images whose 57 variants are all present (a chunk may be mid-write)
        n_var = raw.groupby("rel_path").size()
        raw = raw[raw["rel_path"].isin(n_var[n_var == n_var.max()].index)]
    raw["ops"] = raw["ops"].fillna("")
    for c in ("in_issues", "out_issues"):
        raw[c] = raw[c].fillna("")
    cfg = U.load_decision_config()
    models = [m for m in cfg["models"] if f"logit_{m}" in raw]
    raw["truth"] = np.where(raw["label"] == 1, "FAKE", "REAL")
    for m in models:
        T, tau = cfg["models"][m]["temperature"], cfg["models"][m]["tau"]
        p = 1 / (1 + np.exp(-raw[f"logit_{m}"].to_numpy() / T))
        raw[f"p_{m}"] = p
        raw[f"forced_{m}"] = np.where(p >= 0.5, "FAKE", "REAL")
        raw[f"dec_{m}"] = U.decide_single(p, tau)

    # ---- per-condition metrics ----------------------------------------------------------------
    rows = []
    for key, g in raw.groupby(KEYS, sort=False):
        for m in models:
            bm = ev.binary_metrics(g["label"], g[f"p_{m}"])
            sm = ev.selective_metrics(g["label"], g[f"dec_{m}"])
            rows.append({**dict(zip(KEYS, key)), "model": m, **bm,
                         **{f"sel_{k}": v for k, v in sm.items()},
                         "ece": ev.expected_calibration_error(g["label"], g[f"p_{m}"]),
                         "mean_confidence": float(U.confidence(g[f"p_{m}"]).mean()),
                         "preprocess_ms": g["preprocess_ms"].mean()})
    met = pd.DataFrame(rows)
    met.to_csv(OUT / "metrics_by_condition.csv", index=False)

    # ---- paired comparisons -------------------------------------------------------------------
    rng = np.random.default_rng(config.SEED)
    idx = {k: g for k, g in raw.groupby(KEYS, sort=False)}
    comps = []
    degs = [(d, l) for d, l in raw[["degradation", "level"]].drop_duplicates().itertuples(index=False)]
    for m in models:
        col = f"forced_{m}"
        base = idx[("original", "none", "none")]
        for d, l in degs:
            pairs = [("fixed_vs_none", (d, l, "none"), (d, l, "fixed")),
                     ("adaptive_vs_none", (d, l, "none"), (d, l, "adaptive")),
                     ("adaptive_vs_fixed", (d, l, "fixed"), (d, l, "adaptive"))]
            if d != "original":
                pairs.insert(0, ("degraded_vs_original", ("original", "none", "none"), (d, l, "none")))
            for name, ka, kb in pairs:
                a = base if ka == ("original", "none", "none") else idx[ka]
                r = paired_diff(a, idx[kb], col, rng)
                comps.append({"model": m, "degradation": d, "level": l, "comparison": name, **r,
                              "significant_0.05": r["mcnemar_p"] < 0.05})
    comp = pd.DataFrame(comps)
    comp.to_csv(OUT / "comparisons.csv", index=False)

    # ---- system rule (fine-tuned MesoNet + ViT) -------------------------------------------------
    sysrows = []
    if {"mesonet_finetuned", "vit"} <= set(models):
        a, b = "mesonet_finetuned", "vit"
        pa, pb = raw[f"p_{a}"].to_numpy(), raw[f"p_{b}"].to_numpy()
        ta, tb = cfg["models"][a]["tau"], cfg["models"][b]["tau"]
        finite = np.isfinite(pa) & np.isfinite(pb)
        agree = (pa >= 0.5) == (pb >= 0.5)
        conf_ok = (U.confidence(pa) >= ta) & (U.confidence(pb) >= tb)
        too_small = raw["in_min_side"].to_numpy() < U.MIN_SIDE_PX
        bad_quality = raw["out_n_flags"].to_numpy() >= U.QUALITY_MAX_RESIDUAL_FLAGS
        label = np.where((pa + pb) / 2 >= 0.5, "FAKE", "REAL").astype(object)
        for name, gate in (("system_no_quality_gate", finite & agree & conf_ok),
                           ("system_with_quality_gate", finite & agree & conf_ok & ~too_small & ~bad_quality)):
            dec = np.where(gate, label, U.UNCERTAIN)
            raw[f"dec_{name}"] = dec
        raw["reason_disagree"] = ~agree
        raw["reason_low_conf"] = agree & ~conf_ok
        raw["reason_quality"] = too_small | bad_quality
        for key, g in raw.groupby(KEYS, sort=False):
            for name in ("system_no_quality_gate", "system_with_quality_gate"):
                sm = ev.selective_metrics(g["label"], g[f"dec_{name}"])
                sysrows.append({**dict(zip(KEYS, key)), "rule": name, **sm,
                                "share_disagree": g["reason_disagree"].mean(),
                                "share_low_confidence": g["reason_low_conf"].mean(),
                                "share_quality_flagged": g["reason_quality"].mean()})
    sysm = pd.DataFrame(sysrows)
    sysm.to_csv(OUT / "system_metrics.csv", index=False)

    # ---- adaptive operation frequencies ------------------------------------------------------
    ad = raw[raw.pipeline == "adaptive"].drop_duplicates(["rel_path", "degradation", "level"])
    op_rows = []
    for (d, l), g in ad.groupby(["degradation", "level"], sort=False):
        ops = g["ops"].str.split(";").explode().str.split("(").str[0]
        freq = ops.value_counts() / len(g)
        op_rows.append({"degradation": d, "level": l, **freq.round(4).to_dict(),
                        "mean_ops_per_image": float(g["ops"].str.count(";").add(1).where(g["ops"] != "none", 0).mean())})
    pd.DataFrame(op_rows).fillna(0).to_csv(OUT / "adaptive_ops.csv", index=False)

    # ---- quality vs performance vs uncertainty -----------------------------------------------
    qrows, corr = [], {}
    for m in models:
        correct = (raw[f"forced_{m}"] == raw["truth"]).astype(float)
        conf = U.confidence(raw[f"p_{m}"])
        for k, g in raw.assign(correct=correct, conf=conf).groupby(raw["out_n_flags"].clip(upper=3)):
            sm = ev.selective_metrics(g["label"], g[f"dec_{m}"])
            qrows.append({"model": m, "residual_flags": f"{int(k)}{'+' if k == 3 else ''}", "n": len(g),
                          "accuracy": g["correct"].mean(), "mean_confidence": g["conf"].mean(),
                          "abstention_rate": sm["abstention_rate"], "selective_accuracy": sm["selective_accuracy"]})
        corr[m] = {
            "spearman_flags_vs_correct": float(spearmanr(raw["out_n_flags"], correct).statistic),
            "spearman_flags_vs_confidence": float(spearmanr(raw["out_n_flags"], conf).statistic),
            "spearman_sharpness_vs_confidence": float(spearmanr(raw["out_sharpness"], conf).statistic),
            "spearman_noise_vs_confidence": float(spearmanr(raw["out_noise_sigma"], conf).statistic),
        }
    pd.DataFrame(qrows).to_csv(OUT / "quality_vs_performance.csv", index=False)

    # ---- headline summary ---------------------------------------------------------------------
    summary = {"models": models, "n_images": int(raw["rel_path"].nunique()), "correlations": corr,
               "interim": bool(args.interim), "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
    info_path = config.RESULTS_DIR / "phase6" / "run_info.json"
    if info_path.exists():
        summary["n_images_planned"] = json.loads(info_path.read_text()).get("n_images")
    deg = met[met.degradation != "original"]
    for m in models:
        s = {}
        clean = met[(met.model == m) & (met.degradation == "original") & (met.pipeline == "none")].iloc[0]
        s["clean"] = {k: float(clean[k]) for k in ("accuracy", "f1", "roc_auc", "sel_abstention_rate", "sel_selective_accuracy")}
        s["clean"]["sel_selective_accuracy_pooled"] = float(clean["sel_selective_accuracy"])
        for pipe in ("none", "fixed", "adaptive"):
            g = deg[(deg.model == m) & (deg.pipeline == pipe)]
            s[f"degraded_{pipe}_mean"] = {k: float(g[k].mean()) for k in
                                          ("accuracy", "f1", "roc_auc", "sel_abstention_rate", "sel_selective_accuracy")}
            # pooled over all accepted predictions of the 18 conditions (audit M1): the plain mean of
            # per-condition selective accuracies weights a condition with 5 answers like one with 300
            accepted = (g["sel_n"] - g["sel_n_uncertain"]).sum()
            s[f"degraded_{pipe}_mean"]["sel_selective_accuracy_pooled"] = (
                float(1 - g["sel_n_incorrect"].sum() / accepted) if accepted else float("nan"))
        c = comp[(comp.model == m) & (comp.degradation != "original")]
        for name in ("adaptive_vs_none", "fixed_vs_none", "adaptive_vs_fixed"):
            cc = c[c.comparison == name]
            s[name] = {"conditions": len(cc),
                       "significant_improvements": int(((cc["diff"] > 0) & cc["significant_0.05"]).sum()),
                       "significant_degradations": int(((cc["diff"] < 0) & cc["significant_0.05"]).sum()),
                       "mean_diff": float(cc["diff"].mean())}
        cl = comp[(comp.model == m) & (comp.degradation == "original")]
        s["clean_image_effect"] = cl[["comparison", "diff", "ci_low", "ci_high", "mcnemar_p"]].to_dict("records")
        summary[m] = s
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
