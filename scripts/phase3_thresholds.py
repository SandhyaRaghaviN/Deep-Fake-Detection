"""Phase 3: fit temperature scaling and UNCERTAIN thresholds on the VALIDATION split only.

    python scripts/phase3_thresholds.py

Reads the clean validation predictions written in phases 2 and 7, then for each model:
    temperature  T   minimises validation NLL of sigmoid(fake_logit / T)
    threshold    tau confidence at which TARGET_COVERAGE of validation images are kept (>= TAU_FLOOR)
Writes results/decision_config.json (used by every later experiment and by the app) and
results/phase3/threshold_report.json (validation and test metrics before/after calibration,
risk-coverage curves). Test predictions are only scored, never used to fit anything.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import config, evaluation as ev, uncertainty as U  # noqa: E402

OUT = config.RESULTS_DIR / "phase3"
SOURCES = {
    "mesonet_pretrained": config.RESULTS_DIR / "phase2" / "predictions_mesonet_pretrained.csv",
    "mesonet_finetuned": config.RESULTS_DIR / "phase2" / "predictions_mesonet_finetuned.csv",
    "vit": config.RESULTS_DIR / "phase7" / "predictions_vit.csv",
}


def sig(z, t=1.0):
    return 1 / (1 + np.exp(-np.asarray(z) / t))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = {"target_coverage": U.TARGET_COVERAGE, "tau_floor": U.TAU_FLOOR,
           "quality_max_residual_flags": U.QUALITY_MAX_RESIDUAL_FLAGS, "min_side_px": U.MIN_SIDE_PX,
           "fitted_on": "clean validation split", "models": {}}
    report = {}
    preds = {}
    for name, path in SOURCES.items():
        if not path.exists():
            print(f"skip {name}: {path} not found")
            continue
        df = pd.read_csv(path)
        preds[name] = df
        va, te = df[df.split == "val"], df[df.split == "test"]
        T = ev.fit_temperature(va["label"], va["fake_logit"])
        p_va, p_te = sig(va["fake_logit"], T), sig(te["fake_logit"], T)
        tau = U.choose_threshold(p_va)
        cfg["models"][name] = {"temperature": T, "tau": tau}
        r = {"temperature": T, "tau": tau, "margin_threshold_equivalent": 2 * tau - 1}
        for split, d, p in (("val", va, p_va), ("test", te, p_te)):
            r[split] = {
                "ece_raw": ev.expected_calibration_error(d["label"], sig(d["fake_logit"])),
                "ece_calibrated": ev.expected_calibration_error(d["label"], p),
                **ev.binary_metrics(d["label"], p),
                **{f"sel_{k}": v for k, v in ev.selective_metrics(d["label"], U.decide_single(p, tau)).items()},
            }
            rc = ev.risk_coverage_curve(d["label"], p, 21)
            r[split]["risk_coverage"] = {k: np.round(v, 4).tolist() for k, v in rc.items()}
        report[name] = r
        print(f"{name}: T={T:.3f} tau={tau:.3f}  val coverage {r['val']['sel_coverage']:.3f} "
              f"sel.acc {r['val']['sel_selective_accuracy']:.4f} | test coverage {r['test']['sel_coverage']:.3f} "
              f"sel.acc {r['test']['sel_selective_accuracy']:.4f}  ECE val {r['val']['ece_raw']:.3f}->{r['val']['ece_calibrated']:.3f}")

    # system rule on clean data (MesoNet fine-tuned + ViT), for reference
    if {"mesonet_finetuned", "vit"} <= set(preds):
        a = preds["mesonet_finetuned"].set_index("rel_path")
        b = preds["vit"].set_index("rel_path")
        for split in ("val", "test"):
            idx = a.index[a.split == split]
            decisions = []
            for rp in idx:
                s = {m: float(sig(src.loc[rp, "fake_logit"], cfg["models"][m]["temperature"]))
                     for m, src in (("mesonet_finetuned", a), ("vit", b))}
                decisions.append(U.decide_system(s, {m: cfg["models"][m]["tau"] for m in s}).decision)
            report.setdefault("system", {})[split] = ev.selective_metrics(a.loc[idx, "label"], decisions)
        print("system (clean):", {k: round(v["coverage"], 3) for k, v in report["system"].items()},
              {k: round(v["selective_accuracy"], 4) for k, v in report["system"].items()})
    U.save_decision_config(cfg)
    (OUT / "threshold_report.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
