"""Phase 5a: calibrate quality thresholds on CLEAN validation images and diagnose the estimator.

    python scripts/phase5_calibrate_quality.py

1. Quality measures on all clean validation images -> thresholds (1st/99th percentiles).
2. Diagnostic on 200 validation pairs (400 images, validation only, never test):
   apply each degradation, record which flags fire and which operations the adaptive
   pipeline selects. This measures how well the BLIND estimator recognises each degradation.
3. Time both pipelines.

Outputs: results/quality_thresholds.json, results/phase5/flag_rates.csv,
         results/phase5/adaptive_operation_rates.csv, results/phase5/pipeline_timing.json
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import config, dataset as ds, degradations as D, preprocessing as P, quality as Q  # noqa: E402

OUT = config.RESULTS_DIR / "phase5"


def op_name(op: str) -> str:
    return op.split("(")[0]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    splits = ds.load_splits()
    val = ds.subset(splits, "val")
    t0 = time.time()
    clean = [ds.load_rgb(r) for r in val["rel_path"]]
    th = Q.calibrate_thresholds(clean)
    Q.save_thresholds(th)
    print("thresholds:", {k: round(v, 3) for k, v in th.items() if isinstance(v, float)})

    diag = ds.subset(splits, "val", n_pairs=200)
    imgs = [(r, ds.load_rgb(r)) for r in diag["rel_path"]]
    flag_rows, op_rows = [], []
    t_fixed, t_adapt, n_runs = 0.0, 0.0, 0
    conditions = [("original", "none")] + D.all_conditions()
    for key, level in conditions:
        flags_c, ops_c = Counter(), Counter()
        for rid, rgb in imgs:
            x = rgb if key == "original" else D.apply(rgb, key, level, rid)[0]
            a = Q.assess(x, th)
            for f in a["issues"]:
                flags_c[f] += 1
            if not a["issues"]:
                flags_c["(no flag)"] += 1
            t1 = time.perf_counter()
            _, ops, _ = P.adaptive_pipeline(x, th)
            t_adapt += time.perf_counter() - t1
            for o in sorted({op_name(o) for o in ops}):
                ops_c[o] += 1
            if key in ("original", "gaussian_noise"):      # timing sample for the fixed pipeline
                t1 = time.perf_counter()
                P.fixed_pipeline(x, th)
                t_fixed += time.perf_counter() - t1
                n_runs += 1
        n = len(imgs)
        flag_rows.append({"degradation": key, "level": level, **{k: v / n for k, v in flags_c.items()}})
        op_rows.append({"degradation": key, "level": level, **{k: v / n for k, v in ops_c.items()}})
        print(f"{key:17s} {level:8s} flags={dict(flags_c)}  ops={dict(ops_c)}", flush=True)

    pd.DataFrame(flag_rows).fillna(0).round(3).to_csv(OUT / "flag_rates.csv", index=False)
    pd.DataFrame(op_rows).fillna(0).round(3).to_csv(OUT / "adaptive_operation_rates.csv", index=False)
    timing = {"adaptive_ms_per_image": 1000 * t_adapt / (len(imgs) * len(conditions)),
              "fixed_ms_per_image": 1000 * t_fixed / max(n_runs, 1),
              "diagnostic_images": len(imgs), "total_seconds": time.time() - t0}
    (OUT / "pipeline_timing.json").write_text(json.dumps(timing, indent=2))
    print(timing)


if __name__ == "__main__":
    main()
