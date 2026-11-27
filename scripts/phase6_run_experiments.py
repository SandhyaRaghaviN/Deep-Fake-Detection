"""Phase 6: run conditions A-D for every detector on the same test images (resumable).

    python scripts/phase6_run_experiments.py                      # all test pairs, all models
    python scripts/phase6_run_experiments.py --n-pairs 300        # seeded subset of test pairs
    python scripts/phase6_run_experiments.py --models mesonet_pretrained,mesonet_finetuned

Writes results/phase6/raw_predictions.csv (one row per image x condition x pipeline, with one
logit column per model) and results/phase6/run_info.json. Re-running continues where it stopped.
Every model sees exactly the same images; the subset (if any) is whole REAL/FAKE pairs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import config, dataset as ds, degradations as D, experiment as X, quality as Q  # noqa: E402

OUT = config.RESULTS_DIR / "phase6"
RAW = OUT / "raw_predictions.csv"


def load_detectors(names):
    dets = {}
    for n in names:
        if n == "mesonet_pretrained":
            from research.models.mesonet import MesoNetDetector
            dets[n] = MesoNetDetector("pretrained")
        elif n == "mesonet_finetuned":
            from research.models.mesonet import MesoNetDetector
            dets[n] = MesoNetDetector("finetuned")
        elif n == "vit":
            from research.models.vit import ViTDetector
            dets[n] = ViTDetector()
        else:
            raise ValueError(n)
    return dets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mesonet_pretrained,mesonet_finetuned,vit")
    ap.add_argument("--n-pairs", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=16, help="images per chunk")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    names = args.models.split(",")
    th = Q.load_thresholds()
    rows = ds.subset(ds.load_splits(), args.split, n_pairs=args.n_pairs)
    done = set()
    if RAW.exists():
        prev = pd.read_csv(RAW, usecols=["rel_path"])
        done = set(prev["rel_path"])
    todo = rows[~rows["rel_path"].isin(done)]
    info = {"split": args.split, "n_pairs": args.n_pairs, "n_images": len(rows), "models": names,
            "conditions": 1 + len(D.all_conditions()), "pipelines": list(X.PIPELINES),
            "degradation_table": D.conditions_table().to_dict("records"), "seed": config.SEED,
            "quality_thresholds_file": str(Q.THRESHOLDS_JSON.relative_to(config.ROOT))}
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    (OUT / "evaluation_images.csv").write_text(rows[["rel_path", "label", "pair_id"]].to_csv(index=False))
    print(f"{len(rows)} images, {len(done)} already done, {len(todo)} to run; models {names}", flush=True)

    dets = load_detectors(names)
    timing = []
    t_start = time.time()
    for i in range(0, len(todo), args.chunk):
        chunk = todo.iloc[i:i + args.chunk]
        df, ms = X.run_chunk(chunk, ds.load_rgb, th, dets)
        df.to_csv(RAW, mode="a", header=not RAW.exists(), index=False)
        timing.append({"images": len(chunk), **{f"ms_{k}": v for k, v in ms.items()},
                       "preprocess_fixed_ms": df.loc[df.pipeline == "fixed", "preprocess_ms"].mean(),
                       "preprocess_adaptive_ms": df.loc[df.pipeline == "adaptive", "preprocess_ms"].mean()})
        n_done = i + len(chunk)
        el = time.time() - t_start
        print(f"{n_done}/{len(todo)} images  {el / 60:.1f} min elapsed, ~{el / n_done * (len(todo) - n_done) / 60:.0f} min left  "
              + " ".join(f"{k}={v:.1f}ms" for k, v in ms.items()), flush=True)
        pd.DataFrame(timing).to_csv(OUT / "timing_chunks.csv", mode="a",
                                    header=not (OUT / "timing_chunks.csv").exists(), index=False)
        timing = []
    print("done")


if __name__ == "__main__":
    main()
