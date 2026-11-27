"""Phase A.2: build the pair-matched DeepGuard variant (P4) for ALL pairs and record class statistics.

    python scripts/phaseA_build_matched.py [--out DIR] [--workers 8]

P4 (see scripts/phaseA_shortcut_stats.py): within every REAL/FAKE pair, the sharper image is
Gaussian-blurred until its Laplacian variance AFTER a JPEG q90 encode equals the other's; then both
images are written through the identical encoder (Pillow JPEG q90, 4:2:0, 256x256). Same file names
and the same split file as the original, so every script runs on it via DEEPFAKE_DATASET_DIR.

Default output: %LOCALAPPDATA%/deepfake_research_cache/deepguard_p4 (outside OneDrive).
Statistics (all 10,704 images, before = original files, after = P4) are written to
results/phaseA/matched_dataset_stats.json and matched_dataset_per_image.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import config, dataset as ds  # noqa: E402
from scripts.phaseA_shortcut_stats import (_encoded, decode, jpeg_bytes, lap_var, measure,  # noqa: E402
                                           pair_matched, probe_auc)

OUT_STATS = config.ROOT / "results" / "phaseA"


def process_pair(args):
    pid, real_rp, fake_rp, out_dir = args
    raw = {0: (config.ORIGINAL_DATASET_DIR / real_rp).read_bytes(), 1: (config.ORIGINAL_DATASET_DIR / fake_rp).read_bytes()}
    rgb = {k: decode(v) for k, v in raw.items()}
    blurred = 0 if lap_var(_encoded(rgb[0])) > lap_var(_encoded(rgb[1])) else 1   # same rule as pair_matched
    r, f, sigma = pair_matched(rgb[0], rgb[1])
    rows = []
    for lab, rp, im in ((0, real_rp, r), (1, fake_rp, f)):
        b = jpeg_bytes(im)
        dst = out_dir / rp
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b)
        rows.append({"pair_id": pid, "label": lab, "rel_path": rp, "stage": "before", "blur_sigma": 0.0,
                     **measure(rgb[lab], len(raw[lab]))})
        rows.append({"pair_id": pid, "label": lab, "rel_path": rp, "stage": "after",
                     "blur_sigma": sigma if lab == blurred else 0.0, **measure(decode(b), len(b))})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(config.CACHE_DIR) / "deepguard_p4"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    OUT_STATS.mkdir(parents=True, exist_ok=True)
    s = ds.load_splits()
    piv = s.pivot_table(index="pair_id", columns="label", values="rel_path", aggfunc="first")
    jobs = [(int(pid), r[0], r[1], out_dir) for pid, r in piv.iterrows()]
    t0, rows = time.time(), []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, rr in enumerate(pool.map(process_pair, jobs), 1):
            rows += rr
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} pairs  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).merge(s[["rel_path", "split"]], on="rel_path")
    df.to_csv(OUT_STATS / "matched_dataset_per_image.csv", index=False)

    summary = {"n_pairs": len(jobs), "output_dir": str(out_dir), "seconds": round(time.time() - t0, 1),
               "protocol": "P4 pair-matched Laplacian sharpness in the q90-encoded domain, identical q90 encode",
               "stages": {}}
    for stage, g in df.groupby("stage"):
        rec = {}
        for c in ("bytes", "sharpness", "hf_share"):
            r, f = g[g.label == 0].set_index("pair_id")[c], g[g.label == 1].set_index("pair_id")[c]
            f = f.reindex(r.index)
            rec[c] = {"real_median": float(r.median()), "fake_median": float(f.median()),
                      "fake_over_real_median": float(f.median() / r.median()),
                      "pairs_fake_lower": float((f < r).mean())}
        rec["shortcut_probe_auc_all"] = probe_auc(g)
        rec["shortcut_probe_auc_by_split"] = {sp: probe_auc(gg) for sp, gg in g.groupby("split")}
        summary["stages"][stage] = rec
    sig = df[(df.stage == "after") & (df.blur_sigma > 0)]["blur_sigma"]
    summary["blur_sigma_applied"] = {"n_images": int(len(sig)), "median": float(sig.median()),
                                     "p90": float(sig.quantile(.9)), "max": float(sig.max())}
    summary["blurred_class_counts"] = df[(df.stage == "after") & (df.blur_sigma > 0)]["label"].map(
        {0: "REAL", 1: "FAKE"}).value_counts().to_dict()
    (OUT_STATS / "matched_dataset_stats.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
