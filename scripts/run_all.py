"""Run the remaining pipeline steps strictly one after another (they do not fit in RAM together).

    python scripts/run_all.py [--budget-hours 3]

Steps are skipped when their output already exists, so the script can be re-run after a stop.
The experiment size is chosen from the MEASURED ViT speed: the largest seeded subset of test pairs
whose 57 variants per image fit the time budget (all 803 pairs if they fit). The choice is written
to results/phase6/run_info.json by the experiment script and logged here.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from research import config  # noqa: E402

PY = sys.executable
LOG = config.RESULTS_DIR / "run_all_log.txt"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def step(name: str, args: list[str], done_file: Path | None = None) -> None:
    if done_file is not None and done_file.exists():
        log(f"skip {name}: {done_file.relative_to(ROOT)} exists")
        return
    log(f"start {name}: {' '.join(args)}")
    t0 = time.time()
    r = subprocess.run([PY, "-u", *args], cwd=ROOT)
    if r.returncode != 0:
        log(f"FAILED {name} (exit {r.returncode})")
        raise SystemExit(r.returncode)
    log(f"done {name} in {(time.time() - t0) / 60:.1f} min")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-hours", type=float, default=3.0)
    ap.add_argument("--vit-linear-probe-only", action="store_true",
                    help="skip ViT stage 2 (last-block fine-tuning, ~42 min/epoch on CPU)")
    args = ap.parse_args()
    R = config.RESULTS_DIR

    vit_args = ["scripts/phase7_vit.py"] + (["--skip-last-block"] if args.vit_linear_probe_only else [])
    step("ViT training", vit_args, R / "phase7" / "metrics_vit.json")
    step("thresholds", ["scripts/phase3_thresholds.py"])

    vit_ms = json.loads((R / "phase7" / "metrics_vit.json").read_text())["test"]["ms_per_image"]
    variants = 57
    per_image_s = variants * (vit_ms / 1000 + 0.012 + 0.2)      # ViT + 2 MesoNets + preprocessing
    n_pairs = min(803, max(100, math.floor(args.budget_hours * 3600 / per_image_s / 2)))
    log(f"measured ViT {vit_ms:.0f} ms/image -> ~{per_image_s:.1f} s per test image (57 variants); "
        f"budget {args.budget_hours} h -> {n_pairs} test pairs ({2 * n_pairs} images)")
    exp_args = ["scripts/phase6_run_experiments.py"]
    if n_pairs < 803:
        exp_args += ["--n-pairs", str(n_pairs)]
    step("experiments", exp_args)
    step("analysis", ["scripts/phase6_analyze.py"])
    step("figures", ["scripts/make_figures.py"])
    log("all steps finished")


if __name__ == "__main__":
    main()
