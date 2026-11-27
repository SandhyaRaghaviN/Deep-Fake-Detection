"""Phase A runner: build the P4-matched dataset, retrain everything on it at full length, compare.

    python scripts/phaseA_run.py            # resumable: a step is skipped when its output exists

Writes to results_p4/ and weights/checkpoints_p4/ (the original results/ and weights/checkpoints/ are
never touched), ViT caches to %LOCALAPPDATA%/deepfake_research_cache_p4. Log: results_p4/phaseA_log.txt.
Estimated CPU time on the development laptop (8 cores, CPU only): about 6.5 h.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = Path(os.environ.get("LOCALAPPDATA", ROOT))
P4_DATA = LOCAL / "deepfake_research_cache" / "deepguard_p4"
RES = ROOT / "results_p4"
CKPT = ROOT / "weights" / "checkpoints_p4"
ENV_P4 = {"DEEPFAKE_DATASET_DIR": str(P4_DATA), "DEEPFAKE_RESULTS_DIR": str(RES),
          "DEEPFAKE_CHECKPOINT_DIR": str(CKPT), "DEEPFAKE_CACHE_DIR": str(LOCAL / "deepfake_research_cache_p4"),
          "HF_HUB_OFFLINE": "1"}

STEPS = [  # (name, args, done-file, use P4 environment)
    ("build matched dataset", ["scripts/phaseA_build_matched.py"], ROOT / "results/phaseA/matched_dataset_stats.json", False),
    ("pretrained MesoNet (cross-dataset)", ["scripts/phase2_mesonet_pretrained.py"], RES / "phase2/metrics_mesonet_pretrained.json", True),
    ("quality thresholds", ["scripts/phase5_calibrate_quality.py"], RES / "quality_thresholds.json", True),
    ("MesoNet fine-tune (full)", ["scripts/phase2_finetune_mesonet.py"], RES / "phase2/metrics_mesonet_finetuned.json", True),
    ("ViT linear probe (full)", ["scripts/phase7_vit.py", "--skip-last-block"], RES / "phase7/metrics_vit.json", True),
    ("thresholds", ["scripts/phase3_thresholds.py"], RES / "phase3/threshold_report.json", True),
    ("robust MesoNet (full)", ["scripts/phase8_robust_mesonet.py"], RES / "phase8/metrics.json", True),
    ("robust ViT (full)", ["scripts/phase8_robust_vit.py", "--test-pairs", "100"], RES / "phase8/vit_metrics.json", True),
    ("robust calibration", ["scripts/phase9_calibrate_robust.py"], RES / "phase9/calibration_report.json", True),
    ("degradation-aware fusion", ["scripts/phase10_degradation_aware_fusion.py"], RES / "phase10/summary.json", True),
    ("cross evaluation", ["scripts/phaseA_cross_eval.py"], ROOT / "results/phaseA/cross_eval.json", False),
]


def log(msg: str) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (RES / "phaseA_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    for name, args, done, p4 in STEPS:
        if done.exists():
            log(f"skip {name}: {done.relative_to(ROOT)} exists")
            continue
        env = {**os.environ, "HF_HUB_OFFLINE": "1", **(ENV_P4 if p4 else {})}
        log(f"start {name}")
        t0 = time.time()
        r = subprocess.run([sys.executable, "-u", *args], cwd=ROOT, env=env)
        if r.returncode != 0:
            log(f"FAILED {name} (exit {r.returncode})")
            raise SystemExit(r.returncode)
        log(f"done {name} in {(time.time() - t0) / 60:.1f} min")
    log("phase A finished")


if __name__ == "__main__":
    main()
