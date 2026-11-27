"""Shared helpers for the research Streamlit app: cached models, settings, results, UI pieces.

Nothing in the app computes or hard-codes a reported metric: every number on the results pages is
read from files written by the scripts in scripts/. If a file is missing, the page says which
command produces it.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from research import config
from research import preprocessing as P
from research import quality as Q
from research import uncertainty as U

DECISION_STYLE = {
    "REAL": ("#1a7f37", "#dafbe1", "✔"),
    "FAKE": ("#cf222e", "#ffebe9", "✖"),
    "UNCERTAIN": ("#9a6700", "#fff8c5", "?"),
}
MODEL_NAMES = {"mesonet_pretrained": "MesoNet (pretrained, official Meso4_DF)",
               "mesonet_finetuned": "MesoNet (fine-tuned on DeepGuard)", "vit": "ViT-B/16 (DeepGuard head)"}
SHORT = {"mesonet_pretrained": "MesoNet-pre", "mesonet_finetuned": "MesoNet", "vit": "ViT"}
PIPE_NAMES = {"none": "No preprocessing", "fixed": "Fixed preprocessing", "adaptive": "Adaptive preprocessing"}

RESULT_FILES = {
    "splits": (config.SPLITS_CSV, "python scripts/phase1_inspect_dataset.py"),
    "dataset_report": (config.RESULTS_DIR / "phase1" / "dataset_report.json", "python scripts/phase1_inspect_dataset.py"),
    "meso_verification": (config.RESULTS_DIR / "phase2" / "mesonet_verification.json", "python scripts/phase2_mesonet_pretrained.py"),
    "meso_finetuned": (config.CHECKPOINT_DIR / "meso4_deepguard_best.pt", "python scripts/phase2_finetune_mesonet.py"),
    "quality_thresholds": (Q.THRESHOLDS_JSON, "python scripts/phase5_calibrate_quality.py"),
    "vit": (config.RESULTS_DIR / "phase7" / "vit_selection.json", "python scripts/phase7_vit.py"),
    "decision_config": (U.DECISION_JSON, "python scripts/phase3_thresholds.py"),
    "experiments": (config.RESULTS_DIR / "phase6" / "metrics_by_condition.csv", "python scripts/phase6_run_experiments.py\npython scripts/phase6_analyze.py"),
    "figures": (config.FIGURES_DIR / "figures_index.json", "python scripts/make_figures.py"),
}


def available(key: str) -> bool:
    return RESULT_FILES[key][0].exists()


RUN_ALL_LOG = config.RESULTS_DIR / "run_all_log.txt"
RUN_ALL_CONSOLE = config.RESULTS_DIR / "run_all_console.txt"
PIPELINE_STEPS = ["ViT training", "thresholds", "experiments", "analysis", "figures"]
STEP_RESULT = {"experiments": "Robustness, Model Comparison (degraded) and interim results",
               "analysis": "final Robustness / Research Results tables", "figures": "figures",
               "ViT training": "ViT in Single Image Detection", "thresholds": "two-model decision rule"}
_PROGRESS_RE = re.compile(r"^\s*(\w+): (\d+)/(\d+)\s+([\d.]+) img/s")
_EXP_RE = re.compile(r"^(\d+)/(\d+) images\s+([\d.]+) min elapsed, ~(\d+) min left")


def _read_text_any(path: Path) -> str:
    """Read a log written by Python (UTF-8) or by PowerShell redirection (UTF-16 with BOM)."""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def pipeline_progress() -> dict | None:
    """Parsed state of scripts/run_all.py: per-step status plus the live progress of the running step."""
    if not RUN_ALL_LOG.exists():
        return None
    log = _read_text_any(RUN_ALL_LOG).splitlines()
    state = {s: "waiting" for s in PIPELINE_STEPS}
    started = {}
    for ln in log:
        for s in PIPELINE_STEPS:
            if f"] start {s}:" in ln:
                state[s], started[s] = "running", ln[1:20]
            elif f"] done {s} " in ln:
                state[s] = "done"
            elif f"] skip {s}:" in ln:
                state[s] = "done (skipped, output existed)"
            elif f"] FAILED {s} " in ln:
                state[s] = "FAILED"
    finished = any("all steps finished" in ln for ln in log)
    failed = any(v == "FAILED" for v in state.values())
    running = next((s for s in PIPELINE_STEPS if state[s] == "running"), None)

    detail, fraction, eta_min, stale_min = None, None, None, None
    if RUN_ALL_CONSOLE.exists() and running:
        stale_min = (time.time() - RUN_ALL_CONSOLE.stat().st_mtime) / 60
        lines = [ln.strip() for ln in _read_text_any(RUN_ALL_CONSOLE).replace("\r", "\n").splitlines()
                 if ln.strip() and "Loading weights" not in ln]
        for ln in reversed(lines[-200:]):
            m = _EXP_RE.match(ln)
            if m:
                done, total, _, left = map(float, m.groups())
                fraction, eta_min = done / total, left
                detail = f"degradation experiment: {int(done):,} of {int(total):,} test images ({57} variants each)"
                break
            m = _PROGRESS_RE.match(ln)
            if m:
                split, done, total, rate = m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4))
                fraction = done / total
                # ViT: train + val feature caching, then a clean val+test scoring pass (~3,212 images)
                remaining = total - done + {"train": 1606 + 3212, "val": 3212}.get(split, 0)
                eta_min = remaining / max(rate, 1e-6) / 60 + 15
                detail = f"ViT feature extraction ({split} split): {done:,} of {total:,} images at {rate:.1f} img/s"
                break
            if ln.startswith(("stage", "last_block", "linear probe", "caching", "selected", "  linear")) or "epoch" in ln:
                detail = ln
                break
    return {"state": state, "started": started, "running": running, "finished": finished, "failed": failed,
            "detail": detail, "fraction": fraction, "eta_min": eta_min, "stale_min": stale_min}


def pipeline_panel(expanded: bool = True) -> None:
    """Live status box for the background pipeline (no-op when it was never started)."""
    p = pipeline_progress()
    if p is None or p["finished"]:
        return
    if p["failed"]:
        st.error("The background pipeline stopped with an error. See `results/run_all_log.txt` and "
                 "`results/run_all_console.txt`, fix the cause, then re-run `python scripts/run_all.py` "
                 "(finished steps are skipped).")
        return
    icon = {"done": "✔", "running": "⏳", "waiting": "○", "FAILED": "✖"}
    with st.container(border=True):
        st.markdown(f"**⏳ Background pipeline running:** step **{p['running'] or '...'}**"
                    + (f" (started {p['started'][p['running']]})" if p["running"] in p["started"] else ""))
        if p["fraction"] is not None:
            eta = f" · about {p['eta_min']:.0f} min left for this step" if p["eta_min"] is not None else ""
            st.progress(min(max(p["fraction"], 0.0), 1.0), text=f"{p['detail']}{eta}")
        elif p["detail"]:
            st.caption(p["detail"])
        if p["stale_min"] is not None and p["stale_min"] > 30:
            st.warning(f"No progress output for {p['stale_min']:.0f} min. If the PC went to sleep the run "
                       "resumes on wake; if the process was closed, re-run `python scripts/run_all.py`.")
        if expanded:
            st.markdown("  \n".join(
                f"{icon.get(v.split(' ')[0], '✔')} {s}: {v}" + (f" → unlocks {STEP_RESULT[s]}" if v == "waiting" else "")
                for s, v in p["state"].items()))


def phase6_dir() -> tuple[Path | None, dict | None]:
    """Where the robustness results live: final results if they exist, otherwise interim results
    computed from the images finished so far. Returns (directory, summary) or (None, None)."""
    final = config.RESULTS_DIR / "phase6"
    if (final / "metrics_by_condition.csv").exists():
        return final, load_json(final / "summary.json")
    interim = config.RESULTS_DIR / "phase6_interim"
    if (interim / "metrics_by_condition.csv").exists():
        return interim, load_json(interim / "summary.json")
    return None, None


def interim_banner(summary: dict | None) -> None:
    if summary and summary.get("interim"):
        planned = summary.get("n_images_planned")
        of = f" of {planned:,}" if planned else ""
        st.warning(f"**INTERIM RESULTS**: computed at {summary.get('generated', '?')} from the "
                   f"{summary['n_images']:,}{of} test images finished so far, while the experiment is still "
                   f"running. Numbers will change; final results replace these automatically. "
                   f"Do not quote interim numbers.")


def interim_controls() -> None:
    """Offer to (re)compute interim results while the experiment is still producing raw predictions."""
    raw = config.RESULTS_DIR / "phase6" / "raw_predictions.csv"
    if not raw.exists() or (config.RESULTS_DIR / "phase6" / "metrics_by_condition.csv").exists():
        return
    if st.button("Compute / refresh interim results from the images finished so far", type="primary"):
        with st.spinner("Analysing finished images (about a minute)..."):
            r = subprocess.run([sys.executable, "scripts/phase6_analyze.py", "--interim"], cwd=config.ROOT,
                               capture_output=True, text=True)
        if r.returncode != 0:
            st.error("Interim analysis failed:\n\n```\n" + (r.stderr or r.stdout)[-2000:] + "\n```")
        else:
            st.cache_data.clear()
            st.rerun()


def missing_note(key: str, what: str = "This section", show_panel: bool = True) -> None:
    path, cmd = RESULT_FILES[key]
    p = pipeline_progress()
    if p and not p["finished"] and not p["failed"]:
        if show_panel:
            pipeline_panel()
        st.info(f"{what} appears here automatically when its pipeline step finishes. Refresh the page later "
                f"(it reads `{path.relative_to(config.ROOT).as_posix()}`).")
        return
    st.info(f"{what} needs `{path.relative_to(config.ROOT).as_posix()}`, which has not been generated yet. "
            f"`python scripts/run_all.py` produces it (steps run in order and skip finished work), "
            f"or run directly:\n\n```\n{cmd}\n```\n\nThis page updates automatically once the file exists.")


# ---------------------------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def read_json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text())


@st.cache_data(show_spinner=False)
def read_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def load_json(path: Path) -> dict | None:
    return read_json(str(path), path.stat().st_mtime) if path.exists() else None


def load_csv(path: Path) -> pd.DataFrame | None:
    return read_csv(str(path), path.stat().st_mtime) if path.exists() else None


def thresholds() -> dict | None:
    return load_json(Q.THRESHOLDS_JSON)


def decision_config() -> dict | None:
    return load_json(U.DECISION_JSON)


def _model_files_signature() -> tuple:
    """Modification times of every file the detectors depend on. When a checkpoint or the decision
    config is (re)written, the signature changes and the models are reloaded without a restart."""
    files = [RESULT_FILES["meso_finetuned"][0], RESULT_FILES["vit"][0], U.DECISION_JSON]
    return tuple(f.stat().st_mtime if f.exists() else None for f in files)


def load_detectors() -> dict:
    """Detectors that have weights available. Temperatures come from the validation config."""
    return _load_detectors(_model_files_signature())


@st.cache_resource(show_spinner="Loading detection models...", max_entries=1)
def _load_detectors(signature: tuple) -> dict:
    from research.models.mesonet import MesoNetDetector

    dets, errors = {}, {}
    try:
        dets["mesonet_pretrained"] = MesoNetDetector("pretrained")
    except Exception as exc:  # noqa: BLE001
        errors["mesonet_pretrained"] = str(exc)
    if available("meso_finetuned"):
        try:
            dets["mesonet_finetuned"] = MesoNetDetector("finetuned")
        except Exception as exc:  # noqa: BLE001
            errors["mesonet_finetuned"] = str(exc)
    try:
        from research.models.vit import ViTDetector
        dets["vit"] = ViTDetector()
    except Exception as exc:  # noqa: BLE001
        errors["vit"] = str(exc)
    cfg = decision_config()
    if cfg:
        for k, d in dets.items():
            if k in cfg["models"]:
                d.temperature = cfg["models"][k]["temperature"]
    return {"detectors": dets, "errors": errors}


def _robust_signature() -> tuple:
    from research import robust as R
    return tuple(f.stat().st_mtime if f.exists() else None for f in (R.MESO_CKPT, R.VIT_CKPT, R.ROBUST_JSON))


def load_robust_detectors() -> dict:
    """Robust (degradation-trained) detectors named in decision_config_robust.json."""
    return _load_robust(_robust_signature())


@st.cache_resource(show_spinner="Loading robust detection models...", max_entries=1)
def _load_robust(signature: tuple) -> dict:
    from research import robust as R
    from research.models.mesonet import MesoNetDetector

    cfg = R.load_config()
    dets, errors = {}, {}
    if cfg is None:
        return {"detectors": dets, "errors": errors, "config": None}
    if "mesonet" in cfg["models"]:
        try:
            dets["mesonet"] = MesoNetDetector("finetuned", checkpoint=R.MESO_CKPT,
                                              temperature=cfg["models"]["mesonet"]["temperature"])
        except Exception as exc:  # noqa: BLE001
            errors["mesonet"] = str(exc)
    if "vit" in cfg["models"]:
        try:
            from research.models.vit import ViTDetector
            dets["vit"] = ViTDetector(checkpoint=R.VIT_CKPT, temperature=cfg["models"]["vit"]["temperature"])
        except Exception as exc:  # noqa: BLE001
            errors["vit"] = str(exc)
    return {"detectors": dets, "errors": errors, "config": cfg}


def calibrated_scores(dets: dict, image: np.ndarray) -> tuple[dict, dict]:
    scores, ms = {}, {}
    for name, d in dets.items():
        t0 = time.perf_counter()
        p = float(d.predict_fake_scores([image])[0])
        ms[name] = 1000 * (time.perf_counter() - t0)
        scores[name] = p
    return scores, ms


def preprocess(rgb: np.ndarray, pipeline: str, th: dict) -> tuple[np.ndarray, list[str], float]:
    t0 = time.perf_counter()
    if pipeline == "fixed":
        out, ops = P.fixed_pipeline(rgb, th)
    elif pipeline == "adaptive":
        out, ops, _ = P.adaptive_pipeline(rgb, th)
    else:
        out, ops = P.resize_to(rgb, method="bilinear"), ["resize(bilinear,256) only"]
    return out, ops, 1000 * (time.perf_counter() - t0)


# ---------------------------------------------------------------------------------------------
# UI pieces
# ---------------------------------------------------------------------------------------------

def decision_badge(decision: str, big: bool = False, extra: str = "") -> str:
    fg, bg, icon = DECISION_STYLE[decision]
    size = "1.6rem" if big else "0.9rem"
    pad = "0.5rem 1.1rem" if big else "0.15rem 0.55rem"
    return (f"<span style='display:inline-block;background:{bg};color:{fg};border:2px solid {fg};"
            f"border-radius:8px;padding:{pad};font-weight:700;font-size:{size}'>{icon} {decision}{extra}</span>")


def quality_table(q: dict, th: dict) -> pd.DataFrame:
    rows = [
        ("Sharpness (Laplacian variance)", q["sharpness"], f"< {th['sharpness_low']:.0f} = blurry", q["sharpness"] < th["sharpness_low"]),
        ("Noise sigma (Immerkaer)", q["noise_sigma"], f"> {th['noise_high']:.2f} = noisy", q["noise_sigma"] > th["noise_high"]),
        ("JPEG blockiness ratio", q["blockiness"], f"> {th['blockiness_high']:.3f} = JPEG artifacts", q["blockiness"] > th["blockiness_high"]),
        ("Brightness (mean luma)", q["brightness"], f"{th['brightness_low']:.0f}-{th['brightness_high']:.0f} normal",
         not th["brightness_low"] <= q["brightness"] <= th["brightness_high"]),
        ("Contrast (luma std)", q["contrast"], f"< {th['contrast_low']:.1f} = low", q["contrast"] < th["contrast_low"]),
        ("Smallest side (px)", q["min_side"], f"< {th['min_side_low']} = low resolution", q["min_side"] < th["min_side_low"]),
    ]
    return pd.DataFrame([{"Measure": a, "Value": round(float(b), 3), "Clean-data rule": c,
                          "Flag": "⚠ flagged" if d else "ok"} for a, b, c, d in rows])


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def df_download(df: pd.DataFrame, filename: str, label: str = "Download CSV") -> None:
    st.download_button(label, df.to_csv(index=False).encode(), file_name=filename, mime="text/csv",
                       key=f"dl_{filename}")


def pick_image(key: str) -> tuple[np.ndarray, str, str | None] | None:
    """Image source widget. Returns (rgb, image_id, ground_truth or None)."""
    from research import dataset as ds

    src = st.radio("Image source", ["Test-set sample", "Upload"], horizontal=True, key=f"{key}_src")
    if src == "Upload":
        from modules.image_processor import load_image
        from utils.exceptions import DeepfakeAppError

        up = st.file_uploader("Image", type=["jpg", "jpeg", "png"], key=f"{key}_up")
        if up is None:
            return None
        try:
            img = load_image(up.getvalue(), up.name)
        except DeepfakeAppError as err:
            st.error(err.user_message)
            return None
        return img.rgb, up.name, None
    opts = test_sample_options()
    if opts is None:
        missing_note("splits", "Test-set samples")
        return None
    labels = [f"{r.rel_path}  ({r.label_name})" for r in opts.itertuples()]
    i = st.selectbox("Sample (DeepGuard test split)", range(len(labels)), format_func=lambda j: labels[j],
                     key=f"{key}_sample")
    row = opts.iloc[i]
    return ds.load_rgb(row.rel_path), row.rel_path, row.label_name


def test_sample_options(n: int = 12) -> pd.DataFrame | None:
    """A few test-split images (whole pairs) for pages that let the user pick a dataset sample."""
    if not available("splits"):
        return None
    from research import dataset as ds
    return ds.subset(ds.load_splits(), "test", n_pairs=n // 2, seed=7)
