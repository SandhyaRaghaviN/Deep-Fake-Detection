"""Phase A.1: measure the low-level shortcut (file size / sharpness / high-frequency energy) per class
under candidate re-encoding pipelines, BEFORE choosing one and retraining.

    python scripts/phaseA_shortcut_stats.py --n-pairs 400

Pipelines (every image of both classes goes through exactly the same operations)
    P0  original files as distributed (no re-encoding; file size = bytes on disk)
    P1  identical re-encode: decode -> 256x256 -> JPEG q90 (Pillow, 4:2:0)
    P2  band-limit 192: area-resize to 192 -> bicubic back to 256 -> JPEG q90
    P3  band-limit 128: area-resize to 128 -> bicubic back to 256 -> JPEG q90
        (128 px is the native output size of inswapper_128, the generator of every fake)
    P4  pair-matched sharpness: within each REAL/FAKE pair, the sharper image is Gaussian-blurred
        until its Laplacian variance equals the other's, then both -> JPEG q90. Needs the pairing,
        so it is a dataset-construction protocol (training data / controlled test set), not an
        operation that can be applied to a single uploaded image.

Statistics per class: JPEG size (bytes), Laplacian variance, high-frequency energy share (FFT power
above 0.25 cycles/px over total, luma), plus a SHORTCUT PROBE: 5-fold cross-validated ROC-AUC of a
logistic regression that predicts the label from these three numbers only. 0.5 = the low-level cue
is gone; 1.0 = the label is fully predictable from it. Pairs are kept within one fold.

Uses TRAIN images only. Outputs results/phaseA/shortcut_stats.csv and shortcut_stats.json.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import config, dataset as ds  # noqa: E402

OUT = config.RESULTS_DIR / "phaseA"
QUALITY = 90


def jpeg_bytes(rgb: np.ndarray, quality: int = QUALITY) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, subsampling=2, optimize=False)
    return buf.getvalue()


def decode(b: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def band_limit(rgb: np.ndarray, side: int) -> np.ndarray:
    small = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (256, 256), interpolation=cv2.INTER_CUBIC)


PIPELINES = {
    "P0 original": None,
    "P1 re-encode q90": lambda x: x,
    "P2 band-limit 192 + q90": lambda x: band_limit(x, 192),
    "P3 band-limit 128 + q90": lambda x: band_limit(x, 128),
}


def lap_var(rgb: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def _encoded(rgb: np.ndarray) -> np.ndarray:
    return decode(jpeg_bytes(rgb))


def _blur(rgb: np.ndarray, s: float) -> np.ndarray:
    return rgb if s <= 0 else cv2.GaussianBlur(rgb, (0, 0), s)


def match_sharpness(sharp: np.ndarray, target: float, iters: int = 16) -> tuple[np.ndarray, float]:
    """Gaussian-blur `sharp` so that its Laplacian variance AFTER the q90 encode equals `target`
    (bisection on sigma, measured in the stored/encoded domain)."""
    if lap_var(_encoded(sharp)) <= target:
        return sharp, 0.0
    lo, hi = 0.0, 6.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        if lap_var(_encoded(_blur(sharp, mid))) > target:
            lo = mid
        else:
            hi = mid
    s = (lo + hi) / 2
    return _blur(sharp, s), s


def pair_matched(real: np.ndarray, fake: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """P4: blur whichever image of the pair is sharper to the other's encoded sharpness. Needs the
    pair, so it is a dataset-construction (training / controlled-test) protocol, not an inference step."""
    sr, sf = lap_var(_encoded(real)), lap_var(_encoded(fake))
    if sr > sf:
        real, s = match_sharpness(real, sf)
    else:
        fake, s = match_sharpness(fake, sr)
    return real, fake, s


def hf_share(rgb: np.ndarray, cutoff: float = 0.25) -> float:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g -= g.mean()
    p = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    h, w = g.shape
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(h)), np.fft.fftshift(np.fft.fftfreq(w)), indexing="ij")
    r = np.hypot(fy, fx)
    return float(p[r > cutoff].sum() / max(p.sum(), 1e-9))


def measure(rgb: np.ndarray, nbytes: int) -> dict:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {"bytes": nbytes, "sharpness": float(cv2.Laplacian(g, cv2.CV_64F).var()), "hf_share": hf_share(rgb)}


def probe_auc(df: pd.DataFrame) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = np.column_stack([np.log(df["bytes"]), np.log1p(df["sharpness"]), np.log(df["hf_share"] + 1e-9)])
    y, groups = df["label"].to_numpy(), df["pair_id"].to_numpy()
    scores = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(x, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression()).fit(x[tr], y[tr])
        scores[te] = m.predict_proba(x[te])[:, 1]
    return float(roc_auc_score(y, scores))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=400)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    part = ds.subset(ds.load_splits(), "train", n_pairs=args.n_pairs, seed=config.SEED)
    rows, sigmas = [], []
    for pid, g in part.groupby("pair_id", sort=False):
        imgs = {}
        for rp, lab in zip(g["rel_path"], g["label"]):
            raw = ds.image_path(rp).read_bytes()
            rgb = decode(raw)
            imgs[lab] = rgb
            for name, fn in PIPELINES.items():
                if fn is None:
                    rows.append({"pipeline": name, "label": lab, "pair_id": pid, **measure(rgb, len(raw))})
                else:
                    b = jpeg_bytes(fn(rgb))
                    rows.append({"pipeline": name, "label": lab, "pair_id": pid, **measure(decode(b), len(b))})
        r, f, s = pair_matched(imgs[0], imgs[1])
        sigmas.append(s)
        for lab, im in ((0, r), (1, f)):
            b = jpeg_bytes(im)
            rows.append({"pipeline": "P4 pair-matched sharpness + q90", "label": lab, "pair_id": pid,
                         **measure(decode(b), len(b))})
    print(f"P4 blur sigma applied to the sharper image: median {np.median(sigmas):.2f}, "
          f"90th pct {np.percentile(sigmas, 90):.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shortcut_stats_per_image.csv", index=False)
    summary = []
    for name, g in df.groupby("pipeline", sort=False):
        r, f = g[g.label == 0], g[g.label == 1]
        rec = {"pipeline": name, "n_images": len(g)}
        for c in ("bytes", "sharpness", "hf_share"):
            rec[f"{c}_real_median"] = float(r[c].median())
            rec[f"{c}_fake_median"] = float(f[c].median())
            rec[f"{c}_fake_over_real"] = float(f[c].median() / r[c].median())
            # paired: share of pairs where the fake has the LOWER value
            pr = r.set_index("pair_id")[c]; pf = f.set_index("pair_id")[c].reindex(pr.index)
            rec[f"{c}_pairs_fake_lower"] = float((pf < pr).mean())
        rec["shortcut_probe_auc"] = probe_auc(g)
        summary.append(rec)
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "shortcut_stats.csv", index=False)
    (OUT / "shortcut_stats.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 250)
    cols = ["pipeline", "bytes_fake_over_real", "bytes_pairs_fake_lower", "sharpness_fake_over_real",
            "sharpness_pairs_fake_lower", "hf_share_fake_over_real", "hf_share_pairs_fake_lower", "shortcut_probe_auc"]
    print(s[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
