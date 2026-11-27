"""Generate the 10 research figures from saved results (no metric is computed by hand).

    python scripts/make_figures.py

Figures (results/figures/)
    01_dataset_distribution.png      images per split and class (after exclusions)
    02_original_vs_degraded.png      one REAL and one FAKE test image under every degradation
    03_accuracy_mesonet_vs_vit.png   clean and mean-degraded accuracy per model
    04_f1_comparison.png             F1 per model x pipeline (mean over degraded conditions)
    05_accuracy_by_degradation.png   accuracy per degradation type (severity-averaged)
    06_accuracy_by_severity.png      accuracy vs severity per model and pipeline
    07_fixed_vs_adaptive.png         paired accuracy change vs degraded, with 95% bootstrap CI
    08_confusion_matrices.png        clean-test confusion matrices per model
    09_decision_distribution.png     REAL / FAKE / UNCERTAIN shares per condition group
    10_coverage_vs_selective_acc.png risk-coverage curves on clean test images
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research import config, dataset as ds, degradations as D, evaluation as ev, uncertainty as U  # noqa: E402

FIG = config.FIGURES_DIR
P6 = config.RESULTS_DIR / "phase6"
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
MODEL_COLORS = {"mesonet_pretrained": "#8c959f", "mesonet_finetuned": "#0072B2", "vit": "#E69F00"}
MODEL_NAMES = {"mesonet_pretrained": "MesoNet (pretrained)", "mesonet_finetuned": "MesoNet (fine-tuned)",
               "vit": "ViT-B/16"}
PIPE_COLORS = {"none": "#8c959f", "fixed": "#0072B2", "adaptive": "#D55E00"}
PIPE_NAMES = {"none": "Degraded (no preprocessing)", "fixed": "Fixed preprocessing",
              "adaptive": "Adaptive preprocessing"}
DECISION_COLORS = {"REAL": "#1a7f37", "FAKE": "#cf222e", "UNCERTAIN": "#d4a72c"}
LEVEL_ORDER = ["mild", "moderate", "severe"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def bottom_legend(fig, ax, ncols):
    """One legend centred under all panels (independent of the number of panels)."""
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncols=ncols, bbox_to_anchor=(0.5, 0.0))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    if not fig.legends:
        fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def fig_dataset():
    s = ds.load_splits()
    c = s.groupby(["split", "label_name"]).size().unstack().loc[["train", "val", "test"]]
    fig, ax = plt.subplots(figsize=(5.2, 3))
    x = np.arange(len(c))
    for i, (lab, col) in enumerate((("REAL", "#1a7f37"), ("FAKE", "#cf222e"))):
        bars = ax.bar(x + (i - 0.5) * 0.38, c[lab], 0.36, color=col, label=lab, edgecolor="white", linewidth=1)
        ax.bar_label(bars, fontsize=8, color=INK, padding=2)
    ax.set_xticks(x, [f"{n}\n({c.loc[n].sum():,} images)" for n in c.index])
    ax.set_ylabel("Images")
    ax.set_title("DeepGuard after exclusions: 10,704 images, leakage-safe split", loc="left")
    ax.legend(ncols=2, loc="upper right")
    save(fig, "01_dataset_distribution.png")


def fig_examples():
    src = P6 / "evaluation_images.csv"
    ev_imgs = pd.read_csv(src) if src.exists() else ds.subset(ds.load_splits(), "test")
    pair = ev_imgs["pair_id"].iloc[0]
    rows = ev_imgs[ev_imgs.pair_id == pair].sort_values("label")
    conds = [("original", "none")] + [(k, "moderate") for k in D.TYPES] + [(k, "severe") for k in D.TYPES]
    fig, axes = plt.subplots(2, 7, figsize=(11, 3.6))
    show = [("original", "none")] + [(k, "severe") for k in D.TYPES]
    for r, (rel, lab) in enumerate(zip(rows["rel_path"], rows["label"])):
        rgb = ds.load_rgb(rel)
        for c, (k, lv) in enumerate(show):
            img = rgb if k == "original" else D.apply(rgb, k, lv, rel)[0]
            ax = axes[r, c]
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if r == 0:
                ax.set_title("Original" if k == "original" else f"{D.SPECS[k].name}\n(severe)", fontsize=8)
            if c == 0:
                ax.set_ylabel("REAL" if lab == 0 else "FAKE", color=DECISION_COLORS["REAL" if lab == 0 else "FAKE"])
    del conds
    fig.suptitle("Original vs degraded test images (severe level; downscaled image shown at its own size)",
                 x=0.01, ha="left", fontsize=10)
    save(fig, "02_original_vs_degraded.png")


def load_metrics():
    return pd.read_csv(P6 / "metrics_by_condition.csv")


def fig_accuracy_models(m):
    models = [x for x in MODEL_NAMES if x in m.model.unique()]
    groups = [("Clean", (m.degradation == "original") & (m.pipeline == "none")),
              ("Degraded", (m.degradation != "original") & (m.pipeline == "none")),
              ("Degraded + fixed", (m.degradation != "original") & (m.pipeline == "fixed")),
              ("Degraded + adaptive", (m.degradation != "original") & (m.pipeline == "adaptive"))]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    w = 0.8 / len(models)
    for i, mod in enumerate(models):
        vals = [m[g & (m.model == mod)]["accuracy"].mean() for _, g in groups]
        bars = ax.bar(np.arange(4) + (i - (len(models) - 1) / 2) * w, vals, w * 0.92,
                      color=MODEL_COLORS[mod], label=MODEL_NAMES[mod])
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], fontsize=7, padding=2)
    ax.set_xticks(np.arange(4), [g for g, _ in groups])
    ax.set_ylim(0, 1.08); ax.set_ylabel("Accuracy (test)")
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--"); ax.text(3.45, 0.51, "chance", color=MUTED, fontsize=7, ha="right")
    ax.set_title("Accuracy: MesoNet vs ViT (degraded = mean over 18 conditions)", loc="left")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "03_accuracy_mesonet_vs_vit.png")


def fig_f1(m):
    models = [x for x in MODEL_NAMES if x in m.model.unique()]
    d = m[m.degradation != "original"]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    w = 0.26
    for j, pipe in enumerate(("none", "fixed", "adaptive")):
        vals = [d[(d.model == mod) & (d.pipeline == pipe)]["f1"].mean() for mod in models]
        bars = ax.bar(np.arange(len(models)) + (j - 1) * w, vals, w * 0.92, color=PIPE_COLORS[pipe], label=PIPE_NAMES[pipe])
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], fontsize=7, padding=2)
    clean = [m[(m.model == mod) & (m.degradation == "original") & (m.pipeline == "none")]["f1"].iloc[0] for mod in models]
    ax.scatter(np.arange(len(models)) - 1.5 * w - 0.05, clean, marker="D", s=22, color=INK, zorder=3, label="Clean (reference)")
    ax.set_xticks(np.arange(len(models)), [MODEL_NAMES[x] for x in models])
    ax.set_ylim(0, 1.08); ax.set_ylabel("F1 (FAKE = positive)")
    ax.set_title("F1 on degraded test images (mean over 18 conditions)", loc="left")
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "04_f1_comparison.png")


def fig_by_degradation(m):
    models = [x for x in MODEL_NAMES if x in m.model.unique()]
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, mod in zip(axes, models):
        d = m[(m.model == mod) & (m.degradation != "original")]
        clean = m[(m.model == mod) & (m.degradation == "original") & (m.pipeline == "none")]["accuracy"].iloc[0]
        for j, pipe in enumerate(("none", "fixed", "adaptive")):
            vals = [d[(d.degradation == k) & (d.pipeline == pipe)]["accuracy"].mean() for k in D.TYPES]
            ax.bar(np.arange(6) + (j - 1) * 0.27, vals, 0.25, color=PIPE_COLORS[pipe], label=PIPE_NAMES[pipe])
        ax.axhline(clean, color=INK, lw=1, ls="--")
        ax.text(5.6, clean + 0.01, f"clean {clean:.3f}", ha="right", fontsize=7, color=INK)
        short = {"gaussian_blur": "Blur", "gaussian_noise": "Noise", "jpeg_compression": "JPEG",
                 "downscale": "Down-\nscaling", "brightness": "Bright-\nness", "contrast": "Contrast"}
        ax.set_xticks(np.arange(6), [short.get(k, D.SPECS[k].name) for k in D.TYPES], fontsize=7.5)
        ax.set_title(MODEL_NAMES[mod], loc="left"); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Accuracy (mean of 3 severities)")
    bottom_legend(fig, axes[0], 3)
    save(fig, "05_accuracy_by_degradation.png")


def fig_by_severity(m):
    models = [x for x in MODEL_NAMES if x in m.model.unique()]
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, mod in zip(axes, models):
        clean = m[(m.model == mod) & (m.degradation == "original") & (m.pipeline == "none")]["accuracy"].iloc[0]
        ends = {}
        for pipe in ("none", "fixed", "adaptive"):
            d = m[(m.model == mod) & (m.degradation != "original") & (m.pipeline == pipe)]
            vals = [clean] + [d[d.level == lv]["accuracy"].mean() for lv in LEVEL_ORDER]
            ax.plot(range(4), vals, marker="o", ms=4, lw=2, color=PIPE_COLORS[pipe], label=PIPE_NAMES[pipe])
            ends[pipe] = vals[-1]
        # end labels, nudged apart so close values do not overprint (min gap 0.03 in accuracy units)
        placed = []
        for pipe, v in sorted(ends.items(), key=lambda kv: kv[1]):
            y = v if not placed or v - placed[-1] >= 0.03 else placed[-1] + 0.03
            placed.append(y)
            ax.annotate(f"{v:.3f}", (3, v), xytext=(3.12, y), textcoords="data", fontsize=7,
                        color=PIPE_COLORS[pipe], va="center")
        ax.set_xticks(range(4), ["clean", "mild", "moderate", "severe"])
        ax.set_title(MODEL_NAMES[mod], loc="left"); ax.set_ylim(0.3, 1.02); ax.set_xlim(-0.2, 3.5)
    axes[0].set_ylabel("Accuracy (mean of 6 degradations)")
    bottom_legend(fig, axes[0], 3)
    save(fig, "06_accuracy_by_severity.png")


def fig_fixed_vs_adaptive():
    c = pd.read_csv(P6 / "comparisons.csv")
    models = [x for x in MODEL_NAMES if x in c.model.unique()]
    c = c[c.degradation != "original"]
    labels = [f"{D.SPECS[k].name} · {lv}" for k in D.TYPES for lv in LEVEL_ORDER]
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 6.2), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(labels))[::-1]
    for ax, mod in zip(axes, models):
        for off, (comp, pipe) in zip((0.17, -0.17), (("fixed_vs_none", "fixed"), ("adaptive_vs_none", "adaptive"))):
            d = c[(c.model == mod) & (c.comparison == comp)].set_index(["degradation", "level"])
            d = d.loc[[(k, lv) for k in D.TYPES for lv in LEVEL_ORDER]]
            ax.errorbar(d["diff"], y + off, xerr=[d["diff"] - d["ci_low"], d["ci_high"] - d["diff"]],
                        fmt="o", ms=3.5, color=PIPE_COLORS[pipe], ecolor=PIPE_COLORS[pipe], elinewidth=1,
                        capsize=0, label=PIPE_NAMES[pipe])
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(MODEL_NAMES[mod], loc="left")
        ax.set_xlabel("Accuracy change vs degraded\n(95% bootstrap CI)")
    axes[0].set_yticks(y, labels, fontsize=7)
    bottom_legend(fig, axes[0], 2)
    save(fig, "07_fixed_vs_adaptive.png")


def fig_confusion(m):
    models = [x for x in MODEL_NAMES if x in m.model.unique()]
    fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), 3))
    axes = np.atleast_1d(axes)
    for ax, mod in zip(axes, models):
        r = m[(m.model == mod) & (m.degradation == "original") & (m.pipeline == "none")].iloc[0]
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum() / 2)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.sum() / 4 else INK, fontsize=11)
        ax.set_xticks([0, 1], ["REAL", "FAKE"]); ax.set_yticks([0, 1], ["REAL", "FAKE"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.grid(False)
        ax.set_title(f"{MODEL_NAMES[mod]}\nacc {r.accuracy:.3f}", loc="left")
    fig.suptitle("Confusion matrices, clean test images (threshold 0.5)", x=0.01, ha="left", fontsize=10)
    save(fig, "08_confusion_matrices.png")


def fig_decisions(m):
    models = [x for x in MODEL_NAMES if x in m.model.unique()]
    groups = [("Clean", (m.degradation == "original") & (m.pipeline == "none")),
              ("Degraded", (m.degradation != "original") & (m.pipeline == "none")),
              ("+ fixed", (m.degradation != "original") & (m.pipeline == "fixed")),
              ("+ adaptive", (m.degradation != "original") & (m.pipeline == "adaptive"))]
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, mod in zip(axes, models):
        bottoms = np.zeros(4)
        for dec, col in (("real", "REAL"), ("fake", "FAKE"), ("uncertain", "UNCERTAIN")):
            key = f"sel_n_{dec}_decisions" if dec != "uncertain" else "sel_n_uncertain"
            vals = np.array([m[g & (m.model == mod)][key].sum() / m[g & (m.model == mod)]["n"].sum() for _, g in groups])
            ax.bar(range(4), vals, 0.6, bottom=bottoms, color=DECISION_COLORS[col], label=col, edgecolor="white", linewidth=1)
            for i, v in enumerate(vals):
                if v > 0.06:
                    ax.text(i, bottoms[i] + v / 2, f"{v:.0%}", ha="center", va="center", color="white", fontsize=7)
            bottoms += vals
        ax.set_xticks(range(4), [g for g, _ in groups], fontsize=8)
        ax.set_title(MODEL_NAMES[mod], loc="left"); ax.set_ylim(0, 1)
    axes[0].set_ylabel("Share of test predictions")
    bottom_legend(fig, axes[0], 3)
    save(fig, "09_decision_distribution.png")


def fig_risk_coverage():
    raw = pd.read_csv(P6 / "raw_predictions.csv",
                      usecols=lambda c: c in ("label", "degradation", "pipeline") or c.startswith("logit_"))
    cfg = U.load_decision_config()
    clean = raw[(raw.degradation == "original") & (raw.pipeline == "none")]
    deg = raw[(raw.degradation != "original") & (raw.pipeline == "none")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (title, d) in zip(axes, (("Clean test images", clean), ("Degraded test images (all 18)", deg))):
        for mod in MODEL_NAMES:
            if f"logit_{mod}" not in d or mod not in cfg["models"]:
                continue
            T, tau = cfg["models"][mod]["temperature"], cfg["models"][mod]["tau"]
            p = 1 / (1 + np.exp(-d[f"logit_{mod}"].to_numpy() / T))
            rc = ev.risk_coverage_curve(d["label"], p, 101)
            ax.plot(rc["coverage"], rc["selective_accuracy"], lw=2, color=MODEL_COLORS[mod], label=MODEL_NAMES[mod])
            dec = U.decide_single(p, tau)
            s = ev.selective_metrics(d["label"], dec)
            ax.scatter([s["coverage"]], [s["selective_accuracy"]], s=30, color=MODEL_COLORS[mod],
                       edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_xlabel("Coverage (share of images given REAL/FAKE)")
        ax.set_title(title, loc="left"); ax.set_xlim(0, 1.02)
    axes[0].set_ylabel("Selective accuracy")
    axes[0].legend(loc="lower left")
    fig.suptitle("Coverage vs selective accuracy (dot = operating point with validation thresholds)",
                 x=0.01, ha="left", fontsize=10)
    save(fig, "10_coverage_vs_selective_acc.png")


def write_index():
    (FIG / "figures_index.json").write_text(json.dumps(sorted(p.name for p in FIG.glob("*.png")), indent=2))


def main():
    fig_dataset()
    fig_examples()
    if not (P6 / "metrics_by_condition.csv").exists():
        print("phase 6 results missing; only the dataset figures (01, 02) were made")
        return  # no index: figures_index.json marks the complete set
    m = load_metrics()
    fig_accuracy_models(m)
    fig_f1(m)
    fig_by_degradation(m)
    fig_by_severity(m)
    fig_fixed_vs_adaptive()
    fig_confusion(m)
    fig_decisions(m)
    fig_risk_coverage()
    write_index()


if __name__ == "__main__":
    main()
