# A Degradation-Aware Adaptive Preprocessing Framework for Robust Deepfake Image Detection Using CNN and Vision Transformer Architectures

M.Tech research project. **Base paper:** D. Afchar, V. Nozick, J. Yamagishi, I. Echizen,
*"MesoNet: a Compact Facial Video Forgery Detection Network"*, IEEE WIFS 2018. MesoNet (Meso4) is
the primary baseline architecture.

**Research question.** When a face image is degraded (blur, noise, JPEG, low resolution, low
brightness, low contrast), does preprocessing chosen from a *blind estimate of the image's own
degradation* (adaptive) recover deepfake-detection performance better than one fixed preprocessing
pipeline? Is the answer the same for a CNN (MesoNet) and a Vision Transformer?

The contribution has two parts. (1) The **degradation-aware adaptive preprocessing framework** and
its **controlled comparison** against no preprocessing and fixed preprocessing, for two
architectures, including the effect on prediction uncertainty (phases 1-7; preprocessing operations
themselves are standard and not claimed as novel). Its answer is largely negative (R3). (2) Following
from that result, the proposed **degradation-aware decision fusion** (section 6b): after
degradation-augmented training of both detectors, the same blind degradation estimate selects how
much to trust the CNN vs the ViT and how confident the system must be before it answers REAL or
FAKE; otherwise it answers UNCERTAIN.

---

## Quick start

```powershell
# Python 3.15, Windows, CPU only (see "Environment notes" for the three install pitfalls)
pip install torch --index-url https://download.pytorch.org/whl/cpu
$env:PYYAML_FORCE_LIBYAML = "0"
pip install -r requirements.txt
pip install "pyfive==0.4.0" --no-deps        # pure-Python HDF5 reader for the official Keras weights

# Dataset: download https://huggingface.co/datasets/Sowaiba01/Deepfake and extract so that
#   data/Deepfake_Dataset/metadata.csv, data/Deepfake_Dataset/real/, data/Deepfake_Dataset/fake/ exist
# Official MesoNet weights are in weights/mesonet_official/ (from github.com/DariusAf/MesoNet)

python scripts/phase1_inspect_dataset.py      # inspection + leakage-safe splits      (~2 min)
python scripts/phase2_mesonet_pretrained.py   # verify official weights, cross-dataset (~2 min)
python scripts/phase2_finetune_mesonet.py     # fine-tune Meso4 on DeepGuard          (~1-2 h CPU)
python scripts/phase5_calibrate_quality.py    # quality thresholds from clean val     (~15 min)
python scripts/phase7_vit.py --skip-last-block  # ViT-B/16 linear probe (cached features) (~1.5 h CPU)
# or run steps 7, 3, 6, figures in one go, strictly one after another:
#   python scripts/run_all.py --budget-hours 3 --vit-linear-probe-only
python scripts/phase3_thresholds.py           # temperatures + UNCERTAIN thresholds   (seconds)
python scripts/phase6_run_experiments.py      # conditions A-D, all models, test set  (resumable)
python scripts/phase6_analyze.py              # metrics, paired tests, uncertainty
python scripts/make_figures.py                # the 10 figures
python scripts/phase8_robust_mesonet.py       # robust MesoNet: degradation-augmented training (~1 h CPU)
python scripts/phase8_robust_vit.py           # robust ViT head on clean + degraded features (~1.5 h CPU)
python scripts/phase9_calibrate_robust.py     # robust REAL/FAKE/UNCERTAIN thresholds + test grid
python scripts/phase10_degradation_aware_fusion.py  # proposed fusion vs baselines and ablations
python scripts/phaseA_run.py                  # optional: shortcut study on pair-matched data (section 6c)
streamlit run app.py                          # research application (9 pages)
python -m pytest                              # test suite
```

---

## 1. Dataset: DeepGuard

Source: <https://huggingface.co/datasets/Sowaiba01/Deepfake> (MIT licence). The original MesoNet
dataset could not be downloaded, so DeepGuard is used instead. **This is a change from the base
paper**: pretrained MesoNet weights are evaluated *cross-dataset*.

Facts established by `scripts/phase1_inspect_dataset.py` (`results/phase1/dataset_report.json`):

| Item | Finding |
|---|---|
| Files on disk | 10,852 JPEGs (5,426 real, 5,426 fake), as the dataset card states |
| `metadata.csv` | **5,352 pairs**, columns `id, fake_file, real_file, method, source_identity, target_face` |
| Unlisted files | pair ids 4500-4573 (148 files) have no metadata row, so their identities are unknown. **Excluded.** |
| Images used | **10,704** (5,352 REAL + 5,352 FAKE) |
| Integrity | 0 corrupt/unreadable; all RGB JPEG, all 256 x 256 |
| Generation | InsightFace `inswapper_128` for every fake |
| Pairing | `real_k` is the target photo, `fake_k` the same photo with a source identity swapped in |
| Face reuse | 53 targets and 58 sources used twice; 115 photos used as both source and target |
| Duplicates | 53 exact (MD5) duplicate links, 100 near-duplicate links across pairs (dHash <= 2 bits) |
| Shortcut risk | Same JPEG quantisation tables for both classes (quality 95), but fakes are ~19% smaller files: the swapped face has less fine detail |

**Leakage-safe split.** A real image and its fake share background, hair and pose, face photos are
reused across pairs, and duplicates exist. Pairs are joined into groups (connected components over
pair ids, face-photo ids and duplicate-image links) and **whole groups** are assigned to
train/val/test (70/15/15, seed 42, largest groups first). Result: 5,126 groups; train 7,492 /
val 1,606 / test 1,606 images, each exactly balanced. Zero pairs, face photos, groups or
duplicate links cross splits (checked in the script and in `tests/test_research.py`). The
assignment is saved in `data/splits/splits.csv`.

## 2. Models

### MesoNet (Meso4): primary baseline
TensorFlow has no build for Python 3.15, so Meso4 is re-implemented in PyTorch
(`research/models/mesonet.py`) and the **official `Meso4_DF.h5`** weights are converted
(SHA-256 `036ED30D…790AF5`).

Verified (`results/phase2/mesonet_verification.json`):
- architecture and tensor shapes match the official `classifiers.py` in
  [DariusAf/MesoNet](https://github.com/DariusAf/MesoNet) (28 tensors, 28,073 values);
- the port agrees with an independent NumPy forward pass written in Keras conventions to
  **7.4e-7** (max abs. difference, 12 images);
- input: 256 x 256 RGB, x/255. Output: sigmoid score for **REAL** (Keras `flow_from_directory`
  sorts `df`=0, `real`=1). All four official sample images are classified correctly with this
  convention. `fake_score = 1 - output`.

MesoNet is applied to **single aligned 256 px face images** instead of video frames aggregated per
video, as in the paper. Two variants are reported separately:
- **pretrained**: official Meso4_DF weights, no DeepGuard training (cross-dataset);
- **fine-tuned**: initialised from Meso4_DF, trained on the DeepGuard train split (Adam 1e-4,
  batch 32, horizontal flips, BCE, BatchNorm momentum 0.1, best epoch by validation loss).
  A first run with Keras' BatchNorm momentum (0.99) and lr 1e-3 collapsed to 51% validation
  accuracy at epoch 2 while AUC stayed 0.998 (running statistics lagging).

### Vision Transformer
`google/vit-base-patch16-224-in21k` (ViT-B/16, ImageNet-21k) with a new `Linear(768 -> 2)` head on the
[CLS] token. Input 224 x 224, normalised with mean/std 0.5. On this CPU-only laptop, full
fine-tuning is not feasible, so training is staged (`scripts/phase7_vit.py`):
1. **linear probe**: frozen backbone, head trained on cached features;
2. **last block**: block 12 + final layer norm + head trained on cached block-11 activations.
The stage with lower validation loss is used everywhere (`results/phase7/vit_selection.json`).

**What was actually run.** Stage 1 converged at epoch 153 (validation loss 0.2111, accuracy 0.919).
Stage 2 took **42 min per epoch** on this CPU; after one epoch (validation loss 0.1914, accuracy
0.925) it was stopped by hand to leave time for the degradation experiment, and its weights were
not saved. **The ViT used in every experiment is
therefore the stage-1 linear probe** (frozen backbone + trained head): `python scripts/run_all.py
--vit-linear-probe-only`. Stage 2 can be completed later with `python scripts/phase7_vit.py`
(about 3 h on this machine), followed by re-running steps 3 and 6.

## 3. REAL / FAKE / UNCERTAIN

The data has two classes. **UNCERTAIN is an abstention at inference time**, never a training label
(`research/uncertainty.py`).

- **Scores.** Each model's logit is temperature-scaled; T is fitted on *clean validation* images.
  Scores are therefore calibrated only for clean, DeepGuard-like faces, not under degradation.
- **Confidence and margin.** For two classes, margin = |P(FAKE) - P(REAL)| = 2·confidence - 1. A margin
  threshold is the same as a confidence threshold, so one threshold τ per model is used and
  both numbers are reported.
- **τ** = the confidence that keeps 80% of clean validation images, never below 0.60.
- **Single-model rule:** invalid score or confidence < τ → UNCERTAIN.
- **System rule** (application): invalid image → no usable face (when required) → invalid model
  output → image < 64 px or ≥ 2 quality flags remaining *after* preprocessing → MesoNet and ViT
  disagree → either model below its τ. Each triggers UNCERTAIN with the reason shown.
- Evaluation never drops UNCERTAIN predictions: coverage, abstention rate, selective accuracy,
  number of incorrect accepted predictions and *effective accuracy* (abstention counted as a miss)
  are reported next to the forced-choice metrics.

## 4. Degradations (`research/degradations.py`)

| Type | Mild | Moderate | Severe | Notes |
|---|---|---|---|---|
| Gaussian blur (σ px) | 1.0 | 2.0 | 3.5 | |
| Gaussian noise (σ, 0-255) | 8 | 16 | 30 | seeded per image: crc32(seed, image, type, level) |
| JPEG compression (quality) | 50 | 25 | 10 | OpenCV encoder |
| Downscaling (scale) | 0.50 | 0.33 | 0.20 | small image is kept; each consumer resizes it as usual |
| Brightness (factor) | 0.70 | 0.50 | 0.30 | reduction only (low light) |
| Contrast (factor) | 0.70 | 0.50 | 0.30 | reduction only (washed out) |

Originals are never modified; every degraded image is regenerated deterministically from its id.

## 5. Preprocessing (`research/preprocessing.py`, `research/quality.py`)

**Blind quality estimation**, from pixels only: Laplacian variance (blur), Immerkær noise σ on flat
pixels, 8 x 8 JPEG blockiness ratio, mean luma, RMS contrast, std/mean ratio, smallest side.
Flag thresholds are the 1st/99th percentiles of **clean validation** images
(`results/quality_thresholds.json`). No labels, and no knowledge of the applied degradation, are used.

**Fixed pipeline** (every image, same parameters): bicubic resize to 256 → block-boundary deblocking
(0.5) → bilateral denoising → brightness gain to the clean median → CLAHE (clip 2) → unsharp mask (0.5).

**Adaptive pipeline** (proposed): analyse → select → apply → re-analyse.

| Detected condition | Operation |
|---|---|
| low resolution | Lanczos upscale to 256 |
| JPEG artifacts | block-boundary deblocking, strength from measured blockiness |
| noise | bilateral denoising, range ∝ estimated σ |
| dark / bright | gamma to the clean median brightness |
| low contrast, normal std/mean | darkening → gamma correction |
| low contrast, low std/mean | linear stretch, then CLAHE if still low |
| blur (and not noisy) | cautious unsharp mask (amount ≤ 0.8) |

Non-local-means denoising was tried first but took 1-4 s per 256 px image on this CPU, so the
bilateral filter is used instead.

**How well the blind estimator works** (validation, 400 images, `results/phase5/flag_rates.csv`):
blur, noise, JPEG and downscaling are flagged in ≥ 89.5% of images at every level; clean images get
some flag in ~5%. Mild brightness (×0.7) and mild contrast (×0.7) reductions are **mostly not
detected** (71% and 75% unflagged): a slightly darker photo is indistinguishable from a naturally
darker one. Moderate contrast reduction is sometimes attributed to darkness.

## 6. Experimental design (`scripts/phase6_*.py`)

For every test image: A original; B 18 degraded versions; C each with fixed preprocessing; D each
with adaptive preprocessing (fixed/adaptive are also applied to the clean image as a sanity check),
giving 57 variants per image. All models see **identical images**. Metrics: accuracy, precision,
recall, F1 (FAKE = positive), ROC-AUC, confusion matrix, inference time, performance drop (B-A),
improvement (C-B, D-B, D-C), and the uncertainty metrics above. Paired differences use a 95%
bootstrap CI (1,000 resamples of REAL/FAKE pairs) and an exact McNemar test. No correction for
multiple comparisons is applied; this is stated wherever significance is reported.

## Results

> Every number below is copied from a file generated by the scripts in `scripts/`.

### R1. Clean test set (1,606 images; thresholds and temperatures fitted on validation)

| Model | Accuracy | Precision | Recall (FAKE) | F1 | ROC-AUC | ECE raw → calibrated | τ | Coverage | Selective acc. | UNCERTAIN |
|---|---|---|---|---|---|---|---|---|---|---|
| MesoNet, pretrained (official Meso4_DF, cross-dataset) | 0.6968 | 0.8362 | 0.4894 | 0.6174 | 0.8588 | 0.160 → 0.059 | 0.600 | 75.3% | 0.7684 | 397 |
| MesoNet, fine-tuned on DeepGuard | 0.9925 | 0.9950 | 0.9900 | 0.9925 | 0.9988 | 0.005 → 0.005 | 0.997 | 80.2% | 0.9984 | 318 |
| ViT-B/16, linear probe | 0.9240 | 0.9327 | 0.9141 | 0.9233 | 0.9785 | 0.025 → 0.016 | 0.843 | 81.1% | 0.9770 | 303 |

System rule on clean test images (fine-tuned MesoNet and ViT must agree and both be confident): coverage **65.2%**, selective accuracy **1.0000**, 559 UNCERTAIN, 0 incorrect accepted predictions.

Source: `results/phase3/threshold_report.json`.

### R2. Degradation experiment (314 test images = 157 REAL/FAKE pairs, 57 variants each, 17,898 predictions per model)

The subset is a seeded sample of whole test pairs (`n_pairs=157`), sized to fit a 3-hour CPU budget; every model sees the identical images. Degraded = mean over the 18 conditions (6 types × 3 severities).

**Accuracy (forced REAL/FAKE choice at 0.5)**

| Model | A clean | B degraded | C + fixed | D + adaptive | Drop A→B | D − B | D − C |
|---|---|---|---|---|---|---|---|
| MesoNet, pretrained (official Meso4_DF, cross-dataset) | 0.694 | 0.653 | 0.609 | 0.643 | -0.041 | -0.010 | 0.034 |
| MesoNet, fine-tuned on DeepGuard | 0.994 | 0.738 | 0.732 | 0.676 | -0.256 | -0.062 | -0.057 |
| ViT-B/16, linear probe | 0.924 | 0.679 | 0.643 | 0.668 | -0.245 | -0.011 | 0.025 |

**UNCERTAIN rate / selective accuracy on accepted predictions** (single-model rule; degraded columns pool the accepted predictions of all 18 conditions)

| Model | A clean | B degraded | C + fixed | D + adaptive |
|---|---|---|---|---|
| MesoNet, pretrained (official Meso4_DF, cross-dataset) | 27% / 0.778 | 34% / 0.706 | 25% / 0.648 | 29% / 0.704 |
| MesoNet, fine-tuned on DeepGuard | 18% / 1.000 | 28% / 0.656 | 34% / 0.715 | 22% / 0.693 |
| ViT-B/16, linear probe | 21% / 0.976 | 20% / 0.706 | 20% / 0.671 | 18% / 0.691 |

### R3. Paired tests per condition (exact McNemar, p < 0.05, 18 conditions, no multiple-comparison correction)

| Model | Fixed vs degraded | Adaptive vs degraded | Adaptive vs fixed |
|---|---|---|---|
| MesoNet, pretrained (official Meso4_DF, cross-dataset) | 0 better / 10 worse (mean -0.044) | 1 better / 4 worse (mean -0.010) | 9 better / 1 worse (mean +0.034) |
| MesoNet, fine-tuned on DeepGuard | 1 better / 4 worse (mean -0.005) | 1 better / 6 worse (mean -0.062) | 2 better / 4 worse (mean -0.057) |
| ViT-B/16, linear probe | 2 better / 9 worse (mean -0.036) | 4 better / 6 worse (mean -0.011) | 8 better / 2 worse (mean +0.025) |

Source: `results/phase6/comparisons.csv` (bootstrap 95% CI over pairs for every cell).

### R4. Accuracy by degradation type (mean of mild/moderate/severe): degraded / fixed / adaptive

| Degradation | MesoNet-pre | MesoNet-ft | ViT |
|---|---|---|---|
| Gaussian blur | 0.556 / 0.562 / 0.562 | 0.500 / 0.504 / 0.500 | 0.501 / 0.514 / 0.503 |
| Gaussian noise | 0.634 / 0.574 / 0.627 | 0.500 / 0.500 / 0.500 | 0.700 / 0.608 / 0.706 |
| JPEG compression | 0.679 / 0.593 / 0.682 | 0.954 / 0.919 / 0.591 | 0.625 / 0.606 / 0.515 |
| Downscaling | 0.587 / 0.598 / 0.616 | 0.500 / 0.562 / 0.557 | 0.504 / 0.547 / 0.584 |
| Brightness reduction | 0.722 / 0.643 / 0.685 | 0.994 / 0.951 / 0.926 | 0.870 / 0.821 / 0.816 |
| Contrast reduction | 0.740 / 0.684 / 0.688 | 0.979 / 0.959 / 0.980 | 0.874 / 0.762 / 0.882 |

**Share of images called FAKE / ROC-AUC, degraded without preprocessing** (balanced data: 50% is correct)

| Condition | MesoNet-pre | MesoNet-ft | ViT |
|---|---|---|---|
| Gaussian blur · mild | 63% / 0.753 | 100% / 0.765 | 100% / 0.809 |
| Gaussian blur · moderate | 97% / 0.547 | 100% / 0.464 | 100% / 0.686 |
| Gaussian blur · severe | 97% / 0.518 | 100% / 0.467 | 100% / 0.628 |
| Gaussian noise · mild | 22% / 0.855 | 0% / 0.949 | 24% / 0.871 |
| Gaussian noise · moderate | 19% / 0.832 | 0% / 0.829 | 27% / 0.835 |
| Gaussian noise · severe | 15% / 0.756 | 0% / 0.786 | 36% / 0.778 |
| JPEG compression · mild | 27% / 0.851 | 50% / 1.000 | 79% / 0.930 |
| JPEG compression · moderate | 25% / 0.847 | 51% / 0.997 | 86% / 0.859 |
| JPEG compression · severe | 24% / 0.831 | 59% / 0.980 | 94% / 0.762 |
| Downscaling · mild | 66% / 0.765 | 100% / 0.850 | 99% / 0.871 |
| Downscaling · moderate | 87% / 0.643 | 100% / 0.520 | 100% / 0.778 |
| Downscaling · severe | 98% / 0.544 | 100% / 0.450 | 100% / 0.670 |
| Brightness reduction · mild | 33% / 0.844 | 50% / 1.000 | 50% / 0.965 |
| Brightness reduction · moderate | 35% / 0.831 | 50% / 1.000 | 49% / 0.951 |
| Brightness reduction · severe | 41% / 0.821 | 49% / 1.000 | 45% / 0.918 |
| Contrast reduction · mild | 35% / 0.862 | 50% / 1.000 | 50% / 0.970 |
| Contrast reduction · moderate | 43% / 0.851 | 51% / 1.000 | 51% / 0.949 |
| Contrast reduction · severe | 61% / 0.831 | 55% / 1.000 | 52% / 0.907 |

Significant adaptive-vs-degraded changes: MesoNet-pre downscaling moderate +0.127 [+0.086, +0.175]; MesoNet-pre brightness reduction mild -0.038 [-0.061, -0.019]; MesoNet-pre contrast reduction mild -0.029 [-0.051, -0.006]; MesoNet-pre contrast reduction moderate -0.064 [-0.102, -0.025]; MesoNet-pre contrast reduction severe -0.064 [-0.118, -0.016]; MesoNet-ft jpeg compression mild -0.296 [-0.334, -0.258]; MesoNet-ft jpeg compression moderate -0.417 [-0.446, -0.385]; MesoNet-ft jpeg compression severe -0.376 [-0.411, -0.338]; MesoNet-ft downscaling mild +0.172 [+0.137, +0.210]; MesoNet-ft brightness reduction mild -0.025 [-0.045, -0.010]; MesoNet-ft brightness reduction moderate -0.067 [-0.096, -0.041]; MesoNet-ft brightness reduction severe -0.111 [-0.146, -0.076]; ViT gaussian noise mild +0.041 [+0.016, +0.070]; ViT jpeg compression mild -0.178 [-0.213, -0.137]; ViT jpeg compression moderate -0.118 [-0.153, -0.083]; ViT jpeg compression severe -0.035 [-0.057, -0.013]; ViT downscaling mild +0.191 [+0.150, +0.232]; ViT downscaling moderate +0.041 [+0.022, +0.064]; ViT brightness reduction mild -0.032 [-0.057, -0.010]; ViT brightness reduction moderate -0.086 [-0.131, -0.041]; ViT contrast reduction mild -0.029 [-0.051, -0.010]; ViT contrast reduction severe +0.054 [+0.010, +0.092].


### R5. Side effect of preprocessing on clean images

| Model | Pipeline on clean images | Accuracy change | 95% CI | McNemar p |
|---|---|---|---|---|
| MesoNet, pretrained (official Meso4_DF, cross-dataset) | fixed | -0.096 | [-0.137, -0.057] | 0.000 |
| MesoNet, pretrained (official Meso4_DF, cross-dataset) | adaptive | -0.003 | [-0.010, +0.000] | 1.000 |
| MesoNet, fine-tuned on DeepGuard | fixed | -0.070 | [-0.099, -0.041] | 0.000 |
| MesoNet, fine-tuned on DeepGuard | adaptive | -0.003 | [-0.010, +0.000] | 1.000 |
| ViT-B/16, linear probe | fixed | -0.067 | [-0.105, -0.029] | 0.002 |
| ViT-B/16, linear probe | adaptive | -0.003 | [-0.010, +0.000] | 1.000 |

### R6. System rule (MesoNet-ft + ViT, agreement + confidence + quality gate) under degradation

| Condition | Coverage | Selective acc. (pooled) | Selective acc. (mean of conditions) | Incorrect accepted (sum) | Share disagree |
|---|---|---|---|---|---|
| A clean | 64.3% | 1.000 | 1.000 | 0 | 7.6% |
| B degraded | 45.7% | 0.692 | 0.801 | 796 | 15.1% |
| C + fixed | 45.3% | 0.735 | 0.838 | 677 | 18.9% |
| D + adaptive | 57.6% | 0.745 | 0.796 | 831 | 14.0% |

### R7. Inference cost (CPU, ms per image, **median** over experiment chunks; the mean is distorted by chunks during which the PC went to sleep)

| MesoNet-pre | MesoNet-ft | ViT | Fixed preprocessing | Adaptive preprocessing |
|---|---|---|---|---|
| 10.0 | 10.0 | 389.9 | 22.3 | 13.4 |

Figures: `results/figures/01-10*.png`. All tables: `results/phase6/*.csv`.

## Discussion

The numbers in this section come from the tables above (R1–R7). Significance means an exact McNemar test
at p < 0.05 per condition, without multiple-comparison correction.

**1. On clean images, fine-tuning matters most.** The official Meso4_DF weights transfer poorly to
DeepGuard (accuracy 0.697, FAKE recall 0.489). Fine-tuning them on the training split gives 0.9925
accuracy and AUC 0.9988. The frozen-backbone ViT reaches 0.924 (AUC 0.979). With the validation-fitted
thresholds, the two-model system answers 65% of clean test images, with zero errors.

**2. Robustness is poor, and the failure mode points to a shortcut.** Averaged over the 18 degradations,
accuracy drops by 0.256 (fine-tuned MesoNet) and 0.245 (ViT). The drop is not random:
- Blur and downscaling remove fine detail, and both trained models then call almost **every** image FAKE.
- Additive noise adds fine detail, and fine-tuned MesoNet calls **every** image REAL.
- Brightness and contrast reductions hardly matter (fine-tuned MesoNet ≥ 0.946).

Under mild noise, the ranking survives (MesoNet AUC 0.949), but the decision point moves. The models
have largely learned "less high-frequency detail = fake". This matches the dataset finding that fake
files are about 19% smaller at identical JPEG quality. **High clean-image accuracy on DeepGuard should
therefore not be read as robust deepfake detection.**

**3. Adaptive preprocessing: the hypothesis is not supported overall.** Adaptive (D) does not beat
degraded-without-preprocessing (B) on average for any model (D − B: −0.010, −0.062, −0.011). The paired
tests find more conditions where it is worse than better (1/4, 1/6 and 4/6 better/worse). The two
clear effects have one explanation:
- **It helps where it restores detail.** Lanczos upscaling of downscaled images: +0.172 (MesoNet-ft,
  mild), +0.191 and +0.041 (ViT, mild and moderate), +0.127 (MesoNet-pre, moderate). ViT under mild
  noise also gains +0.041.
- **It hurts where it removes detail.** JPEG deblocking smooths the image, and the models read the
  smoothing as "fake". MesoNet-ft loses 0.30–0.42 and ViT loses 0.04–0.18 across the three JPEG levels.

The adaptive pipeline is only as good as the model's tolerance to the operations it chooses. With
detail-sensitive detectors, a deblocking filter is the wrong choice.

**4. Adaptive is better than fixed in two of three models, and much safer on clean images.** Against the
fixed pipeline, adaptive is significantly better in 9/18 (MesoNet-pre) and 8/18 (ViT) conditions and
worse in 1 and 2. For fine-tuned MesoNet it is better in 2 and worse in 4, because of JPEG. On **clean**
images, the fixed pipeline costs 7–10 accuracy points for every model (all p ≤ 0.002), while adaptive
changes accuracy by only −0.003 (p = 1.0): it correctly does almost nothing when nothing is wrong.
Adaptive is also faster (13.4 vs 22.3 ms per image, median).

**5. UNCERTAIN does not protect against degradation by itself.** The thresholds come from clean
validation images, and models are confidently wrong on degraded inputs. Under degradation (B), pooled
selective accuracy falls to 0.66–0.71 for the single models. Requiring MesoNet and ViT to agree helps
but does not fix this: on degraded images the system answers 46% (B) to 58% (D), with pooled selective
accuracy 0.692 (B), 0.735 (C) and 0.745 (D), compared with 1.000 on clean images. (An earlier version
of this README averaged per-condition selective accuracies, 0.796–0.838, which over-weights conditions
where the system answered rarely; pooled values are the correct aggregate.) Calibration under
distribution shift remains an open problem.

**6. MesoNet vs ViT.** On clean images, fine-tuned MesoNet is more accurate, and it is about 39 times
faster (10 vs 390 ms per image on CPU). Under degradation, both fail in the same direction. The ViT is
less extreme under noise (0.69–0.72 vs 0.50) but worse under JPEG without preprocessing (0.55–0.70 vs
0.89–0.99). The ViT here is only a linear probe, so this comparison is not CNN vs a *fine-tuned*
transformer.

**What would most likely improve robustness** (not tested here): train with the same degradations as
augmentation; let the adaptive selector skip operations that remove high-frequency detail (deblocking,
denoising) for detail-sensitive detectors; and refit thresholds on degraded validation data.

## 6b. Robust system and proposed method: degradation-aware decision fusion (phases 8-10)

**Motivation.** Phases 3-6 showed two problems. (1) Trained on clean images only, both detectors
collapse under mild degradation: with Gaussian blur sigma 1 or 2x downscaling the fine-tuned MesoNet
called **every** REAL test image FAKE (R4). (2) Choosing *preprocessing* from the blind degradation
estimate did not reliably help (R3). The robust system addresses (1) with training, and the proposed
method re-uses the blind degradation estimate for the *decision* instead of for preprocessing.

**Phase 8: degradation-augmented training** (`research/augment.py`). Every training image is
re-degraded at random in every epoch: blur sigma 0.3-4, noise sigma 2-35, JPEG quality 8-95,
downscaling 0.15-0.9x, brightness 0.25-1.35x, contrast 0.25-1.25x (one operation, or two with
p = 0.35; 25 % left clean), plus flips and 80-100 % framing jitter. Labels never change. MesoNet is
fine-tuned from the phase-2 checkpoint; the ViT head is retrained on clean + degraded [CLS] features
(backbone frozen). Model selection uses a **mixed validation set**: clean val plus one seeded
degraded copy of every val image (one of the 18 evaluation conditions).

**Phase 9: calibration** (`research/robust.py`). Temperatures, a blur gate (sharpness below which
validation accuracy falls under 85 % -> UNCERTAIN "too blurry to judge") and a confidence
threshold for 97 % selective accuracy, all on the mixed validation set.

**Phase 10: degradation-aware decision fusion (proposed)** (`research/fusion.py`).
1. *Blind regime*: the quality flags of `research/quality.py`, computed from pixels only at the
   image's own resolution, map each image to one regime (priority low resolution > blurry > noisy >
   JPEG > low light > clean).
2. *Regime weights*: `p = w_r * p_MesoNet + (1 - w_r) * p_ViT`, `w_r` in {0, 0.05, ..., 1} minimising
   validation NLL within the regime. A CNN (local texture) and a ViT (global structure) fail under
   different degradations, so a fixed average discards information.
3. *Regime thresholds*: `tau_r` = the lowest confidence reaching 97 % selective accuracy within the
   regime; a regime that never reaches it always answers UNCERTAIN.
Compared on identical test images against MesoNet alone, ViT alone and the 50/50 average (all with
one global threshold for the same target), with two ablations (weights only, thresholds only) and a
paired bootstrap over REAL/FAKE pairs.

### R8. Robust training (accuracy, mean of three severities per degradation type)

| Model | Clean | Blur | Noise | JPEG | Downscale | Brightness | Contrast |
|---|---|---|---|---|---|---|---|
| MesoNet-ft, clean-trained (314 images) | 0.994 | 0.500 | 0.500 | 0.954 | 0.500 | 0.994 | 0.979 |
| MesoNet robust (1,606 images) | 0.951 | 0.501 | 0.842 | 0.896 | 0.523 | 0.953 | 0.957 |

Noise, the worst case before, rises from 0.50 to 0.84. Blur and downscaling stay near chance: a blurred
real photo carries the same cue as every fake (see 6c). The robust MesoNet run was stopped after 6
epochs for time.

**Robust selective system** (phase 9; T = 0.815 MesoNet / 1.127 ViT, blur gate at sharpness 604,
τ = 0.60): on clean test images the robust MesoNet answers **95.8%** with **97.1%** selective accuracy.
Moderate/severe blur and severe downscaling are now answered UNCERTAIN instead of FAKE. Remaining
weakness: under mild blur and mild downscaling, 22% and 26% of real images are still called FAKE.

### R9. Degradation-aware fusion vs baselines (80 test images × 19 conditions = 1,520 predictions)

| System | Coverage | Selective acc. | Wrong (% of all) |
|---|---|---|---|
| S1 MesoNet robust | 56.3% | 0.922 | 4.4% |
| S2 ViT robust | 18.0% | 0.942 | 1.1% |
| S3 mean fusion, global τ | 60.3% | 0.914 | 5.2% |
| A1 regime weights, global τ | 61.3% | 0.923 | 4.7% |
| A2 mean fusion, regime τ | 50.5% | 0.961 | 2.0% |
| **S4 degradation-aware fusion (proposed)** | 51.8% | 0.956 | 2.3% |
| S4+ proposed + blur gate + disagreement (app) | 44.6% | 0.960 | 1.8% |

Against S3, S4 makes fewer wrong answers (−2.9 points, 95% CI [−4.3, −1.6]) but answers fewer images
(−8.5 [−12.6, −4.3]). S4 and A2 do not differ significantly: **the benefit comes from the
regime-specific thresholds, not from the regime weights.** With one global threshold, selective
accuracy on images estimated as low-resolution or blurry is only 0.743 and 0.824; regime thresholds
raise these to 1.000 and 0.955 by abstaining more. Source: `results/phase10/`.

## 6c. Shortcut analysis and pair-matched data (Phase A)

`scripts/phaseA_shortcut_stats.py` trains a logistic-regression *shortcut probe* on file size,
Laplacian sharpness and high-frequency energy only. On the original data it separates REAL from FAKE
with AUC **0.865**: every fake is blurrier than its own source photo (median sharpness ratio 0.41).
`scripts/phaseA_build_matched.py` builds a **pair-matched (P4)** variant: within each pair the sharper
image is blurred until both have the same sharpness after an identical quality-90 encode. This lowers
the probe AUC to **0.643**.

`scripts/phaseA_run.py` retrains every detector on P4 and `scripts/phaseA_cross_eval.py` tests each
on both variants. Main findings:

- MesoNet-ft trained on P4 still reaches 0.990 accuracy on P4 test images, so it does not rely on
  global sharpness alone.
- The ViT trained on original data drops from 0.924 to 0.712 on P4 test images: it relied on the
  sharpness gap much more than MesoNet.
- Share of a balanced test set called FAKE after mild blur (0.5 is ideal): robust MesoNet 0.94 →
  **0.60**, robust ViT 0.77 → **0.42** when trained on P4 instead of original data (the P4 runs also
  trained longer, so the gain is not due to the data alone).

Variants are selected with environment variables, so every script runs unchanged on them:
`DEEPFAKE_DATASET_DIR`, `DEEPFAKE_RESULTS_DIR`, `DEEPFAKE_CHECKPOINT_DIR` (see `research/config.py`).
`phaseA_run.py` writes to `results_p4/` and `weights/checkpoints_p4/`; both are regenerated, not
stored in the repository.

## 7. Streamlit application (`app.py`, `research_app/`)

1. **Research Dashboard**: question, pipeline status, headline numbers from `summary.json`
2. **Single Image Detection** (robust system, section 6b): upload → validation → optional face crop
   (off by default; falls back to the whole image) → robust MesoNet + robust ViT → REAL (green) /
   FAKE (red) / UNCERTAIN (amber) with probabilities, per-model predictions, UNCERTAIN reasons
   (too blurry, too small, low confidence, models disagree) and **XAI**: Grad-CAM on MesoNet's last
   conv block and an 8x8 occlusion-sensitivity map for the predicted label
3. **Proposed Method (Fusion)**: regime weights and thresholds, the system comparison and ablations
   (section 6b)
4. **Image Degradation**: the six degradations at three levels, quality measures, PNG download
5. **Preprocessing Comparison**: degraded vs fixed vs adaptive for one image, with live scores
6. **Model Comparison**: clean val/test metrics, calibration, timing, confusion matrices
7. **Robustness Analysis**: by type, by severity, paired fixed vs adaptive tests, MesoNet vs ViT,
   abstention and system rule
8. **Dataset Analysis**: inspection report, exclusions, identity grouping, split, shortcut note
9. **Research Results**: all figures, CSV tables and JSON reports with downloads; limitations

The Image Degradation, Preprocessing Comparison and Dataset Analysis pages load sample photos from
`data/Deepfake_Dataset/`, so download the dataset first (see Quick start).

## 8. Project structure

```
research/                 research pipeline (importable package)
  config.py               paths, seed, split fractions
  dataset.py              metadata, integrity checks, identity grouping, splits
  quality.py              blind quality measures and clean-data thresholds
  degradations.py         six degradations x three severities
  preprocessing.py        fixed and adaptive pipelines
  uncertainty.py          REAL / FAKE / UNCERTAIN rules (phase 3-6 research system)
  augment.py              random degradation augmentation for robust training (phase 8)
  robust.py               robust system decision rule used by the app (phase 9)
  fusion.py               degradation-aware fusion: regimes, weights, thresholds (phase 10)
  xai.py                  Grad-CAM (MesoNet) and occlusion sensitivity
  evaluation.py           metrics, selective prediction, calibration
  experiment.py           builds the 57 variants per image and runs the models
  models/mesonet.py       Meso4 PyTorch port + official weight conversion
  models/meso_reference.py independent NumPy (Keras-semantics) forward pass for verification
  models/vit.py           ViT-B/16 detector
scripts/                  one script per phase (see Quick start)
research_app/             the 9 Streamlit pages
app.py                    research app entry point
modules/, utils/          upload validation (image_processor), Haar face detection, error types
data/Deepfake_Dataset/    dataset (download separately, not in the repository)
data/splits/splits.csv    split assignment
weights/                  official Meso4_DF weights (Apache-2.0 licence and notice), trained checkpoints
results/                  the generated tables, JSON reports and figures the app reads
                          (logs and raw per-image predictions are regenerated by the scripts)
tests/                    pytest suite
```

## 9. Limitations

- One dataset and one generator (inswapper_128); nothing is claimed about other manipulation methods.
- The base paper's dataset was unavailable; MesoNet is adapted to single images and evaluated cross-dataset.
- Measured shortcut: fakes contain less high-frequency detail, and blur and downscaling remove the same
  cue. Pair-matching (6c) reduces it but does not remove it.
- Six synthetic degradations, applied one at a time; brightness and contrast only in the reducing direction.
- The rule-based estimator misses mild brightness/contrast changes; thresholds use clean DeepGuard statistics only.
- CPU-only hardware (laptop CPU, 8 GB RAM): the ViT is a **linear probe** on a frozen ImageNet-21k
  backbone; last-block fine-tuning was started and stopped after one epoch for time, and full
  fine-tuning was not attempted. ViT results are therefore a lower bound for a fine-tuned ViT.
- The phase 3-6 system is calibrated on clean validation images only. The robust system (6b) is
  calibrated on mixed validation data, which also selected its checkpoints, so validation figures
  are optimistic; test figures are unaffected.
- Each model was trained once (single seed); the fusion comparison uses 80 test images.
- Significance tests are per condition, without multiple-comparison correction.

## Environment notes

- **PyYAML** on Python 3.15 needs `PYYAML_FORCE_LIBYAML=0` to install without a compiler.
- **OpenCV** must stay `<5` (Haar cascades were removed from the main package in 5.x).
- **PyTorch** on Windows needs the Microsoft Visual C++ 2015-2022 redistributable.
- **h5py / TensorFlow** have no Python 3.15 wheels; `pyfive==0.4.0 --no-deps` reads the Keras file.
- Large ViT activation caches go to `%LOCALAPPDATA%\deepfake_research_cache` (override with
  `DEEPFAKE_CACHE_DIR`), outside the OneDrive-synced folder.
#   D e e p - F a k e - D e t e c t i o n  
 