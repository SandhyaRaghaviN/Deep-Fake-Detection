"""Research pipeline: Degradation-Aware Adaptive Preprocessing for Robust Deepfake Detection.

Sub-modules
-----------
config          paths, seeds, constants shared by every experiment
dataset         DeepGuard loader, integrity inspection, leakage-safe splits
quality         no-reference image-quality estimation
degradations    six synthetic degradations x three severities
preprocessing   fixed pipeline and rule-based adaptive pipeline
models          MesoNet (Meso4, PyTorch port of official Keras weights) and ViT
uncertainty     REAL / FAKE / UNCERTAIN decision rule
evaluation      metrics (classification, selective prediction, timing)
"""
