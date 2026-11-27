"""Central paths and constants. Every script imports from here so runs are reproducible."""
from __future__ import annotations

from pathlib import Path

import os  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Dataset variants (Phase A): the same split and file names, different pixels. Selected with
# environment variables so every script runs unchanged on a variant:
#   DEEPFAKE_DATASET_DIR     image root (default: the original DeepGuard files)
#   DEEPFAKE_RESULTS_DIR     where results are written (default: results/)
#   DEEPFAKE_CHECKPOINT_DIR  where checkpoints are written (default: weights/checkpoints/)
#   DEEPFAKE_CACHE_DIR       ViT feature caches (default: %LOCALAPPDATA%/deepfake_research_cache)
DATA_DIR = ROOT / "data"
ORIGINAL_DATASET_DIR = DATA_DIR / "Deepfake_Dataset"  # extracted DeepGuard dataset (read-only)
DATASET_DIR = Path(os.environ.get("DEEPFAKE_DATASET_DIR", ORIGINAL_DATASET_DIR))
METADATA_CSV = ORIGINAL_DATASET_DIR / "metadata.csv"
SPLITS_DIR = DATA_DIR / "splits"
SPLITS_CSV = SPLITS_DIR / "splits.csv"               # one row per image with its split (all variants)

WEIGHTS_DIR = ROOT / "weights"
MESONET_OFFICIAL_DIR = WEIGHTS_DIR / "mesonet_official"
MESO4_DF_H5 = MESONET_OFFICIAL_DIR / "Meso4_DF.h5"
MESO4_DF_SHA256 = "036ED30D04FFD9C7506F825B97C86AA64915F5818931DA96817B169AAD790AF5"
CHECKPOINT_DIR = Path(os.environ.get("DEEPFAKE_CHECKPOINT_DIR", WEIGHTS_DIR / "checkpoints"))

# Large regenerable caches (ViT activations) live outside the OneDrive-synced project folder.
CACHE_DIR = Path(os.environ.get("DEEPFAKE_CACHE_DIR",
                                Path(os.environ.get("LOCALAPPDATA", ROOT)) / "deepfake_research_cache"))

RESULTS_DIR = Path(os.environ.get("DEEPFAKE_RESULTS_DIR", ROOT / "results"))
FIGURES_DIR = RESULTS_DIR / "figures"

SEED = 42
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

LABELS = ("REAL", "FAKE")       # ground truth classes; index 1 = FAKE is the positive class
POSITIVE_LABEL = "FAKE"
UNCERTAIN = "UNCERTAIN"         # inference-time abstention, never a training label


def ensure_dirs() -> None:
    for d in (SPLITS_DIR, CHECKPOINT_DIR, RESULTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
