"""DeepGuard dataset: metadata loading, integrity inspection and leakage-safe splitting.

Dataset layout (verified by inspection, see results/phase1):
    Deepfake_Dataset/
        metadata.csv   id, fake_file, real_file, method, source_identity, target_face, label_fake, label_real
        real/real_XXXXX.jpg
        fake/fake_XXXXX.jpg

Each metadata row is a PAIR: a real photo of a target face and the fake produced by swapping a
source identity onto that target with InsightFace inswapper_128.

Leakage model
-------------
A real image and its fake share the target's background, hair, pose and lighting, so they must be in
the same split. A face photo can also appear in several rows (as a target, as a source, or both),
and exact or near-duplicate image files may exist. We therefore build a graph whose nodes are
pair ids, face-photo identifiers and duplicate-image clusters, and assign whole connected
components to a split. No pair, face photo or duplicate image can cross splits.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from . import config

# ---------------------------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------------------------

EXPECTED_COLUMNS = ["id", "fake_file", "real_file", "method", "source_identity",
                    "target_face", "label_fake", "label_real"]


def load_metadata(path=config.METADATA_CSV) -> pd.DataFrame:
    meta = pd.read_csv(path, dtype={"source_identity": str, "target_face": str})
    missing = [c for c in EXPECTED_COLUMNS if c not in meta.columns]
    if missing:
        raise ValueError(f"metadata.csv is missing columns {missing}")
    return meta


def pairs_to_images(meta: pd.DataFrame) -> pd.DataFrame:
    """One row per image file. label: 0 = REAL, 1 = FAKE."""
    real = pd.DataFrame({"rel_path": meta["real_file"], "label": 0})
    fake = pd.DataFrame({"rel_path": meta["fake_file"], "label": 1})
    for part in (real, fake):
        part["pair_id"] = meta["id"].to_numpy()
        part["source_identity"] = meta["source_identity"].to_numpy()
        part["target_face"] = meta["target_face"].to_numpy()
        part["method"] = meta["method"].to_numpy()
    images = pd.concat([real, fake], ignore_index=True)
    images["label_name"] = images["label"].map({0: "REAL", 1: "FAKE"})
    return images


def image_path(rel_path: str):
    return config.DATASET_DIR / rel_path


def load_rgb(rel_path_or_path) -> np.ndarray:
    """Load an image as uint8 RGB (H, W, 3). Never modifies the file on disk."""
    p = rel_path_or_path
    if not hasattr(p, "exists"):
        p = image_path(str(p))
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


# ---------------------------------------------------------------------------------------------
# Integrity inspection
# ---------------------------------------------------------------------------------------------

def dhash64(rgb: np.ndarray) -> int:
    """64-bit difference hash (perceptual). Robust to re-encoding and small resizes."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def inspect_file(rel_path: str) -> dict:
    p = image_path(rel_path)
    row = {"rel_path": rel_path, "exists": p.exists(), "readable": False, "error": "",
           "file_bytes": np.nan, "width": np.nan, "height": np.nan, "mode": "", "format": "",
           "md5": "", "dhash": np.nan, "mean_intensity": np.nan}
    if not row["exists"]:
        row["error"] = "missing"
        return row
    try:
        raw = p.read_bytes()
        row["file_bytes"] = len(raw)
        row["md5"] = hashlib.md5(raw).hexdigest()
        with Image.open(p) as im:
            im.verify()                       # structural check
        with Image.open(p) as im:
            row["mode"], row["format"] = im.mode, im.format
            rgb = np.asarray(im.convert("RGB"))   # full decode (catches truncated files)
        row["height"], row["width"] = rgb.shape[:2]
        row["dhash"] = dhash64(rgb)
        row["mean_intensity"] = float(rgb.mean())
        row["readable"] = True
    except Exception as exc:  # noqa: BLE001 - we record every failure type
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def near_duplicate_pairs(hashes: np.ndarray, max_distance: int = 2,
                         chunk: int = 512) -> list[tuple[int, int, int]]:
    """All index pairs (i < j) whose 64-bit dHashes differ in <= max_distance bits."""
    h = hashes.astype(np.uint64)
    out = []
    for start in range(0, len(h), chunk):
        block = h[start:start + chunk, None] ^ h[None, :]
        dist = np.bitwise_count(block)
        ii, jj = np.nonzero(dist <= max_distance)
        for i, j in zip(ii + start, jj):
            if i < j:
                out.append((int(i), int(j), int(dist[i - start, j])))
    return out


# ---------------------------------------------------------------------------------------------
# Leakage-safe grouping and splitting
# ---------------------------------------------------------------------------------------------

class UnionFind:
    def __init__(self):
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


@dataclass
class GroupingReport:
    n_pairs: int
    n_groups: int
    largest_group_pairs: int
    groups_with_multiple_pairs: int
    pairs_in_multi_pair_groups: int
    duplicate_links: int


def leakage_groups(meta: pd.DataFrame, images: pd.DataFrame | None = None,
                   duplicate_pairs: list[tuple[str, str]] | None = None,
                   ) -> tuple[pd.Series, GroupingReport]:
    """Connected components over pairs, face-photo ids and duplicate image files.

    meta: metadata (one row per pair). duplicate_pairs: (rel_path_a, rel_path_b) links between
    image files judged identical / near-identical. Returns group id per pair id.
    """
    uf = UnionFind()
    for pid, src, tgt in zip(meta["id"], meta["source_identity"], meta["target_face"]):
        uf.union(("pair", pid), ("face", str(tgt)))
        uf.union(("pair", pid), ("face", str(src)))
    dup_links = 0
    if duplicate_pairs:
        path_to_pair = dict(zip(meta["real_file"], meta["id"])) | dict(zip(meta["fake_file"], meta["id"]))
        for a, b in duplicate_pairs:
            pa, pb = path_to_pair.get(a), path_to_pair.get(b)
            if pa is not None and pb is not None and pa != pb:
                uf.union(("pair", pa), ("pair", pb))
                dup_links += 1
    roots = {pid: uf.find(("pair", pid)) for pid in meta["id"]}
    root_ids = {r: i for i, r in enumerate(sorted(set(roots.values()), key=str))}
    group = pd.Series({pid: root_ids[r] for pid, r in roots.items()}, name="group_id")
    sizes = group.value_counts()
    report = GroupingReport(
        n_pairs=len(meta), n_groups=int(sizes.size), largest_group_pairs=int(sizes.max()),
        groups_with_multiple_pairs=int((sizes > 1).sum()),
        pairs_in_multi_pair_groups=int(sizes[sizes > 1].sum()), duplicate_links=dup_links)
    return group, report


def assign_splits(group_of_pair: pd.Series, fractions=None, seed: int = config.SEED) -> pd.Series:
    """Greedy group assignment: largest groups first, each to the split furthest below target.

    Ties among equal-size groups are broken by a seeded shuffle, so the split is reproducible.
    """
    fractions = fractions or config.SPLIT_FRACTIONS
    names = list(fractions)
    sizes = group_of_pair.value_counts()
    rng = np.random.default_rng(seed)
    order = pd.DataFrame({"group": sizes.index, "size": sizes.to_numpy(),
                          "tie": rng.random(len(sizes))}).sort_values(["size", "tie"],
                                                                       ascending=[False, True])
    total = float(sizes.sum())
    filled = {n: 0 for n in names}
    split_of_group = {}
    for g, size in zip(order["group"], order["size"]):
        deficit = {n: fractions[n] - filled[n] / total for n in names}
        target = max(names, key=lambda n: deficit[n])
        split_of_group[g] = target
        filled[target] += size
    return group_of_pair.map(split_of_group).rename("split")


def load_splits(path=config.SPLITS_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/phase1_inspect_dataset.py")
    return pd.read_csv(path, dtype={"source_identity": str, "target_face": str})


def subset(splits: pd.DataFrame, split: str, n_pairs: int | None = None,
           seed: int = config.SEED) -> pd.DataFrame:
    """Rows of one split. With n_pairs, sample whole pairs (keeps REAL/FAKE exactly balanced)."""
    part = splits[splits["split"] == split]
    if n_pairs is not None:
        pair_ids = np.sort(part["pair_id"].unique())
        rng = np.random.default_rng(seed)
        chosen = rng.choice(pair_ids, size=min(n_pairs, len(pair_ids)), replace=False)
        part = part[part["pair_id"].isin(chosen)]
    return part.sort_values(["pair_id", "label"]).reset_index(drop=True)
