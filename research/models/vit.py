"""Vision Transformer detector: ImageNet-21k ViT-B/16 backbone + 2-class head trained on DeepGuard.

Backbone   google/vit-base-patch16-224-in21k (ImageNet-21k pre-training, no task head)
Input      RGB resized to 224 x 224 (bilinear, as the official image processor), x/255, then
           normalised with mean 0.5, std 0.5 per channel (values from the processor config)
Head       Linear(768 -> 2) on the final-layernorm [CLS] token; classes (0 REAL, 1 FAKE)

Training stages (scripts/phase7_vit.py)
    linear_probe   backbone frozen; only the head is trained on cached [CLS] features
    last_block     block 12 + final layernorm + head trained on cached block-11 outputs
                   (backbone blocks 1-11 frozen); used only if compute allows
fake logit = z_FAKE - z_REAL, so sigmoid(fake logit) equals softmax P(FAKE).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .. import config

BACKBONE_ID = "google/vit-base-patch16-224-in21k"
INPUT_SIZE = 224
HIDDEN = 768


def load_backbone():
    from transformers import ViTModel

    model = ViTModel.from_pretrained(BACKBONE_ID, add_pooling_layer=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def encoder_blocks(backbone) -> nn.ModuleList:
    """The 12 transformer blocks. transformers <5 exposes them as backbone.encoder.layer,
    newer versions as backbone.layers."""
    if hasattr(backbone, "layers"):
        return backbone.layers
    return backbone.encoder.layer


def run_block(block, h: torch.Tensor) -> torch.Tensor:
    out = block(h)
    return out[0] if isinstance(out, tuple) else out


def to_input(images) -> torch.Tensor:
    arrs = []
    for rgb in images:
        if rgb.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
            rgb = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        arrs.append(rgb)
    x = np.stack(arrs).astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def cls_features(backbone, images, batch_size: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(images), batch_size):
        h = backbone(pixel_values=to_input(images[i:i + batch_size])).last_hidden_state
        out.append(h[:, 0].numpy())
    return np.concatenate(out) if out else np.zeros((0, HIDDEN), np.float32)


@torch.no_grad()
def block_inputs(backbone, images, upto: int = 11, batch_size: int = 32) -> np.ndarray:
    """Hidden states after `upto` encoder blocks (input to block upto+1), float16."""
    out = []
    for i in range(0, len(images), batch_size):
        hs = backbone(pixel_values=to_input(images[i:i + batch_size]),
                      output_hidden_states=True).hidden_states
        out.append(hs[upto].numpy().astype(np.float16))
    return np.concatenate(out)


class ViTDetector:
    """Uniform interface: fake_logits(list of RGB) / predict_fake_scores(list of RGB)."""

    name = "ViT"

    def __init__(self, checkpoint: Path | None = None, temperature: float = 1.0, backbone=None):
        ckpt_path = checkpoint or default_checkpoint()
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.variant = state["stage"]
        self.backbone = backbone or load_backbone()
        if state.get("block_state"):
            encoder_blocks(self.backbone)[-1].load_state_dict(state["block_state"])
            self.backbone.layernorm.load_state_dict(state["layernorm_state"])
        self.head = nn.Linear(HIDDEN, 2)
        self.head.load_state_dict(state["head"])
        self.head.eval()
        self.temperature = temperature
        self.load_info = {"source": str(ckpt_path), "stage": self.variant, "epoch": state.get("epoch")}

    @property
    def label(self) -> str:
        return f"ViT-B/16 ({self.variant})"

    @torch.no_grad()
    def fake_logits(self, images, batch_size: int = 32) -> np.ndarray:
        z = self.head(torch.from_numpy(cls_features(self.backbone, images, batch_size)))
        return (z[:, 1] - z[:, 0]).numpy()

    def predict_fake_scores(self, images, batch_size: int = 32) -> np.ndarray:
        z = self.fake_logits(images, batch_size)
        return 1.0 / (1.0 + np.exp(-z / self.temperature))


SELECTION_JSON = config.RESULTS_DIR / "phase7" / "vit_selection.json"


def default_checkpoint() -> Path:
    """The stage selected by validation loss in phase 7 (recorded in vit_selection.json)."""
    import json

    if SELECTION_JSON.exists():
        return config.CHECKPOINT_DIR / json.loads(SELECTION_JSON.read_text())["checkpoint"]
    p = config.CHECKPOINT_DIR / "vit_linear_probe_best.pt"
    if p.exists():
        return p
    raise FileNotFoundError("No ViT checkpoint. Run: python scripts/phase7_vit.py")
