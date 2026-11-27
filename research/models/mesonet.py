"""Meso4 (Afchar et al., 2018) re-implemented in PyTorch with the official Keras weights.

Why a port: TensorFlow has no build for this Python version, so the official Keras model
(weights/mesonet_official/classifiers.py) cannot run directly. The PyTorch module below reproduces
it layer by layer, and `load_keras_weights` converts the official HDF5 weights.

Facts verified from the official repository (classifiers.py, pipeline.py, example.py):
    input           256 x 256 RGB, pixel values rescaled by 1/255 (ImageDataGenerator(rescale=1/255))
    blocks          Conv(8,3x3) Conv(8,5x5) Conv(16,5x5) Conv(16,5x5), each: conv -> ReLU -> BN -> maxpool
    pools           2, 2, 2, 4  (256 -> 128 -> 64 -> 32 -> 8), so 'same' padding adds nothing
    head            Flatten(8*8*16=1024) -> Dropout .5 -> Dense 16 -> LeakyReLU(.1) -> Dropout .5 -> Dense 1 sigmoid
    output label    flow_from_directory sorts class folders alphabetically: 'df' = 0, 'real' = 1,
                    so the sigmoid output is the score for REAL. We expose fake_score = 1 - output.

Keras -> PyTorch conversion details
    conv kernel     (kh, kw, in, out) -> (out, in, kh, kw)
    dense kernel    (in, out) -> (out, in)
    BN epsilon      Keras default 1e-3 (PyTorch default is 1e-5)
    flatten order   Keras flattens channels-last (H, W, C); we permute before flattening
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import config

INPUT_SIZE = 256


class Meso4(nn.Module):
    def __init__(self):
        super().__init__()

        def block(cin, cout, k, pool):
            return nn.Sequential(
                nn.Conv2d(cin, cout, k, padding=k // 2), nn.ReLU(inplace=True),
                nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01), nn.MaxPool2d(pool))

        self.b1 = block(3, 8, 3, 2)
        self.b2 = block(8, 8, 5, 2)
        self.b3 = block(8, 16, 5, 2)
        self.b4 = block(16, 16, 5, 4)
        self.drop1 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(1024, 16)
        self.act = nn.LeakyReLU(0.1)
        self.drop2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(16, 1)

    def forward_logit(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, 3, 256, 256) float in [0, 1]. Returns the pre-sigmoid logit for REAL."""
        x = self.b4(self.b3(self.b2(self.b1(x))))
        x = x.permute(0, 2, 3, 1).flatten(1)          # channels-last flatten, as Keras
        x = self.act(self.fc1(self.drop1(x)))
        return self.fc2(self.drop2(x)).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sigmoid score for REAL (the official model's output)."""
        return torch.sigmoid(self.forward_logit(x))


# ---------------------------------------------------------------------------------------------
# Official weights
# ---------------------------------------------------------------------------------------------

def read_keras_h5(path: Path) -> dict[str, np.ndarray]:
    """Read every weight tensor in a Keras 2 HDF5 weights file -> {"layer/param": array}.

    Uses pyfive (pure-Python HDF5 reader) because h5py has no wheel for this Python version.
    """
    import pyfive

    f = pyfive.File(str(path))
    out = {}

    def walk(group, prefix=""):
        for key in group.keys():
            obj = group[key]
            name = f"{prefix}/{key}" if prefix else key
            if hasattr(obj, "keys"):
                walk(obj, name)
            else:
                out[name] = np.asarray(obj[...], dtype=np.float32)

    walk(f)
    return out


def keras_layer_order(weights: dict[str, np.ndarray]) -> dict[str, list[str]]:
    """Group weight names by layer type in network order (conv2d_5 < conv2d_6 < ...)."""
    def layers(kind):
        names = sorted({k.split("/")[0] for k in weights if k.startswith(kind)},
                       key=lambda n: int(n.rsplit("_", 1)[1]))
        return names
    return {"conv": layers("conv2d_"), "bn": layers("batch_normalization_"), "dense": layers("dense_")}


def _param(weights, layer, name):
    matches = [v for k, v in weights.items() if k.startswith(layer + "/") and k.endswith(name + ":0")]
    if len(matches) != 1:
        raise KeyError(f"{layer}/{name}: found {len(matches)} tensors")
    return matches[0]


def load_keras_weights(model: Meso4, path: Path = config.MESO4_DF_H5) -> dict:
    """Copy official Keras weights into the PyTorch model. Returns a verification record."""
    w = read_keras_h5(path)
    order = keras_layer_order(w)
    if len(order["conv"]) != 4 or len(order["bn"]) != 4 or len(order["dense"]) != 2:
        raise ValueError(f"Unexpected layer structure in {path}: {order}")
    blocks = [model.b1, model.b2, model.b3, model.b4]
    with torch.no_grad():
        for blk, conv_name, bn_name in zip(blocks, order["conv"], order["bn"]):
            conv, bn = blk[0], blk[2]
            k = _param(w, conv_name, "kernel")
            if k.shape != (conv.kernel_size[0], conv.kernel_size[1], conv.in_channels, conv.out_channels):
                raise ValueError(f"{conv_name} kernel shape {k.shape} does not match {conv}")
            conv.weight.copy_(torch.from_numpy(k.transpose(3, 2, 0, 1).copy()))
            conv.bias.copy_(torch.from_numpy(_param(w, conv_name, "bias")))
            bn.weight.copy_(torch.from_numpy(_param(w, bn_name, "gamma")))
            bn.bias.copy_(torch.from_numpy(_param(w, bn_name, "beta")))
            bn.running_mean.copy_(torch.from_numpy(_param(w, bn_name, "moving_mean")))
            bn.running_var.copy_(torch.from_numpy(_param(w, bn_name, "moving_variance")))
        for lin, dname in zip([model.fc1, model.fc2], order["dense"]):
            k = _param(w, dname, "kernel")
            if k.shape != (lin.in_features, lin.out_features):
                raise ValueError(f"{dname} kernel shape {k.shape} does not match {lin}")
            lin.weight.copy_(torch.from_numpy(k.T.copy()))
            lin.bias.copy_(torch.from_numpy(_param(w, dname, "bias")))
    n_params = sum(int(np.prod(v.shape)) for v in w.values())
    n_model = sum(p.numel() for p in model.parameters()) + sum(
        b.numel() for name, b in model.named_buffers() if "running" in name)
    return {"source": str(path), "tensors": len(w), "values_in_file": n_params,
            "values_in_model": n_model, "layers": order}


def to_input(batch_rgb: list[np.ndarray] | np.ndarray) -> torch.Tensor:
    """uint8 RGB images -> (N,3,256,256) float in [0,1]. Resizes with bilinear if needed."""
    import cv2

    arrs = []
    for rgb in batch_rgb:
        if rgb.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
            rgb = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        arrs.append(rgb)
    x = np.stack(arrs).astype(np.float32) / 255.0
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


class MesoNetDetector:
    """Inference wrapper with a uniform interface: predict_fake_scores(list of RGB) -> array."""

    name = "MesoNet"

    def __init__(self, variant: str = "pretrained", checkpoint: Path | None = None,
                 temperature: float = 1.0):
        self.variant = variant
        self.model = Meso4()
        if variant == "pretrained":
            self.load_info = load_keras_weights(self.model)
        elif variant == "finetuned":
            ckpt = checkpoint or (config.CHECKPOINT_DIR / "meso4_deepguard_best.pt")
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state["model"])
            self.load_info = {"source": str(ckpt), "epoch": state.get("epoch")}
        else:
            raise ValueError(variant)
        self.model.eval()
        self.temperature = temperature

    @property
    def label(self) -> str:
        return f"MesoNet ({self.variant})"

    @torch.no_grad()
    def fake_logits(self, images, batch_size: int = 64) -> np.ndarray:
        """Logit for FAKE (= minus the logit for REAL), before temperature scaling."""
        out = []
        for i in range(0, len(images), batch_size):
            x = to_input(images[i:i + batch_size])
            out.append((-self.model.forward_logit(x)).numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def predict_fake_scores(self, images, batch_size: int = 64) -> np.ndarray:
        z = self.fake_logits(images, batch_size)
        return 1.0 / (1.0 + np.exp(-z / self.temperature))
